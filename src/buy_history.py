"""Buy The Odds API's historical closing lines for finished games of this season or an earlier one, with ten books
named in every call, and keep them in the private repository. A dry run by default: credits are only spent with --buy.

    python src/buy_history.py --season 2025 --weeks 5-18 --markets attempts                  # the games, what is bought, the most it can cost
    python src/buy_history.py --season 2025 --weeks 5-18 --markets attempts --buy --limit 1  # buy one game first and check what it cost
    python src/buy_history.py --season 2025 --weeks 5-18 --markets attempts --buy            # buy the rest, never into the reserve
    python src/buy_history.py --adopt                                                         # copy the earlier two-book purchases into the same store
    python src/private_logs.py --push                                                         # send what was bought to the private repository

--markets takes any of: attempts, rush_yds, receptions, reception_yds, td, or "others" (the four that are not
attempts) or "all". --weeks takes numbers and ranges: 5-9, or 5 6 7.

Costs (the-odds-api.com/liveapi/guides/v4 and its historical odds page, read 2026-12-17):
    /historical/sports/{sport}/events               1 credit for a week's list of games
    /historical/sports/{sport}/events/{id}/odds     10 for each market, for each group of up to ten bookmakers
Ten books are named (fetch_odds.BOOKMAKERS and LOG_BOOKS), so a game costs 10 a market, the price of two books. A call
that costs more than that stops the purchase at once. Snapshots are 5 minutes apart and the one returned is the last
at or before the time asked for: kickoff minus 5 minutes here, or an hour before kickoff when that one has no lines.

The reserve: before every paid call the balance The Odds API reported on the call before it is checked, and the call
is not made if it could leave fewer than --reserve credits (3,000 unless told otherwise). The first balance comes
from a free call. Without a reported balance nothing is bought.

Where it goes: private_logs/history/<season>/<event id>.<markets>.json.gz, one file for each call, the response as it
came, and private_logs/history/<season>/events/ for the weeks' lists of games, so a later pass does not pay for a list
twice. private_logs/ is a clone of the private repository (src/private_logs.py) and is in .gitignore here: these are
the books' prices, and The Odds API's terms do not allow republishing them. Every paid call is a row in
logs/odds_credits.csv, which holds what was asked and what it cost, and no prices.

A game is never bought twice for the same market with ten books. A game with no lines in either snapshot is written
down as asked, so it is not asked again. The earlier purchases (backfill_volume.py and backfill_td.py, two books, kept
in data/odds/history/ on this PC only) are copied in by --adopt; a market they hold can still be bought with ten books.

props() hands everything bought to the back-test (src/backtest_history.py) as one table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

import pandas as pd

import backfill_volume
import fetch_nflverse as nfl
import fetch_odds as odds
from common import PRIVATE_LOGS, az, utc_now

BOOKS = odds.BOOKMAKERS + odds.LOG_BOOKS  # ten: one bookmaker group, so the price of two
STORE = PRIVATE_LOGS / "history"
MARKET_OF = {"attempts": "player_rush_attempts", "rush_yds": "player_rush_yds", "receptions": "player_receptions",
             "reception_yds": "player_reception_yds", "td": "player_anytime_td"}
SHORT = {"player_rush_attempts": "att", "player_rush_yds": "ruyd", "player_receptions": "rec",
         "player_reception_yds": "reyd", "player_anytime_td": "td"}
SETS = {"others": ("rush_yds", "receptions", "reception_yds", "td"), "all": tuple(MARKET_OF)}
PER_MARKET = 10  # credits for one market of one game, for up to ten named books
RESERVE = 3000  # credits a purchase never goes below
LEAD, RETRY_LEAD, OVER_AFTER = backfill_volume.LEAD, backfill_volume.RETRY_LEAD, backfill_volume.OVER_AFTER
PAUSE = 0.4  # seconds between calls, to stay well inside the rate limit
MAX_FAILS = 3  # calls that fail one after another before the purchase gives up
OLD_FOLDERS = (backfill_volume.HISTORY_DIR, backfill_volume.HISTORY_DIR / "td")  # the two-book purchases, see adopt()
PROPS_COLUMNS = odds.PROP_COLUMNS + ["snapshot_utc", "season", "named"]  # what props() hands over


# ------------------------------------------------------------------ the store


def season_dir(season: int) -> Path:
    return STORE / str(season)


def tag_of(markets: tuple[str, ...]) -> str:
    """The part of a file's name that says which markets the call asked for: "att", or "ruyd+rec+reyd+td"."""
    return "+".join(SHORT[market] for market in MARKET_OF.values() if market in markets)


write_record, read_record = odds.write_packed, odds.read_packed  # one gzipped response; the same record, the same bytes


def records(season: int | None = None) -> Iterator[tuple[Path, dict]]:
    """Every response in the store, or one season's: (file, record), the ten-book purchases before the others."""
    folders = [season_dir(season)] if season is not None else sorted(path for path in STORE.glob("*") if path.is_dir())
    for folder in folders:
        found = [(path, read_record(path)) for path in sorted(folder.glob("*.json.gz"))]
        yield from sorted(found, key=lambda item: (-len(books_asked(item[1])), item[0].name))


def books_asked(record: dict) -> tuple[str, ...]:
    return tuple(filter(None, str(record.get("params", {}).get("bookmakers", "")).split(",")))


def markets_asked(record: dict) -> tuple[str, ...]:
    return tuple(filter(None, str(record.get("params", {}).get("markets", "")).split(",")))


def game_of(record: dict) -> dict | None:
    """The game a record is for: The Odds API's event, from the lines it returned or, when there were none, from the
    week's list of games."""
    event = record.get("data") or record.get("event") or {}
    return event if event.get("home_team") and event.get("away_team") else None


def bought(season: int) -> dict[tuple[str, str], dict[str, Path]]:
    """(away, home) -> {market: the file that holds it}, for the markets one season's games were asked for with all
    ten books. Two teams meet once at each one's home in a regular season, so the pair names the game."""
    found: dict[tuple[str, str], dict[str, Path]] = {}
    for path, record in records(season):
        event = game_of(record)
        if event is None or not set(BOOKS) <= set(books_asked(record)):
            continue
        for market in markets_asked(record):
            found.setdefault((odds._abbr(event["away_team"]), odds._abbr(event["home_team"])), {}).setdefault(market, path)
    return found


def props(season: int | None = None) -> pd.DataFrame:
    """Everything bought as one table: fetch_odds' props columns, then "snapshot_utc" (the time the lines are from),
    "season" and "named" (how many books the purchase named: 10, or 2 for an earlier one). A book's lines in a market
    are taken from one purchase only: the ten-book one when the same game was bought both ways."""
    rows, taken = [], set()
    for path, record in records(season):
        if game_of(record) is None or not record.get("data"):
            continue
        here = set()
        for row in odds._prop_rows(record):
            mark = (row["event_id"], row["book"], row["market"])
            if mark in taken:
                continue
            here.add(mark)
            rows.append({**row, "snapshot_utc": record.get("snapshot_utc") or record["fetched_utc"], "season": int(path.parent.name),
                         "named": len(books_asked(record))})
        taken |= here
    return pd.DataFrame(rows, columns=PROPS_COLUMNS)


season_of = odds.season_of  # January's and February's games end the season that started the year before


def adopt() -> int:
    """Copy the earlier two-book purchases (data/odds/history/ and its td/ folder, on this PC only) into the store,
    each response as it is. Returns how many were copied; one that is there already is left alone."""
    copied = 0
    for folder in OLD_FOLDERS:
        for path in sorted(folder.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            event = game_of(record)
            markets = tuple(market for market in markets_asked(record) if market in SHORT)
            if event is None or not markets:
                continue
            dest = season_dir(season_of(event["commence_time"])) / f"{event['id']}.{tag_of(markets)}.two.json.gz"
            if not dest.exists():
                write_record(dest, record)
                copied += 1
    return copied


# ------------------------------------------------------------------ the games


def parse_weeks(texts: list[str]) -> list[int]:
    """["5-9", "12"] -> [5, 6, 7, 8, 9, 12]."""
    weeks: set[int] = set()
    for text in texts:
        first, _, last = text.partition("-")
        if not first.isdigit() or (last and not last.isdigit()) or (not last and "-" in text):
            raise ValueError(f"not a week or a range of weeks: {text!r}")
        low, high = int(first), int(last or first)
        if low > high:
            raise ValueError(f"a range of weeks must run upward: {text!r}")
        weeks.update(range(low, high + 1))
    return sorted(weeks)


def parse_markets(names: list[str]) -> tuple[str, ...]:
    """["others"] or ["attempts", "td"] -> The Odds API's market keys, in MARKET_OF's order."""
    wanted: set[str] = set()
    for name in names:
        if name not in MARKET_OF and name not in SETS:
            raise ValueError(f"not a market: {name!r} (use {', '.join([*MARKET_OF, *SETS])})")
        wanted.update(MARKET_OF[short] for short in SETS.get(name, (name,)))
    return tuple(market for market in MARKET_OF.values() if market in wanted)


def finished_games(season: int, weeks: list[int], now: datetime) -> pd.DataFrame:
    """One season's regular-season games in `weeks` that are over, earliest first, with their kickoff in UTC."""
    games = nfl.load("schedules", ["game_id", "season", "game_type", "week", "gameday", "gametime", "away_team", "home_team"])
    games = games[(games["season"] == season) & (games["game_type"] == "REG") & games["week"].isin(weeks)].copy()
    games["kick"] = nfl.kickoff_arizona(games).dt.tz_convert("UTC")
    return games[games["kick"] < now - OVER_AFTER].sort_values(["kick", "game_id"]).reset_index(drop=True)


def last_balance() -> int | None:
    """The balance on the last row of the credit log, for the dry run: nothing is called to find it."""
    try:
        left = pd.read_csv(odds.CREDIT_LOG, usecols=["remaining"])["remaining"].dropna()
    except (OSError, ValueError):
        return None
    return int(left.iloc[-1]) if len(left) else None


# ---------------------------------------------------------------- the purchase


class Budget:
    """What may still be spent: never into the reserve, never past the cap. `remaining` is the balance The Odds API
    reported on the last call."""

    def __init__(self, remaining: int, reserve: int, cap: int | None = None) -> None:
        self.remaining, self.reserve, self.cap, self.spent = remaining, reserve, cap, 0

    def room(self, cost: int) -> bool:
        return self.remaining - cost >= self.reserve and (self.cap is None or self.spent + cost <= self.cap)

    def why_not(self, cost: int) -> str:
        if self.remaining - cost < self.reserve:
            return f"the next call could leave {self.remaining - cost:,} credits, under the reserve of {self.reserve:,}"
        return f"the next call could take the spend past the cap of {self.cap:,}"

    def took(self, credits: dict, most: int) -> int:
        """Count one call. A call that reports no cost is counted at the most it could have cost."""
        cost = credits.get("cost")
        cost = most if cost is None else cost
        self.spent += cost
        self.remaining = self.remaining - cost if credits.get("remaining") is None else credits["remaining"]
        return cost


class Dear(RuntimeError):
    """A call cost more than ten credits a market: the purchase stops so it can be looked at."""


def balance(key: str) -> int | None:
    """The balance now, from a call that costs nothing (the list of coming games)."""
    _, credits = odds.api_get(f"/sports/{odds.SPORT}/events", {"dateFormat": "iso"}, key)
    return credits.get("remaining")


def week_events(key: str, season: int, week: int, first_kick: datetime, budget: Budget) -> list[dict] | None:
    """The games The Odds API listed an hour before a week's first kickoff: from the store when the list was bought
    before, else for 1 credit. None when the reserve or the cap leaves no room for the call."""
    path = season_dir(season) / "events" / f"week{week:02d}.json.gz"
    if path.exists():
        return read_record(path)["data"]
    if not budget.room(1):
        return None
    params = {"dateFormat": "iso", "date": odds._z(first_kick - timedelta(hours=1))}
    data, credits = odds.api_get(f"/historical/sports/{odds.SPORT}/events", params, key)
    odds._log("historical events", credits)
    budget.took(credits, 1)
    events = data.get("data") or []
    if events:
        write_record(path, {"fetched_utc": utc_now().isoformat(timespec="seconds"), "snapshot_utc": data.get("timestamp"),
                            "params": params, "credits": credits, "data": events})
    return events


def _teams(event: dict) -> tuple[str, str] | None:
    """(away, home) as the schedule writes them, or None for a listed game between teams it does not know."""
    try:
        return odds._abbr(event["away_team"]), odds._abbr(event["home_team"])
    except (odds.OddsApiError, KeyError):
        return None


def find_event(events: list[dict], away: str, home: str, kick: datetime) -> dict | None:
    """The listed game between these two teams that kicks off nearest `kick`, if it is within 12 hours of it."""
    same = [event for event in events if _teams(event) == (away, home)]
    best = min(same, key=lambda event: abs(odds._kickoff(event) - kick), default=None)
    return best if best is not None and abs(odds._kickoff(best) - kick) <= timedelta(hours=12) else None


def buy_game(key: str, event: dict, kick: datetime, markets: tuple[str, ...], folder: Path, budget: Budget) -> tuple[dict | None, int]:
    """One game's lines in `markets` at the last snapshot before kickoff, all ten books named, saved in `folder`.
    Returns (the saved record, credits spent); the record is None, and nothing is saved, when the reserve or the
    cap stopped either call. A game with no lines in either snapshot is saved too, with no lines, so it is not asked
    again."""
    most, spent, record = PER_MARKET * len(markets), 0, None
    stub = {name: event[name] for name in ("id", "home_team", "away_team", "commence_time")}
    for lead in (LEAD, RETRY_LEAD):
        if not budget.room(most):
            return None, spent
        endpoint = f"/historical/sports/{odds.SPORT}/events/{event['id']}/odds"
        params = {"bookmakers": ",".join(BOOKS), "markets": ",".join(markets), "oddsFormat": "american",
                  "dateFormat": "iso", "date": odds._z(kick - lead)}
        data, credits = odds.api_get(endpoint, params, key)
        found = data.get("data") or {}
        returned = {market["key"] for book in found.get("bookmakers", []) for market in book.get("markets", [])}
        odds._log("historical props", credits, event, asked=len(markets), returned=len(returned))
        cost = budget.took(credits, most)
        spent += cost
        time.sleep(PAUSE)
        record = {"fetched_utc": utc_now().isoformat(timespec="seconds"), "snapshot_utc": data.get("timestamp"),
                  "endpoint": endpoint, "params": params, "credits": credits, "event": stub, "data": found if returned else None}
        if cost > most:
            write_record(folder / f"{event['id']}.{tag_of(markets)}.json.gz", record)
            raise Dear(f"{odds._matchup(event)} cost {cost} credits, more than the {most} expected")
        if returned:
            break
    write_record(folder / f"{event['id']}.{tag_of(markets)}.json.gz", record)
    return record, spent


def _counts(record: dict) -> str:
    """"att 9 books", or "ruyd 9, rec 9, reyd 10, td 8 books": how many books posted each market."""
    books: dict[str, set[str]] = {}
    for book in (record.get("data") or {}).get("bookmakers", []):
        for market in book.get("markets", []):
            if market.get("outcomes"):
                books.setdefault(market["key"], set()).add(book["key"])
    parts = [f"{SHORT[market]} {len(books.get(market, ()))}" for market in markets_asked(record)]
    return ", ".join(parts) + " books"


def _shown(path: Path) -> str:
    return backfill_volume._shown(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Buy historical closing lines for finished games, ten books in every call.")
    parser.add_argument("--season", type=int, default=None, help="the season the games are from (this season unless told otherwise)")
    parser.add_argument("--weeks", nargs="+", default=None, help="weeks and ranges of weeks, e.g. 5-9 or 5 6 7")
    parser.add_argument("--markets", nargs="+", default=None, help=f"any of: {', '.join([*MARKET_OF, *SETS])}")
    parser.add_argument("--buy", action="store_true", help="spend credits (without it, a free dry run)")
    parser.add_argument("--reserve", type=int, default=RESERVE, help=f"never leave fewer credits than this (default {RESERVE:,})")
    parser.add_argument("--max-credits", type=int, default=None, help="never spend more than this in one go")
    parser.add_argument("--limit", type=int, default=None, help="buy at most this many games")
    parser.add_argument("--adopt", action="store_true", help="copy the earlier two-book purchases into the store, and nothing else")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.adopt:
        copied = adopt()
        print(f"{copied} earlier purchases copied into {_shown(STORE)}. Send them with: python src/private_logs.py --push")
        return 0
    if not args.weeks or not args.markets:
        parser.error("--weeks and --markets are needed (or --adopt)")
    try:
        weeks, markets = parse_weeks(args.weeks), parse_markets(args.markets)
    except ValueError as problem:
        parser.error(str(problem))
    season = nfl.run_info()["current_season"] if args.season is None else args.season
    folder, per_game = season_dir(season), PER_MARKET * len(markets)

    games = finished_games(season, weeks, utc_now())
    have = bought(season) if folder.exists() else {}
    games["have"] = [have.get((g.away_team, g.home_team), {}) for g in games.itertuples()]
    games["to_buy"] = [tuple(market for market in markets if market not in g.have) for g in games.itertuples()]
    wanted = games[games["to_buy"].map(bool)]
    if args.limit is not None:
        wanted = wanted.head(args.limit)
    chosen = set(wanted["game_id"])
    lists = [week for week in sorted(wanted["week"].unique()) if not (folder / "events" / f"week{week:02d}.json.gz").exists()]
    most = len(lists) + sum(PER_MARKET * len(g.to_buy) for g in wanted.itertuples())
    names = ", ".join(name for name, market in MARKET_OF.items() if market in markets)
    print(f"\nHISTORICAL LINES, TEN BOOKS | {az(utc_now())} | season {season}, weeks {', '.join(map(str, weeks))} | {names}")
    print("books named in every call: " + ", ".join(odds.BOOK_TITLES[book] for book in BOOKS))
    for week, part in games.groupby("week"):
        print(f"\nweek {week}: {len(part)} finished games")
        for g in part.itertuples():
            if not g.to_buy:
                record = read_record(g.have[markets[0]])
                seen = record.get("snapshot_utc")
                state = ("bought, no lines in either snapshot" if not record.get("data") else
                         f"bought: snapshot {az(datetime.fromisoformat(seen.replace('Z', '+00:00')))}" if seen else "bought")
            elif g.game_id not in chosen:
                state = "not bought (--limit)"
            else:
                state = "to buy" if len(g.to_buy) == len(markets) else "to buy: " + ", ".join(SHORT[market] for market in g.to_buy)
            print(f"  {g.away_team + '@' + g.home_team:<9}{az(g.kick.to_pydatetime()):<26} {state}")
    print(f"\n{len(wanted)} games to buy: at most {most:,} credits ({len(lists)} for the weeks' lists of games, "
          f"{per_game} a game); reserve {args.reserve:,}" + (f"; cap {args.max_credits:,}" if args.max_credits is not None else ""))
    if not args.buy:
        left = last_balance()
        if left is not None:
            print(f"balance on the last logged call: {left:,}, so {max(left - args.reserve, 0):,} can be spent")
        print("Dry run: nothing was bought. Add --buy to spend.")
        return 0
    if wanted.empty:
        print("Nothing to buy.")
        return 0

    key, source = odds.load_key()
    print(f"key loaded from {source} (not shown)")
    left = balance(key)
    if left is None:
        print("The Odds API did not report the balance, so the reserve could not be kept: nothing was bought.")
        return 1
    budget = Budget(left, args.reserve, args.max_credits)
    print(f"balance now: {left:,}, so {max(left - args.reserve, 0):,} can be spent\n")
    done, empty, missing, fails, stopped = 0, [], [], 0, None
    try:
        for week in sorted(wanted["week"].unique()):
            part = wanted[wanted["week"] == week]
            events = week_events(key, season, int(week), part["kick"].min().to_pydatetime(), budget)
            if events is None:
                stopped = budget.why_not(1)
                break
            for g in part.itertuples():
                kick, name = g.kick.to_pydatetime(), f"{g.away_team}@{g.home_team}"
                event = find_event(events, g.away_team, g.home_team, kick)
                if event is None:
                    missing.append(name)
                    print(f"  {name}: not in The Odds API's list of games for week {week}, skipped")
                    continue
                if not budget.room(PER_MARKET * len(g.to_buy)):
                    stopped = budget.why_not(PER_MARKET * len(g.to_buy))
                    break
                try:
                    record, cost = buy_game(key, event, kick, g.to_buy, folder, budget)
                except odds.OddsApiError as problem:
                    fails += 1
                    print(f"  {name}: {problem}")
                    if fails >= MAX_FAILS:
                        stopped = f"{MAX_FAILS} calls failed one after another"
                        break
                    continue
                fails = 0
                if record is None:
                    stopped = budget.why_not(PER_MARKET * len(g.to_buy))
                    break
                if not record.get("data"):
                    empty.append(name)
                    print(f"  {name:<9}no lines in either snapshot ({cost} credits)")
                    continue
                done += 1
                seen = az(datetime.fromisoformat(record["snapshot_utc"].replace("Z", "+00:00")))
                print(f"  {name:<9}snapshot {seen:<26} {cost} credits | {_counts(record)} | {budget.remaining:,} left")
            if stopped:
                break
    except Dear as problem:
        print(f"  {problem}: stopping to check")
        print(f"\nbought {done} games; spent {budget.spent:,} credits; balance {budget.remaining:,}")
        return 1
    if stopped:
        print(f"  stopping: {stopped}")
    print(f"\nbought {done} games" + (f"; no lines for {', '.join(empty)}" if empty else "")
          + (f"; not listed: {', '.join(missing)}" if missing else "") + f"; spent {budget.spent:,} credits; balance {budget.remaining:,}")
    print(f"saved to {_shown(folder)} (the private folder, not committed here); credit log: {_shown(odds.CREDIT_LOG)}")
    print("Send it to the private repository with: python src/private_logs.py --push")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
