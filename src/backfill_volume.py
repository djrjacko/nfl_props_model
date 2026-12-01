"""Buy The Odds API's historical rush attempts and receptions lines for finished games, at the last snapshot before
kickoff, to back-test model.VOLUME_ANCHOR. A dry run by default: credits are only spent with --buy.

    python src/backfill_volume.py --weeks 10 11 12                    # the games, what is cached, the most it can cost
    python src/backfill_volume.py --weeks 10 11 12 --buy --limit 1    # buy one game first and check what it cost
    python src/backfill_volume.py --weeks 10 11 12 --buy              # buy the rest, never more than --max-credits

Costs (the-odds-api.com/liveapi/guides/v4, read 2026-11-30):
    /historical/sports/{sport}/events               1 credit; nothing when no events are found
    /historical/sports/{sport}/events/{id}/odds     10 x markets returned x bookmaker groups: 20 for both markets
A response with no lines costs nothing. Snapshots are 5 minutes apart and the one returned is the last at or before
the time asked for: kickoff minus 5 minutes here, or an hour before kickoff when that snapshot has no lines.

A game whose lines are already cached is never bought: data/odds/history/ (what this script bought) or the live
props cache in data/odds/props/, which still holds the pull of 2026-11-25 for four Thanksgiving games. Both folders
are gitignored like the rest of the odds cache, and every paid call is a row in logs/odds_credits.csv.

src/backfill_td.py buys anytime TD prices the same way, through run() below, into data/odds/history/td/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

import fetch_nflverse as nfl
import fetch_odds as odds
from common import az, utc_now

HISTORY_DIR = odds.CACHE_DIR / "history"
MARKETS = ("player_rush_attempts", "player_receptions")  # model.VOLUME_MARKETS
LEAD = timedelta(minutes=5)  # the snapshot asked for: this long before kickoff
RETRY_LEAD = timedelta(hours=1)  # asked once more, this early, when the first snapshot has no lines
OVER_AFTER = timedelta(hours=4)  # a game is treated as over this long after kickoff
DEFAULT_MAX_CREDITS = 800


def finished_games(weeks: list[int], now: datetime) -> pd.DataFrame:
    """This season's games in `weeks` that are over, earliest first, with their kickoff in UTC."""
    games = nfl.load("schedules", ["game_id", "season", "week", "gameday", "gametime", "away_team", "home_team"])
    games = games[(games["season"] == nfl.run_info()["current_season"]) & games["week"].isin(weeks)].copy()
    games["kick"] = nfl.kickoff_arizona(games).dt.tz_convert("UTC")
    return games[games["kick"] < now - OVER_AFTER].sort_values(["kick", "game_id"]).reset_index(drop=True)


def game_key(away: str, home: str, kickoff_utc: str) -> tuple[str, str, str]:
    return away, home, kickoff_utc[:10]


def cached_records(markets: tuple[str, ...] | None = None, folders: tuple[Path, ...] | None = None) -> dict[tuple[str, str, str], Path]:
    """(away, home, kickoff date in UTC) -> the cached response that holds lines in one of `markets` (attempts or
    receptions unless told otherwise) for that game: one bought as history, else one from a live pull."""
    markets = MARKETS if markets is None else markets
    found: dict[tuple[str, str, str], Path] = {}
    for folder in ((HISTORY_DIR, odds.PROPS_DIR) if folders is None else folders):
        for path in sorted(folder.glob("*.json")):
            event = json.loads(path.read_text(encoding="utf-8")).get("data") or {}
            returned = {m["key"] for b in event.get("bookmakers", []) for m in b.get("markets", [])}
            if event.get("home_team") and returned & set(markets):
                found.setdefault(game_key(odds._abbr(event["away_team"]), odds._abbr(event["home_team"]), event["commence_time"]), path)
    return found


def history_props(folders: tuple[Path, ...] | None = None) -> pd.DataFrame:
    """Every cached game's lines as one table (fetch_odds' props columns plus "snapshot_utc", the time the lines are
    from): the bought snapshots, then the live pulls of games not bought."""
    rows, seen = [], set()
    for folder in ((HISTORY_DIR, odds.PROPS_DIR) if folders is None else folders):
        for path in sorted(folder.glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            event = record.get("data") or {}
            if not event.get("home_team") or event["id"] in seen:
                continue
            seen.add(event["id"])
            snapshot = record.get("snapshot_utc") or record["fetched_utc"]
            rows += [{**row, "snapshot_utc": snapshot} for row in odds._prop_rows(record)]
    return pd.DataFrame(rows, columns=odds.PROP_COLUMNS + ["snapshot_utc"])


def week_events(key: str, first_kick: datetime) -> tuple[list[dict], dict]:
    """The events The Odds API listed an hour before a week's first kickoff (1 credit)."""
    params = {"dateFormat": "iso", "date": odds._z(first_kick - timedelta(hours=1))}
    data, credits = odds.api_get(f"/historical/sports/{odds.SPORT}/events", params, key)
    odds._log("historical events", credits)
    return (data.get("data") or []), credits


def buy_lines(key: str, event: dict, kick: datetime, markets: tuple[str, ...] | None = None,
              folder: Path | None = None) -> tuple[dict | None, int, dict]:
    """One game's lines in `markets` (attempts and receptions unless told otherwise) at the last snapshot before
    kickoff, saved in `folder`. Returns (saved record or None, credits spent, the usage headers of the last call)."""
    markets, folder = MARKETS if markets is None else markets, HISTORY_DIR if folder is None else folder
    spent, credits = 0, {}
    for lead in (LEAD, RETRY_LEAD):
        endpoint = f"/historical/sports/{odds.SPORT}/events/{event['id']}/odds"
        params = {"bookmakers": ",".join(odds.BOOKMAKERS), "markets": ",".join(markets), "oddsFormat": "american",
                  "dateFormat": "iso", "date": odds._z(kick - lead)}
        data, credits = odds.api_get(endpoint, params, key)
        found = data.get("data") or {}
        returned = {m["key"] for b in found.get("bookmakers", []) for m in b.get("markets", [])}
        odds._log("historical props", credits, event, asked=len(markets), returned=len(returned))
        spent += credits.get("cost") or 0
        time.sleep(0.4)  # stay well inside the rate limit
        if returned:
            record = {"fetched_utc": utc_now().isoformat(timespec="seconds"), "snapshot_utc": data.get("timestamp"),
                      "endpoint": endpoint, "params": params, "credits": credits, "data": found}
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{event['id']}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
            return record, spent, credits
    return None, spent, credits


def main(argv: list[str] | None = None) -> int:
    return run(argv, markets=MARKETS, folder=HISTORY_DIR, also=(odds.PROPS_DIR,), title="HISTORICAL VOLUME LINES",
               noun="attempts or receptions lines", about="Buy historical attempts and receptions lines for finished games.",
               default_cap=DEFAULT_MAX_CREDITS)


def run(argv: list[str] | None, markets: tuple[str, ...], folder: Path, also: tuple[Path, ...], title: str, noun: str,
        about: str, default_cap: int) -> int:
    """The dry run or the purchase for one set of markets: bought into `folder`, and never a game whose lines are
    in `folder` or in one of `also` already."""
    parser = argparse.ArgumentParser(description=about)
    parser.add_argument("--weeks", type=int, nargs="+", required=True, help="weeks of this season, e.g. 10 11 12")
    parser.add_argument("--buy", action="store_true", help="spend credits (without it, a free dry run)")
    parser.add_argument("--max-credits", type=int, default=default_cap, help="never spend more than this")
    parser.add_argument("--limit", type=int, default=None, help="buy at most this many games")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    per_game = 10 * len(markets)  # every market returned, one bookmaker group (DraftKings and FanDuel)

    games = finished_games(args.weeks, utc_now())
    have = cached_records(markets, (folder, *also))
    games["cached"] = [have.get(game_key(g.away_team, g.home_team, g.kick.strftime("%Y-%m-%d"))) for g in games.itertuples()]
    wanted = games[games["cached"].isna()]
    if args.limit is not None:
        wanted = wanted.head(args.limit)
    weeks_to_list = sorted(wanted["week"].unique())
    most = len(weeks_to_list) + per_game * len(wanted)
    print(f"\n{title} | {az(utc_now())} | weeks {', '.join(map(str, args.weeks))}")
    for week, part in games.groupby("week"):
        print(f"\nweek {week}: {len(part)} finished games")
        for g in part.itertuples():
            if g.cached is None:
                state = "to buy" if g.game_id in set(wanted["game_id"]) else "not bought (--limit)"
            else:
                record = json.loads(Path(g.cached).read_text(encoding="utf-8"))
                state = (f"cached: snapshot {az(datetime.fromisoformat(record['snapshot_utc'].replace('Z', '+00:00')))}"
                         if record.get("snapshot_utc") else f"cached: live pull {az(datetime.fromisoformat(record['fetched_utc']))}")
            print(f"  {g.away_team + '@' + g.home_team:<9}{az(g.kick.to_pydatetime()):<26} {state}")
    print(f"\n{len(wanted)} games to buy: at most {most} credits ({len(weeks_to_list)} for the events lists, "
          f"{per_game} per game); cap {args.max_credits}")
    if not args.buy:
        print("Dry run: nothing was bought. Add --buy to spend.")
        return 0
    if most > args.max_credits and args.limit is None:
        print(f"That could pass the cap of {args.max_credits}; the purchase stops before it would.")
    key, source = odds.load_key()
    print(f"key loaded from {source} (not shown)\n")
    spent, credits, bought, empty = 0, {}, 0, []
    for week in weeks_to_list:
        part = wanted[wanted["week"] == week]
        if spent + 1 > args.max_credits:
            break
        events, credits = week_events(key, part["kick"].min().to_pydatetime())
        spent += credits.get("cost") or 0
        by_teams = {(odds._abbr(e["away_team"]), odds._abbr(e["home_team"])): e for e in events}
        for g in part.itertuples():
            event = by_teams.get((g.away_team, g.home_team))
            if event is None or abs(odds._kickoff(event) - g.kick.to_pydatetime()) > timedelta(hours=12):
                print(f"  {g.away_team}@{g.home_team}: not in The Odds API's events list for that week, skipped")
                continue
            if spent + per_game > args.max_credits:
                print(f"  stopping: the next game could take the spend past the cap of {args.max_credits}")
                break
            record, cost, credits = buy_lines(key, event, g.kick.to_pydatetime(), markets, folder)
            spent += cost
            if bought == 0 and record and cost > per_game:
                print(f"  {g.away_team}@{g.home_team} cost {cost} credits, more than the {per_game} expected: stopping to check")
                return 1
            if record is None:
                empty.append(f"{g.away_team}@{g.home_team}")
                print(f"  {g.away_team}@{g.home_team}: no {noun} in either snapshot ({cost} credits)")
                continue
            bought += 1
            table = pd.DataFrame(odds._prop_rows(record), columns=odds.PROP_COLUMNS)
            counts = ", ".join(f"{market.replace('player_', '')} {book}: {n}" for (market, book), n
                               in table.groupby(["market", "book"])["player"].nunique().items())
            snapshot = az(datetime.fromisoformat(record["snapshot_utc"].replace("Z", "+00:00")))
            print(f"  {g.away_team + '@' + g.home_team:<9}snapshot {snapshot:<26} {cost} credits | players: {counts}")
    print(f"\nbought {bought} games" + (f"; no lines for {', '.join(empty)}" if empty else "") + f"; spent {spent} credits. "
          + odds._credit_line(credits))
    print(f"saved to {_shown(folder)} (not committed); credit log: {_shown(odds.CREDIT_LOG)}")
    return 0


def _shown(path: Path) -> str:
    """A path as the project would write it, when it is inside the project."""
    try:
        return str(path.relative_to(odds.ROOT))
    except ValueError:
        return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
