"""What the bought closing lines say: which books post each market, a walk-forward back-test of the model on every
bought game, and how lines that sit apart from the other books' turned out. Then the same count of books for the
live pulls. It reads the private store that src/buy_history.py fills, the record the board runs keep and the
nflverse files on this machine. Nothing is called and nothing is written.

    python src/backtest_history.py                    # every part, every season bought
    python src/backtest_history.py --season 2025      # one season
    python src/backtest_history.py --only backtest    # one part: books, backtest, outliers or live

THE BACK-TEST prices each bought game the way a board run would have, with today's model and switches:

  - only the two books the board is priced on (fetch_odds.BOOKMAKERS); the other eight are never shown to the model
  - only games that kicked off before it: the model's tables are cut at the game's kickoff as the SCHEDULE has it.
    The Odds API often lists a kickoff two to five minutes later, and pricing at that time would count the game's
    own box score as history, so its time is never used
  - a season's games only: like the live model, nothing is carried over from the season before, which is why a
    back-test starts at week 5
  - each player on the team of his last game before kickoff. A player who then turned out for another team in this
    game is left out, as he would be on the board (no games with his new team)
  - the schedule's closing spread and total standing in for the books' game lines, which were not bought
  - the last snapshot before kickoff, about ten minutes out: the closing line. The live board's last look is usually
    an hour or more before kickoff, so these prices are harder to beat than the ones it lists

What it cannot see, and what that does to the tiers:

  - no injury report, depth chart or inactives list for past weeks. Every player is treated as active and every
    quarterback as last week's. On the live board a questionable player, a quarterback change or a teammate's absence
    flags a leg, and a flagged leg is B tier at most. So some A tier legs here would have been B on the board. A
    player who did not play is void, here as there
  - no alt lines: a favourite of 10 or more's starters get no yards leg (the board would look for a lower alt line)
  - the model's fitted numbers are today's, fitted on 2026 weeks 5 to 11. For 2026 weeks 5 to 9 they have seen the
    answers. For 2025 they have not: that season is the clean test
  - receptions on both sides, and since 2026-12-18 every other over, are on hold on the live board, which makes
    each of those legs B tier. Here a hold is left out of the tier, so the table shows what the hold is costing or
    saving

UNDERS BY HALF OF A SEASON splits each season's unders into weeks 5 to 11 and weeks 12 to 18, by market and tier,
and says how firm the change from one half to the next is. It was asked for on 2026-12-18: the live board's
receptions unders had gone 6-14 in A tier and 64-71 in B tier since week 12, while this back-test had them as its
steadiest leg.

A leg is graded as the nightly grader grades it (grade.py): one unit at the listed price, a push returns the stake,
a player who did not play is void and left out. "Every line, bet blind" is the yardstick: each side of every line
the two books posted for a player the model could project, at the posted price.

THE OUTLIER COUNT looks at every player and market that at least three of the ten books posted in the same snapshot.
A book is an outlier when its line is a point or more from the median of the other books' lines. The consensus side
is the under when the outlier's line is the higher one and the over when it is the lower, graded at the outlier's own
line and price. "One book alone" keeps the cases where exactly one book is an outlier; "every outlier" counts each
book that is one. Anytime TD has no line, so it has no outliers.

THE LIVE RECORD (--only live) is the answers the board runs keep in private_logs/books/: every props pull with all
ten named books' lines (fetch_odds.log_books). It counts which books had each market up at each game's last pull.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import buy_history
import fetch_nflverse as nfl
import fetch_odds as odds
import grade
import model
from common import load_config, norm_name

PAST_DIR = nfl.DATA_DIR / "past"  # the earlier seasons' nflverse files, see backtest_weather.py --download
LABEL = {key: spec["label"] for key, spec in model.MARKETS.items()}
LINE_MARKETS = tuple(key for key, spec in model.MARKETS.items() if spec["kind"] != "td")
OUTLIER_GAP = 1.0  # a line this far from the median of the other books' lines is an outlier
MIN_OTHERS = 2  # the other books needed to call their median a consensus
RESAMPLES = 10000
SEED = 20261217
PARTS = ("books", "backtest", "outliers", "live")
HALVES = ((5, 11), (12, 18))  # the weeks a season's back-test can cover, cut in two
BY_WEEK = "player_receptions"  # the market whose unders are also listed week by week: the one the halves were asked about
EDGE_BUCKETS = ((-1.0, 0.02, "under 2%"), (0.02, 0.05, "2 to 5%"), (0.05, 0.08, "5 to 8%"), (0.08, 0.12, "8 to 12%"),
                (0.12, 0.20, "12 to 20%"), (0.20, 9.0, "20% and up (not trusted)"))


# ------------------------------------------------------------------ the files


def past_file(key: str, season: int) -> Path:
    return PAST_DIR / nfl.BY_KEY[key].file_for(season)


def season_frames(season: int, current: int) -> dict[str, pd.DataFrame]:
    """One season's play-by-play, weekly stats and snap counts: this season's from the files every run fetches, an
    earlier one's from data/nflverse/past/."""
    wanted = {"pbp": model.PBP_COLUMNS, "player_week": sorted({*model.PLAYER_WEEK_COLUMNS, *grade.STAT_COLUMNS}),
              "snap_counts": sorted({*model.SNAP_COLUMNS, *grade.SNAP_COLUMNS})}
    if season == current:
        return {key: nfl.load(key, columns) for key, columns in wanted.items()}
    missing = [past_file(key, season).name for key in wanted if not past_file(key, season).exists()]
    if missing:
        raise FileNotFoundError(f"season {season}'s nflverse files are not on this machine ({', '.join(missing)}). Fetch them with: "
                                "python src/backtest_weather.py --download, then --download players")
    return {key: pd.read_parquet(past_file(key, season), columns=columns) for key, columns in wanted.items()}


def season_data(season: int, current: int) -> tuple[model.Tables, dict[str, dict]]:
    """(the model's tables for one season, its box scores for grading)."""
    frames = season_frames(season, current)
    players = nfl.load("players", sorted({*model.PLAYER_COLUMNS, *grade.PLAYER_COLUMNS}))
    tables = model.build_tables(pbp=frames["pbp"], player_week=frames["player_week"][model.PLAYER_WEEK_COLUMNS],
                                snaps=frames["snap_counts"][model.SNAP_COLUMNS], games=nfl.load("schedules", model.GAME_COLUMNS),
                                players=players[model.PLAYER_COLUMNS], season=season)
    games = nfl.load("schedules", grade.GAME_COLUMNS)
    boxes = grade.box_scores(games[games["season"] == season], frames["player_week"][grade.STAT_COLUMNS],
                             frames["snap_counts"][grade.SNAP_COLUMNS], players[grade.PLAYER_COLUMNS])
    return tables, boxes


# ---------------------------------------------------------- pricing one game


def roster_before(t: model.Tables, kick, game_id: str | None = None) -> pd.DataFrame:
    """The player table as price_slate() reads it, as it stood going into a game: every player on the team of his
    last game before `kick`. A player who turned out for a different team in `game_id` had changed teams, and is
    left out: the board would have had him on the new team, with no games to price him on."""
    before = t.player_games[t.player_games["kick"] < kick].sort_values("kick")
    last = before.groupby("gsis_id", sort=False).tail(1)
    if game_id is not None:
        now = t.player_games[t.player_games["game_id"] == game_id].set_index("gsis_id")["team"]
        moved = last["gsis_id"].map(now)
        last = last[moved.isna() | (moved == last["team"])]
    names = t.players.drop_duplicates("gsis_id").set_index("gsis_id")["display_name"]
    shown = last["gsis_id"].map(names).astype(object)  # the player table's name; the box score's for a player it does not have
    return pd.DataFrame({"gsis_id": last["gsis_id"].to_numpy(), "display_name": shown.fillna(last["name"].astype(object)).to_numpy(),
                         "position": last["position"].to_numpy(), "latest_team": last["team"].to_numpy(), "status": "ACT",
                         "last_season": t.season, "pfr_id": None})


def all_active(teams: tuple[str, str]) -> dict:
    """A status file that says nothing is wrong: no one hurt, and each team's quarterback the one who played last."""
    return {"players": [], "teams": {team: {"starting_qb": {"name": "the starter", "status": "active", "same_as_last_game": True}}
                                     for team in teams}}


def schedule_game(t: model.Tables, away: str, home: str, commence_time: str) -> pd.Series | None:
    """The schedule's row for a bought game: the same two teams, within three days of the time The Odds API gives."""
    kick = pd.Timestamp(commence_time)
    known = t.games[(t.games["home_team"] == home) & (t.games["away_team"] == away) & ((t.games["kick"] - kick).abs() < pd.Timedelta(days=3))]
    return None if known.empty else known.iloc[0]


def price_game(t: model.Tables, game: pd.Series, rows: pd.DataFrame) -> dict:
    """model.price_slate() for one bought game: `rows` are its lines at the books the board is priced on. The game is
    priced at the schedule's kickoff, on the roster going into it, with the schedule's closing spread and total."""
    kick = game["kick"]
    stamp = kick.isoformat()
    event_id = rows["event_id"].iloc[0]
    props = rows.assign(commence_time=stamp)[odds.PROP_COLUMNS]
    lines = pd.DataFrame([{**dict.fromkeys(odds.GAME_LINE_COLUMNS), "event_id": event_id, "commence_time": stamp, "away": game["away_team"],
                           "home": game["home_team"], "book": "schedule",
                           # the schedule counts points the home team is favoured by; the board's home spread is the other way up
                           "home_spread": -float(game["spread_line"]), "total": float(game["total_line"])}], columns=odds.GAME_LINE_COLUMNS)
    kept = t.players
    t.players = roster_before(t, kick, game["game_id"])
    try:
        return model.price_slate(t, props, lines, all_active((game["away_team"], game["home_team"])))
    finally:
        t.players = kept


def open_tier(leg: dict) -> str:
    """A leg's tier with the hold left out: A for an edge of 8% or more and no other flag, else B."""
    others = [flag for flag in leg["flags"] if not flag.startswith(model.HOLD_FLAG)]
    return "A" if leg["edge"] >= model.A_TIER_EDGE and not others else "B"


def graded(box: dict, player_id: str, market: str, side: str, line: float | None, price: float) -> tuple[str, float, float | None]:
    actual = grade.actual_of(box, player_id, market)
    result = grade.result_of(side, line, actual)
    return result, grade.profit_of(result, price), actual


def backtest_season(t: model.Tables, boxes: dict[str, dict], bought: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Price and grade one season's bought games. Returns (legs, every priced prop with the model's lean, every
    posted side for the blind yardstick, notes)."""
    legs, leans, blind, notes = [], [], [], []
    board = bought[bought["book"].isin(odds.BOOKMAKERS)]
    for event_id, rows in board.groupby("event_id", sort=False):
        first = rows.iloc[0]
        game = schedule_game(t, first["away"], first["home"], first["commence_time"])
        if game is None or pd.isna(game["spread_line"]) or pd.isna(game["total_line"]):
            notes.append(f"{first['away']}@{first['home']} {str(first['commence_time'])[:10]}: not in the schedule with a closing spread and total, left out")
            continue
        box = boxes.get(game["game_id"])
        if not box or not box["ready"]:
            notes.append(f"{game['game_id']}: no box score to grade it with, left out")
            continue
        priced = price_game(t, game, rows)
        base = {"season": t.season, "week": int(game["week"]), "game_id": game["game_id"]}
        for leg in priced["legs"]:
            result, profit, actual = graded(box, leg["player_id"], leg["market_key"], leg["side"], leg["line"], leg["price"])
            legs.append({**base, "player": leg["player"], "player_id": leg["player_id"], "position": leg["position"], "team": leg["team"],
                         "market": leg["market_key"], "side": leg["side"], "line": leg["line"], "book": leg["book"], "price": leg["price"],
                         "model_prob": leg["model_prob"], "implied_prob": leg["implied_prob"], "edge": leg["edge"],
                         "board_tier": leg["tier"], "tier": open_tier(leg), "flags": "; ".join(leg["flags"]),
                         "alt": "(alt line)" in leg["market"], "actual": actual, "result": result, "profit": profit})
        for lean in priced["priced"]:
            result, profit, actual = graded(box, lean["player_id"], lean["market_key"], lean["side"], lean["line"], lean["price"])
            leans.append({**base, "player_id": lean["player_id"], "market": lean["market_key"], "side": lean["side"], "line": lean["line"],
                          "book": lean["book"], "price": lean["price"], "edge": lean["edge"], "result": result, "profit": profit})
        for (_, player_id, market), books in priced["quotes"].items():
            for book, quote in books.items():
                for side, price in quote["prices"].items():
                    result, profit, _ = graded(box, player_id, market, side, quote["line"], price)
                    blind.append({**base, "player_id": player_id, "market": market, "side": side, "line": quote["line"], "book": book,
                                  "price": price, "result": result, "profit": profit})
    return pd.DataFrame(legs), pd.DataFrame(leans), pd.DataFrame(blind), notes


# -------------------------------------------------------------------- tallies


def breakeven(prices: pd.Series) -> float | None:
    """The hit rate a set of prices needs to break even: the average of each price's own."""
    return float((1.0 / prices.map(grade.decimal_odds)).mean()) if len(prices) else None


def record(rows: pd.DataFrame) -> dict:
    """grade.tally() with the hit rate (pushes left out) and the hit rate the prices needed."""
    out = grade.tally(rows)
    counted = rows[rows["result"] != "void"] if len(rows) else rows
    decided = out["w"] + out["l"]
    out["hit"] = out["w"] / decided if decided else None
    out["need"] = breakeven(counted["price"]) if len(counted) else None
    return out


def interval(rows: pd.DataFrame, resamples: int = RESAMPLES, seed: int = SEED) -> dict | None:
    """How firm a return is: the games are drawn again with replacement `resamples` times (a game's legs stay
    together, because they share a game script) and the return is worked out each time. Returns the middle 95% of
    those returns and the share of them at or below zero. None with fewer than two games."""
    returns = redrawn(rows, resamples, np.random.default_rng(seed))
    if returns is None:
        return None
    return {"low": float(np.quantile(returns, 0.025)), "high": float(np.quantile(returns, 0.975)),
            "at_or_below_zero": float((returns <= 0).mean()), "games": int(rows.loc[rows["result"] != "void", "game_id"].nunique())}


def redrawn(rows: pd.DataFrame, resamples: int, rng: np.random.Generator) -> np.ndarray | None:
    """The return of `rows` with its games drawn again with replacement, `resamples` times over. None with fewer than
    two games, which cannot be redrawn."""
    counted = rows[rows["result"] != "void"] if len(rows) else rows
    if len(counted) == 0 or counted["game_id"].nunique() < 2:
        return None
    per = counted.groupby("game_id")["profit"].agg(["sum", "size"])
    profit, bets = per["sum"].to_numpy(), per["size"].to_numpy()
    picks = rng.integers(0, len(per), size=(resamples, len(per)))
    return profit[picks].sum(axis=1) / bets[picks].sum(axis=1)


def change(early: pd.DataFrame, late: pd.DataFrame, resamples: int = RESAMPLES, seed: int = SEED) -> dict | None:
    """How firm a change in return from one set of games to a later set is. Each set's games are drawn again
    (redrawn()) and the later return less the earlier one is worked out each time. Returns the change, the middle 95%
    of the redrawn changes and the share of them at or above zero, which is how often the later games did no worse.
    None when either set has fewer than two games."""
    rng = np.random.default_rng(seed)
    first, second = redrawn(early, resamples, rng), redrawn(late, resamples, rng)
    if first is None or second is None:
        return None
    gaps = second - first
    return {"change": record(late)["roi"] - record(early)["roi"], "low": float(np.quantile(gaps, 0.025)),
            "high": float(np.quantile(gaps, 0.975)), "at_or_above_zero": float((gaps >= 0).mean())}


def pct(value: float | None, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value * 100:+.1f}%" if signed else f"{value * 100:.1f}%"


def record_cells(rows: pd.DataFrame) -> list[str]:
    r = record(rows)
    if not r["n"]:
        return ["0", "-", "-", "-", "-", "-"]
    return [str(r["n"]), f"{r['w']}-{r['l']}" + (f"-{r['p']}" if r["p"] else ""), pct(r["hit"]), pct(r["need"]),
            f"{r['profit']:+.2f}u", pct(r["roi"], signed=True)]


RECORD_HEAD = ["bets", "W-L", "hit", "needs", "units", "return"]


def show(head: list[str], lines: list[list[str]], indent: str = "  ") -> list[str]:
    """A plain table: the first column left-aligned, the rest right-aligned."""
    if not lines:
        return [indent + "(none)"]
    widths = [max(len(str(row[i])) for row in [head, *lines]) for i in range(len(head))]
    def cells(row: list[str]) -> str:
        return indent + "  ".join(str(cell).ljust(widths[i]) if i == 0 else str(cell).rjust(widths[i]) for i, cell in enumerate(row)).rstrip()
    return [cells(head), indent + "  ".join("-" * width for width in widths), *[cells(row) for row in lines]]


def band_text(rows: pd.DataFrame) -> str:
    """The middle 95% of the redrawn returns, "-12.4% to +36.1%", or "-" when there are too few games."""
    band = interval(rows)
    return "-" if band is None else f"{pct(band['low'], signed=True)} to {pct(band['high'], signed=True)}"


def firm_text(rows: pd.DataFrame) -> str:
    """One line on how firm a return is, from interval()."""
    r, band = record(rows), interval(rows)
    if not r["n"] or band is None:
        return "too few games to say"
    return (f"{pct(r['roi'], signed=True)} on {r['n']} bets in {band['games']} games; redrawing the games {RESAMPLES:,} times puts the return "
            f"between {pct(band['low'], signed=True)} and {pct(band['high'], signed=True)} 19 times in 20, and at or below zero "
            f"{pct(band['at_or_below_zero'])} of the time")


# ---------------------------------------------------------------- the reports


def weeks_text(weeks) -> str:
    """[5, 6, 7, 9] -> "5 to 7, 9"."""
    weeks, parts, start = sorted({int(week) for week in weeks}), [], None
    for i, week in enumerate(weeks):
        start = week if start is None else start
        if i + 1 == len(weeks) or weeks[i + 1] != week + 1:
            parts.append(str(start) if start == week else f"{start} to {week}")
            start = None
    return ", ".join(parts)


def live_props() -> pd.DataFrame:
    """Each game's last pull in the live record (private_logs/books/, kept by fetch_odds.log_books), as the table
    buy_history.props() gives. A run pulls only games that have not kicked off, so a game's last pull is the last
    look at it before kickoff."""
    rows = []
    for folder in sorted(path for path in odds.BOOKS_LOG.glob("*/*") if path.is_dir() and path.parent.name.isdigit()):
        pulls = sorted(folder.glob("*.json.gz"))  # named by the time of the pull, so the last name is the last pull
        if not pulls:
            continue
        record = odds.read_packed(pulls[-1])
        named = len(buy_history.books_asked(record))
        rows += [{**row, "snapshot_utc": record["fetched_utc"], "season": int(folder.parent.name), "named": named}
                 for row in odds._prop_rows(record)]
    return pd.DataFrame(rows, columns=buy_history.PROPS_COLUMNS)


def books_report(bought: pd.DataFrame, live: bool = False) -> list[str]:
    """Which books posted each market, in the games bought with all ten named (or, with `live`, in the live pulls'
    record): the games each had at least one line in, and its players a game."""
    title = ("WHICH BOOKS POST EACH MARKET, LIVE | each game's last pull before kickoff, from the record the board runs keep" if live else
             "WHICH BOOKS POST EACH MARKET | the last snapshot before kickoff, about ten minutes out, in the games bought with ten books named")
    out = ["", title, "  games: the games the book had at least one line in. players: how many it listed in a typical one (the median)."]
    bought = bought[bought["named"] >= len(buy_history.BOOKS)]
    if bought.empty:
        return out + ["", "  No pull has been kept yet: every board run keeps one for each game it pulls." if live else
                      "  No game has been bought with ten books named."]
    for season, part in bought.groupby("season"):
        for market in model.MARKETS:
            mine = part[part["market"] == market]
            asked = part.loc[part["market"] == market, "event_id"].nunique()
            if not asked:
                continue
            out += ["", f"  {season} {LABEL[market]}: {asked} games with a line at any book"]
            lines = []
            for book in buy_history.BOOKS:
                rows = mine[mine["book"] == book]
                games = rows["event_id"].nunique()
                typical = rows.groupby("event_id")["player"].nunique().median() if games else None
                lines.append([odds.BOOK_TITLES[book], str(games), pct(games / asked), "-" if typical is None else f"{typical:g}"])
            out += show(["book", "games", "share", "players"], lines, indent="    ")
    return out


def backtest_report(legs: pd.DataFrame, leans: pd.DataFrame, blind: pd.DataFrame, notes: list[str]) -> list[str]:
    out = ["", "THE WALK-FORWARD BACK-TEST | today's model on every bought game, each priced only from games before its kickoff",
           "  tier: A is an edge of 8% or more and no flag, B an edge of 5% or more. A hold is left out of the tier.",
           "  needs: the hit rate the prices needed to break even. A void (did not play) is left out.",
           f"  19 times in 20: where the return lands when the games are drawn again {RESAMPLES:,} times. A range that holds zero is not a firm edge."]
    if legs.empty:
        return out + ["", "  No legs: nothing bought could be priced."] + [f"  note: {note}" for note in notes]
    seasons = [(f"SEASON {season}", season, part) for season, part in legs.groupby("season")]
    if len(seasons) > 1:
        seasons.append(("EVERY SEASON", "every season", legs))
    for title, season, part in seasons:
        seen = blind if season == "every season" else blind[blind["season"] == season]
        weeks = "" if season == "every season" else f", weeks {weeks_text(part['week'])}"
        out += ["", f"  {title} | {part['game_id'].nunique()} games with a leg{weeks}"]
        lines = []
        for market in model.MARKETS:
            mine = part[part["market"] == market]
            if mine.empty:
                continue
            for side in ("over", "under", "yes"):
                for tier in ("A", "B"):
                    rows = mine[(mine["side"] == side) & (mine["tier"] == tier)]
                    if len(rows):
                        lines.append([f"{LABEL[market]} {side}", tier, "" if season == "every season" else weeks_text(rows["week"]),
                                      *record_cells(rows), band_text(rows)])
        for side in ("over", "under"):  # the four markets with a line, together
            for tier in ("A", "B"):
                rows = part[(part["side"] == side) & (part["tier"] == tier)]
                if len(rows):
                    lines.append([f"every {side}", tier, "" if season == "every season" else weeks_text(rows["week"]), *record_cells(rows), band_text(rows)])
        for tier in ("A", "B"):
            rows = part[part["tier"] == tier]
            lines.append(["every market", tier, "" if season == "every season" else weeks_text(part["week"]), *record_cells(rows), band_text(rows)])
        out += show(["market and side", "tier", "weeks", *RECORD_HEAD, "19 times in 20"], lines, indent="    ")
        out += ["", f"    every line the two books posted, bet blind ({season}):"]
        lines = [[f"{LABEL[market]} {side}", *record_cells(seen[(seen["market"] == market) & (seen["side"] == side)]),
                  band_text(seen[(seen["market"] == market) & (seen["side"] == side)])]
                 for market in model.MARKETS for side in ("over", "under", "yes")
                 if len(seen[(seen["market"] == market) & (seen["side"] == side)])]
        lines += [[f"every {side}", *record_cells(seen[seen["side"] == side]), band_text(seen[seen["side"] == side])]
                  for side in ("over", "under") if (seen["side"] == side).any()]
        out += show(["market and side", *RECORD_HEAD, "19 times in 20"], lines, indent="    ")
    voids = int((legs["result"] == "void").sum())
    out += ["", f"  {voids} legs were void (the player did not play) and are in no line above."]
    out += [f"  note: {note}" for note in notes]
    return out


def attempts_unders_report(legs: pd.DataFrame, leans: pd.DataFrame, blind: pd.DataFrame) -> list[str]:
    """Rush attempts unders: how firm, and whether last season alone holds."""
    market = "player_rush_attempts"
    mine = legs[(legs["market"] == market) & (legs["side"] == "under")] if len(legs) else legs
    out = ["", "RUSH ATTEMPTS UNDERS | how firm the edge is"]
    if mine.empty:
        return out + ["  No rush attempts under was a leg in the bought games."]
    lines = []
    for label, rows in [*[(f"{season}, A tier", part[part["tier"] == "A"]) for season, part in mine.groupby("season")],
                        *[(f"{season}, B tier", part[part["tier"] == "B"]) for season, part in mine.groupby("season")],
                        *[(f"{season}, both tiers", part) for season, part in mine.groupby("season")],
                        ("every season, A tier", mine[mine["tier"] == "A"]), ("every season, both tiers", mine)]:
        band = interval(rows)
        lines.append([label, *record_cells(rows), "-" if band is None else f"{pct(band['low'], signed=True)} to {pct(band['high'], signed=True)}",
                      "-" if band is None else pct(band["at_or_below_zero"])])
    out += show(["legs", *RECORD_HEAD, "19 times in 20", "at or below zero"], lines)
    out += ["", "  the same legs by the size of the model's edge (every under the model leaned to, leg or not):"]
    seen = leans[(leans["market"] == market) & (leans["side"] == "under")]
    lines = []
    for season, part in [*seen.groupby("season"), ("every season", seen)]:
        for low, high, name in EDGE_BUCKETS:
            rows = part[(part["edge"] >= low) & (part["edge"] < high)]
            if len(rows):
                lines.append([str(season), name, *record_cells(rows)])
    out += show(["season", "model's edge", *RECORD_HEAD], lines)
    out += ["", "  the yardstick, every rush attempts line the two books posted, bet blind:"]
    posted = blind[blind["market"] == market]
    lines = [[str(season), side, *record_cells(part[part["side"] == side])]
             for season, part in [*posted.groupby("season"), ("every season", posted)] for side in ("under", "over")]
    out += show(["season", "side", *RECORD_HEAD], lines)
    out += ["", "  by half of a season, A tier:"]
    lines = []
    for season, part in mine[mine["tier"] == "A"].groupby("season"):
        middle = float(np.median(sorted(part["week"].unique())))
        for label, rows in ((f"weeks {weeks_text(part.loc[part['week'] <= middle, 'week'])}", part[part["week"] <= middle]),
                            (f"weeks {weeks_text(part.loc[part['week'] > middle, 'week'])}", part[part["week"] > middle])):
            if len(rows):
                lines.append([str(season), label, *record_cells(rows)])
    out += show(["season", "weeks", *RECORD_HEAD], lines)
    out += ["", "  by the book the leg was priced at, A tier (the board takes the better of the two books' prices):"]
    titles = {label: odds.BOOK_TITLES[key] for key, label in model.BOOK_NAME.items()}  # a leg carries the board's short name for its book
    lines = [[str(season), titles.get(book, book), *record_cells(rows)]
             for (season, book), rows in mine[mine["tier"] == "A"].groupby(["season", "book"])]
    out += show(["season", "book", *RECORD_HEAD], lines)
    out += ["", "  in words:"]
    for season, part in mine.groupby("season"):
        out.append(f"    {season}, A tier: {firm_text(part[part['tier'] == 'A'])}.")
    out.append(f"    every season, A tier: {firm_text(mine[mine['tier'] == 'A'])}.")
    return out


def unders_by_half_report(legs: pd.DataFrame, blind: pd.DataFrame) -> list[str]:
    """Each season's unders in two halves (HALVES), by market and tier, with how firm the change between them is."""
    (a, b), (c, d) = HALVES
    out = ["", f"UNDERS BY HALF OF A SEASON | weeks {a} to {b} against weeks {c} to {d}",
           "  each under the model made a leg of, in the tier it has with every hold left out.",
           "  change: the later half's return less the earlier half's. Its 19 times in 20 is where that change lands when each",
           f"  half's games are drawn again {RESAMPLES:,} times: a range that holds zero is neither a firm drop nor a firm gain."]
    unders = legs[legs["side"] == "under"] if len(legs) else legs
    if unders.empty:
        return out + ["", "  No under was a leg in the bought games."]
    posted = blind[blind["side"] == "under"] if len(blind) else blind

    def split(rows: pd.DataFrame, *label: str) -> list[list[str]]:
        early, late = (rows[rows["week"].between(low, high)] for low, high in HALVES)
        gap = change(early, late)
        lines = [[*label, weeks_text(part["week"]) or "-", *record_cells(part), band_text(part)] for part in (early, late)]
        said = ["-", "-"] if gap is None else [pct(gap["change"], signed=True), f"{pct(gap['low'], signed=True)} to {pct(gap['high'], signed=True)}"]
        return lines + [[*label, "change", "", "", "", "", "", *said]]

    seasons = [(str(season), part, posted[posted["season"] == season] if len(posted) else posted) for season, part in unders.groupby("season")]
    if len(seasons) > 1:
        seasons.append(("every season", unders, posted))
    for title, part, seen in seasons:
        out += ["", f"  {title.upper() if title == 'every season' else 'SEASON ' + title} | {part['game_id'].nunique()} games with an under leg"]
        lines = []
        for market in LINE_MARKETS:
            for tier in ("A", "B"):
                rows = part[(part["market"] == market) & (part["tier"] == tier)]
                if len(rows):
                    lines += split(rows, f"{LABEL[market]} under", tier)
        for tier in ("A", "B"):
            lines += split(part[part["tier"] == tier], "every under", tier)
        out += show(["market and side", "tier", "weeks", *RECORD_HEAD, "19 times in 20"], lines, indent="    ")
        out += ["", f"    the yardstick, every under the two books posted, bet blind ({title}):"]
        lines = [line for market in LINE_MARKETS if len(seen) and (seen["market"] == market).any()
                 for line in split(seen[seen["market"] == market], f"{LABEL[market]} under")]
        out += show(["market and side", "weeks", *RECORD_HEAD, "19 times in 20"], lines + (split(seen, "every under") if len(seen) else []), indent="    ")
    mine = unders[unders["market"] == BY_WEEK]
    out += ["", f"  {LABEL[BY_WEEK]} unders week by week (A tier, B tier, and every {LABEL[BY_WEEK]} under posted, bet blind):"]
    lines = []
    for (season, week), rows in mine.groupby(["season", "week"]):
        seen = posted[(posted["season"] == season) & (posted["week"] == week) & (posted["market"] == BY_WEEK)] if len(posted) else posted
        cells = [cell for part in (rows[rows["tier"] == "A"], rows[rows["tier"] == "B"], seen) for cell in (record_cells(part)[1], record_cells(part)[5])]
        lines.append([str(season), str(week), *cells])
    return out + show(["season", "week", "A W-L", "A return", "B W-L", "B return", "blind W-L", "blind return"], lines)


# ------------------------------------------------------------------- outliers


def name_ids(t: model.Tables, game: pd.Series) -> dict[str, str]:
    """A book's name for a player -> his nflverse id, for the two teams' rosters going into a game. A name two
    players share is left out."""
    roster = roster_before(t, game["kick"], game["game_id"])
    roster = roster[roster["latest_team"].isin((game["away_team"], game["home_team"]))]
    keys = roster["display_name"].map(norm_name)
    once = keys[~keys.duplicated(keep=False)]
    return dict(zip(once, roster.loc[once.index, "gsis_id"]))


def outlier_rows(t: model.Tables, boxes: dict[str, dict], bought: pd.DataFrame) -> pd.DataFrame:
    """Every (player, market, book) whose line is OUTLIER_GAP or more from the median of the other books' lines in the
    same snapshot, with the consensus side graded at that book's own line and price."""
    rows = []
    lined = bought[bought["market"].isin(LINE_MARKETS) & bought["side"].isin(("Over", "Under")) & bought["line"].notna()]
    for event_id, part in lined.groupby("event_id", sort=False):
        first = part.iloc[0]
        game = schedule_game(t, first["away"], first["home"], first["commence_time"])
        box = boxes.get(game["game_id"]) if game is not None else None
        if not box or not box["ready"]:
            continue
        ids = name_ids(t, game)
        for (market, player), quotes in part.groupby(["market", "player"], sort=False):
            player_id = ids.get(norm_name(player))
            offers = {}
            for book, offer in model._offers(quotes).items():
                # a book that lists one player at two lines in the same market has no single line to compare
                if offer["line"] is not None and "over" in offer and "under" in offer and quotes[quotes["book"] == book]["line"].nunique() == 1:
                    offers[book] = offer
            if player_id is None or len(offers) < MIN_OTHERS + 1:
                continue
            gaps = {book: offer["line"] - float(np.median([other["line"] for name, other in offers.items() if name != book]))
                    for book, offer in offers.items()}
            apart = [book for book, gap in gaps.items() if abs(gap) >= OUTLIER_GAP]
            for book in apart:
                side = "under" if gaps[book] > 0 else "over"
                offer = offers[book]
                result, profit, actual = graded(box, player_id, market, side, offer["line"], offer[side])
                rows.append({"season": t.season, "week": int(game["week"]), "game_id": game["game_id"], "player": player, "player_id": player_id,
                             "market": market, "book": book, "books": len(offers), "line": offer["line"], "consensus": offer["line"] - gaps[book],
                             "gap": abs(gaps[book]), "side": side, "price": offer[side], "alone": len(apart) == 1, "actual": actual,
                             "result": result, "profit": profit})
    return pd.DataFrame(rows)


def compared(t: model.Tables, bought: pd.DataFrame) -> pd.DataFrame:
    """How many players each market had at three or more books in a snapshot: what the outliers are a share of."""
    lined = bought[bought["market"].isin(LINE_MARKETS) & bought["line"].notna()]
    books = lined.groupby(["season", "market", "event_id", "player"])["book"].nunique()
    return books[books >= MIN_OTHERS + 1].groupby(level=["season", "market"]).size().rename("players").reset_index()


def gap_bucket(market: str, gap: float) -> str:
    if model.MARKETS[market]["kind"] == "count":
        return "1" if gap < 1.5 else "1.5 or more"
    return "1 to 2.5" if gap < 3 else ("3 to 4.5" if gap < 5 else "5 or more")


def outliers_report(found: pd.DataFrame, base: pd.DataFrame) -> list[str]:
    out = ["", f"LINES APART FROM THE OTHER BOOKS | a line {OUTLIER_GAP:g} point or more from the median of the other books' lines, ten books",
           "  consensus side: the under when the outlier's line is the higher one, the over when it is the lower, at the outlier's line and price.",
           "  hit: how often the result landed on the consensus side. needs: what the outlier's prices needed to break even."]
    if found.empty:
        return out + ["", "  No line was that far from the others."]
    for title, rows in (("ONE BOOK ALONE (exactly one book apart from the rest)", found[found["alone"]]), ("EVERY OUTLIER (each book that is apart)", found)):
        out += ["", f"  {title}"]
        lines = []
        for season, part in [*rows.groupby("season"), ("every season", rows)]:
            for market in LINE_MARKETS:
                mine = part[part["market"] == market]
                if mine.empty:
                    continue
                seen = base[(base["market"] == market) & ((base["season"] == season) | (season == "every season"))]["players"].sum()
                band = interval(mine)
                lines.append([str(season), LABEL[market], str(int(seen)), str(mine.groupby(["game_id", "player_id"]).ngroups), *record_cells(mine),
                              "-" if band is None else f"{pct(band['low'], signed=True)} to {pct(band['high'], signed=True)}"])
            if len(part):
                band = interval(part)
                lines.append([str(season), "all four", "", str(part.groupby(["game_id", "player_id", "market"]).ngroups), *record_cells(part),
                              "-" if band is None else f"{pct(band['low'], signed=True)} to {pct(band['high'], signed=True)}"])
        out += show(["season", "market", "players compared", "with an outlier", *RECORD_HEAD, "19 times in 20"], lines, indent="    ")
    alone = found[found["alone"]]
    out += ["", "  one book alone, by how far apart and which way the consensus points (every season):"]
    lines = []
    for market in LINE_MARKETS:
        mine = alone[alone["market"] == market]
        for bucket in sorted(mine["gap"].map(lambda gap: gap_bucket(market, gap)).unique()) if len(mine) else []:
            for side in ("under", "over"):
                rows = mine[(mine["gap"].map(lambda gap: gap_bucket(market, gap)) == bucket) & (mine["side"] == side)]
                if len(rows):
                    lines.append([LABEL[market], bucket, side, *record_cells(rows)])
    out += show(["market", "apart by", "consensus side", *RECORD_HEAD], lines, indent="    ")
    out += ["", "  one book alone, by season and which way the consensus points (every market):"]
    lines = [[str(season), side, *record_cells(part[part["side"] == side]), band_text(part[part["side"] == side])]
             for season, part in [*alone.groupby("season"), ("every season", alone)] for side in ("under", "over") if (part["side"] == side).any()]
    out += show(["season", "consensus side", *RECORD_HEAD, "19 times in 20"], lines, indent="    ")
    out += ["", "  one book alone, by the book that was apart (every season, every market):"]
    lines = [[odds.BOOK_TITLES.get(book, book), *record_cells(rows)] for book, rows in sorted(alone.groupby("book"), key=lambda item: -len(item[1]))]
    out += show(["book", *RECORD_HEAD], lines, indent="    ")
    return out


# ----------------------------------------------------------------------- main


def run(seasons: list[int] | None = None, parts: tuple[str, ...] = PARTS) -> dict:
    """Everything the reports are made from: {"bought", "legs", "leans", "blind", "notes", "outliers", "compared",
    "live"}."""
    config = load_config()
    model.load_settings(config)
    model.load_recalibration(config)
    current = nfl.run_info()["current_season"]
    bought = buy_history.props()
    if seasons:
        bought = bought[bought["season"].isin(seasons)]
    live = live_props() if "live" in parts else pd.DataFrame(columns=buy_history.PROPS_COLUMNS)
    found = {"bought": bought, "legs": pd.DataFrame(), "leans": pd.DataFrame(), "blind": pd.DataFrame(), "notes": [],
             "outliers": pd.DataFrame(), "compared": pd.DataFrame(columns=["season", "market", "players"]),
             "live": live[live["season"].isin(seasons)] if seasons else live}
    if not ({"backtest", "outliers"} & set(parts)):
        return found
    legs, leans, blind, apart, base = [], [], [], [], []
    for season, part in bought.groupby("season"):
        try:
            t, boxes = season_data(int(season), current)
        except FileNotFoundError as problem:
            found["notes"].append(str(problem))
            continue
        if "backtest" in parts:
            a, b, c, notes = backtest_season(t, boxes, part)
            legs.append(a), leans.append(b), blind.append(c)
            found["notes"] += notes
        if "outliers" in parts:
            apart.append(outlier_rows(t, boxes, part))
            base.append(compared(t, part))
    for name, frames in (("legs", legs), ("leans", leans), ("blind", blind), ("outliers", apart), ("compared", base)):
        frames = [frame for frame in frames if len(frame)]
        if frames:
            found[name] = pd.concat(frames, ignore_index=True)
    return found


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Back-test the model on every bought closing line, and count the outliers.")
    parser.add_argument("--season", type=int, nargs="+", default=None, help="only these seasons (every season bought unless told otherwise)")
    parser.add_argument("--only", choices=PARTS, default=None, help="one part of the report")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parts = (args.only,) if args.only else PARTS
    found = run(args.season, parts)
    bought = found["bought"]
    out: list[str] = []
    if bought.empty and parts != ("live",):
        out.append("Nothing has been bought yet: see python src/buy_history.py --help")
    elif parts != ("live",):
        out.append(f"BOUGHT CLOSING LINES | {bought['event_id'].nunique()} games, seasons {', '.join(map(str, sorted(bought['season'].unique())))} | "
                   f"{len(bought):,} prices at {bought['book'].nunique()} books")
        if "books" in parts:
            out += books_report(bought)
        if "backtest" in parts:
            out += backtest_report(found["legs"], found["leans"], found["blind"], found["notes"])
            out += attempts_unders_report(found["legs"], found["leans"], found["blind"])
            out += unders_by_half_report(found["legs"], found["blind"])
        if "outliers" in parts:
            out += outliers_report(found["outliers"], found["compared"])
    if "live" in parts:
        out += books_report(found["live"], live=True)
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
