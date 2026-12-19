"""Buy The Odds API's historical anytime TD prices for finished games, at the last snapshot before kickoff, so the
touchdown back-test (src/backtest_td.py) has closing prices to benchmark the model against. A dry run by default:
credits are only spent with --buy.

    python src/backfill_td.py --weeks 5 6 7 8 9 10 11                    # the games, what is cached, the most it can cost
    python src/backfill_td.py --weeks 5 6 7 8 9 10 11 --buy --limit 1    # buy one game first and check what it cost
    python src/backfill_td.py --weeks 5 6 7 8 9 10 11 --buy              # buy the rest, never more than --max-credits
    python src/backfill_td.py --to-log                                   # copy what was bought into the private TD log
    python src/backfill_td.py --rewrite-log                              # price the bought games again and swap their rows

It is backfill_volume.py's purchase with one market: 1 credit for each week's events list and 10 for each game (one
market returned, one bookmaker group). The snapshot is the last at or before kickoff minus 5 minutes, or an hour
before kickoff when that one has no prices. A game is never bought twice, and a game whose TD prices are still in
the live props cache (data/odds/props/, four Thanksgiving-week games from the pull of 2026-11-25) is not bought.

The responses are saved in data/odds/history/td/, which is gitignored like the rest of the odds cache, and every paid
call is a row in logs/odds_credits.csv. From 2026-12-01 every board run also logs the TD prices it sees to the
private TD log for free (private_logs/td_log.csv, see private_logs.py), so buying is only needed for games played
before that.

--to-log writes the bought games into that same log, each priced the way a board run at the snapshot would have
priced it: the same name matching, the same vig removal, the model's chance from the games before kickoff. It spends
nothing, and a game already in the log is left alone. The nightly grader reads the log for the History tab's
"TD favourites" line, and it cannot see data/odds/ on this PC, so this is how the bought games reach it. Send the
rows with: python src/private_logs.py --push

A bought game is priced as things stood at the SCHEDULE's kickoff:
  - at that time, not the one The Odds API lists. It lists about half the kickoffs two to five minutes later, and
    at that time the model counts the game's own box score among the games before it. Until 2026-12-18 --to-log
    priced at The Odds API's time, so 50 of the 115 bought games' rows had seen the game they were pricing.
  - on the roster going into the game: each player on the team of his last game before it
    (backtest_history.roster_before()), not on today's. Until that day it was the roster of the day --to-log ran,
    which had already moved a traded player to his new team and so left him out of his old team's games.
--rewrite-log put both right: it prices every bought game again and swaps the rows --to-log wrote for it (the same
game at the same snapshot time) for the new ones, where they stood. Rows the board runs logged are never touched,
no game is added, and a second run changes nothing. It spends nothing either.
"""
from __future__ import annotations

import csv
import os
import sys
from datetime import datetime

import pandas as pd

import backfill_volume
import backtest_history
import board
import fetch_odds as odds
import model
import private_logs
from common import az, load_config

MARKETS = ("player_anytime_td",)
TD_DIR = backfill_volume.HISTORY_DIR / "td"
DEFAULT_MAX_CREDITS = 1200


def history_props() -> pd.DataFrame:
    """Every bought game's anytime TD prices as one table: fetch_odds' props columns plus "snapshot_utc"."""
    return backfill_volume.history_props((TD_DIR,))


def log_rows(t: model.Tables, skip: set[str] | frozenset[str] = frozenset()) -> list[dict]:
    """Every bought game (and the games still in the live cache) as TD log rows, except the games in `skip`. Each
    game goes through model.price_slate() with only its TD prices, the schedule's closing spread and total standing
    in for the books' game lines, and no status file, so the rows are what a board run at the snapshot would have
    logged: every back, receiver and tight end it could match and project, at each book.

    The game is priced at the schedule's kickoff, never at the time The Odds API lists: that one can be minutes
    later, and the model would then count this game's own box score among the games before it. A game that has been
    played is priced on the roster going into it (backtest_history.roster_before()); today's player table has
    since moved, cut or retired some of the players the books listed that day."""
    table = backfill_volume.history_props((TD_DIR, odds.PROPS_DIR))
    table = table[(table["market"] == "player_anytime_td") & (table["side"] == "Yes")]
    played = set(t.player_games["game_id"])
    rows = []
    for event_id, props in table.groupby("event_id", sort=False):
        first = props.iloc[0]
        listed = pd.Timestamp(first["commence_time"])
        known = t.games[(t.games["home_team"] == first["home"]) & (t.games["away_team"] == first["away"])
                        & ((t.games["kick"] - listed).abs() < pd.Timedelta(days=3))]
        if known.empty or known["game_id"].iloc[0] in skip or pd.isna(known["spread_line"].iloc[0]) or pd.isna(known["total_line"].iloc[0]):
            continue
        kick = known["kick"].iloc[0].isoformat()  # the schedule's
        lines = pd.DataFrame([{**dict.fromkeys(odds.GAME_LINE_COLUMNS), "event_id": event_id, "commence_time": kick,
                               "away": first["away"], "home": first["home"], "book": "schedule",
                               # the schedule counts points the home team is favoured by; the board's home spread is the other way up
                               "home_spread": -float(known["spread_line"].iloc[0]), "total": float(known["total_line"].iloc[0])}],
                             columns=odds.GAME_LINE_COLUMNS)
        game_id, today = known["game_id"].iloc[0], t.players
        if game_id in played:
            t.players = backtest_history.roster_before(t, known["kick"].iloc[0], game_id)
        try:
            priced = model.price_slate(t, props.assign(commence_time=kick)[odds.PROP_COLUMNS], lines, None)
        finally:
            t.players = today
        seen = datetime.fromisoformat(str(first["snapshot_utc"]).replace("Z", "+00:00"))
        rows += [{"run_utc": seen.isoformat(timespec="seconds"), "run_arizona": az(seen), **line} for line in priced["td_lines"]]
    return rows


def board_tables() -> model.Tables:
    """The model's tables with the switches a board run prices with (config.json), so a bought game is priced the
    way the board prices."""
    config = load_config()
    model.load_settings(config)
    model.load_recalibration(config)
    return model.load_tables()


def spelled(row: dict) -> dict[str, str]:
    """A log row with every value as the CSV writer writes it, so it compares equal to the same row read back."""
    return {field: "" if row.get(field) is None else str(row[field]) for field in board.TD_LOG_FIELDS}


def swap_rows(old: list[dict], new: list[dict]) -> tuple[list[dict], dict[str, int]]:
    """The log's rows with each bought game's rows swapped for the ones in `new`. A game's bought rows are the ones
    --to-log wrote for it: the same game at the same "run_utc", which is the purchase's snapshot time. The new rows
    go where the first of them stood. Every other row stays as it is and where it is, the board runs' rows for the
    same game included, and a game with no bought rows in the log is not added (that is --to-log's job).
    Returns (the rows, {"games", "rows_out", "rows_in", "same", "changed", "added", "dropped"})."""
    new = [spelled(row) for row in new]
    by_game: dict[str, list[dict]] = {}
    for row in new:
        by_game.setdefault(row["game_id"], []).append(row)
    stamps = {game_id: {row["run_utc"] for row in rows} for game_id, rows in by_game.items()}
    out, placed, taken = [], set(), []
    for row in old:
        if row["run_utc"] in stamps.get(row["game_id"], ()):
            taken.append(row)
            if row["game_id"] not in placed:
                placed.add(row["game_id"])
                out.extend(by_game[row["game_id"]])
            continue
        out.append(row)
    key = lambda row: (row["game_id"], row["player_id"], row["book"])  # noqa: E731
    before = {key(row): row for row in taken}
    after = {key(row): row for game_id in placed for row in by_game[game_id]}
    same = sum(1 for k in before.keys() & after.keys() if before[k] == after[k])
    return out, {"games": len(placed), "rows_out": len(taken), "rows_in": len(after), "same": same,
                 "changed": len(before.keys() & after.keys()) - same, "added": len(after.keys() - before.keys()),
                 "dropped": len(before.keys() - after.keys())}


def rewrite_log() -> dict[str, int]:
    """Price the bought games again and swap their rows in the private TD log (swap_rows()). Returns the counts. The
    file is only written when a row differs, so a second run leaves it alone."""
    print(private_logs.sync())
    if not board.TD_LOG.exists():
        print(f"{backfill_volume._shown(board.TD_LOG)} is not there, so there is nothing to rewrite.")
        return {}
    board.widen_log(board.TD_LOG, board.TD_LOG_FIELDS)
    with open(board.TD_LOG, newline="", encoding="utf-8") as fh:
        old = list(csv.DictReader(fh))
    out, counts = swap_rows(old, log_rows(board_tables()))
    print(f"{counts['games']} bought games priced again at the schedule's kickoff: {counts['rows_out']:,} rows out, {counts['rows_in']:,} in "
          f"({counts['same']:,} the same, {counts['changed']:,} changed, {counts['added']:,} new, {counts['dropped']:,} gone); "
          f"{len(old) - counts['rows_out']:,} rows from board runs left as they were.")
    if out == old:
        print("Every row already stands as priced: nothing written.")
        return counts
    part = board.TD_LOG.with_name(board.TD_LOG.name + ".part")
    with open(part, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=board.TD_LOG_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    os.replace(part, board.TD_LOG)
    print(f"{backfill_volume._shown(board.TD_LOG)} rewritten: {len(out):,} rows. Send it with: python src/private_logs.py --push")
    return counts


def to_log() -> int:
    """Add the bought games that are not in the private TD log yet. Returns the rows written."""
    print(private_logs.sync())
    have = set(pd.read_csv(board.TD_LOG, dtype=str, usecols=["game_id"])["game_id"]) if board.TD_LOG.exists() else set()
    rows = log_rows(board_tables(), have)
    written = board.append_rows(board.TD_LOG, board.TD_LOG_FIELDS, rows)
    games = len({row["game_id"] for row in rows})
    print(f"{written:,} rows for {games} bought games added to {backfill_volume._shown(board.TD_LOG)}; {len(have)} games were in it already. "
          "Send them with: python src/private_logs.py --push")
    return written


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--to-log" in argv or "--rewrite-log" in argv:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="replace")
        rewrite_log() if "--rewrite-log" in argv else to_log()
        return 0
    return backfill_volume.run(argv, markets=MARKETS, folder=TD_DIR, also=(odds.PROPS_DIR,), title="HISTORICAL ANYTIME TD PRICES",
                               noun="anytime TD prices", about="Buy historical anytime TD prices for finished games.",
                               default_cap=DEFAULT_MAX_CREDITS)


if __name__ == "__main__":
    raise SystemExit(main())
