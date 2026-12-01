"""Buy The Odds API's historical anytime TD prices for finished games, at the last snapshot before kickoff, so the
touchdown back-test (src/backtest_td.py) has closing prices to benchmark the model against. A dry run by default:
credits are only spent with --buy.

    python src/backfill_td.py --weeks 5 6 7 8 9 10 11                    # the games, what is cached, the most it can cost
    python src/backfill_td.py --weeks 5 6 7 8 9 10 11 --buy --limit 1    # buy one game first and check what it cost
    python src/backfill_td.py --weeks 5 6 7 8 9 10 11 --buy              # buy the rest, never more than --max-credits
    python src/backfill_td.py --to-log                                   # copy what was bought into the private TD log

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
"""
from __future__ import annotations

import sys
from datetime import datetime

import pandas as pd

import backfill_volume
import board
import fetch_odds as odds
import model
import private_logs
from common import az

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
    logged: every back, receiver and tight end it could match and project, at each book."""
    table = backfill_volume.history_props((TD_DIR, odds.PROPS_DIR))
    table = table[(table["market"] == "player_anytime_td") & (table["side"] == "Yes")]
    rows = []
    for event_id, props in table.groupby("event_id", sort=False):
        first = props.iloc[0]
        kick = pd.Timestamp(first["commence_time"])
        known = t.games[(t.games["home_team"] == first["home"]) & (t.games["away_team"] == first["away"])
                        & ((t.games["kick"] - kick).abs() < pd.Timedelta(days=3))]
        if known.empty or known["game_id"].iloc[0] in skip or pd.isna(known["spread_line"].iloc[0]) or pd.isna(known["total_line"].iloc[0]):
            continue
        lines = pd.DataFrame([{**dict.fromkeys(odds.GAME_LINE_COLUMNS), "event_id": event_id, "commence_time": first["commence_time"],
                               "away": first["away"], "home": first["home"], "book": "schedule",
                               # the schedule counts points the home team is favoured by; the board's home spread is the other way up
                               "home_spread": -float(known["spread_line"].iloc[0]), "total": float(known["total_line"].iloc[0])}],
                             columns=odds.GAME_LINE_COLUMNS)
        priced = model.price_slate(t, props[odds.PROP_COLUMNS], lines, None)
        seen = datetime.fromisoformat(str(first["snapshot_utc"]).replace("Z", "+00:00"))
        rows += [{"run_utc": seen.isoformat(timespec="seconds"), "run_arizona": az(seen), **line} for line in priced["td_lines"]]
    return rows


def to_log() -> int:
    """Add the bought games that are not in the private TD log yet. Returns the rows written."""
    print(private_logs.sync())
    have = set(pd.read_csv(board.TD_LOG, dtype=str, usecols=["game_id"])["game_id"]) if board.TD_LOG.exists() else set()
    rows = log_rows(model.load_tables(), have)
    written = board.append_rows(board.TD_LOG, board.TD_LOG_FIELDS, rows)
    games = len({row["game_id"] for row in rows})
    print(f"{written:,} rows for {games} bought games added to {backfill_volume._shown(board.TD_LOG)}; {len(have)} games were in it already. "
          "Send them with: python src/private_logs.py --push")
    return written


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if "--to-log" in argv:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(errors="replace")
        to_log()
        return 0
    return backfill_volume.run(argv, markets=MARKETS, folder=TD_DIR, also=(odds.PROPS_DIR,), title="HISTORICAL ANYTIME TD PRICES",
                               noun="anytime TD prices", about="Buy historical anytime TD prices for finished games.",
                               default_cap=DEFAULT_MAX_CREDITS)


if __name__ == "__main__":
    raise SystemExit(main())
