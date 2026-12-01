"""Buy The Odds API's historical anytime TD prices for finished games, at the last snapshot before kickoff, so the
touchdown back-test (src/backtest_td.py) has closing prices to benchmark the model against. A dry run by default:
credits are only spent with --buy.

    python src/backfill_td.py --weeks 5 6 7 8 9 10 11                    # the games, what is cached, the most it can cost
    python src/backfill_td.py --weeks 5 6 7 8 9 10 11 --buy --limit 1    # buy one game first and check what it cost
    python src/backfill_td.py --weeks 5 6 7 8 9 10 11 --buy              # buy the rest, never more than --max-credits

It is backfill_volume.py's purchase with one market: 1 credit for each week's events list and 10 for each game (one
market returned, one bookmaker group). The snapshot is the last at or before kickoff minus 5 minutes, or an hour
before kickoff when that one has no prices. A game is never bought twice.

The responses are saved in data/odds/history/td/, which is gitignored like the rest of the odds cache, and every paid
call is a row in logs/odds_credits.csv. From 2026-12-01 every board run also logs the TD prices it sees to
logs/td_log.csv for free, so this is only needed for games played before that.
"""
from __future__ import annotations

import pandas as pd

import backfill_volume

MARKETS = ("player_anytime_td",)
TD_DIR = backfill_volume.HISTORY_DIR / "td"
DEFAULT_MAX_CREDITS = 1200


def history_props() -> pd.DataFrame:
    """Every bought game's anytime TD prices as one table: fetch_odds' props columns plus "snapshot_utc"."""
    return backfill_volume.history_props((TD_DIR,))


def main(argv: list[str] | None = None) -> int:
    return backfill_volume.run(argv, markets=MARKETS, folder=TD_DIR, also=(), title="HISTORICAL ANYTIME TD PRICES",
                               noun="anytime TD prices", about="Buy historical anytime TD prices for finished games.",
                               default_cap=DEFAULT_MAX_CREDITS)


if __name__ == "__main__":
    raise SystemExit(main())
