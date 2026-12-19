"""Tests for src/backtest_td.py (the walk-forward touchdown back-test) and src/backfill_td.py (buying historical
anytime TD prices). No network: The Odds API is a stand-in, the player-games are made up and the files are temporary.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import backfill_td  # noqa: E402
import backfill_volume  # noqa: E402
import backtest_history  # noqa: E402
import backtest_td  # noqa: E402
import board  # noqa: E402
import model  # noqa: E402


def made_up(share: tuple[float, float, float], count: int = 40000, seed: int = 3, weeks: tuple[int, ...] = tuple(range(2, 10))) -> pd.DataFrame:
    """Player-games whose touchdowns really come from `share`: floor + a x red-zone share + b x touch share."""
    rng = np.random.default_rng(seed)
    touch = rng.uniform(0.0, 0.35, count)
    frame = pd.DataFrame({"week": rng.choice(weeks, count), "game_id": [f"g{number % 400}" for number in range(count)],
                          "rz_share": np.clip(touch + rng.normal(0.0, 0.08, count), 0.0, 1.0), "touch_share": touch,
                          "team_tds": rng.uniform(1.5, 3.5, count), "snap_share": rng.uniform(0.2, 0.9, count)})
    frame["scored"] = (rng.random(count) < backtest_td.chance(frame, share)).astype(float)
    return frame


class FitTests(unittest.TestCase):
    def test_the_fit_finds_the_numbers_the_touchdowns_came_from(self):
        truth = (0.02, 0.15, 0.50)
        frame = made_up(truth)
        floor, on_red_zone, on_touches = backtest_td.fit_share(frame)
        self.assertAlmostEqual(floor, truth[0], delta=0.006)
        self.assertAlmostEqual(on_red_zone, truth[1], delta=0.06)
        self.assertAlmostEqual(on_touches, truth[2], delta=0.07)
        total = lambda share: backtest_td.loss(backtest_td.chance(frame, share), frame["scored"]).sum()  # noqa: E731
        best = total((floor, on_red_zone, on_touches))
        self.assertLessEqual(best, total(truth) + 1e-6)  # nothing fits these games better, not even the truth
        for nudge in ((0.003, 0, 0), (-0.003, 0, 0), (0, 0.03, 0), (0, -0.03, 0), (0, 0, 0.03), (0, 0, -0.03)):
            self.assertLessEqual(best, total(tuple(a + b for a, b in zip((floor, on_red_zone, on_touches), nudge))) + 1e-6)

    def test_the_start_does_not_change_the_answer(self):
        frame = made_up((0.03, 0.10, 0.60), count=8000)
        first, second = backtest_td.fit_share(frame, (0.015, 0.20, 0.60)), backtest_td.fit_share(frame, (0.10, 0.0, 0.10))
        for a, b in zip(first, second):
            self.assertAlmostEqual(a, b, places=4)

    def test_a_number_the_games_have_no_use_for_stays_at_zero_not_below(self):
        rng = np.random.default_rng(5)
        frame = made_up((0.02, 0.0, 0.50), count=6000)
        # make red-zone share count against scoring: the best unconstrained weight would be negative
        frame["scored"] = (rng.random(len(frame)) < np.clip(backtest_td.chance(frame, (0.03, 0.0, 0.7)) - 0.5 * frame["rz_share"], 0.001, 1)).astype(float)
        share = backtest_td.fit_share(frame)
        self.assertEqual(share[1], 0.0)
        self.assertTrue(all(number >= 0 for number in share))

    def test_the_formula_matches_the_models_own(self):
        frame = pd.DataFrame({"rz_share": [0.30], "touch_share": [0.25], "team_tds": [2.4]})
        expected = (0.015 + 0.20 * 0.30 + 0.60 * 0.25) * 2.4
        self.assertAlmostEqual(backtest_td.chance(frame, (0.015, 0.20, 0.60))[0], model.model_probability("td", None, expected)[0])


class WalkForwardTests(unittest.TestCase):
    def setUp(self):
        self.season = made_up((0.02, 0.15, 0.50), count=6000, weeks=tuple(range(2, 9)))

    def test_a_week_is_priced_with_numbers_fitted_on_earlier_weeks_only(self):
        priced, fits = backtest_td.walk_forward(self.season)
        self.assertEqual(sorted(fits), [5, 6, 7, 8, 9])  # weeks 5 to 8, and the numbers a refit would use next
        self.assertTrue(priced.loc[priced["week"] < 5, "p_refit"].isna().all())  # nothing before it to fit on, by the rule
        self.assertTrue(priced.loc[priced["week"] >= 5, "p_refit"].notna().all())
        changed = self.season.copy()
        week_six = changed["week"] == 6
        changed.loc[week_six, "scored"] = 1.0 - changed.loc[week_six, "scored"]  # turn week 6 upside down
        priced_again, fits_again = backtest_td.walk_forward(changed)
        for week in (5, 6):  # week 6's own results cannot reach the numbers week 6 is priced with
            self.assertEqual(fits_again[week]["share"], fits[week]["share"])
        self.assertTrue(np.allclose(priced_again.loc[week_six, "p_refit"], priced.loc[week_six, "p_refit"]))
        self.assertNotEqual(fits_again[7]["share"], fits[7]["share"])  # but they do reach week 7's

    def test_only_players_the_board_would_price_are_fitted_on(self):
        _, fits = backtest_td.walk_forward(self.season)
        earlier = self.season[self.season["week"] < 6]
        self.assertEqual(fits[6]["n"], int((earlier["snap_share"] >= model.PART_TIME_SNAPS).sum()))
        self.assertLess(fits[6]["n"], len(earlier))
        self.assertEqual(fits[6]["share"], backtest_td.fit_share(earlier[backtest_td.gated(earlier)]))

    def test_the_formula_in_force_is_carried_beside_the_refit(self):
        priced, _ = backtest_td.walk_forward(self.season)
        self.assertTrue(np.allclose(priced["p_formula"], backtest_td.chance(self.season, model.TD_SHARE)))


class DecisionTests(unittest.TestCase):
    def test_the_nearest_weight_that_is_clearly_better_is_chosen(self):
        found = {0.25: (-0.0027, -0.0047, -0.0006), 0.5: (-0.0039, -0.0079, 0.0000), 0.75: (-0.0037, -0.0098, 0.0019), 1.0: (-0.0022, -0.0096, 0.0055)}
        self.assertEqual(backtest_td.decide_weight(found, 0.0)[0], 0.25)  # 2026-11-30: 0.5 was better still, but not clearly
        both = {0.25: (-0.002, -0.004, -0.001), 0.5: (-0.004, -0.007, -0.001)}
        self.assertEqual(backtest_td.decide_weight(both, 0.0)[0], 0.25)  # the smallest change that is clearly better

    def test_better_but_not_clearly_better_keeps_the_weight(self):
        found = {0.0: (0.0027, 0.0006, 0.0047), 0.5: (-0.0012, -0.0031, 0.0007), 0.75: (-0.0010, -0.0050, 0.0026), 1.0: (0.0005, -0.0049, 0.0061)}
        self.assertEqual(backtest_td.decide_weight(found, 0.25), (0.25, "no weight is clearly better than 0.25, so it stays"))

    # The back-test of 2026-12-18 (1,850 priced player-games, weeks 5 to 14), which moved the blend from 0.25 to 0.5.
    DEC_18 = [{"weight": 0.0, "loss": 0.5081, "current": (0.0036, 0.0018, 0.0054), "pick": (0.0057, 0.0023, 0.0090)},
              {"weight": 0.25, "loss": 0.5045, "current": None, "pick": (0.0021, 0.0005, 0.0037)},
              {"weight": 0.5, "loss": 0.5024, "current": (-0.0021, -0.0037, -0.0004), "pick": None},
              {"weight": 0.75, "loss": 0.5017, "current": (-0.0028, -0.0060, 0.0007), "pick": (-0.0007, -0.0024, 0.0009)},
              {"weight": 1.0, "loss": 0.5024, "current": (-0.0021, -0.0068, 0.0027), "pick": (-0.0001, -0.0034, 0.0033)}]

    def test_the_day_the_blend_moved_to_a_half(self):
        found = {row["weight"]: row["current"] for row in self.DEC_18 if row["current"]}
        self.assertEqual(backtest_td.decide_weight(found, 0.25), (0.5, "0.5 is clearly better than 0.25, and the nearest weight that is"))
        self.assertEqual(backtest_td.beats(self.DEC_18, "current"), [0.5])  # 0.75 and the book alone score lower still, not clearly
        self.assertEqual(backtest_td.beats(self.DEC_18, "pick"), [])  # and nothing clearly beats 0.5: the owner's rule moves the blend there
        self.assertEqual(backtest_td.weight_table(self.DEC_18, 0.25, 0.5), [
            "| Blend | Log loss | Minus the 25% in force (95% interval) | Minus 50%, the rule's pick (95% interval) |",
            "|---|---|---|---|",
            "| the formula alone | 0.5081 | +0.0036 (+0.0018 to +0.0054) | +0.0057 (+0.0023 to +0.0090) |",
            "| 25% of the way to the book (in force) | 0.5045 | - | +0.0021 (+0.0005 to +0.0037) |",
            "| 50% of the way to the book (the rule's pick) | 0.5024 | -0.0021 (-0.0037 to -0.0004) | - |",
            "| 75% of the way to the book | 0.5017 | -0.0028 (-0.0060 to +0.0007) | -0.0007 (-0.0024 to +0.0009) |",
            "| the book alone | 0.5024 | -0.0021 (-0.0068 to +0.0027) | -0.0001 (-0.0034 to +0.0033) |",
            "  clearly better than 50%: no weight"])

    def test_with_the_pick_in_force_the_table_has_one_comparison_and_says_when_the_book_is_clearly_ahead(self):
        rows = [{**row, "current": row["pick"], "pick": None} for row in self.DEC_18]  # 0.5 in force, and the rule keeps it
        table = backtest_td.weight_table(rows, 0.5, 0.5)
        self.assertEqual(table[:2], ["| Blend | Log loss | Minus the 50% in force (95% interval) |", "|---|---|---|"])
        self.assertEqual(table[4], "| 50% of the way to the book (in force) | 0.5024 | - |")
        self.assertEqual(table[5], "| 75% of the way to the book | 0.5017 | -0.0007 (-0.0024 to +0.0009) |")
        self.assertEqual(table[-1], "  clearly better than 50%: no weight")
        self.assertEqual(len(table), 8)
        # were the book's own price clearly better than the half-and-half mix, the formula would be adding little to it
        book = [{**row, "current": (-0.0030, -0.0055, -0.0004)} if row["weight"] >= 0.75 else row for row in rows]
        self.assertEqual(backtest_td.beats(book, "current"), [0.75, 1.0])
        self.assertEqual(backtest_td.weight_table(book, 0.5, 0.5)[-1], "  clearly better than 50%: 75% of the way to the book, the book alone "
                         "(further toward the book: the formula adds little to the book's price)")
        back = [{**row, "current": (-0.0030, -0.0055, -0.0004)} if row["weight"] == 0.25 else row for row in rows]
        self.assertEqual(backtest_td.weight_table(back, 0.5, 0.5)[-1], "  clearly better than 50%: 25% of the way to the book")  # toward the formula says no such thing

    def test_a_closed_range_opens_only_when_the_model_clearly_beats_the_book_however_the_vig_is_removed(self):
        ahead = {"proportional": (-0.0084, -0.0191, 0.0005), "power": (-0.0100, -0.0200, -0.0010), "odds": (-0.0088, -0.0190, -0.0002)}
        self.assertEqual(backtest_td.bucket_verdict(False, 362, ahead, "proportional"), (False, "stays closed: the model is ahead, inside the noise"))
        clearly = {method: (-0.010, -0.019, -0.001) for method in ahead}
        self.assertEqual(backtest_td.bucket_verdict(False, 362, clearly, "proportional"), (True, "OPEN IT: the model clearly beat the book"))
        self.assertEqual(backtest_td.bucket_verdict(False, 60, clearly, "proportional"), (False, "stays closed: too few player-games to say"))
        one_way = {**clearly, "power": (-0.004, -0.012, 0.004)}  # clear only with the vig removed the kindest way for the model
        self.assertFalse(backtest_td.bucket_verdict(False, 362, one_way, "proportional")[0])
        behind = {method: (0.0027, -0.0058, 0.0117) for method in ahead}
        self.assertEqual(backtest_td.bucket_verdict(False, 586, behind, "proportional"), (False, "stays closed: the book is ahead, inside the noise"))

    def test_an_open_range_closes_only_when_the_book_clearly_beats_the_model(self):
        behind = {"proportional": (0.0022, -0.0116, 0.0159), "power": (0.0061, -0.0080, 0.0200), "odds": (0.0048, -0.0090, 0.0190)}
        self.assertEqual(backtest_td.bucket_verdict(True, 370, behind, "proportional"), (True, "stays open: the book is ahead, inside the noise"))
        clearly = {method: (0.012, 0.002, 0.022) for method in behind}
        self.assertEqual(backtest_td.bucket_verdict(True, 370, clearly, "proportional"), (False, "CLOSE IT: the book clearly beat the model"))
        self.assertTrue(backtest_td.bucket_verdict(True, 40, clearly, "proportional")[0])  # too few player-games to close it on


class ScoringTests(unittest.TestCase):
    def test_log_loss_and_the_blend(self):
        self.assertAlmostEqual(backtest_td.loss([0.25], [1.0])[0], -np.log(0.25))
        self.assertAlmostEqual(backtest_td.loss([0.25], [0.0])[0], -np.log(0.75))
        self.assertTrue(np.isfinite(backtest_td.loss([0.0, 1.0], [1.0, 0.0])).all())  # a sure thing that missed is not infinite
        self.assertTrue(np.allclose(backtest_td.blended([0.40, 0.10], [0.30, 0.20], 0.25), [0.375, 0.125]))
        self.assertTrue(np.allclose(backtest_td.blended([0.40], [0.30], 1.0), [0.30]))  # all the way is the book itself

    def test_every_weight_is_set_beside_the_one_in_force_and_beside_the_rule_s_pick(self):
        rng = np.random.default_rng(3)
        games = np.repeat(np.arange(60), 8)
        book = rng.uniform(0.08, 0.55, len(games))
        own = np.clip(book + rng.normal(0.0, 0.10, len(games)), 0.02, 0.9)
        frame = pd.DataFrame({"game_id": games, "p": own, "book": book,
                              "scored": (rng.uniform(size=len(games)) < (own + book) / 2).astype(float)})
        plain = {w: float(backtest_td.loss(backtest_td.blended(frame["p"], frame["book"], w), frame["scored"]).mean()) for w in backtest_td.WEIGHTS}
        found = backtest_td.weight_intervals(frame, "p", 0.25, np.random.default_rng(7))
        rows = backtest_td.weight_rows(frame, "p", 0.25, 0.5, found, np.random.default_rng(8))
        self.assertEqual([row["weight"] for row in rows], list(backtest_td.WEIGHTS))
        for row in rows:
            with self.subTest(weight=row["weight"]):
                self.assertAlmostEqual(row["loss"], plain[row["weight"]])
                self.assertEqual(row["current"], None if row["weight"] == 0.25 else found[row["weight"]])
                if row["weight"] == 0.5:
                    self.assertIsNone(row["pick"])
                else:
                    mean, low, high = row["pick"]
                    self.assertAlmostEqual(mean, plain[row["weight"]] - plain[0.5])  # the difference of the two log losses
                    self.assertTrue(low <= mean <= high)
        self.assertAlmostEqual(rows[2]["current"][0], -rows[1]["pick"][0])  # 0.5 against 0.25 is 0.25 against 0.5 the other way round
        kept = backtest_td.weight_rows(frame, "p", 0.25, 0.25, found, np.random.default_rng(8))  # the rule keeps the weight in force
        self.assertEqual([row["pick"] for row in kept], [None] * len(backtest_td.WEIGHTS))
        self.assertEqual([(row["weight"], row["loss"], row["current"]) for row in kept], [(row["weight"], row["loss"], row["current"]) for row in rows])

    def test_the_interval_resamples_whole_games(self):
        rng = np.random.default_rng(1)
        mean, low, high = backtest_td.interval([0.01] * 6, ["a", "a", "b", "b", "c", "c"], rng)
        self.assertEqual((round(mean, 6), round(low, 6), round(high, 6)), (0.01, 0.01, 0.01))
        mean, low, high = backtest_td.interval([0.3, 0.3, 0.3, -0.3, -0.3, -0.3], ["a", "a", "a", "b", "b", "b"], rng)
        self.assertAlmostEqual(mean, 0.0)
        self.assertEqual((round(low, 6), round(high, 6)), (-0.3, 0.3))  # a game is drawn or left out as a whole

    def test_the_legs_are_the_ones_five_to_twenty_points_over_the_book(self):
        frame = pd.DataFrame({"price": [150, 300, 900, 250], "best": [0.36, 0.20, 0.08, 0.25], "scored": [1.0, 0.0, 1.0, 0.0]})
        picked = backtest_td.legs(frame, [0.42, 0.24, 0.30, 0.31], "best")  # edges of 6, 4, 22 and 6 points
        self.assertEqual(picked["price"].tolist(), [150, 250])  # 4 points is no leg and 22 is too large to trust
        self.assertEqual(picked["said"].tolist(), [0.42, 0.31])
        self.assertEqual(picked["profit"].tolist(), [1.5, -1.0])  # a flat unit at the closing price


GAMES = pd.DataFrame([{"game_id": "2026_10_WAS_NYG", "week": 10, "away_team": "WAS", "home_team": "NYG",
                       "kick": pd.Timestamp("2026-11-13T01:15:00Z"), "total_line": 45.0},
                      {"game_id": "2026_10_NE_DET", "week": 10, "away_team": "NE", "home_team": "DET",
                       "kick": pd.Timestamp("2026-11-15T18:00:00Z"), "total_line": 48.5}])
SEASON = pd.DataFrame([{"game_id": "2026_10_WAS_NYG", "gsis_id": "00-1", "name": "Some Back", "week": 10, "snap_share": 0.6},
                       {"game_id": "2026_10_WAS_NYG", "gsis_id": "00-2", "name": "Deep Bench Jr.", "week": 10, "snap_share": 0.2},
                       {"game_id": "2026_10_NE_DET", "gsis_id": "00-3", "name": "Other Back", "week": 10, "snap_share": 0.7}])


def td_event(event_id: str, away: str, home: str, kick: str, prices: dict[str, dict[str, int]]) -> dict:
    """An Odds API event with a Yes-only anytime TD list at each book: {book: {player: price}}."""
    return {"id": event_id, "sport_key": "americanfootball_nfl", "commence_time": kick, "home_team": home, "away_team": away,
            "bookmakers": [{"key": book, "markets": [{"key": "player_anytime_td", "last_update": kick, "outcomes": [
                {"name": "Yes", "description": player, "price": price} for player, price in listed.items()]}]}
                           for book, listed in prices.items()]}


LISTED = {"Some Back": -120, "Deep Bench": 900, "A Quarterback": 300, "Washington Commanders D/ST": 600,
          **{f"Filler {number}": 250 for number in range(14)}}  # 18 names: the list adds up to well over 4.28 scorers
WAS_NYG = td_event("ev1", "Washington Commanders", "New York Giants", "2026-11-13T01:15:00Z",
                   {"draftkings": LISTED, "fanduel": {**LISTED, "Some Back": -110, "Deep Bench": 1100}})


class Folders(unittest.TestCase):
    """Each test gets its own history folders, live props folder, credit log and TD log."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        self.history, self.live, self.credit_log, self.td_log = root / "history", root / "props", root / "odds_credits.csv", root / "td_log.csv"
        self.td = self.history / "td"
        for made in (self.history, self.live, self.td):
            made.mkdir(parents=True)
        for patch in (mock.patch.object(backfill_volume, "HISTORY_DIR", self.history), mock.patch.object(backfill_td, "TD_DIR", self.td),
                      mock.patch.object(backfill_volume.odds, "PROPS_DIR", self.live),
                      mock.patch.object(backfill_volume.odds, "CREDIT_LOG", self.credit_log), mock.patch.object(board, "TD_LOG", self.td_log)):
            patch.start()
            self.addCleanup(patch.stop)

    def write(self, folder: Path, name: str, data: dict, **extra) -> None:
        (folder / name).write_text(json.dumps({"fetched_utc": "2026-11-25T17:29:37+00:00", **extra, "data": data}), encoding="utf-8")


class ClosingPriceTests(Folders):
    TABLES = SimpleNamespace(games=GAMES)

    def log(self, rows: list[dict]) -> None:
        base = {"game_id": "2026_10_NE_DET", "game": "NE@DET", "player": "Other Back", "player_id": "00-3", "book": "DK"}
        pd.DataFrame([{field: {**base, **row}.get(field, "") for field in board.TD_LOG_FIELDS} for row in rows]).to_csv(self.td_log, index=False)

    def test_a_bought_snapshot_gives_each_book_s_price_with_the_vig_removed_three_ways(self):
        self.write(self.td, "ev1.json", WAS_NYG, snapshot_utc="2026-11-13T01:05:00Z")
        prices = backtest_td.closing_prices(self.TABLES, SEASON)
        self.assertEqual(sorted(zip(prices["gsis_id"], prices["book"], prices["price"])),
                         [("00-1", "draftkings", -120.0), ("00-1", "fanduel", -110.0), ("00-2", "draftkings", 900.0), ("00-2", "fanduel", 1100.0)])
        self.assertEqual(set(prices["source"]), {"closing"})  # the quarterback, the defense and the fillers have no player-game here
        back = prices[(prices["gsis_id"] == "00-1") & (prices["book"] == "draftkings")].iloc[0]
        implied = [model.american_to_prob(price) for price in LISTED.values()]
        self.assertAlmostEqual(back["fair_proportional"], model.american_to_prob(-120) / (sum(implied) / model.expected_scorers(45.0)))
        self.assertGreater(back["fair_power"], back["fair_proportional"])  # the favourite keeps more of his price
        self.assertLess(back["fair_proportional"], model.american_to_prob(-120))

    def test_a_player_counts_once_at_his_longest_price_with_the_books_averaged(self):
        self.write(self.td, "ev1.json", WAS_NYG, snapshot_utc="2026-11-13T01:05:00Z")
        prices = backtest_td.closing_prices(self.TABLES, SEASON)
        priced = backtest_td.priced_table(SEASON, prices).set_index("gsis_id")
        self.assertEqual((priced.loc["00-1", "price"], priced.loc["00-1", "bucket"], priced.loc["00-1", "books"]), (-110.0, "under +200", 2))
        self.assertEqual((priced.loc["00-2", "price"], priced.loc["00-2", "bucket"]), (1100.0, "over +500"))
        both = prices[prices["gsis_id"] == "00-2"]["fair_proportional"]
        self.assertAlmostEqual(priced.loc["00-2", "fair_proportional"], both.mean())  # "the book" is the average of the two
        self.assertAlmostEqual(priced.loc["00-2", "best_proportional"], both.min())  # an edge is measured at his best price
        self.assertNotIn("00-3", priced.index)  # no price kept for his game

    def test_a_logged_game_uses_the_last_price_before_kickoff(self):
        self.log([{"run_utc": "2026-11-14T13:37:00+00:00", "price": 150, "fair_prob": 0.34},
                  {"run_utc": "2026-11-15T17:01:00+00:00", "price": 135, "fair_prob": 0.36},
                  {"run_utc": "2026-11-15T19:00:00+00:00", "price": 400, "fair_prob": 0.17},  # after kickoff: live betting, not a closing price
                  {"run_utc": "2026-11-15T16:45:00+00:00", "price": 140, "fair_prob": 0.35, "book": "FD"}])
        prices = backtest_td.closing_prices(self.TABLES, SEASON)
        self.assertEqual(sorted(zip(prices["book"], prices["price"], prices["fair_proportional"], prices["fair_power"], prices["source"])),
                         [("DK", 135.0, 0.36, 0.36, "logged"), ("FD", 140.0, 0.35, 0.35, "logged")])

    def test_a_bought_snapshot_wins_over_the_log_for_the_same_game(self):
        self.write(self.td, "ev1.json", WAS_NYG, snapshot_utc="2026-11-13T01:05:00Z")
        self.log([{"game_id": "2026_10_WAS_NYG", "player_id": "00-1", "run_utc": "2026-11-12T13:37:00+00:00", "price": 100, "fair_prob": 0.42}])
        prices = backtest_td.closing_prices(self.TABLES, SEASON)
        self.assertEqual(set(prices["source"]), {"closing"})
        self.assertNotIn(100.0, prices["price"].tolist())

    def test_no_prices_at_all_is_an_empty_table_not_an_error(self):
        prices = backtest_td.closing_prices(self.TABLES, SEASON)
        self.assertTrue(prices.empty)
        self.assertIn("fair_odds", prices.columns)


class BuyTests(Folders):
    FINISHED = GAMES.assign(season=2026)

    def fake_api(self):
        calls = []

        def api_get(path: str, params: dict, key: str):
            calls.append((path, dict(params)))
            if path.endswith("/events"):
                return {"timestamp": params["date"], "data": [WAS_NYG]}, {"cost": 1, "used": 1, "remaining": 19999}
            return {"timestamp": "2026-11-13T01:05:00Z", "data": WAS_NYG}, {"cost": 10, "used": 11, "remaining": 19989}

        return api_get, calls

    def run_main(self, argv: list[str], api_get) -> tuple[int, str]:
        with mock.patch.object(backfill_volume, "finished_games", return_value=self.FINISHED.copy()), \
                mock.patch.object(backfill_volume.odds, "api_get", api_get), \
                mock.patch.object(backfill_volume.odds, "load_key", return_value=("not-a-real-key", "a test")), \
                mock.patch.object(backfill_volume.time, "sleep"), redirect_stdout(io.StringIO()) as shown:
            code = backfill_td.main(argv)
        return code, shown.getvalue()

    def test_a_dry_run_spends_nothing_and_says_what_it_would_cost(self):
        def refuse(*args):
            raise AssertionError("the dry run called The Odds API")
        code, shown = self.run_main(["--weeks", "10"], refuse)
        self.assertEqual(code, 0)
        self.assertIn("HISTORICAL ANYTIME TD PRICES", shown)
        self.assertIn("2 games to buy: at most 21 credits (1 for the events lists, 10 per game); cap 1200", shown)
        self.assertIn("Dry run: nothing was bought.", shown)
        self.assertFalse(self.credit_log.exists())

    def test_it_buys_the_one_market_into_its_own_folder(self):
        api_get, calls = self.fake_api()
        code, shown = self.run_main(["--weeks", "10", "--buy"], api_get)
        self.assertEqual(code, 0)
        self.assertEqual([path.split("/")[-1] for path, _ in calls], ["events", "odds"])  # NE at DET was not in the events list
        self.assertEqual((calls[1][1]["markets"], calls[1][1]["date"]), ("player_anytime_td", "2026-11-13T01:10:00Z"))
        self.assertIn("NE@DET: not in The Odds API's events list for that week, skipped", shown)
        self.assertIn("bought 1 games; spent 11 credits", shown)
        self.assertTrue((self.td / "ev1.json").exists())
        self.assertEqual(list(self.history.glob("*.json")), [])  # nothing lands among the attempts and receptions lines
        self.assertEqual(set(backfill_td.history_props()["market"]), {"player_anytime_td"})
        self.assertNotIn("not-a-real-key", self.credit_log.read_text(encoding="utf-8") + shown)

    def test_a_game_is_never_bought_twice_and_volume_lines_do_not_count_as_td_prices(self):
        volume = {**WAS_NYG, "bookmakers": [{"key": "draftkings", "markets": [{"key": "player_receptions", "last_update": "", "outcomes": [
            {"name": "Over", "description": "Some Back", "price": -120, "point": 2.5}, {"name": "Under", "description": "Some Back", "price": 100, "point": 2.5}]}]}]}
        self.write(self.history, "ev1.json", volume, snapshot_utc="2026-11-13T01:05:00Z")
        _, shown = self.run_main(["--weeks", "10"], None)
        self.assertIn("2 games to buy", shown)  # the game's receptions lines are no use here
        self.write(self.td, "ev1.json", WAS_NYG, snapshot_utc="2026-11-13T01:05:00Z")
        _, shown = self.run_main(["--weeks", "10"], None)
        self.assertIn("1 games to buy: at most 11 credits", shown)
        self.assertIn("WAS@NYG", shown)
        self.assertEqual(set(backfill_volume.history_props()["market"]), {"player_receptions"})  # and the volume back-test never sees TD files
        self.assertEqual(set(backfill_volume.cached_records()), {("WAS", "NYG", "2026-11-13")})


FIXTURE = ROOT / "tests" / "fixtures" / "gb_la"
LA_WAS = "2026_09_LA_WAS"  # the Rams' week 9 game in the fixture; the schedule has its kickoff at 18:00 UTC on 2026-11-08
ON_TIME, LATER = "2026-11-08T18:00:00Z", "2026-11-08T18:05:00Z"  # the schedule's kickoff, and the one The Odds API would list
SNAPSHOT = "2026-11-08T17:50:36Z"
RAMS = {"Kyren Williams": -150, "Puka Nacua": -105, "Blake Corum": 190, "Tyler Higbee": 320, "Colby Parkinson": 380, "Tutu Atwell": 450,
        "Konata Mumpfield": 700, "Davis Allen": 800, "Matthew Stafford": 1400, "Los Angeles Rams D/ST": 650,
        **{f"Filler {number}": 300 for number in range(8)}}


def rams_at_washington(kick: str) -> dict:
    return td_event("evla", "Los Angeles Rams", "Washington Commanders", kick,
                    {"draftkings": RAMS, "fanduel": {**RAMS, "Kyren Williams": -140, "Blake Corum": 200}})


def csv_lines(rows: list[dict]) -> str:
    """Rows as the log holds them: the header, then each row the way the CSV writer spells it."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=board.TD_LOG_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


class LogFixture(Folders):
    """The bought games as TD log rows, on the GB@LA fixture's tables: no network, no bought prices, no real log."""

    @classmethod
    def setUpClass(cls):
        frames = {name: pd.read_parquet(FIXTURE / f"{name}.parquet") for name in ("pbp", "player_week", "snaps", "games", "players")}
        cls.tables = model.build_tables(pbp=frames["pbp"], player_week=frames["player_week"], snaps=frames["snaps"], games=frames["games"],
                                        players=frames["players"], season=int((FIXTURE / "season.txt").read_text().strip()))

    def bought(self, kick: str = LATER, name: str = "evla.json") -> None:
        self.write(self.td, name, rams_at_washington(kick), snapshot_utc=SNAPSHOT)

    def as_the_slip_wrote_them(self) -> list[dict]:
        """The same game's rows priced at the later kickoff, on today's roster: what --to-log wrote until 2026-12-18."""
        table = backfill_td.history_props()
        lines = pd.DataFrame([{**dict.fromkeys(backfill_td.odds.GAME_LINE_COLUMNS), "event_id": "evla", "commence_time": LATER, "away": "LA",
                               "home": "WAS", "book": "schedule", "home_spread": 4.5, "total": 48.5}], columns=backfill_td.odds.GAME_LINE_COLUMNS)
        priced = model.price_slate(self.tables, table[backfill_td.odds.PROP_COLUMNS], lines, None)
        return [{"run_utc": "2026-11-08T17:50:36+00:00", "run_arizona": "Sun Nov 8 10:50 AM MST", **line} for line in priced["td_lines"]]


class LogRowsTests(LogFixture):
    def test_a_bought_game_is_priced_at_the_schedule_s_kickoff_never_the_later_one_the_odds_api_lists(self):
        self.bought(LATER)
        seen, real = {}, model.price_slate

        def spy(t, props, lines, status, **more):
            seen.update(props=props, lines=lines, status=status)
            return real(t, props, lines, status, **more)

        with mock.patch.object(backfill_td.model, "price_slate", spy):
            rows = backfill_td.log_rows(self.tables)
        kick = pd.Timestamp(ON_TIME).isoformat()
        self.assertEqual(seen["lines"]["commence_time"].tolist(), [kick])
        self.assertEqual(set(seen["props"]["commence_time"]), {kick})
        self.assertEqual(list(seen["props"].columns), backfill_td.odds.PROP_COLUMNS)
        self.assertEqual((seen["lines"]["home_spread"].iloc[0], seen["lines"]["total"].iloc[0]), (4.5, 48.5))  # the schedule's, the board's way up
        self.assertIsNone(seen["status"])
        self.assertTrue(rows)
        self.assertEqual({row["game_id"] for row in rows}, {LA_WAS})
        self.assertEqual({row["kickoff_utc"] for row in rows}, {"2026-11-08T18:00+00:00"})
        self.assertEqual({(row["run_utc"], row["run_arizona"]) for row in rows}, {("2026-11-08T17:50:36+00:00", "Sun Nov 8 10:50 AM MST")})
        self.assertEqual(set(rows[0]), set(board.TD_LOG_FIELDS))
        self.assertEqual({row["book"] for row in rows}, {"DK", "FD"})

    def test_the_game_s_own_box_score_is_not_among_the_games_before_it(self):
        self.bought(LATER)
        late = backfill_td.log_rows(self.tables)
        self.bought(ON_TIME)
        on_time = backfill_td.log_rows(self.tables)
        self.assertEqual(late, on_time)  # the time The Odds API lists changes nothing
        slipped = self.as_the_slip_wrote_them()
        key = lambda row: (row["player_id"], row["book"])  # noqa: E731
        now, then = {key(row): row for row in late}, {key(row): row for row in slipped}
        moved = [k for k in now.keys() & then.keys() if (now[k]["own_prob"], now[k]["snap_share"]) != (then[k]["own_prob"], then[k]["snap_share"])]
        self.assertTrue(moved)  # priced five minutes later, the game itself had moved his chance and his snap share
        back = next(row for row in late if row["player"] == "Kyren Williams" and row["book"] == "DK")
        before = self.tables.player_before(back["player_id"], pd.Timestamp(ON_TIME))
        self.assertNotIn(LA_WAS, set(before["game_id"]))
        self.assertIn(LA_WAS, set(self.tables.player_before(back["player_id"], pd.Timestamp(LATER))["game_id"]))
        self.assertEqual((back["price"], back["position"], back["team"]), (-150, "RB", "LA"))

    def test_a_played_game_is_priced_on_the_roster_going_into_it_not_today_s(self):
        self.bought(LATER)
        today = self.tables.players
        back = "00-0037840"  # Kyren Williams, who ran for the Rams that day
        moved = today.assign(latest_team=today["latest_team"].where(today["gsis_id"] != back, "SEA"),
                             status=today["status"].where(today["gsis_id"] != "00-0039075", "RET"))  # and Puka Nacua has since retired
        seen, real = {}, model.price_slate

        def spy(t, props, lines, status, **more):
            seen["roster"] = t.players
            return real(t, props, lines, status, **more)

        with mock.patch.object(self.tables, "players", moved), mock.patch.object(backfill_td.model, "price_slate", spy):
            rows = backfill_td.log_rows(self.tables)
            self.assertIs(self.tables.players, moved)  # the model's own table is put back
        going_in = backtest_history.roster_before(self.tables, pd.Timestamp(ON_TIME), LA_WAS)
        pd.testing.assert_frame_equal(seen["roster"].reset_index(drop=True), going_in.reset_index(drop=True))
        self.assertEqual(rows, backfill_td.log_rows(self.tables))  # what today's table says about him changes nothing
        self.assertEqual({row["team"] for row in rows if row["player_id"] == back}, {"LA"})
        self.assertIn("Puka Nacua", {row["player"] for row in rows})
        with mock.patch.object(self.tables, "players", moved), mock.patch.object(backfill_td.model, "price_slate", side_effect=RuntimeError("no")), \
                self.assertRaises(RuntimeError):
            backfill_td.log_rows(self.tables)
        self.assertIs(self.tables.players, today)  # put back when pricing fails, too

    def test_a_game_still_to_be_played_is_priced_on_today_s_roster(self):
        self.bought(LATER)
        seen = {}

        def spy(t, props, lines, status, **more):
            seen["roster"] = t.players
            return {"td_lines": []}

        unplayed = self.tables.player_games[self.tables.player_games["game_id"] != LA_WAS]
        with mock.patch.object(self.tables, "player_games", unplayed), mock.patch.object(backfill_td.model, "price_slate", spy), \
                mock.patch.object(backfill_td.backtest_history, "roster_before", side_effect=AssertionError("no game to go into yet")):
            self.assertEqual(backfill_td.log_rows(self.tables), [])
            self.assertIs(seen["roster"], self.tables.players)

    def test_a_game_in_skip_or_without_a_closing_spread_and_total_is_left_out(self):
        self.bought(LATER)
        self.assertEqual(backfill_td.log_rows(self.tables, {LA_WAS}), [])
        games = self.tables.games.copy()
        games.loc[games["game_id"] == LA_WAS, "total_line"] = float("nan")
        with mock.patch.object(self.tables, "games", games):
            self.assertEqual(backfill_td.log_rows(self.tables), [])

    def test_the_tables_are_loaded_with_the_board_s_own_switches(self):
        with mock.patch.object(backfill_td, "load_config", return_value={"passing_fix": True}), \
                mock.patch.object(backfill_td.model, "load_settings") as settings, mock.patch.object(backfill_td.model, "load_recalibration") as refit, \
                mock.patch.object(backfill_td.model, "load_tables", return_value="the tables"):
            self.assertEqual(backfill_td.board_tables(), "the tables")
        settings.assert_called_once_with({"passing_fix": True})
        refit.assert_called_once_with({"passing_fix": True})


def log_row(game_id: str, run_utc: str, player_id: str, book: str = "DK", **more) -> dict:
    return {**dict.fromkeys(board.TD_LOG_FIELDS, ""), "game_id": game_id, "run_utc": run_utc, "player_id": player_id, "book": book,
            "price": "150", "own_prob": "0.3", **{key: str(value) for key, value in more.items()}}


class SwapRowsTests(unittest.TestCase):
    BOUGHT, BOARD_RUN = "2026-11-08T17:50:36+00:00", "2026-11-08T16:45:02+00:00"
    OLD = [log_row("g1", BOUGHT, "a"), log_row("g1", BOUGHT, "a", "FD"), log_row("g2", "2026-11-09T01:05:00+00:00", "x"),
           log_row("g1", BOUGHT, "b"), log_row("g1", BOARD_RUN, "a", price=140), log_row("g3", "2026-12-03T13:38:00+00:00", "y")]

    def test_a_game_s_bought_rows_are_swapped_where_the_first_stood_and_nothing_else_moves(self):
        new = [log_row("g1", self.BOUGHT, "a", own_prob=0.25), log_row("g1", self.BOUGHT, "a", "FD"), log_row("g1", self.BOUGHT, "c")]
        out, counts = backfill_td.swap_rows(self.OLD, new)
        self.assertEqual(out, [new[0], new[1], new[2], self.OLD[2], self.OLD[4], self.OLD[5]])
        self.assertEqual(counts, {"games": 1, "rows_out": 3, "rows_in": 3, "same": 1, "changed": 1, "added": 1, "dropped": 1})
        self.assertIs(out[3], self.OLD[2])  # the other games' rows, and the board run's row for this game, are the very same rows
        self.assertIs(out[4], self.OLD[4])

    def test_new_rows_are_spelled_the_way_the_log_spells_them(self):
        fresh = {"game_id": "g1", "run_utc": self.BOUGHT, "player_id": "a", "book": "DK", "price": 150, "own_prob": 0.3, "snap_share": None}
        out, counts = backfill_td.swap_rows(self.OLD[:1], [fresh])
        self.assertEqual(out, [log_row("g1", self.BOUGHT, "a")])  # 150 -> "150", None -> "", a missing column -> ""
        self.assertEqual((counts["same"], counts["changed"]), (1, 0))

    def test_a_game_with_no_bought_rows_in_the_log_is_not_added(self):
        new = [log_row("g9", self.BOUGHT, "z"), log_row("g3", self.BOUGHT, "y")]  # g3 is in the log, but only from a board run
        out, counts = backfill_td.swap_rows(self.OLD, new)
        self.assertEqual(out, self.OLD)
        self.assertEqual(counts, {"games": 0, "rows_out": 0, "rows_in": 0, "same": 0, "changed": 0, "added": 0, "dropped": 0})

    def test_doing_it_twice_changes_nothing_more(self):
        new = [log_row("g1", self.BOUGHT, "a", own_prob=0.25), log_row("g1", self.BOUGHT, "c")]
        once, _ = backfill_td.swap_rows(self.OLD, new)
        twice, counts = backfill_td.swap_rows(once, new)
        self.assertEqual(twice, once)
        self.assertEqual(counts, {"games": 1, "rows_out": 2, "rows_in": 2, "same": 2, "changed": 0, "added": 0, "dropped": 0})


class RewriteLogTests(LogFixture):
    OTHER = [log_row("2026_13_DAL_DET", "2026-12-03T13:38:00+00:00", "00-9", player="Some, Other \"Back\"", price=-110),
             log_row(LA_WAS, "2026-11-08T16:45:02+00:00", "00-0037840", player="Kyren Williams", price=-145)]

    def run_main(self, argv: list[str]) -> str:
        with mock.patch.object(backfill_td.private_logs, "sync", return_value="private logs: a test"), \
                mock.patch.object(backfill_td, "board_tables", return_value=self.tables), redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(backfill_td.main(argv), 0)
        return shown.getvalue()

    def test_the_bought_rows_are_priced_again_and_every_other_line_of_the_file_is_untouched(self):
        self.bought(LATER)
        slipped = self.as_the_slip_wrote_them()
        self.td_log.write_text(csv_lines(slipped[:5] + self.OTHER[:1] + slipped[5:] + self.OTHER[1:]), encoding="utf-8", newline="\n")
        shown = self.run_main(["--rewrite-log"])
        right = backfill_td.log_rows(self.tables)
        self.assertNotEqual([backfill_td.spelled(row) for row in right], [backfill_td.spelled(row) for row in slipped])
        self.assertEqual(self.td_log.read_text(encoding="utf-8"), csv_lines(right + self.OTHER))  # where the first bought row stood
        self.assertIn(csv_lines(self.OTHER).split("\n", 1)[1], self.td_log.read_text(encoding="utf-8"))  # byte for byte, commas and quotes too
        self.assertIn("private logs: a test", shown)
        self.assertIn(f"1 bought games priced again at the schedule's kickoff: {len(slipped)} rows out, {len(right)} in", shown)
        self.assertIn("2 rows from board runs left as they were.", shown)
        self.assertIn("td_log.csv rewritten", shown)
        self.assertIn("python src/private_logs.py --push", shown)
        self.assertEqual([path.name for path in self.td_log.parent.iterdir() if path.name.endswith(".part")], [])

    def test_a_second_run_writes_nothing(self):
        self.bought(LATER)
        self.td_log.write_text(csv_lines(self.as_the_slip_wrote_them() + self.OTHER), encoding="utf-8", newline="\n")
        self.run_main(["--rewrite-log"])
        first = self.td_log.read_bytes()
        with mock.patch.object(backfill_td.os, "replace", side_effect=AssertionError("the log was written again")):
            shown = self.run_main(["--rewrite-log"])
        self.assertEqual(self.td_log.read_bytes(), first)
        self.assertIn("Every row already stands as priced: nothing written.", shown)
        self.assertIn("0 changed, 0 new, 0 gone", shown)

    def test_a_game_the_board_runs_logged_gets_no_rows_from_a_purchase(self):
        self.bought(LATER)
        self.td_log.write_text(csv_lines(self.OTHER), encoding="utf-8", newline="\n")  # the Rams' game is there from a board run only
        before = self.td_log.read_bytes()
        shown = self.run_main(["--rewrite-log"])
        self.assertEqual(self.td_log.read_bytes(), before)
        self.assertIn("0 bought games priced again", shown)

    def test_without_a_log_there_is_nothing_to_rewrite(self):
        shown = self.run_main(["--rewrite-log"])
        self.assertIn("is not there, so there is nothing to rewrite", shown)
        self.assertFalse(self.td_log.exists())

    def test_to_log_still_adds_a_bought_game_and_prices_it_at_the_schedule_s_kickoff(self):
        self.bought(LATER)
        self.td_log.write_text(csv_lines(self.OTHER[:1]), encoding="utf-8", newline="\n")
        shown = self.run_main(["--to-log"])
        right = backfill_td.log_rows(self.tables)
        self.assertEqual(self.td_log.read_text(encoding="utf-8"), csv_lines(self.OTHER[:1] + right))
        self.assertIn(f"{len(right):,} rows for 1 bought games added", shown)
        self.assertIn("priced again", self.run_main(["--rewrite-log"]))
        self.assertEqual(self.td_log.read_text(encoding="utf-8"), csv_lines(self.OTHER[:1] + right))  # and a rewrite then has nothing to change


if __name__ == "__main__":
    unittest.main()
