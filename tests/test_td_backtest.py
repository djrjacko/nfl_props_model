"""Tests for src/backtest_td.py (the walk-forward touchdown back-test) and src/backfill_td.py (buying historical
anytime TD prices). No network: The Odds API is a stand-in, the player-games are made up and the files are temporary.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import backfill_td  # noqa: E402
import backfill_volume  # noqa: E402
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


if __name__ == "__main__":
    unittest.main()
