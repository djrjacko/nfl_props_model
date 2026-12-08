"""Tests for src/backtest_team_volume.py, the back-test of the team volume fix. Made-up rows, the cached game (GB at
LA, week 12) and temporary files; no network.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import backfill_volume  # noqa: E402
import backtest_team_volume as fixtest  # noqa: E402
import board  # noqa: E402
import model  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "gb_la"
KICK = pd.Timestamp("2026-12-06T18:00:00Z")
GAMES = pd.DataFrame([{"game_id": "2026_13_AAA_BBB", "week": 13, "away_team": "GB", "home_team": "LA", "kick": KICK}])
FLAG = "calibration flips the literal lean"


def leg_row(**values) -> SimpleNamespace:
    base = {"market_key": "player_receptions", "side": "under", "flags": float("nan"), "literal_prob": 0.62, "implied_prob": 0.50}
    return SimpleNamespace(**{**base, **values})


class SwitchTests(unittest.TestCase):
    def test_the_switch_is_put_back_even_when_pricing_fails(self):
        self.assertFalse(model.VOLUME_FIX)
        with fixtest.fix(True):
            self.assertTrue(model.VOLUME_FIX)
            with fixtest.fix(False):
                self.assertFalse(model.VOLUME_FIX)
            self.assertTrue(model.VOLUME_FIX)
        self.assertFalse(model.VOLUME_FIX)
        with self.assertRaises(ValueError):
            with fixtest.fix(True):
                raise ValueError("pricing failed")
        self.assertFalse(model.VOLUME_FIX)

    def test_the_passing_fix_can_be_priced_alone_and_is_put_back_too(self):
        self.assertFalse(model.PASSING_FIX)
        with fixtest.fix(False, True):
            self.assertEqual((model.VOLUME_FIX, model.PASSING_FIX), (False, True))
            with fixtest.fix(True):  # the control and the full fix never carry the narrow switch along
                self.assertEqual((model.VOLUME_FIX, model.PASSING_FIX), (True, False))
            self.assertEqual((model.VOLUME_FIX, model.PASSING_FIX), (False, True))
        self.assertEqual((model.VOLUME_FIX, model.PASSING_FIX), (False, False))
        self.assertEqual(fixtest.NARROW, (("narrow", False, True),))


class CalibrationTests(unittest.TestCase):
    def rows(self) -> pd.DataFrame:
        rng = np.random.default_rng(4)
        count = 3000
        frame = pd.DataFrame({"week": rng.integers(5, 14, count), "position": rng.choice(["RB", "WR", "TE"], count),
                              "raw_rush_att": rng.uniform(0, 22, count), "raw_targets": rng.uniform(0, 10, count)})
        frame["raw_rush_yds"], frame["raw_rec"], frame["raw_rec_yds"] = frame["raw_rush_att"] * 4.3, frame["raw_targets"] * 0.66, frame["raw_targets"] * 7.5
        early = frame["week"] <= 11
        for stat, (intercept, slope) in {"rush_att": (1.0, 0.9), "rush_yds": (-2.0, 1.0), "rec": (0.2, 0.9), "rec_yds": (1.5, 0.92)}.items():
            noise = rng.normal(0, 0.01, count)
            # weeks after the fitting window follow another line altogether, so using them would show
            frame[f"a_{stat}"] = np.where(early, intercept + slope * frame[f"raw_{stat}"], 50.0 - frame[f"raw_{stat}"]) + noise
        return frame

    def test_the_lines_are_fitted_on_weeks_5_to_11_and_on_players_with_a_real_role(self):
        fitted = fixtest.fit_calibration(self.rows())
        self.assertEqual(set(fitted), {"rush_att", "rush_yds", "rec", "rec_yds"})
        for stat, (intercept, slope) in {"rush_att": (1.0, 0.9), "rush_yds": (-2.0, 1.0), "rec": (0.2, 0.9), "rec_yds": (1.5, 0.92)}.items():
            self.assertAlmostEqual(fitted[stat][0], intercept, delta=0.02)
            self.assertAlmostEqual(fitted[stat][1], slope, delta=0.002)

    def test_the_role_gates_are_the_boards(self):
        bt = pd.DataFrame({"position": ["RB", "RB", "WR", "TE", "WR"], "raw_rush_att": [6.0, 5.9, 8.0, 0.0, 0.0], "raw_targets": [3.0, 2.0, 3.0, 5.0, 2.9]})
        masks = fixtest.role_masks(bt)
        self.assertEqual(masks["rush_att"].tolist(), [True, False, False, False, False])  # backs with 6 raw carries
        self.assertEqual(masks["rec"].tolist(), [True, False, True, True, False])  # anyone with 3 raw targets
        self.assertEqual(masks["rec_yds"].tolist(), [False, False, True, True, False])  # receivers and tight ends only

    def test_the_models_lines_for_the_fix_are_the_fitted_ones_in_shape(self):
        self.assertEqual(set(model.CALIBRATION_FIX), set(model.CALIBRATION))
        for stat, (intercept, slope) in model.CALIBRATION_FIX.items():
            self.assertTrue(0.8 < slope < 1.1, stat)
            self.assertGreater(slope, model.CALIBRATION[stat][1], stat)  # steadier team volume needs less pulling toward the middle


class ScoringTests(unittest.TestCase):
    def test_what_the_board_does_with_an_edge(self):
        self.assertEqual([fixtest.status_of(edge) for edge in (0.049, 0.05, 0.199, 0.20, float("nan"))],
                         ["no edge", "leg", "leg", "benched", "not priced"])

    def test_a_record_counts_wins_and_losses_only(self):
        rows = pd.DataFrame({"result": ["win", "win", "loss", "push", "void"]})
        self.assertEqual(fixtest.record(rows), "2-1")
        self.assertEqual(fixtest.record(rows.iloc[3:]), "-")

    def test_the_interval_resamples_whole_games(self):
        mean, low, high = fixtest.interval([0.3, 0.3, 0.3, -0.3, -0.3, -0.3], ["a", "a", "a", "b", "b", "b"])
        self.assertAlmostEqual(mean, 0.0)
        self.assertEqual((round(low, 6), round(high, 6)), (-0.3, 0.3))
        self.assertTrue(all(np.isnan(value) for value in fixtest.interval([], [])))

    def test_a_repriced_legs_tier_leaves_the_hold_aside_and_works_the_flip_flag_out_again(self):
        held = "on hold: receptions unders went 5-14 in A tier through week 13"
        self.assertEqual(fixtest.tier_of(leg_row(flags=held), 0.60, 0.10), "A")  # the hold is not counted against it
        self.assertEqual(fixtest.tier_of(leg_row(), 0.57, 0.07), "B")  # under 8%
        self.assertEqual(fixtest.tier_of(leg_row(flags="role change: A is out"), 0.60, 0.10), "B")  # its own flags still count
        self.assertEqual(fixtest.tier_of(leg_row(flags=FLAG), 0.60, 0.10), "A")  # the old flip flag is dropped: both now say under
        self.assertEqual(fixtest.tier_of(leg_row(literal_prob=0.45), 0.60, 0.10), "B")  # and a new disagreement is caught
        self.assertEqual(fixtest.tier_of(leg_row(literal_prob=float("nan")), 0.60, 0.10), "A")


def legs_frame() -> pd.DataFrame:
    """Six graded legs: two rush attempts unders the fix keeps (one A tier), one it drops, and three receptions legs."""
    rows = [("player_rush_attempts", "under", "A", "win", 0.91, "g1", "leg", "A", "leg", "A"),
            ("player_rush_attempts", "under", "A", "win", 0.91, "g2", "leg", "A", "leg", "B"),
            ("player_rush_attempts", "under", "B", "win", 0.95, "g3", "leg", "B", "no edge", None),
            ("player_receptions", "under", "A", "loss", -1.0, "g1", "leg", "A", "leg", "B"),
            ("player_receptions", "under", "B", "win", 1.05, "g2", "leg", "B", "no edge", None),
            ("player_receptions", "over", "B", "loss", -1.0, "g3", "leg", "B", "benched", None)]
    frame = pd.DataFrame(rows, columns=["market_key", "side", "tier", "result", "profit", "game_id", "status_off", "tier_off", "status_on", "tier_on"])
    return frame.assign(prob_off=0.6, prob_on=0.55)


class SurvivalTests(unittest.TestCase):
    def test_the_table_sets_the_graded_record_beside_the_legs_each_switch_keeps(self):
        lines = fixtest.survival_table(legs_frame())
        attempts = next(line for line in lines if line.startswith("| Rush attempts unders"))
        self.assertEqual([cell.strip() for cell in attempts.strip("|").split("|")],
                         ["Rush attempts unders", "3", "2-0", "1-0", "3", "2-0", "1-0", "-", "2", "1-0", "1-0", "1-0"])
        overs = next(line for line in lines if line.startswith("| Receptions overs"))
        self.assertTrue(overs.rstrip().endswith("| 0 | - | - | 0-1 |"))  # benched is not a leg either
        total = [cell.strip() for cell in lines[-1].strip("|").split("|")]
        self.assertEqual((total[0], total[1], total[8], total[11]), ("All four markets", "6", "3", "2-1"))
        self.assertFalse([line for line in lines if "Rush yards" in line])  # a market with no graded leg gets no row

    def test_kept_against_dropped_gives_both_records_and_an_interval(self):
        found = fixtest.kept_against_dropped(legs_frame())
        self.assertEqual((found["kept"], found["kept_record"], found["dropped"], found["dropped_record"]), (3, "2-1", 3, "2-1"))
        self.assertAlmostEqual(found["hit"][0], 0.0)
        self.assertTrue(found["hit"][1] <= found["hit"][0] <= found["hit"][2])
        self.assertAlmostEqual(found["kept_back"][0], (0.91 + 0.91 - 1.0) / 3)
        every = legs_frame().assign(status_on="leg")
        self.assertIsNone(fixtest.kept_against_dropped(every))  # nothing dropped: nothing to compare
        text = "\n".join(fixtest.firmness(legs_frame()))
        self.assertIn("| All four markets | 3 | 2-1 | 3 | 2-1 |", text)
        self.assertIn("whose chance was closer on the 6 legs priced both ways", text)


class PassingAloneTests(unittest.TestCase):
    """Part 7: the passing fix alone must leave three markets as they are and price receiving yards as the full fix."""

    def legs(self) -> pd.DataFrame:
        nan = float("nan")
        rows = [("player_rush_attempts", "win", 0.91, "g1", "leg", 0.60, "no edge", 0.52, "leg", 0.60),
                ("player_receptions", "loss", -1.0, "g1", "leg", 0.61, "leg", 0.58, "leg", 0.61),
                ("player_reception_yds", "win", 0.9, "g1", "leg", 0.62, "leg", 0.60, "leg", 0.60),
                ("player_reception_yds", "win", 0.9, "g2", "leg", 0.62, "leg", 0.59, "leg", 0.59),
                ("player_reception_yds", "loss", -1.0, "g2", "leg", 0.57, "no edge", 0.53, "no edge", 0.53),
                ("player_reception_yds", "loss", -1.0, "g3", "leg", 0.57, "not priced", nan, "not priced", nan)]
        return pd.DataFrame(rows, columns=["market_key", "result", "profit", "game_id", "status_off", "prob_off", "status_on", "prob_on",
                                           "status_narrow", "prob_narrow"])

    def test_it_says_what_the_narrow_switch_leaves_alone_and_how_its_receiving_yards_did(self):
        lines = fixtest.passing_alone(self.legs())
        self.assertIn("rush attempts, rush yards and receptions: 2 legs, every one priced exactly as with the switches off: True", lines[0])
        self.assertIn("receiving yards: 4 legs, every one priced exactly as the full fix prices it: True", lines[1])
        self.assertIn("still legs 2 (2-0), not legs any more 2 (0-2)", lines[2])

    def test_a_leg_the_narrow_switch_should_not_have_touched_is_caught(self):
        moved = self.legs()
        moved.loc[0, "prob_narrow"] = 0.55  # a rush attempts leg priced differently with the passing fix on
        self.assertTrue(fixtest.passing_alone(moved)[0].endswith("False"))
        apart = self.legs()
        apart.loc[2, ["status_narrow", "prob_narrow"]] = ["no edge", 0.54]  # receiving yards that are not the full fix's
        self.assertTrue(fixtest.passing_alone(apart)[1].endswith("False"))
        every = self.legs().assign(status_narrow="leg")
        self.assertIn("4 of 4 are still legs (2-2)", fixtest.passing_alone(every)[2])  # nothing dropped: nothing to set against


class LinesTests(unittest.TestCase):
    """The books' attempts and receptions lines a leg is re-priced with."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.log = Path(self.folder.name) / "volume_log.csv"
        base = {"game_id": "2026_13_AAA_BBB", "game": "GB@LA", "player": "Some Back", "player_id": "00-1", "market_key": "player_rush_attempts", "book": "DK"}
        rows = [{**base, "run_utc": "2026-12-05T13:37:00+00:00", "line": 14.5, "over": -110, "under": -110},
                {**base, "run_utc": "2026-12-06T16:45:00+00:00", "line": 15.5, "over": 100, "under": -125},
                {**base, "run_utc": "2026-12-06T19:00:00+00:00", "line": 9.5, "over": -110, "under": -110},  # a live line after kickoff
                {**base, "run_utc": "2026-12-06T13:37:00+00:00", "market_key": "player_receptions", "book": "FD", "line": 2.5, "over": 120, "under": None}]
        pd.DataFrame([{field: row.get(field, "") for field in board.VOLUME_LOG_FIELDS} for row in rows]).to_csv(self.log, index=False)
        bought = pd.DataFrame([{"event_id": "ev", "commence_time": "2026-12-06T18:00:00Z", "away": "GB", "home": "LA", "book": "draftkings",
                                "market": "player_receptions", "player": "Bought Catcher Jr.", "side": side, "line": 4.5, "price": price,
                                "last_update": "", "fetched_utc": "", "snapshot_utc": "2026-12-06T17:50:00Z"} for side, price in (("Over", -120), ("Under", 100))])
        for patch in (mock.patch.object(board, "VOLUME_LOG", self.log), mock.patch.object(backfill_volume, "history_props", return_value=bought)):
            patch.start()
            self.addCleanup(patch.stop)
        self.lines = fixtest.Lines(SimpleNamespace(games=GAMES))

    def at(self, run: str, player_id: str = "00-1", name: str = "Some Back") -> pd.DataFrame:
        return self.lines.at("2026_13_AAA_BBB", player_id, name, pd.Timestamp(run))

    def test_a_leg_sees_the_lines_its_own_run_saw(self):
        early = self.at("2026-12-05T20:00:00+00:00")
        self.assertEqual(sorted(zip(early["market"], early["side"], early["line"], early["price"])),
                         [("player_rush_attempts", "Over", 14.5, -110.0), ("player_rush_attempts", "Under", 14.5, -110.0)])
        final = self.at("2026-12-06T16:45:00+00:00")
        attempts = final[final["market"] == "player_rush_attempts"]
        self.assertEqual(sorted(zip(attempts["side"], attempts["line"], attempts["price"])), [("Over", 15.5, 100.0), ("Under", 15.5, -125.0)])
        self.assertEqual(set(final["book"]), {"draftkings", "fanduel"})  # spelled the way model.market_volume() expects
        catches = final[final["market"] == "player_receptions"]
        self.assertEqual(catches["side"].tolist(), ["Over"])  # FanDuel posted no under: that side is simply absent
        self.assertEqual(set(model.market_volume(final)), {"rush_att"})  # and a one-sided line gives no average

    def test_before_the_log_has_him_the_closing_lines_that_were_bought_are_used_by_name(self):
        rows = self.at("2026-12-06T16:45:00+00:00", player_id="00-9", name="Bought Catcher")  # "Jr." and all, names are reduced
        self.assertEqual(sorted(zip(rows["side"], rows["line"])), [("Over", 4.5), ("Under", 4.5)])
        self.assertTrue(self.at("2026-12-06T16:45:00+00:00", player_id="00-8", name="Nobody Known").empty)
        self.assertTrue(self.at("2026-12-04T00:00:00+00:00").empty or len(self.at("2026-12-04T00:00:00+00:00")) == 0)

    def test_the_close_is_the_bought_snapshot_or_the_logs_last_rows_before_kickoff(self):
        self.assertEqual(set(self.lines.closing("2026_13_AAA_BBB")), {"bought catcher"})  # a bought game uses what was bought
        with mock.patch.object(backfill_volume, "history_props", return_value=pd.DataFrame(columns=["event_id", "commence_time", "away", "home", "book",
                                                                                                    "market", "player", "side", "line", "price"])):
            logged = fixtest.Lines(SimpleNamespace(games=GAMES))
        closing = logged.closing("2026_13_AAA_BBB")
        self.assertEqual(set(closing), {"00-1"})
        attempts = closing["00-1"][closing["00-1"]["market"] == "player_rush_attempts"]
        self.assertEqual(set(attempts["line"]), {15.5})  # the 9.5 came after kickoff
        self.assertEqual(logged.games(), ["2026_13_AAA_BBB"])


class RepriceTests(unittest.TestCase):
    """A graded leg re-priced on the cached game: with the switch off it comes out as the board priced it."""

    @classmethod
    def setUpClass(cls):
        read = lambda name: pd.read_parquet(FIXTURE / f"{name}.parquet")  # noqa: E731
        cls.tables = model.build_tables(pbp=read("pbp"), player_week=read("player_week"), snaps=read("snaps"), games=read("games"),
                                        players=read("players"), season=int((FIXTURE / "season.txt").read_text().strip()))
        cls.props = pd.read_csv(FIXTURE / "props.csv")
        with mock.patch.object(model, "HELD", {}):
            cls.result = model.price_slate(cls.tables, cls.props, pd.read_csv(FIXTURE / "game_lines.csv"),
                                           json.loads((FIXTURE / "status.json").read_text(encoding="utf-8")))

    def graded(self, leg: dict) -> SimpleNamespace:
        """The leg as a row of the graded record, at the spread and total that run saw."""
        return SimpleNamespace(game_id=leg["game_id"], player_id=leg["player_id"], player=leg["player"], team=leg["team"], market_key=leg["market_key"],
                               side=leg["side"], line=leg["line"], implied_prob=leg["implied_prob"], literal_prob=leg["literal_prob"],
                               flags="; ".join(leg["flags"]), home_spread=-2.5, total=44.0, run=pd.Timestamp("2026-11-25T03:00:00Z"))

    def lines(self) -> SimpleNamespace:
        def at(game_id, player_id, name, run):
            mine = self.props[(self.props["player"] == name) & self.props["market"].isin(model.VOLUME_MARKETS.values())]
            return mine[["book", "market", "side", "line", "price"]]
        return SimpleNamespace(at=at)

    def test_with_the_switch_off_every_volume_leg_comes_out_as_the_board_priced_it(self):
        legs = [leg for leg in self.result["legs"] if leg["market_key"] in fixtest.MARKET_KEYS]
        self.assertGreater(len(legs), 5)
        for leg in legs:
            with self.subTest(leg=leg["id"]):
                again = fixtest.reprice(self.tables, self.graded(leg), self.lines())
                self.assertEqual(again["status"], "leg")
                self.assertAlmostEqual(again["prob"], leg["model_prob"], places=3)
                self.assertAlmostEqual(again["edge"], leg["edge"], places=3)
                self.assertEqual(fixtest.tier_of(self.graded(leg), again["prob"], again["edge"]), leg["tier"])

    def test_with_the_switch_on_the_same_legs_are_priced_on_the_leagues_team_volume(self):
        legs = pd.DataFrame([vars(self.graded(leg)) for leg in self.result["legs"] if leg["market_key"] in fixtest.MARKET_KEYS])
        legs = legs.assign(result="win", profit=0.9)
        priced = fixtest.repriced(self.tables, legs, self.lines())
        self.assertFalse(model.VOLUME_FIX)  # the switch is back where it was
        self.assertTrue((priced["status_off"] == "leg").all())
        self.assertGreater(int((priced["prob_on"].round(4) != priced["prob_off"].round(4)).sum()), len(priced) // 2)
        self.assertEqual(set(priced["status_on"]) - {"leg", "no edge", "benched", "not priced"}, set())
        still = priced[priced["status_on"] == "leg"]
        self.assertTrue(still["tier_on"].isin(["A", "B"]).all())
        self.assertTrue(priced.loc[priced["status_on"] != "leg", "tier_on"].isna().all())

    def test_the_passing_fix_alone_reprices_receiving_yards_as_the_full_fix_and_nothing_else(self):
        legs = pd.DataFrame([vars(self.graded(leg)) for leg in self.result["legs"] if leg["market_key"] in fixtest.MARKET_KEYS])
        legs = legs.assign(result="win", profit=0.9)
        priced = fixtest.repriced(self.tables, fixtest.repriced(self.tables, legs, self.lines()), self.lines(), fixtest.NARROW)
        self.assertEqual((model.VOLUME_FIX, model.PASSING_FIX), (False, False))  # both switches are back where they were
        yards = priced["market_key"] == "player_reception_yds"
        self.assertTrue(yards.any() and (~yards).any())
        self.assertTrue((priced.loc[~yards, "prob_narrow"] == priced.loc[~yards, "prob_off"]).all())
        self.assertTrue((priced.loc[~yards, "status_narrow"] == priced.loc[~yards, "status_off"]).all())
        self.assertTrue(((priced.loc[yards, "prob_narrow"] - priced.loc[yards, "prob_on"]).abs() < 1e-9).all())
        self.assertFalse((priced.loc[yards, "prob_narrow"].round(4) == priced.loc[yards, "prob_off"].round(4)).all())
        said = fixtest.passing_alone(priced)
        self.assertTrue(said[0].endswith("True") and said[1].endswith("True"), said)

    def test_a_player_whose_role_is_too_small_on_league_volume_is_not_priced(self):
        leg = next(leg for leg in self.result["legs"] if leg["market_key"] == "player_rush_attempts")
        with mock.patch.dict(model.MIN_ROLE, {"carries": 99.0}):
            self.assertEqual(fixtest.reprice(self.tables, self.graded(leg), self.lines())["status"], "not priced")
        unknown = SimpleNamespace(**{**vars(self.graded(leg)), "player_id": "00-0000000"})
        self.assertEqual(fixtest.reprice(self.tables, unknown, self.lines())["status"], "not priced")


if __name__ == "__main__":
    unittest.main()
