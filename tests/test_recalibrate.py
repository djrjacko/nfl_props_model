"""Tests for src/recalibrate.py and the refit's place in the model and the board.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import board  # noqa: E402
import model  # noqa: E402
import recalibrate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN = "2026-12-01T03:37:00+00:00"


def graded_rows(n: int, market: str = "player_receptions", hits=None, model_prob: float = 0.62, side: str = "over",
                run: str = RUN, **extra) -> list[dict]:
    """n official legs; `hits` says which of them won (default: every other one)."""
    rows = []
    for i in range(n):
        won = hits(i) if hits else i % 2 == 0
        rows.append({"game_id": f"2026_13_G{i % 9}", "kickoff_utc": f"2026-12-{1 + i % 28:02d}T18:00+00:00", "kind": "leg",
                     "on_final_board": True, "run_utc": run, "market_key": market, "side": side, "model_prob": model_prob,
                     "implied_prob": 0.52, "price": -110, "result": "win" if won else "loss",
                     "profit": 0.9091 if won else -1.0, **extra})
    return rows


def overconfident() -> list[dict]:
    """500 receptions legs the model gives 62% to 70% that hit 46% to 54% of the time: the right order, far too sure."""
    rows = []
    for i, row in enumerate(graded_rows(500)):
        level = i % 5
        won = i // 5 < 46 + 2 * level  # 100 legs at each level
        rows.append({**row, "model_prob": 0.62 + 0.02 * level, "result": "win" if won else "loss", "profit": 0.9091 if won else -1.0})
    return rows


class FitTests(unittest.TestCase):
    def test_the_fit_finds_the_curve_the_results_came_from(self):
        rng = np.random.default_rng(7)
        x = recalibrate.logit(rng.uniform(0.25, 0.75, 40000))
        y = (rng.uniform(size=x.size) < recalibrate.sigmoid(-0.3 + 0.6 * x)).astype(float)
        a, b = recalibrate.fit(x, y)
        self.assertAlmostEqual(a, -0.3, delta=0.05)
        self.assertAlmostEqual(b, 0.6, delta=0.08)

    def test_a_model_that_is_already_right_is_left_alone(self):
        rng = np.random.default_rng(11)
        p = rng.uniform(0.3, 0.7, 40000)
        y = (rng.uniform(size=p.size) < p).astype(float)
        a, b = recalibrate.fit(recalibrate.logit(p), y)
        self.assertAlmostEqual(a, 0.0, delta=0.05)
        self.assertAlmostEqual(b, 1.0, delta=0.1)

    def test_the_slate_logs_record_of_a_refit_reads_back(self):
        with mock.patch.dict(model.RECALIBRATION, {"player_receptions": (-0.1234, 0.71), "player_rush_yds": (0.05, 0.9)}, clear=True):
            text = model.recalibration_text()
        self.assertEqual(text, "player_receptions=-0.1234/0.71; player_rush_yds=0.05/0.9")
        self.assertEqual(recalibrate.parse_fits(text), {"player_receptions": (-0.1234, 0.71), "player_rush_yds": (0.05, 0.9)})
        self.assertEqual(recalibrate.parse_fits(""), {})
        self.assertEqual(recalibrate.parse_fits(float("nan")), {})


class LegsTests(unittest.TestCase):
    def test_only_official_legs_that_won_or_lost_are_fitted_and_the_over_is_what_is_fitted(self):
        rows = graded_rows(4)
        rows[0].update(side="under", model_prob=0.70, result="loss")  # the under lost: the over hit
        rows[1].update(side="yes", market_key="player_anytime_td", model_prob=0.30, result="win")
        rows[2].update(result="push")
        rows[3].update(on_final_board=False)
        extra = graded_rows(2)
        extra[0].update(kind="skip")
        extra[1].update(result="void")
        legs = recalibrate.legs_to_fit(pd.DataFrame(rows + extra), pd.DataFrame())
        self.assertEqual(len(legs), 2)
        by_market = legs.set_index("market_key")
        self.assertAlmostEqual(by_market.loc["player_receptions", "p_model"], 0.30)  # P(over) of an under at 70%
        self.assertEqual(by_market.loc["player_receptions", "over_hit"], 1.0)
        self.assertAlmostEqual(by_market.loc["player_anytime_td", "p_model"], 0.30)
        self.assertEqual(by_market.loc["player_anytime_td", "over_hit"], 1.0)

    def test_a_refit_that_was_in_force_is_undone_so_the_next_fit_starts_from_the_model(self):
        fit = (-0.2, 0.7)
        with mock.patch.dict(model.RECALIBRATION, {"player_receptions": fit}, clear=True):
            priced = model.recalibrated("player_receptions", 0.64, 0.36)[0]
            used = model.recalibration_text()
        rows = graded_rows(1, model_prob=priced)
        slates = pd.DataFrame([{"run_utc": RUN, "game_id": "2026_13_G0", "recalibration": used}])
        self.assertAlmostEqual(recalibrate.legs_to_fit(pd.DataFrame(rows), slates)["p_model"].iloc[0], 0.64, places=4)
        self.assertAlmostEqual(recalibrate.legs_to_fit(pd.DataFrame(rows), pd.DataFrame())["p_model"].iloc[0], priced)


class ProposalTests(unittest.TestCase):
    def test_a_market_under_100_graded_legs_is_left_as_it_is(self):
        proposals = recalibrate.propose(recalibrate.legs_to_fit(pd.DataFrame(graded_rows(99)), pd.DataFrame()), {})
        receptions = next(item for item in proposals if item["market"] == "player_receptions")
        self.assertEqual((receptions["n"], receptions["apply"]), (99, False))
        self.assertNotIn("a", receptions)
        self.assertIn("receptions: 99 graded legs, needs 1 more. Priced as it is.", recalibrate.report(proposals))

    def test_an_overconfident_market_gets_a_refit_that_pulls_it_toward_the_results(self):
        proposals = recalibrate.propose(recalibrate.legs_to_fit(pd.DataFrame(overconfident()), pd.DataFrame()), {})
        receptions = next(item for item in proposals if item["market"] == "player_receptions")
        self.assertTrue(receptions["apply"])
        self.assertGreater(receptions["b"], 0)
        self.assertLess(receptions["loss_held_out"], receptions["loss_now"])
        new = float(recalibrate.sigmoid(receptions["a"] + receptions["b"] * recalibrate.logit(0.66)))
        self.assertAlmostEqual(new, 0.5, delta=0.03)  # the 66% legs hit 50%
        self.assertEqual(receptions["n_kept"] + receptions["n_dropped"], 500)
        text = recalibrate.report(proposals)
        self.assertIn("receptions: 500 graded legs through 2026-12-28.", text)
        self.assertIn("-> would apply", text)

    def test_a_refit_in_force_is_what_a_new_one_has_to_beat(self):
        legs = recalibrate.legs_to_fit(pd.DataFrame(overconfident()), pd.DataFrame())
        first = next(item for item in recalibrate.propose(legs, {}) if item["market"] == "player_receptions")
        again = next(item for item in recalibrate.propose(legs, {"player_receptions": (first["a"], first["b"])})
                     if item["market"] == "player_receptions")
        self.assertAlmostEqual(again["loss_now"], first["loss_fit"])
        self.assertFalse(again["apply"])  # the same fit again cannot beat itself out of sample

    def test_a_backwards_fit_is_never_applied(self):
        rows = [{**row, "model_prob": 0.55 + 0.2 * (i % 2)} for i, row in enumerate(graded_rows(300, hits=lambda i: i % 2 == 0))]
        proposals = recalibrate.propose(recalibrate.legs_to_fit(pd.DataFrame(rows), pd.DataFrame()), {})
        receptions = next(item for item in proposals if item["market"] == "player_receptions")
        self.assertLessEqual(receptions["b"], 0)  # the 55% legs all hit and the 75% legs all missed
        self.assertFalse(receptions["apply"])
        self.assertIn("the model's order is backwards", recalibrate.report(proposals))


class ReportTests(unittest.TestCase):
    """What the owner reads before approving a refit: only the markets asked for, how firm the gain is, and what the
    refit would do to the bets that are benched today."""

    def test_only_the_markets_asked_for_are_proposed(self):
        legs = recalibrate.legs_to_fit(pd.DataFrame(overconfident() + graded_rows(120, market="player_reception_yds")), pd.DataFrame())
        only = recalibrate.propose(legs, {}, ["player_reception_yds"])
        self.assertEqual([item["market"] for item in only], ["player_reception_yds"])
        self.assertEqual(len(recalibrate.propose(legs, {})), len(model.MARKETS))
        self.assertEqual(recalibrate.which_markets(["receptions", "Receiving Yards", "player_anytime_td"]),
                         ["player_receptions", "player_reception_yds", "player_anytime_td"])
        self.assertIsNone(recalibrate.which_markets(None))
        with self.assertRaises(SystemExit) as stopped:
            recalibrate.which_markets(["catches"])
        self.assertIn("unknown market: catches", str(stopped.exception))

    def test_the_gain_comes_with_an_interval_from_resampling_whole_games(self):
        proposals = recalibrate.propose(recalibrate.legs_to_fit(pd.DataFrame(overconfident()), pd.DataFrame()), {}, ["player_receptions"])
        mean, low, high = proposals[0]["gain"]
        self.assertAlmostEqual(mean, proposals[0]["loss_held_out"] - proposals[0]["loss_now"])
        self.assertTrue(low <= mean <= high)
        self.assertLess(high, 0)  # 500 legs that hit 50% when the model said 66%: clearly better
        self.assertNotIn("inside the noise", recalibrate.report(proposals))
        self.assertNotIn("less than the noise", recalibrate.report(proposals))
        same = recalibrate.interval(np.array([0.01] * 6), ["a", "a", "b", "b", "c", "c"])
        self.assertEqual(tuple(round(value, 6) for value in same), (0.01, 0.01, 0.01))

    def test_a_gain_inside_the_noise_is_called_that(self):
        rows = [{**row, "model_prob": 0.56 + 0.04 * (i % 3)} for i, row in enumerate(graded_rows(120, hits=lambda i: i % 9 < 5))]
        item = recalibrate.propose(recalibrate.legs_to_fit(pd.DataFrame(rows), pd.DataFrame()), {}, ["player_receptions"])[0]
        self.assertTrue(item["gain"][1] < 0 < item["gain"][2] or item["gain"][1] > 0)  # nine games: nothing here is firm
        if item["gain"][1] < 0 < item["gain"][2]:
            self.assertIn("inside the noise", recalibrate.report([item]))

    def test_bets_benched_as_too_large_to_trust_are_counted_when_a_refit_would_bring_them_back(self):
        benched_rows = [{**row, "kind": "skip", "skip_kind": "not trusted", "model_prob": 0.80, "implied_prob": 0.50}
                        for row in graded_rows(10, hits=lambda i: i < 3)]  # 80% said, 3 of 10 hit
        popular = [{**row, "kind": "skip", "skip_kind": "popular"} for row in graded_rows(5)]
        graded = pd.DataFrame([{**row, "skip_kind": None} for row in overconfident()] + benched_rows + popular)
        skipped = recalibrate.benched(graded)
        self.assertEqual((len(skipped), set(skipped["skip_kind"])), (10, {"not trusted"}))
        item = recalibrate.propose(recalibrate.legs_to_fit(graded, pd.DataFrame()), {}, ["player_receptions"], skipped)[0]
        new = float(recalibrate.sigmoid(item["a"] + item["b"] * recalibrate.logit(0.80)))
        expected = 10 if model.MIN_EDGE <= new - 0.50 < model.BIG_EDGE else 0
        self.assertEqual((item["n_benched"], item["n_back"]), (10, expected))
        text = recalibrate.report([item])
        self.assertIn(f"of the 10 bets benched as too large to trust, {expected} would come back as legs", text)
        if expected:
            self.assertIn("(3-7, ", text)
            self.assertIn("the fit never saw them", text)
        self.assertEqual(len(recalibrate.benched(pd.DataFrame())), 0)

    def test_the_markets_option_limits_what_apply_writes(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            config, graded = folder / "config.json", folder / "graded.csv"
            config.write_text((ROOT / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            both = overconfident() + [{**row, "market_key": "player_reception_yds"} for row in overconfident()]
            pd.DataFrame(both).to_csv(graded, index=False)
            with mock.patch.object(recalibrate, "CONFIG_FILE", config), mock.patch.object(recalibrate, "GRADED_FILE", graded), \
                    mock.patch.object(recalibrate, "SLATE_LOG", folder / "none.csv"), redirect_stdout(io.StringIO()) as shown:
                recalibrate.main(["--markets", "receiving yards", "--apply"])
            self.assertEqual(list(json.loads(config.read_text(encoding="utf-8"))["recalibration"]), ["player_reception_yds"])
            self.assertNotIn("receptions:", shown.getvalue())


class ConfigTests(unittest.TestCase):
    def test_config_json_keeps_its_layout(self):
        text = (ROOT / "config.json").read_text(encoding="utf-8")
        self.assertEqual(recalibrate.config_text(json.loads(text)), text)

    def test_apply_writes_only_the_refits_that_would_apply_and_leaves_the_rest_of_the_config(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            config, graded = folder / "config.json", folder / "graded.csv"
            config.write_text((ROOT / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
            pd.DataFrame(overconfident() + graded_rows(50, market="player_rush_yds")).to_csv(graded, index=False)
            with mock.patch.object(recalibrate, "CONFIG_FILE", config), mock.patch.object(recalibrate, "GRADED_FILE", graded), \
                    mock.patch.object(recalibrate, "SLATE_LOG", folder / "none.csv"):
                with redirect_stdout(io.StringIO()) as shown:
                    recalibrate.main([])
                self.assertEqual(config.read_text(encoding="utf-8"), (ROOT / "config.json").read_text(encoding="utf-8"))  # a look changes nothing
                self.assertIn("Nothing was changed.", shown.getvalue())
                with redirect_stdout(io.StringIO()) as shown:
                    recalibrate.main(["--apply"])
            written = json.loads(config.read_text(encoding="utf-8"))
            self.assertEqual(list(written["recalibration"]), ["player_receptions"])
            self.assertEqual(set(written["recalibration"]["player_receptions"]), {"a", "b", "legs", "through", "approved"})
            self.assertEqual({k: v for k, v in written.items() if k != "recalibration"}, json.loads((ROOT / "config.json").read_text(encoding="utf-8")))
            self.assertIn("Wrote the refit for receptions into config.json", shown.getvalue())


class ModelTests(unittest.TestCase):
    def test_without_a_refit_nothing_changes(self):
        with mock.patch.dict(model.RECALIBRATION, {}, clear=True):
            self.assertEqual(model.recalibrated("player_receptions", 0.6, 0.4), (0.6, 0.4))
        with mock.patch.dict(model.RECALIBRATION, {"player_receptions": (0.0, 1.0)}, clear=True):
            over, under = model.recalibrated("player_receptions", 0.6, 0.4)
            self.assertAlmostEqual(over, 0.6)
            self.assertAlmostEqual(under, 0.4)

    def test_a_refit_moves_the_probability_and_a_push_keeps_its_share(self):
        with mock.patch.dict(model.RECALIBRATION, {"player_receptions": (-0.2, 0.7)}, clear=True):
            over, under = model.recalibrated("player_receptions", 0.6, 0.4)
            self.assertAlmostEqual(over, 1 / (1 + math.exp(-(-0.2 + 0.7 * math.log(0.6 / 0.4)))))
            self.assertAlmostEqual(over + under, 1.0)
            over, under = model.recalibrated("player_receptions", 0.45, 0.40)  # a whole-number line: 15% push
            self.assertAlmostEqual(over + under, 0.85)
            self.assertEqual(model.recalibrated("player_rush_yds", 0.6, 0.4), (0.6, 0.4))  # another market is untouched

    def test_the_rules_as_written_never_take_a_refit(self):
        config = {"recalibration": {"player_receptions": {"a": -0.2, "b": 0.7}}}
        with mock.patch.dict(model.RECALIBRATION, {}, clear=True):
            literal = model.literal_probability("rec", 4.5, 4.0)
            model.load_recalibration(config)
            self.assertEqual(model.RECALIBRATION, {"player_receptions": (-0.2, 0.7)})
            self.assertEqual(model.literal_probability("rec", 4.5, 4.0), literal)  # the literal side never sees it
            with mock.patch.object(model, "LITERAL_RULES", True):
                model.load_recalibration(config)
                self.assertEqual(model.RECALIBRATION, {})

    def test_a_bad_entry_in_config_is_ignored_instead_of_stopping_the_board(self):
        config = {"recalibration": {"player_receptions": {"a": -0.2, "b": 0.7}, "player_passing_yds": {"a": 0, "b": 1},
                                    "player_rush_yds": {"a": "x", "b": 1}, "player_rush_attempts": {"b": 1},
                                    "player_reception_yds": {"a": 0.1, "b": -0.5}, "player_anytime_td": None}}
        with mock.patch.dict(model.RECALIBRATION, {}, clear=True):
            model.load_recalibration(config)
            self.assertEqual(model.RECALIBRATION, {"player_receptions": (-0.2, 0.7)})
            model.load_recalibration({"recalibration": None})
            self.assertEqual(model.RECALIBRATION, {})

    def test_each_run_records_its_refits_in_the_slate_log(self):
        game = {"game": "A@B", "game_id": "2026_13_A_B", "away": "A", "home": "B", "kickoff_utc": "2026-12-01T18:00+00:00",
                "home_spread": -3.0, "total": 44.5, "favorite": "B"}
        rows = board.slate_rows({"generated_utc": RUN, "generated_arizona": "Mon Nov 30 8:37 PM MST", "slate": [game],
                                 "recalibration": "player_receptions=-0.2/0.7"})
        self.assertEqual(rows[0]["recalibration"], "player_receptions=-0.2/0.7")
        self.assertEqual(list(rows[0]), board.SLATE_LOG_FIELDS)
        old = board.slate_rows({"generated_utc": RUN, "generated_arizona": "x", "slate": [game]})  # a board from before refits
        self.assertEqual(old[0]["recalibration"], "")


if __name__ == "__main__":
    unittest.main()
