"""Tests for src/autopsy.py, which takes a set of graded legs apart. Made-up legs and team-games; no files outside a
temporary folder and no network.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import autopsy  # noqa: E402
import model  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "gb_la"


def legs(rows: list[tuple]) -> pd.DataFrame:
    """Made-up graded legs: (won, model probability, profit, the model's number, line, actual)."""
    frame = pd.DataFrame(rows, columns=["won", "model_prob", "profit", "projection", "line", "actual"])
    return frame.assign(won=frame["won"].astype(float))


class BucketTests(unittest.TestCase):
    def test_flags_are_reduced_to_their_kinds(self):
        self.assertEqual(autopsy.flag_key(""), "no flag")
        self.assertEqual(autopsy.flag_key(float("nan")), "no flag")
        self.assertEqual(autopsy.flag_key("books differ: DK 2.5, FD 3.5"), "books differ")
        self.assertEqual(autopsy.flag_key("role change: A is out but played in 2 of the last 3 games; snap share moved 45% to 72%"),
                         "role change; snap share moved")
        self.assertEqual(autopsy.flag_key("QB Joe Burrow questionable (Wrist; practice: limited Wed)"), "QB questionable")
        self.assertEqual(autopsy.flag_key("questionable (Illness; practice: limited Thu, limited Fri)"), "questionable")
        self.assertEqual(autopsy.flag_key("did not play in GB's last 2 games; only 2 games of history with GB"), "missed games; thin history")
        self.assertEqual(autopsy.flag_key("on hold: receptions unders went 5-14 in A tier through week 13"), "on hold")

    def test_how_far_the_models_number_was_on_the_bets_side_of_the_line(self):
        self.assertAlmostEqual(autopsy.toward("under", 4.5, 3.6), 0.9)  # an under with the model below the line
        self.assertAlmostEqual(autopsy.toward("over", 4.5, 3.6), -0.9)  # the same number is against an over
        receptions, yards = "player_receptions", "player_reception_yds"
        self.assertEqual([autopsy.toward_bucket(receptions, value, 4.5) for value in (-0.2, 0.0, 0.49, 0.5, 0.99, 1.0)],
                         ["on the wrong side of the line", "0 to 0.5 on its side", "0 to 0.5 on its side", "0.5 to 1 on its side",
                          "0.5 to 1 on its side", "1 or more on its side"])
        self.assertEqual([autopsy.toward_bucket(yards, value, 50.0) for value in (-1.0, 4.0, 5.0, 12.0)],
                         ["on the wrong side of the line", "0 to 10% on its side", "10 to 20% on its side", "20% or more on its side"])
        self.assertEqual(autopsy.toward_bucket(receptions, float("nan"), 4.5), "not known")
        self.assertEqual([autopsy.book_bucket(gap) for gap in (0.1, 0.3, 0.6, 0.95, float("nan"))],
                         ["within 0.3 of the book", "0.3 to 0.6 past the book", "0.6 to 0.9 past the book", "0.9 or more past the book", "not known"])

    def test_game_script_is_the_share_of_plays_run_while_behind(self):
        self.assertEqual([autopsy.script_of(share) for share in (0.9, 0.51, 0.5, 0.2, 0.19, 0.0)],
                         ["trailing most of the game", "trailing most of the game", "in between", "in between",
                          "ahead or level nearly throughout", "ahead or level nearly throughout"])
        self.assertEqual(autopsy.script_of(float("nan")), "not known")


class SplitTests(unittest.TestCase):
    def test_each_label_gets_its_record_and_averages_in_the_order_asked_for(self):
        frame = legs([(1, 0.60, 0.91, 3.0, 3.5, 2.0), (0, 0.64, -1.0, 3.2, 3.5, 5.0), (0, 0.70, -1.0, 2.6, 3.5, 6.0), (1, 0.55, 1.04, 2.5, 2.5, 1.0)])
        rows = autopsy.split(frame, ["behind", "behind", "ahead", "ahead"], order=("behind", "ahead"))
        self.assertEqual([row["label"] for row in rows], ["behind", "ahead"])
        behind = rows[0]
        self.assertEqual((behind["n"], behind["wins"], behind["losses"]), (2, 1, 1))
        self.assertAlmostEqual(behind["said"], 0.62)
        self.assertAlmostEqual(behind["hit"], 0.5)
        self.assertAlmostEqual(behind["units"], -0.09)
        self.assertAlmostEqual(behind["actual"], 3.5)
        self.assertEqual([row["label"] for row in autopsy.split(frame, ["b", "b", "a", "a"])], ["a", "b"])  # no order given: by name


class RecordTests(unittest.TestCase):
    """official_legs(): the official record's decided legs, with the model's number from the picks log."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        base = {"game_id": "2026_13_AAA_BBB", "game": "AAA@BBB", "kind": "leg", "on_final_board": True, "run_utc": "2026-12-06T16:45:00+00:00",
                "player_id": "00-1", "player": "Some Catcher", "market": "receptions", "market_key": "player_receptions", "side": "under",
                "tier": "A", "line": 4.5, "result": "loss", "profit": -1.0}
        rows = [base, {**base, "player_id": "00-2", "tier": "B", "result": "win"}, {**base, "player_id": "00-3", "side": "over", "result": "win"},
                {**base, "player_id": "00-4", "result": "void"}, {**base, "player_id": "00-5", "on_final_board": False},
                {**base, "player_id": "00-6", "kind": "skip"},
                {**base, "player_id": "00-7", "market": "rush yards", "market_key": "player_rush_yds"}]
        pd.DataFrame(rows).to_csv(root / "graded.csv", index=False)
        picks = [{"run_utc": base["run_utc"], "game_id": base["game_id"], "player_id": row["player_id"], "market": row["market"], "side": row["side"],
                  "projection": 3.1 + index} for index, row in enumerate(rows)]
        picks.append({**picks[0], "run_utc": "2026-12-05T13:37:00+00:00", "projection": 9.9})  # an earlier run's number is not the one
        pd.DataFrame(picks).to_csv(root / "picks_log.csv", index=False)
        for patch in (mock.patch.object(autopsy.grade, "GRADED_FILE", root / "graded.csv"), mock.patch.object(autopsy, "PICKS_LOG", root / "picks_log.csv")):
            patch.start()
            self.addCleanup(patch.stop)

    def test_only_decided_official_legs_of_the_market_side_and_tier_asked_for(self):
        self.assertEqual(autopsy.official_legs("player_receptions", "under", "A")["player_id"].tolist(), ["00-1"])
        self.assertEqual(autopsy.official_legs("player_receptions", "under")["player_id"].tolist(), ["00-1", "00-2"])
        self.assertEqual(sorted(autopsy.official_legs("player_receptions")["player_id"]), ["00-1", "00-2", "00-3"])
        self.assertEqual(len(autopsy.official_legs()), 4)  # the void, the leg off the final board and the skip are never in it

    def test_the_models_number_is_the_last_runs(self):
        self.assertEqual(autopsy.official_legs("player_receptions", "under", "A")["projection"].tolist(), [3.1])


class TeamVolumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read = lambda name: pd.read_parquet(FIXTURE / f"{name}.parquet")  # noqa: E731
        cls.tables = model.build_tables(pbp=read("pbp"), player_week=read("player_week"), snaps=read("snaps"), games=read("games"),
                                        players=read("players"), season=int((FIXTURE / "season.txt").read_text().strip()))

    def test_every_team_game_is_projected_from_earlier_games_and_set_beside_what_happened(self):
        teams = autopsy.team_volume(self.tables)
        self.assertGreater(len(teams), 10)
        row = teams.iloc[-1]
        game = self.tables.team_games[(self.tables.team_games["game_id"] == row["game_id"]) & (self.tables.team_games["team"] == row["team"])].iloc[0]
        projected = model.project_team(self.tables, row["team"], game["kick"], game["fav"])
        self.assertAlmostEqual(row["p_targets"], projected["targets"])
        self.assertAlmostEqual(row["a_targets"], float(game["targets"]))
        earlier = self.tables.team_games[self.tables.team_games["kick"] < game["kick"]]
        self.assertAlmostEqual(row["l_targets"], float(earlier["targets"].mean()))  # the league's average over earlier games only
        self.assertAlmostEqual(row["l_rate"], float(earlier["rush_att"].sum() / earlier["plays"].sum()))
        self.assertAlmostEqual(row["s_runs"], projected["league"]["runs"])  # what the team volume fix would use: league plus the spread
        self.assertAlmostEqual(row["s_rate"], row["l_rate"] + model.SCRIPT_SLOPE * row["fav"])
        self.assertAlmostEqual(row["a_runs"], float(game["rush_att"]))

    def test_the_report_sets_the_model_against_the_leagues_average(self):
        rng = np.random.default_rng(2)
        actual = rng.normal(31.0, 7.0, 200)
        teams = pd.DataFrame({"fav": rng.normal(0, 5, 200), "p_plays": 62.0, "a_plays": 62.0, "l_plays": 62.0, "p_rate": 0.43, "a_rate": 0.43, "l_rate": 0.43,
                              "p_targets": rng.normal(31.0, 5.0, 200), "a_targets": actual, "l_targets": 31.0, "p_runs": 27.0, "a_runs": 27.0, "l_runs": 27.0,
                              "s_plays": 62.0, "s_rate": 0.43, "s_runs": 27.0, "s_targets": 31.0})
        teams["p_runs"] += rng.normal(0, 3, 200)
        teams["a_runs"] += rng.normal(0, 6, 200)
        teams["p_plays"] += rng.normal(0, 4, 200)
        teams["a_plays"] += rng.normal(0, 7, 200)
        teams["p_rate"] += rng.normal(0, 0.05, 200)
        teams["a_rate"] += rng.normal(0, 0.1, 200)
        lines = autopsy.volume_report(teams)
        self.assertIn("every team-game from week 5 (200)", lines[0])
        targets = next(line for line in lines if line.strip().startswith("targets"))
        model_error, league_error = float(np.abs(teams["p_targets"] - actual).mean()), float(np.abs(31.0 - actual).mean())
        self.assertIn(f"{model_error:.2f}", targets)
        self.assertIn(f"{league_error:.2f}", targets)
        self.assertLess(league_error, model_error)  # a projection that is pure noise loses to the average
        self.assertEqual(sum("targets from the league" in line for line in lines), 5)


if __name__ == "__main__":
    unittest.main()
