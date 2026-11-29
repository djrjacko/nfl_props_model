"""Unit tests for the grader, grade.py. No files and no network: made-up logs and box scores.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import grade  # noqa: E402

KICK = "2026-11-26T18:00+00:00"  # Thursday 11:00 AM in Arizona
RUNS = ["2026-11-26T04:07:04+00:00", "2026-11-26T13:37:04+00:00", "2026-11-26T16:45:18+00:00"]  # 9:07 PM, 6:37 AM, 9:45 AM
AFTER = "2026-11-26T22:37:05+00:00"  # a run after kickoff: it no longer covers the game


def leg_row(run: str, player: str = "Kyle Monangai", player_id: str = "00-0040001", market: str = "rush attempts", side: str = "over",
            line: float | None = 8.5, price: int = -112, book: str = "DK", tier: str = "A", model: float = 0.63, literal: float = 0.77,
            implied: float = 0.49, flags: str = "", tags: str = "", status: str = "active", team: str = "CHI") -> dict:
    return {"run_utc": run, "run_arizona": "x", "game_id": "2026_12_CHI_DET", "game": "CHI@DET", "kickoff_utc": KICK, "player": player,
            "player_id": player_id, "team": team, "opponent": "DET" if team == "CHI" else "CHI", "position": "RB", "market": market,
            "side": side, "line": line, "book": book, "price": price, "model_prob": model, "literal_prob": literal, "implied_prob": implied,
            "edge": round(model - implied, 4), "tier": tier, "flags": flags, "tags": tags, "status": status,
            "correlation_group": "CHI@DET: CHI ahead", "projection": 9.7}


def skip_row(run: str, player: str = "Amon-Ra St. Brown", player_id: str = "00-0036963", market: str = "anytime TD", side: str = "yes",
             line: float | None = None, price: int = -145, kind: str = "popular") -> dict:
    return {"run_utc": run, "run_arizona": "x", "game_id": "2026_12_CHI_DET", "game": "CHI@DET", "kickoff_utc": KICK, "player": player,
            "player_id": player_id, "team": "DET", "position": "WR", "market": market, "market_key": grade.market_key(market), "side": side,
            "line": line, "book": "FD", "price": price, "model_prob": 0.30, "implied_prob": 0.53, "edge": -0.23, "kind": kind,
            "reason": "Model gives 30% to score, the price implies 53% after vig.", "projection": 0.35}


def slate_row(run: str, spread: float = 1.5, total: float = 55.5, favorite: str = "CHI") -> dict:
    return {"run_utc": run, "run_arizona": "x", "game_id": "2026_12_CHI_DET", "game": "CHI@DET", "away": "CHI", "home": "DET",
            "kickoff_utc": KICK, "home_spread": spread, "total": total, "favorite": favorite}


def boxes(ready: bool = True, why: str = "", stats: dict | None = None, played: set | None = None) -> dict:
    base = {"00-0040001": {"carries": 8, "rushing_yards": 15, "receptions": 1, "receiving_yards": 14, "tds": 2},
            "00-0036963": {"carries": 0, "rushing_yards": 0, "receptions": 9, "receiving_yards": 146, "tds": 0}}
    return {"2026_12_CHI_DET": {"ready": ready, "why": why, "away_score": 39, "home_score": 35, "season": 2026, "week": 12, "away": "CHI", "home": "DET",
                                "spread_line": -1.5, "total_line": 56.5, "stats": base if stats is None else stats,
                                "played": played if played is not None else {"00-0040001", "00-0036963", "00-0099999"}}}


def frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class OneBetTests(unittest.TestCase):
    def test_overs_unders_and_pushes(self):
        self.assertEqual(grade.result_of("over", 8.5, 9), "win")
        self.assertEqual(grade.result_of("over", 8.5, 8), "loss")
        self.assertEqual(grade.result_of("under", 8.5, 8), "win")
        self.assertEqual(grade.result_of("under", 8.5, 9), "loss")
        self.assertEqual(grade.result_of("over", 4.0, 4), "push")  # equal is a push
        self.assertEqual(grade.result_of("under", 4.0, 4), "push")
        self.assertEqual(grade.result_of("over", 8.5, None), "void")  # did not play

    def test_anytime_td(self):
        self.assertEqual(grade.result_of("yes", None, 1), "win")
        self.assertEqual(grade.result_of("yes", None, 2), "win")
        self.assertEqual(grade.result_of("yes", None, 0), "loss")
        self.assertEqual(grade.result_of("yes", None, None), "void")

    def test_the_margin_says_how_many_more_would_have_flipped_it(self):
        self.assertEqual(grade.margin_text("loss", "rush attempts", "over", 8.5, 7), "missed by 2 carries")  # the example: 7 against 8.5
        self.assertEqual(grade.margin_text("loss", "rush attempts", "over", 8.5, 8), "missed by 1 carry")
        self.assertEqual(grade.margin_text("win", "receptions", "under", 3.5, 3), "won by 1 catch")
        self.assertEqual(grade.margin_text("win", "receptions", "over", 3.5, 6), "won by 3 catches")
        self.assertEqual(grade.margin_text("loss", "rush yards", "under", 60.5, 184), "missed by 124 yards")
        self.assertEqual(grade.margin_text("win", "receiving yards (alt line)", "over", 24.5, 30), "won by 6 yards")
        self.assertEqual(grade.margin_text("push", "receptions", "over", 4.0, 4), "push")
        self.assertEqual(grade.margin_text("win", "anytime TD", "yes", None, 2), "scored 2")
        self.assertEqual(grade.margin_text("loss", "anytime TD", "yes", None, 0), "no touchdown")
        self.assertEqual(grade.margin_text("void", "rush yards", "over", 50.5, None), "did not play")
        self.assertEqual(grade.margin_of("over", 8.5, 7), -1.5)
        self.assertEqual(grade.margin_of("under", 60.5, 184), -123.5)
        self.assertIsNone(grade.margin_of("yes", None, 1))

    def test_profit_at_one_unit_and_breakeven(self):
        self.assertAlmostEqual(grade.profit_of("win", -110), 100 / 110, places=4)
        self.assertEqual(grade.profit_of("win", 150), 1.5)
        self.assertEqual(grade.profit_of("loss", 150), -1.0)
        self.assertEqual((grade.profit_of("push", -110), grade.profit_of("void", -110)), (0.0, 0.0))
        self.assertAlmostEqual(1 / grade.decimal_odds(-110), 110 / 210)

    def test_game_buckets(self):
        self.assertEqual([grade.total_bucket(t) for t in (41.5, 42, 48, 48.5)], ["under 42", "42 to 48", "42 to 48", "over 48"])
        self.assertIsNone(grade.total_bucket(None))
        self.assertEqual((grade.fav_of("CHI", "CHI"), grade.fav_of("DET", "CHI"), grade.fav_of("DET", "")), ("favorite", "underdog", "pick'em"))

    def test_both_halves_agree(self):
        self.assertTrue(grade.literal_agrees("under", 0.62, 0.55, 0.50))
        self.assertFalse(grade.literal_agrees("under", 0.60, 0.45, 0.48))
        self.assertTrue(grade.literal_agrees("yes", 0.41, 0.50, 0.34))
        self.assertFalse(grade.literal_agrees("yes", 0.41, 0.30, 0.34))
        self.assertIsNone(grade.literal_agrees("yes", 0.41, None, 0.34))

    def test_market_keys_fold_alt_lines_in(self):
        self.assertEqual(grade.market_key("rush yards (alt line)"), "player_rush_yds")
        self.assertEqual(grade.market_key("anytime TD"), "player_anytime_td")


class BoxScoreTests(unittest.TestCase):
    def test_a_game_is_ready_only_with_a_final_score_stats_and_snap_counts(self):
        games = pd.DataFrame([
            {"game_id": "g1", "season": 2026, "week": 12, "away_team": "A", "home_team": "B", "away_score": 20, "home_score": 17, "spread_line": 3.0, "total_line": 44.5},
            {"game_id": "g2", "season": 2026, "week": 12, "away_team": "C", "home_team": "D", "away_score": None, "home_score": None, "spread_line": 1.0, "total_line": 40.0},
            {"game_id": "g3", "season": 2026, "week": 12, "away_team": "E", "home_team": "F", "away_score": 10, "home_score": 7, "spread_line": 1.0, "total_line": 40.0},
            {"game_id": "g4", "season": 2026, "week": 12, "away_team": "G", "home_team": "H", "away_score": 10, "home_score": 7, "spread_line": 1.0, "total_line": 40.0}])
        stats = pd.DataFrame([
            {"game_id": "g1", "player_id": "p1", "carries": 10, "rushing_yards": 40, "rushing_tds": 1, "receptions": 2, "receiving_yards": 9,
             "receiving_tds": 0, "special_teams_tds": 1},
            {"game_id": "g4", "player_id": "p9", "carries": 1, "rushing_yards": 1, "rushing_tds": 0, "receptions": 0, "receiving_yards": 0,
             "receiving_tds": 0, "special_teams_tds": 0}])
        snaps = pd.DataFrame([
            {"game_id": "g1", "player": "Zero Stats", "pfr_player_id": "ZeroZe00", "team": "A", "offense_snaps": 12, "st_snaps": 0},
            {"game_id": "g1", "player": "Special Teamer", "pfr_player_id": None, "team": "A", "offense_snaps": 0, "st_snaps": 9},
            {"game_id": "g1", "player": "Bench Guy", "pfr_player_id": "BencBe00", "team": "A", "offense_snaps": 0, "st_snaps": 0},
            {"game_id": "g3", "player": "Someone", "pfr_player_id": "SomeSo00", "team": "E", "offense_snaps": 5, "st_snaps": 0}])
        players = pd.DataFrame([
            {"gsis_id": "p2", "display_name": "Zero Stats", "latest_team": "A", "pfr_id": "ZeroZe00"},
            {"gsis_id": "p3", "display_name": "Special Teamer", "latest_team": "A", "pfr_id": None},
            {"gsis_id": "p4", "display_name": "Bench Guy", "latest_team": "A", "pfr_id": "BencBe00"}])
        found = grade.box_scores(games, stats, snaps, players)
        self.assertEqual({game: (box["ready"], box["why"]) for game, box in found.items()},
                         {"g1": (True, ""), "g2": (False, "not final"), "g3": (False, "no player stats yet"), "g4": (False, "no snap counts yet")})
        box = found["g1"]
        self.assertEqual(box["stats"]["p1"]["tds"], 2)  # a rushing and a return touchdown
        self.assertEqual(box["played"], {"p2", "p3"})  # by pfr id, and by name when there is no pfr id; no snaps is not playing
        self.assertEqual(grade.actual_stat(box, "p1", "rush attempts"), 10.0)
        self.assertEqual(grade.actual_stat(box, "p1", "anytime TD"), 2.0)
        self.assertEqual(grade.actual_stat(box, "p2", "receptions"), 0.0)  # played, recorded nothing
        self.assertIsNone(grade.actual_stat(box, "p4", "receptions"))  # did not play


class GradeTests(unittest.TestCase):
    def legs(self) -> pd.DataFrame:
        return frame([leg_row(RUNS[0], price=-114, line=7.5), leg_row(RUNS[1], price=-110), leg_row(RUNS[2]),
                      leg_row(AFTER, price=-150),  # after kickoff: ignored
                      leg_row(RUNS[0], player="Dropped Back", player_id="00-0099999", market="rush yards", side="under", line=40.5)])

    def run_grade(self, legs=None, skips=None, slates=None, box=None):
        legs = self.legs() if legs is None else legs
        skips = frame([skip_row(RUNS[1], price=-150), skip_row(RUNS[2])]) if skips is None else skips
        slates = frame([slate_row(run) for run in RUNS] + [slate_row(AFTER)]) if slates is None else slates
        return grade.grade(legs, skips, slates, boxes() if box is None else box)

    def test_the_last_run_before_kickoff_is_the_record_and_the_first_run_shows_the_move(self):
        graded, waiting = self.run_grade()
        self.assertEqual(waiting, [])
        leg = graded[(graded["kind"] == "leg") & (graded["player"] == "Kyle Monangai")].iloc[0]
        self.assertEqual((leg["run_utc"], leg["line"], leg["price"]), (RUNS[2], 8.5, -112))  # the 9:45 AM run
        self.assertEqual((leg["first_line"], leg["first_price"], leg["runs"]), (7.5, -114, 3))  # first listed at 7.5, -114
        self.assertTrue(leg["on_final_board"])
        self.assertEqual((leg["actual"], leg["result"], leg["margin_text"], leg["profit"]), (8.0, "loss", "missed by 1 carry", -1.0))
        self.assertEqual((leg["fav"], leg["total_bucket"], leg["home_spread"], leg["total"]), ("favorite", "over 48", 1.5, 55.5))
        self.assertTrue(leg["literal_agrees"])

    def test_a_leg_that_left_the_board_is_graded_but_not_on_the_final_board(self):
        graded, _ = self.run_grade()
        dropped = graded[graded["player"] == "Dropped Back"].iloc[0]
        self.assertFalse(dropped["on_final_board"])
        self.assertEqual((dropped["actual"], dropped["result"]), (0.0, "win"))  # he played (snaps) and had no stat row
        record = grade.record_json(graded, boxes(), [], 2026)
        self.assertEqual([row["player"] for row in record["legs"]], ["Kyle Monangai"])  # only the final board is the record

    def test_the_final_board_can_be_empty_for_a_game(self):
        # the last run before kickoff covered the game but listed nothing for it: earlier legs are not the record
        legs = frame([leg_row(RUNS[0]), leg_row(RUNS[1])])
        graded, _ = self.run_grade(legs=legs, skips=frame([skip_row(RUNS[0])]))
        self.assertFalse(graded["on_final_board"].any())
        self.assertEqual(grade.record_json(graded, boxes(), [], 2026)["legs"], [])

    def test_without_a_slate_log_the_legs_and_skips_say_which_run_was_last(self):
        graded, _ = self.run_grade(slates=frame([]).reindex(columns=["run_utc", "game_id", "kickoff_utc", "home_spread", "total", "favorite"]))
        leg = graded[graded["player"] == "Kyle Monangai"].iloc[0]
        self.assertTrue(leg["on_final_board"])
        self.assertEqual((leg["home_spread"], leg["total"], leg["fav"]), (1.5, 56.5, "favorite"))  # from nflverse: CHI favoured by 1.5

    def test_skips_are_graded_on_the_bet_that_was_skipped(self):
        graded, _ = self.run_grade()
        skip = graded[graded["kind"] == "skip"].iloc[0]
        self.assertEqual((skip["skip_kind"], skip["side"], skip["actual"], skip["result"], skip["profit"]), ("popular", "yes", 0.0, "loss", -1.0))
        self.assertEqual((skip["price"], skip["first_price"]), (-145, -150))
        self.assertIsNone(skip["literal_agrees"])
        record = grade.record_json(graded, boxes(), [], 2026)
        self.assertEqual(record["skips"][0]["reason"], "Model gives 30% to score, the price implies 53% after vig.")

    def test_a_player_who_did_not_play_is_a_void(self):
        box = boxes(stats={"00-0036963": boxes()["2026_12_CHI_DET"]["stats"]["00-0036963"]}, played={"00-0036963"})
        graded, _ = self.run_grade(box=box)
        leg = graded[graded["player"] == "Kyle Monangai"].iloc[0]
        self.assertTrue(pd.isna(leg["actual"]))  # no number; record.json writes it as null
        self.assertEqual((leg["result"], leg["profit"], leg["margin_text"]), ("void", 0.0, "did not play"))
        self.assertIsNone(grade.record_json(graded, box, [], 2026)["legs"][0]["actual"])

    def test_games_not_ready_wait_quietly(self):
        graded, waiting = self.run_grade(box=boxes(ready=False, why="no player stats yet"))
        self.assertTrue(graded.empty)
        self.assertEqual(waiting, [{"game_id": "2026_12_CHI_DET", "why": "no player stats yet"}])
        graded, waiting = self.run_grade(box=boxes(ready=False, why="not final"))
        self.assertEqual((len(graded), waiting), (0, []))  # a game still to be played is not "waiting"

    def test_record_json_has_the_games_newest_first_and_lists_ready_for_the_page(self):
        graded, _ = self.run_grade()
        record = grade.record_json(graded, boxes(), [{"game_id": "2026_12_CHI_DET", "why": "no snap counts yet"}], 2026)
        self.assertEqual(record["games"], [{"game_id": "2026_12_CHI_DET", "game": "CHI@DET", "away": "CHI", "home": "DET", "season": 2026, "week": 12,
                                            "kickoff_utc": KICK, "away_score": 39, "home_score": 35, "home_spread": 1.5, "total": 55.5}])
        leg = record["legs"][0]
        self.assertEqual(leg["id"], "00-0040001|player_rush_attempts|over")
        self.assertEqual((leg["flags"], leg["tags"], leg["market_key"]), ([], [], "player_rush_attempts"))
        self.assertEqual(record["waiting"], [{"game_id": "2026_12_CHI_DET", "game": "CHI@DET", "why": "no snap counts yet"}])
        json.dumps(record)  # nothing from pandas or numpy is left in it

    def test_the_records_season_is_the_newest_graded_one_so_the_off_season_still_shows_it(self):
        graded, _ = self.run_grade()
        self.assertEqual(grade.record_json(graded, boxes(), [], 2027)["season"], 2026)  # nflverse has moved on, no 2027 game yet
        self.assertEqual(grade.record_json(graded.iloc[0:0], boxes(), [], 2027)["season"], 2027)  # nothing graded: nflverse's season


class FileTests(unittest.TestCase):
    def test_the_record_file_only_changes_when_the_record_does(self):
        folder = Path(tempfile.mkdtemp())
        graded, _ = GradeTests().run_grade()
        record = grade.record_json(graded, boxes(), [], 2026)
        with mock.patch.object(grade, "GRADED_FILE", folder / "graded.csv"), mock.patch.object(grade, "RECORD_FILE", folder / "record.json"):
            self.assertTrue(grade.save(graded, record))
            first = (folder / "record.json").read_text(encoding="utf-8")
            self.assertFalse(grade.save(graded, record))  # same record: the file and its time stay
            self.assertEqual((folder / "record.json").read_text(encoding="utf-8"), first)
            self.assertNotIn(b"\r", (folder / "graded.csv").read_bytes())
            self.assertEqual(list(pd.read_csv(folder / "graded.csv").columns), grade.GRADED_FIELDS)
            record["games"][0]["home_score"] = 36
            self.assertTrue(grade.save(graded, record))

    def test_the_summary_line(self):
        graded, waiting = GradeTests().run_grade()
        self.assertEqual(grade.summary(graded, waiting), "graded 1 games: record 0-1-0 (0 void), -1.00 units")


class WorkflowTests(unittest.TestCase):
    def test_the_grader_runs_in_the_nightly_board_run_and_cannot_stop_it(self):
        text = (ROOT / ".github" / "workflows" / "run.yml").read_text(encoding="utf-8")
        step = text.split("- name: Grade finished games")[1].split("- name:")[0]
        self.assertIn("continue-on-error: true", step)
        self.assertIn("python src/grade.py", step)
        self.assertIn("TZ=America/Phoenix", step)
        self.assertLess(text.index("- name: Build the board"), text.index("- name: Grade finished games"))
        self.assertLess(text.index("- name: Grade finished games"), text.index("- name: Commit docs and logs"))
        self.assertNotIn("ODDS_API_KEY", step)  # the grader makes no Odds API calls


if __name__ == "__main__":
    unittest.main()
