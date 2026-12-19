"""Unit tests for the grader, grade.py. No files and no network: made-up logs and box scores.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import board  # noqa: E402
import common  # noqa: E402
import grade  # noqa: E402
import model  # noqa: E402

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
            self.assertEqual(list(pd.read_csv(folder / "graded.csv").columns), grade.PUBLIC_FIELDS)
            record["games"][0]["home_score"] = 36
            self.assertTrue(grade.save(graded, record))

    def test_the_summary_line(self):
        graded, waiting = GradeTests().run_grade()
        self.assertEqual(grade.summary(graded, waiting), "graded 1 games: record 0-1-0 (0 void), -1.00 units")


class FlagTests(unittest.TestCase):
    def test_a_flag_with_a_semicolon_inside_its_brackets_stays_one_flag(self):
        text = "questionable (Illness; practice: limited Thu, limited Fri); books differ: DK 2.5, FD 3.5; role change: A is out"
        self.assertEqual(grade.split_flags(text), ["questionable (Illness; practice: limited Thu, limited Fri)", "books differ: DK 2.5, FD 3.5",
                                                   "role change: A is out"])
        self.assertEqual(grade.split_flags("rooting conflict"), ["rooting conflict"])
        self.assertEqual(grade.split_flags(""), [])
        self.assertEqual(grade.split_flags(float("nan")), [])
        self.assertEqual(grade.split_flags(None), [])


class LastRowTests(unittest.TestCase):
    """A leg is graded as it stood at the last run before kickoff, blank cells included."""

    def test_a_flag_that_had_cleared_by_the_last_run_is_not_carried_into_the_record(self):
        rows = [leg_row(RUNS[0], tier="B", flags="books differ: DK 8.5, FD 9.5", tags="rooting conflict"),
                leg_row(RUNS[1], tier="B", flags="books differ: DK 8.5, FD 9.5"),
                leg_row(RUNS[2], tier="A", flags="", tags="")]  # the books agree by the last run: no flag, A tier
        log = grade.prepare(pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)), dtype={"player_id": str, "game_id": str}))
        final = grade.collapse(log, {"2026_12_CHI_DET": log["run"].max()}).iloc[0]
        self.assertEqual(final["tier"], "A")
        self.assertTrue(pd.isna(final["flags"]) and pd.isna(final["tags"]))  # until 2026-12-07 this came back as "books differ..."
        self.assertEqual((final["runs"], bool(final["on_final_board"])), (3, True))
        self.assertEqual(final["run_utc"], RUNS[2])

    def test_the_first_line_and_price_are_the_first_runs_own(self):
        rows = [leg_row(RUNS[0], line=7.5, price=105, book="FD"), leg_row(RUNS[1], line=8.5, price=-112), leg_row(RUNS[2], line=8.5, price=-120)]
        log = grade.prepare(pd.read_csv(io.StringIO(pd.DataFrame(rows).to_csv(index=False)), dtype={"player_id": str, "game_id": str}))
        final = grade.collapse(log, {}).iloc[0]
        self.assertEqual((final["first_line"], final["first_price"], final["first_book"]), (7.5, 105, "FD"))
        self.assertEqual((final["line"], final["price"]), (8.5, -120))


class ShadowTests(unittest.TestCase):
    """Live against shadow: the board's receiving yards legs and the shadow run's, graded on the same games."""

    AMON, MONANGAI, THIRD, SAT = "00-0036963", "00-0040001", "00-0050003", "00-0077777"

    @staticmethod
    def yards(run: str, player_id: str, side: str = "over", line: float = 80.5, price: int = -110, book: str = "DK", **more) -> dict:
        return leg_row(run, player=f"player {player_id[-1]}", player_id=player_id, market="receiving yards", side=side, line=line, price=price,
                       book=book, tier="B", **more)

    def box(self, ready: bool = True) -> dict:
        """Amon-Ra had 146 receiving yards, Monangai 14 and a third catcher 60; a fourth man never played."""
        stats = {**boxes()["2026_12_CHI_DET"]["stats"], self.THIRD: {"carries": 0, "rushing_yards": 0, "receptions": 5, "receiving_yards": 60, "tds": 0}}
        return boxes(ready=ready, why="" if ready else "no snap counts yet", stats=stats, played={self.AMON, self.MONANGAI, self.THIRD})

    def live(self) -> pd.DataFrame:
        return frame([self.yards(RUNS[0], self.AMON, line=78.5), self.yards(RUNS[2], self.AMON),  # over 80.5: wins
                      self.yards(RUNS[2], self.MONANGAI, line=20.5),  # over 20.5: loses
                      leg_row(RUNS[2])])  # a rush attempts leg: another market, not part of this

    def shadow(self) -> pd.DataFrame:
        rows = [self.yards(RUNS[1], self.MONANGAI, line=20.5),  # the shadow listed him once, and had dropped him by the last run
                self.yards(RUNS[1], self.AMON, line=78.5, price=-112, book="FD"),
                self.yards(RUNS[2], self.AMON, line=79.5, price=-115, book="FD"),  # both list him, each at its own line and price
                self.yards(RUNS[2], self.THIRD, side="under", line=70.5, price=100),  # only the shadow: under 70.5 wins
                self.yards(RUNS[2], self.SAT, side="under", line=30.5)]  # only the shadow, and he did not play: a void
        return frame([{**row, "switch": "passing_fix"} for row in rows])

    def slates(self, marked=(RUNS[1], RUNS[2])) -> pd.DataFrame:
        return frame([{**slate_row(run), "shadow": "passing_fix" if run in marked else ""} for run in RUNS] + [{**slate_row(AFTER), "shadow": "passing_fix"}])

    def block(self, live=None, shadow=None, slates=None, box=None) -> dict:
        live = self.live() if live is None else live
        slates = self.slates() if slates is None else slates
        box = self.box() if box is None else box
        skips = frame([skip_row(RUNS[2])])
        graded, _ = grade.grade(live, skips, slates, box)
        shadow_graded, coverage = grade.grade_shadow(self.shadow() if shadow is None else shadow, live, skips, slates, box)
        return grade.shadow_record(graded, shadow_graded, coverage, box)

    def rows(self, block: dict) -> dict[str, tuple]:
        return {row["key"]: (row["n"], row["w"], row["l"], row["p"], row["voids"], row["profit"]) for row in block["rows"]}

    def test_the_shadow_legs_are_graded_like_the_boards_against_the_same_last_run(self):
        skips = frame([skip_row(RUNS[2])])
        graded, coverage = grade.grade_shadow(self.shadow(), self.live(), skips, self.slates(), self.box())
        self.assertEqual(list(graded.columns), grade.GRADED_FIELDS)
        self.assertEqual(set(graded["kind"]), {"leg"})
        by_player = graded.set_index("player_id")
        self.assertEqual(by_player["on_final_board"].to_dict(), {self.AMON: True, self.THIRD: True, self.SAT: True, self.MONANGAI: False})
        self.assertEqual(by_player["result"].to_dict(), {self.AMON: "win", self.THIRD: "win", self.SAT: "void", self.MONANGAI: "loss"})
        amon = by_player.loc[self.AMON]
        self.assertEqual((amon["line"], amon["book"], amon["price"], amon["first_line"], amon["first_price"], amon["runs"]), (79.5, "FD", -115, 78.5, -112, 2))
        self.assertEqual(coverage, {"games": {"2026_12_CHI_DET"}, "since_utc": RUNS[1]})

    def test_the_two_versions_are_set_side_by_side_with_the_legs_only_one_of_them_lists(self):
        block = self.block()
        self.assertEqual((block["switch"], block["market"], block["games"], block["since_utc"]), ("passing_fix", "receiving yards", 1, RUNS[1]))
        self.assertEqual([(row["key"], row["label"]) for row in block["rows"]], [("live", "Live"), ("shadow", "Shadow"), ("live_only", "Only live lists"),
                                                                                ("shadow_only", "Only shadow lists")])
        rows = self.rows(block)
        self.assertEqual(rows["live"], (2, 1, 1, 0, 0, round(100 / 110 - 1, 4)))  # receiving yards only: the rush attempts leg is not here
        self.assertEqual(rows["shadow"], (2, 2, 0, 0, 1, round(100 / 115 + 1.0, 4)))  # at its own line and price; the void is left out
        self.assertEqual(rows["live_only"], (1, 0, 1, 0, 0, -1.0))  # Monangai's over, which the shadow had dropped by the last run
        self.assertEqual(rows["shadow_only"], (1, 1, 0, 0, 1, 1.0))
        self.assertEqual([row["roi"] for row in block["rows"]], [round((0.9091 - 1.0) / 2, 4), round((0.8696 + 1.0) / 2, 4), -1.0, 1.0])  # from each leg's own profit, as graded
        self.assertIn("never shown on the board", block["note"])
        json.dumps(block)  # plain numbers and text, ready for record.json
        self.assertEqual(grade.shadow_text(block), " | receiving yards on the 1 graded games priced both ways: live 1-1 (-0.09u), shadow 2-0 (+1.87u)")

    def test_a_game_counts_only_when_its_last_run_before_kickoff_priced_both(self):
        empty = {key: (0, 0, 0, 0, 0, 0.0) for key in ("live", "shadow", "live_only", "shadow_only")}
        failed = self.block(slates=self.slates(marked=(RUNS[1],)))  # the last run could not price the shadow
        self.assertEqual((self.rows(failed), failed["games"], failed["since_utc"]), (empty, 0, RUNS[1]))
        self.assertEqual([row["roi"] for row in failed["rows"]], [None] * 4)
        waiting = self.block(box=self.box(ready=False))  # priced both ways, but its stats are not out yet
        self.assertEqual((self.rows(waiting), waiting["games"]), (empty, 0))
        old = lambda rows: frame([{**row, "game_id": "2026_11_AAA_BBB", "game": "AAA@BBB"} for row in rows.to_dict("records")])  # noqa: E731
        earlier = pd.concat([self.live(), old(self.live())], ignore_index=True)  # the same legs in a game from before the shadow began
        unmarked = frame([{**slate_row(run), "game_id": "2026_11_AAA_BBB", "game": "AAA@BBB", "shadow": ""} for run in RUNS])
        both = {**self.box(), "2026_11_AAA_BBB": self.box()["2026_12_CHI_DET"]}
        block = self.block(live=earlier, slates=pd.concat([self.slates(), unmarked], ignore_index=True), box=both)
        self.assertEqual((self.rows(block)["live"], block["games"]), ((2, 1, 1, 0, 0, round(100 / 110 - 1, 4)), 1))  # its legs are on neither side

    def test_before_any_run_has_priced_the_shadow_the_block_is_there_and_empty(self):
        none = pd.DataFrame(columns=["run_utc", "kickoff_utc", "game_id"])
        for slates in (self.slates(marked=()).drop(columns="shadow"), self.slates(marked=()).iloc[:3]):  # an older slate log, and one with no mark yet
            with self.subTest(columns=list(slates.columns)):
                block = self.block(shadow=none, slates=slates)
                self.assertEqual((block["since_utc"], block["games"]), (None, 0))
                self.assertEqual([(row["label"], row["n"], row["roi"]) for row in block["rows"]],
                                 [("Live", 0, None), ("Shadow", 0, None), ("Only live lists", 0, None), ("Only shadow lists", 0, None)])
                self.assertEqual(grade.shadow_text(block), " | shadow: no run has priced it yet")

    def test_a_push_counts_as_a_leg_that_returned_its_stake(self):
        live = frame([self.yards(RUNS[2], self.AMON, line=146.0)])
        rows = self.rows(self.block(live=live))
        self.assertEqual(rows["live"], (1, 0, 0, 1, 0, 0.0))
        self.assertEqual(grade.tally(pd.DataFrame(columns=["result", "profit"])), {"n": 0, "w": 0, "l": 0, "p": 0, "voids": 0, "profit": 0.0, "roi": None})

    def test_the_shadow_logs_live_beside_the_picks_log_and_the_page_gets_its_block(self):
        self.assertEqual(grade.SHADOW_LOG, board.SHADOW_LOG)
        self.assertEqual(grade.SHADOW_GRADED_FILE.parent, grade.GRADED_FILE.parent)
        self.assertEqual((grade.SHADOW_SWITCH, grade.SHADOW_MARKET), (model.SHADOW_SWITCH, model.SHADOW_MARKETS[0]))
        self.assertEqual(len(model.SHADOW_MARKETS), 1)  # the block compares one market: a second one needs its own rows
        text = (ROOT / ".github" / "workflows" / "run.yml").read_text(encoding="utf-8")
        self.assertIn("git add docs logs", text)  # the shadow log and its graded file ride along with the other logs


def close_row(run: str, player_id: str = "00-0040001", market: str = "rush attempts", side: str = "over", book: str = "DK",
              line: float | None = 8.5, price: int | None = -118, implied: float | None = 0.51) -> dict:
    """A closing-log row: where one leg stood at one run, at the book that first listed it."""
    return {"run_utc": run, "run_arizona": "x", "game_id": "2026_12_CHI_DET", "game": "CHI@DET", "kickoff_utc": KICK, "player": "x",
            "player_id": player_id, "market": market, "side": side, "book": book, "line": line, "price": price, "implied_prob": implied}


class ClosingLineTests(unittest.TestCase):
    """Each graded leg's closing price: the last one pulled before kickoff, at the book that first listed the leg."""

    def graded(self, legs: pd.DataFrame, closing: list[dict] | None) -> pd.DataFrame:
        slates = frame([slate_row(run) for run in RUNS] + [slate_row(AFTER)])
        return grade.grade(legs, frame([skip_row(RUNS[2])]), slates, boxes(), None if closing is None else frame(closing))[0]

    def test_a_moved_line_decides_which_way_the_market_went(self):
        move = grade.move_of
        self.assertEqual(move("over", 7.5, -114, 8.5, -110), "toward")  # an over whose line went up: the market came his way
        self.assertEqual(move("over", 8.5, -114, 7.5, -150), "against")  # down is against an over, whatever the price did
        self.assertEqual(move("under", 57.5, -113, 60.5, -113), "against")
        self.assertEqual(move("under", 75.5, -111, 73.5, -114), "toward")
        self.assertEqual(move("under", 75.5, -111, 73.5, 140), "toward")  # the line says toward even at a longer price

    def test_the_price_decides_only_when_the_line_stayed_and_for_a_touchdown(self):
        move = grade.move_of
        self.assertEqual(move("under", 3.5, -130, 3.5, -121), "against")  # the same line, now paying more: the market went the other way
        self.assertEqual(move("under", 12.5, 104, 12.5, -123), "toward")  # from plus money to minus: shorter
        self.assertEqual(move("over", 2.5, 120, 2.5, 120), "same")
        self.assertEqual(move("yes", None, 145, None, 135), "toward")
        self.assertEqual(move("yes", None, 145, None, 160), "against")
        self.assertEqual(move("yes", None, -120, None, -120), "same")
        self.assertEqual(move("over", 8.5, -110, None, -125), "toward")  # no line on record at the close: the price is all there is
        self.assertEqual(grade.MOVES, ("toward", "against", "same"))

    def test_a_leg_gets_the_first_books_line_and_price_at_the_last_run_before_kickoff(self):
        legs = frame([leg_row(RUNS[0], line=7.5, price=-114, tier="B", implied=0.47), leg_row(RUNS[1], price=-110),
                      leg_row(RUNS[2], book="FD", price=-112)])  # by the last board the leg's best price is at FanDuel
        closing = [close_row(RUNS[1], price=-105, implied=0.49), close_row(RUNS[2], price=-118, implied=0.5104),
                   close_row(AFTER, price=-300, implied=0.7)]  # a pull from after kickoff is not a closing price
        graded = self.graded(legs, closing)
        leg = graded[graded["kind"] == "leg"].iloc[0]
        self.assertEqual((leg["book"], leg["price"], leg["tier"]), ("FD", -112, "A"))  # the record is still the leg as it stood on the last board
        self.assertEqual((leg["first_book"], leg["first_line"], leg["first_price"], leg["first_implied"], leg["first_tier"]), ("DK", 7.5, -114, 0.47, "B"))
        self.assertEqual((leg["close_book"], leg["close_line"], leg["close_price"], leg["close_implied"], leg["move"]), ("DK", 8.5, -118, 0.5104, "toward"))

    def test_a_leg_that_left_the_board_is_followed_to_the_close_too(self):
        closing = [close_row(RUNS[2]), close_row(RUNS[2], player_id="00-0099999", market="rush yards", side="under", line=38.5, price=-110)]
        graded = self.graded(GradeTests().legs(), closing)  # "Dropped Back" under 40.5 was listed once, on the first board
        dropped = graded[graded["player"] == "Dropped Back"].iloc[0]
        self.assertFalse(dropped["on_final_board"])
        self.assertEqual((dropped["close_line"], dropped["close_price"], dropped["move"]), (38.5, -110, "toward"))  # his line fell to 38.5
        block = grade.closing_record(graded)
        self.assertEqual(block["legs"], [
            {"game_id": "2026_12_CHI_DET", "tier": "A", "market_key": "player_rush_yds", "final": False, "move": "toward"},
            {"game_id": "2026_12_CHI_DET", "tier": "A", "market_key": "player_rush_attempts", "final": True, "move": "toward"}])
        self.assertEqual(set(block), {"note", "gap", "every_leg_from_utc", "legs"})
        self.assertIn("in the tier it had when first listed", block["note"])
        self.assertIn("lean against the model", block["gap"])
        self.assertLess(pd.Timestamp("2026-12-08T00:00:00+00:00"), pd.Timestamp(block["every_leg_from_utc"]))
        json.dumps(block)  # plain values, ready for record.json
        self.assertEqual(grade.closing_text(block), " | closing line: toward the model on 2 of the 2 legs that moved (100%), 0 did not move")
        self.assertEqual(grade.closing_text(grade.closing_record(graded.iloc[0:0])), " | closing line: no leg has moved yet")

    def test_a_leg_first_listed_on_the_last_board_one_taken_down_and_one_with_nothing_kept(self):
        twice = lambda name, player_id: [leg_row(RUNS[0], player=name, player_id=player_id), leg_row(RUNS[2], player=name, player_id=player_id)]  # noqa: E731
        legs = frame([leg_row(RUNS[2])] + twice("Gone Dark", "00-0000002") + twice("Not Kept", "00-0000003") + twice("Other Book", "00-0000004"))
        closing = [close_row(RUNS[2]), close_row(RUNS[2], player_id="00-0000002", line=None, price=None, implied=None),
                   close_row(RUNS[2], player_id="00-0000004", book="FD")]  # a row for another book than the one that first listed him
        graded = self.graded(legs, closing)
        rows = graded[graded["kind"] == "leg"].set_index("player")
        self.assertEqual((rows.loc["Kyle Monangai", "move"], rows.loc["Kyle Monangai", "close_price"]), ("new", -118))  # nothing earlier to move from
        self.assertEqual(rows.loc["Gone Dark", "move"], "off")  # the book had taken his price down
        self.assertTrue(pd.isna(rows.loc["Gone Dark", "close_price"]) and rows.loc["Gone Dark", "close_book"] == "DK")
        for name in ("Not Kept", "Other Book"):
            self.assertTrue(pd.isna(rows.loc[name, "move"]) and pd.isna(rows.loc[name, "close_price"]) and pd.isna(rows.loc[name, "close_book"]), name)
        counted = [row["move"] for row in grade.closing_record(graded)["legs"]]
        self.assertEqual((counted.count("new"), counted.count("off"), counted.count(None)), (1, 1, 2))
        self.assertEqual(grade.closing_text(grade.closing_record(graded)), " | closing line: no leg has moved yet")

    def test_without_a_closing_log_nothing_is_made_up_and_skips_never_have_one(self):
        empty = pd.DataFrame(columns=["run_utc", "game_id", "player_id", "market", "side"])
        for closing in (None, empty):
            graded = grade.grade(GradeTests().legs(), frame([skip_row(RUNS[2])]), frame([slate_row(run) for run in RUNS]), boxes(), closing)[0]
            self.assertEqual(list(graded.columns), grade.GRADED_FIELDS)
            self.assertTrue(graded[["close_book", "close_line", "close_price", "close_implied", "move"]].isna().all().all())
        graded = self.graded(GradeTests().legs(), [close_row(RUNS[2]), close_row(RUNS[2], player_id="00-0036963", market="anytime TD", side="yes",
                                                                                 book="FD", line=None, price=-150)])
        skip = graded[graded["kind"] == "skip"].iloc[0]
        self.assertTrue(all(pd.isna(skip[field]) for field in ("close_book", "close_line", "close_price", "close_implied", "move", "first_tier")))

    def test_the_public_files_say_which_way_a_leg_went_and_only_the_private_file_keeps_the_price(self):
        graded = self.graded(GradeTests().legs(), [close_row(RUNS[2])])
        record = grade.record_json(graded, boxes(), [], 2026)
        self.assertEqual(record["legs"][0]["move"], "toward")
        for row in record["legs"] + record["skips"]:
            self.assertFalse({"first_implied", "first_tier", *grade.CLOSE_PRICES} & set(row))
        self.assertEqual(grade.CLOSING_SHOWN, ("move",))
        self.assertNotIn("move", record["skips"][0])
        self.assertNotIn("close_", json.dumps(record))  # the closing line block has no price in it either
        folder = Path(tempfile.mkdtemp())
        private = folder / "private_logs" / "closing_graded.csv"
        with mock.patch.object(grade, "GRADED_FILE", folder / "graded.csv"), mock.patch.object(grade, "RECORD_FILE", folder / "record.json"), \
                mock.patch.object(grade, "CLOSING_GRADED_FILE", private):
            grade.save(graded, record)
            public = (folder / "graded.csv").read_text(encoding="utf-8")
            self.assertEqual(list(pd.read_csv(folder / "graded.csv").columns), grade.PUBLIC_FIELDS)
            self.assertFalse(set(grade.CLOSE_PRICES) & set(grade.PUBLIC_FIELDS))
            self.assertIn(",7.5,DK,-114,0.49,A,toward,", public)  # the first listing, then the direction and nothing of the close
            self.assertNotIn("-118", public + (folder / "record.json").read_text(encoding="utf-8"))  # the closing price is in neither public file
            self.assertFalse(private.parent.exists())  # save() writes nothing private
            grade.save_closing(graded)
            kept = pd.read_csv(private, dtype={"player_id": str})
            self.assertEqual(list(kept.columns), grade.CLOSING_GRADED_FIELDS)
            self.assertEqual(kept["player"].tolist(), ["Dropped Back", "Kyle Monangai"])  # every graded leg, on the last board or not; no skips
            self.assertIn(",A,DK,7.5,-114,0.49,DK,8.5,-118,0.51,toward,loss\n", private.read_text(encoding="utf-8"))  # -118, not -118.0
            self.assertTrue(kept[kept["player"] == "Dropped Back"][grade.CLOSE_PRICES + ["move"]].isna().all().all())  # nothing kept for him
            self.assertNotIn(b"\r", private.read_bytes())
            blind = self.graded(GradeTests().legs(), None)
            self.assertTrue(grade.save(blind, grade.record_json(blind, boxes(), [], 2026)))
            self.assertNotIn("toward", (folder / "graded.csv").read_text(encoding="utf-8"))  # no closing log and nothing kept: the column is there, empty

    def test_the_closing_log_is_read_only_from_the_private_repositorys_own_checkout(self):
        folder = Path(tempfile.mkdtemp()) / "private_logs"
        with mock.patch.object(grade, "CLOSING_LOG", folder / "closing_log.csv"), mock.patch.object(grade, "PRIVATE_CHECKOUT", folder / ".git"):
            self.assertIsNone(grade.read_closing())  # no folder at all: a PC that has not cloned it
            folder.mkdir()
            frame([close_row(RUNS[2])]).to_csv(folder / "closing_log.csv", index=False)
            self.assertFalse(grade.private_logs_here())
            self.assertIsNone(grade.read_closing())  # a board run whose checkout failed wrote this: one run, and nothing before it
            (folder / ".git").mkdir()
            self.assertTrue(grade.private_logs_here())
            log = grade.read_closing()
            self.assertEqual((len(log), log["player_id"].iloc[0], log["game_id"].iloc[0]), (1, "00-0040001", "2026_12_CHI_DET"))
            (folder / "closing_log.csv").write_bytes(b"")
            self.assertIsNone(grade.read_closing())  # there, but it cannot be read
            (folder / "closing_log.csv").unlink()
            self.assertIsNone(grade.read_closing())  # the checkout is there and the log is not in it
        self.assertEqual((grade.CLOSING_LOG, grade.CLOSING_GRADED_FILE), (common.PRIVATE_LOGS / "closing_log.csv", common.PRIVATE_LOGS / "closing_graded.csv"))
        self.assertEqual(grade.PRIVATE_CHECKOUT, common.PRIVATE_LOGS / ".git")

    def test_a_run_that_cannot_see_the_closing_log_keeps_every_legs_last_move(self):
        twice = lambda name, player_id: [leg_row(RUNS[0], player=name, player_id=player_id), leg_row(RUNS[2], player=name, player_id=player_id)]  # noqa: E731
        legs = (twice("Kyle Monangai", "00-0040001") + twice("Gone Dark", "00-0000002") + twice("Not Kept", "00-0000003")
                + [leg_row(RUNS[2], player="Late", player_id="00-0000005")])
        closing = [close_row(RUNS[2], line=9.5), close_row(RUNS[2], player_id="00-0000002", line=None, price=None, implied=None),
                   close_row(RUNS[2], player_id="00-0000005")]
        said = lambda graded: {name: move for name, move in graded.set_index("player")["move"].items() if isinstance(move, str)}  # noqa: E731
        seen = self.graded(frame(legs), closing)
        self.assertEqual(said(seen), {"Kyle Monangai": "toward", "Gone Dark": "off", "Late": "new"})
        folder = Path(tempfile.mkdtemp())
        with mock.patch.object(grade, "GRADED_FILE", folder / "graded.csv"), mock.patch.object(grade, "RECORD_FILE", folder / "record.json"):
            grade.save(seen, grade.record_json(seen, boxes(), [], 2026))
            old = grade.read_log(folder / "graded.csv", grade.GRADED_FIELDS)  # all a later run has: the public file, moves and no prices
        blind = self.graded(frame(legs + twice("First Time", "00-0000006")), None)  # the next night: no log, and one more leg to grade
        self.assertEqual(said(blind), {"Late": "new"})  # a leg first listed on the last board needs no log to be called new
        kept = grade.keep_moves(blind, old)
        self.assertEqual(said(kept), {"Kyle Monangai": "toward", "Gone Dark": "off", "Late": "new"})
        self.assertEqual(list(kept.columns), grade.GRADED_FIELDS)
        self.assertTrue(kept[grade.CLOSE_PRICES].isna().all().all())  # the direction is kept; no price is, the public file never had one
        moves = lambda graded: sorted(str(row["move"]) for row in grade.closing_record(graded)["legs"])  # noqa: E731
        self.assertEqual(moves(kept), sorted(moves(seen) + ["None"]))  # the card keeps its numbers, and the new leg waits for a later run
        self.assertEqual(said(grade.keep_moves(blind, old.drop(columns="move"))), {"Late": "new"})  # a graded.csv from before the closing line
        self.assertEqual(said(grade.keep_moves(blind, pd.DataFrame(columns=grade.GRADED_FIELDS))), {"Late": "new"})  # no graded.csv at all
        twins = pd.concat([old, old[old["player"] == "Kyle Monangai"].assign(move="against")])
        self.assertEqual(said(grade.keep_moves(blind, twins)), {"Gone Dark": "off", "Late": "new"})  # two old rows alike: neither is guessed
        self.assertEqual(grade.leg_key(old[old["player"] == "Kyle Monangai"].iloc[0].to_dict()),
                         grade.leg_key(blind[blind["player"] == "Kyle Monangai"].iloc[0].to_dict()))  # read back or in memory, one spelling


MONANGAI_OVER = ("00-0040001|player_rush_attempts|over", "Kyle Monangai", "over 7.5 rush attempts", "over", 7.5, -114)  # 8 carries: wins
MONANGAI_TD = ("00-0040001|player_anytime_td|yes", "Kyle Monangai", "anytime TD", "yes", None, 150)  # two touchdowns: wins
AMON_UNDER = ("00-0036963|player_receptions|under", "Amon-Ra St. Brown", "under 8.5 receptions", "under", 8.5, -120)  # 9 catches: loses
AMON_PUSH = ("00-0036963|player_receptions|over", "Amon-Ra St. Brown", "over 9 receptions", "over", 9.0, 100)  # exactly 9: a push
SAT_OUT = ("00-0077777|player_receptions|over", "Sat Out", "over 2.5 receptions", "over", 2.5, -110)  # no snap: a void
BEARS = ("CHI@DET|moneyline|CHI", "CHI", "moneyline", "win", None, -125)  # Chicago won 39-35
LIONS = ("CHI@DET|moneyline|DET", "DET", "moneyline", "win", None, 105)


def ticket(run: str, name: str, place: int, legs: list[tuple], price: int = 238, boost: float | None = None, boosted: int | None = None) -> list[dict]:
    """One ticket as tickets-log rows, one per leg."""
    return [{"run_utc": run, "run_arizona": "x", "game_id": "2026_12_CHI_DET", "game": "CHI@DET", "kickoff_utc": KICK, "list": name, "place": place,
             "name": f"{boost:.0%} boost" if boost else None, "boost": boost, "book": "DK", "price": price, "boosted_price": boosted,
             "model_prob": 0.31, "value": 0.05, "group": "CHI@DET: CHI ahead", "leg": number, "leg_id": leg_id, "player": player, "team": "CHI",
             "bet": bet, "side": side, "line": line, "leg_price": leg_price}
            for number, (leg_id, player, bet, side, line, leg_price) in enumerate(legs, 1)]


class TicketGradingTests(unittest.TestCase):
    """The suggested tickets, each graded as one whole bet at one unit."""

    BOTH = (1 + 100 / 114) * (1 + 100 / 125) - 1  # Monangai's over at -114 with the Bears at -125: what a unit wins

    def settle(self, rows: list[dict], box: dict | None = None) -> pd.DataFrame:
        slates = frame([slate_row(run) for run in RUNS] + [slate_row(AFTER)])
        tickets = pd.read_csv(io.StringIO(pd.DataFrame(rows, columns=board.TICKETS_LOG_FIELDS).to_csv(index=False)), dtype={"game_id": str})
        return grade.grade_tickets(tickets, GradeTests().legs(), frame([skip_row(RUNS[2])]), slates, boxes() if box is None else box)

    def test_a_ticket_wins_only_when_every_leg_wins(self):
        self.assertEqual(grade.settle(["win", "win"], [-114, -125]), ("win", round(self.BOTH, 4)))
        self.assertEqual(grade.settle(["win", "loss"], [-114, -125]), ("loss", -1.0))
        self.assertEqual(grade.settle(["loss", "void", "push"], [-114, -125, 100]), ("loss", -1.0))  # one lost leg loses it, whatever the others did
        self.assertEqual(grade.settle(["win", "win", "win"], [100, 100, 100]), ("win", 7.0))

    def test_a_leg_that_pushed_or_did_not_play_is_taken_out_and_the_rest_still_pay(self):
        self.assertEqual(grade.settle(["win", "push"], [150, 100]), ("win", 1.5))  # down to the one leg that won
        self.assertEqual(grade.settle(["win", "void", "win"], [-114, -110, -125]), ("win", round(self.BOTH, 4)))
        self.assertEqual(grade.settle(["push", "void"], [100, -110]), ("push", 0.0))  # nothing left to win: the stake comes back
        self.assertEqual(grade.settle(["push", "push"], [100, -110]), ("push", 0.0))
        self.assertEqual(grade.settle(["void", "void"], [100, -110]), ("void", 0.0))  # nobody played: no bet

    def test_a_boost_is_paid_on_the_winnings(self):
        self.assertEqual(grade.settle(["win", "win"], [-114, -125], 0.5), ("win", round(1.5 * self.BOTH, 4)))
        self.assertEqual(grade.settle(["win", "win"], [100, 100], 1.0), ("win", 6.0))  # +300 doubled to +600
        self.assertEqual(grade.settle(["win", "loss"], [-114, -125], 0.5), ("loss", -1.0))

    def test_a_ticket_leg_is_graded_at_the_tickets_own_line(self):
        box = boxes()["2026_12_CHI_DET"]
        result = lambda leg: grade.ticket_leg(box, dict(zip(("leg_id", "player", "bet", "side", "line", "leg_price"), leg)))  # noqa: E731
        self.assertEqual([result(leg) for leg in (MONANGAI_OVER, MONANGAI_TD, AMON_UNDER, AMON_PUSH, SAT_OUT)], ["win", "win", "loss", "push", "void"])
        self.assertEqual(result(("00-0040001|player_rush_attempts|over", "Kyle Monangai", "over 8.5 rush attempts", "over", 8.5, -112)), "loss")  # 8 against 8.5
        self.assertEqual(result(("00-0036963|player_reception_yds|over|alt", "Amon-Ra St. Brown", "over 99.5 receiving yards (alt line)", "over", 99.5, -200)), "win")
        self.assertEqual(result(("00-0036963|player_anytime_td|yes", "Amon-Ra St. Brown", "anytime TD", "yes", float("nan"), 120)), "loss")  # as read from the log

    def test_a_moneyline_leg_follows_the_final_score(self):
        box = boxes()["2026_12_CHI_DET"]  # CHI 39 at DET 35
        result = lambda leg, scores=box: grade.ticket_leg(scores, dict(zip(("leg_id", "player", "bet", "side", "line", "leg_price"), leg)))  # noqa: E731
        self.assertEqual((result(BEARS), result(LIONS)), ("win", "loss"))
        tied = {**box, "home_score": 39}
        self.assertEqual((result(BEARS, tied), result(LIONS, tied)), ("push", "push"))
        with self.assertRaises(ValueError):
            result(("CHI@DET|moneyline|GB", "GB", "moneyline", "win", None, -125))

    def test_only_the_tickets_on_the_last_board_before_kickoff_are_graded_each_as_one_bet(self):
        rows = (ticket(RUNS[1], "two_leg", 1, [MONANGAI_OVER, AMON_UNDER])  # an earlier board's ticket: not the record
                + ticket(RUNS[2], "boost", 1, [MONANGAI_OVER, BEARS], boost=0.5, boosted=357)
                + ticket(RUNS[2], "three_leg", 1, [MONANGAI_OVER, BEARS, AMON_UNDER], price=519)
                + ticket(RUNS[2], "two_leg", 2, [MONANGAI_TD, AMON_PUSH], price=400)
                + ticket(RUNS[2], "two_leg", 1, [MONANGAI_OVER, BEARS])
                + ticket(AFTER, "two_leg", 1, [MONANGAI_OVER, BEARS]))  # written after kickoff: never the record
        settled = self.settle(rows)
        self.assertEqual(list(settled.columns), grade.TICKET_FIELDS)
        self.assertEqual(list(zip(settled["list"], settled["place"])), [("two_leg", 1), ("two_leg", 2), ("three_leg", 1), ("boost", 1)])
        self.assertEqual(set(settled["run_utc"]), {RUNS[2]})
        self.assertEqual(settled["result"].tolist(), ["win", "win", "loss", "win"])
        self.assertEqual(settled["results"].tolist(), ["W W", "W P", "W W L", "W W"])
        self.assertEqual(settled["profit"].tolist(), [round(self.BOTH, 4), 1.5, -1.0, round(1.5 * self.BOTH, 4)])
        first, boosted = settled.iloc[0], settled.iloc[3]
        self.assertEqual((first["game"], first["week"], first["book"], first["size"], first["price"]), ("CHI@DET", 12, "DK", 2, 238))
        self.assertEqual(first["legs"], "Kyle Monangai over 7.5 rush attempts (-114) + CHI moneyline (-125)")
        self.assertTrue(pd.isna(first["boost"]) and pd.isna(first["boosted_price"]) and first["name"] == "")
        self.assertEqual((boosted["name"], boosted["boost"], boosted["boosted_price"]), ("50% boost", 0.5, 357))

    def test_a_void_leg_leaves_the_rest_of_the_ticket_standing(self):
        settled = self.settle(ticket(RUNS[2], "two_leg", 1, [MONANGAI_OVER, SAT_OUT]) + ticket(RUNS[2], "two_leg", 2, [AMON_PUSH, SAT_OUT])
                              + ticket(RUNS[2], "two_leg", 3, [SAT_OUT]))
        self.assertEqual(list(zip(settled["results"], settled["result"], settled["profit"])),
                         [("W V", "win", round(100 / 114, 4)), ("P V", "push", 0.0), ("V", "void", 0.0)])
        self.assertEqual(grade.tally(settled), {"n": 2, "w": 1, "l": 0, "p": 1, "voids": 1, "profit": round(100 / 114, 4), "roi": round(100 / 114 / 2, 4)})

    def test_a_game_waiting_for_its_stats_and_an_empty_log_grade_nothing(self):
        rows = ticket(RUNS[2], "two_leg", 1, [MONANGAI_OVER, BEARS])
        self.assertTrue(self.settle(rows, boxes(ready=False, why="no snap counts yet")).empty)
        self.assertTrue(self.settle(rows, {}).empty)
        empty = pd.DataFrame(columns=["run_utc", "kickoff_utc", "game_id", "list", "place"])  # what read_log() gives before the log exists
        settled = grade.grade_tickets(empty, GradeTests().legs(), frame([skip_row(RUNS[2])]), frame([slate_row(run) for run in RUNS]), boxes())
        self.assertEqual((len(settled), list(settled.columns)), (0, grade.TICKET_FIELDS))
        block = grade.tickets_record(settled)
        self.assertEqual((block["rows"], grade.tickets_text(block)), ([], " | tickets: none graded yet"))

    def test_the_page_gets_each_ticket_with_the_price_it_was_paid_at(self):
        rows = (ticket(RUNS[2], "two_leg", 1, [MONANGAI_OVER, BEARS]) + ticket(RUNS[2], "two_leg", 2, [MONANGAI_TD, AMON_PUSH], price=400)
                + ticket(RUNS[2], "three_leg", 1, [MONANGAI_OVER, BEARS, AMON_UNDER], price=519)
                + ticket(RUNS[2], "boost", 1, [MONANGAI_OVER, BEARS], boost=0.5, boosted=357))
        block = grade.tickets_record(self.settle(rows))
        self.assertEqual(block["lists"], [{"key": "two_leg", "label": "Two leg"}, {"key": "three_leg", "label": "Three leg"}, {"key": "boost", "label": "Boost"}])
        game = "2026_12_CHI_DET"
        self.assertEqual(block["rows"], [
            {"game_id": game, "list": "two_leg", "price": 238, "result": "win", "profit": round(self.BOTH, 4)},
            {"game_id": game, "list": "two_leg", "price": 400, "result": "win", "profit": 1.5},
            {"game_id": game, "list": "three_leg", "price": 519, "result": "loss", "profit": -1.0},
            {"game_id": game, "list": "boost", "price": 357, "result": "win", "profit": round(1.5 * self.BOTH, 4)}])  # the boosted price
        self.assertIn("legs multiplied together", block["note"])
        self.assertIn("boosted price", block["note"])
        json.dumps(block)  # plain values, ready for record.json
        self.assertEqual(grade.tickets_text(block), " | tickets: two leg 2-0 (+3.88u), three leg 0-1 (-1.00u), boost 1-0 (+3.57u)")


class OversHoldTests(unittest.TestCase):
    """Every over on hold from the boards of Sat Dec 19: the A tier's record on the boards before the hold and since."""

    FRIDAY_NIGHT, SATURDAY_MORNING = "2026-12-19T04:07:04+00:00", "2026-12-19T13:37:04+00:00"  # 9:07 PM Dec 18 and 6:37 AM Dec 19 in Arizona
    SATURDAY = {"game_id": "2026_15_AAA_BBB", "game": "AAA@BBB", "kickoff_utc": "2026-12-20T01:15+00:00"}
    MISSED = {"game_id": "2026_15_CCC_DDD", "game": "CCC@DDD", "kickoff_utc": "2026-12-19T21:30+00:00"}  # only Friday night's board covered it
    HOLD = "on hold: rush attempts overs went 37-64 in the two-season back-test (8-22 in A tier)"

    @staticmethod
    def box(away: str, home: str, week: int, stats: dict, played: set | None = None) -> dict:
        return {"ready": True, "why": "", "away_score": 20, "home_score": 17, "season": 2026, "week": week, "away": away, "home": home,
                "spread_line": -1.5, "total_line": 44.5, "stats": stats, "played": set(stats) if played is None else played}

    def boxes(self) -> dict:
        line = lambda **stat: {"carries": 0, "rushing_yards": 0, "receptions": 0, "receiving_yards": 0, "tds": 0, **stat}  # noqa: E731
        return {**boxes(),
                self.SATURDAY["game_id"]: self.box("AAA", "BBB", 15, {"00-1": line(carries=12), "00-2": line(receiving_yards=60), "00-3": line(tds=1),
                                                                      "00-5": line(rushing_yards=90)}),
                self.MISSED["game_id"]: self.box("CCC", "DDD", 15, {"00-6": line(receiving_yards=45)})}

    def legs(self) -> pd.DataFrame:
        monangai, amon = {"player": "Kyle Monangai", "player_id": "00-0040001"}, {"player": "Amon-Ra St. Brown", "player_id": "00-0036963"}
        thanksgiving = [  # graded on a board from November: Monangai ran 8 times for 15 yards and scored twice, Amon-Ra caught 9 for 146
            leg_row(RUNS[2], **monangai, market="rush attempts", side="over", line=8.5, price=-112),  # A tier over: loses
            leg_row(RUNS[2], **amon, market="receiving yards", side="over", line=80.5, price=-110),  # A tier over: wins
            leg_row(RUNS[2], **amon, market="receptions", side="under", line=9.5, price=100),  # A tier under: wins
            leg_row(RUNS[2], **monangai, market="anytime TD", side="yes", line=None, price=150),  # A tier TD: wins
            leg_row(RUNS[2], **monangai, market="rush yards", side="under", line=20.5, price=-110, tier="B")]  # B tier: in no row
        saturday = [{**row, **self.SATURDAY} for row in (
            leg_row(self.FRIDAY_NIGHT, player="Back", player_id="00-1", market="rush attempts", side="over", line=10.5, price=-120),  # A tier on Friday's board
            leg_row(self.SATURDAY_MORNING, player="Back", player_id="00-1", market="rush attempts", side="over", line=10.5, price=-120, tier="B",
                    flags=self.HOLD),  # and held on the board he is graded on: wins with 12 carries
            leg_row(self.SATURDAY_MORNING, player="Catcher", player_id="00-2", market="receiving yards", side="under", line=50.5, price=-110),  # A: loses
            leg_row(self.SATURDAY_MORNING, player="Scorer", player_id="00-3", market="anytime TD", side="yes", line=None, price=120),  # A: wins
            leg_row(self.SATURDAY_MORNING, player="Scratch", player_id="00-4", market="receptions", side="over", line=3.5, price=-105, tier="B",
                    flags="on hold: receptions overs went 14-23 through week 13"),  # a held over who did not play: a void
            leg_row(self.FRIDAY_NIGHT, player="Dropped", player_id="00-5", market="rush yards", side="over", line=40.5, price=-110))]  # off the last board
        missed = [{**leg_row(self.FRIDAY_NIGHT, player="Early", player_id="00-6", market="receiving yards", side="over", line=30.5, price=-110),
                   **self.MISSED}]  # an A tier over on the only board his game had, which was made before the hold: wins with 45 yards
        return frame(thanksgiving + saturday + missed)

    def block(self) -> dict:
        slates = frame([slate_row(run) for run in RUNS])
        graded, waiting = grade.grade(self.legs(), frame([skip_row(RUNS[2])]), slates, self.boxes())
        self.assertEqual(waiting, [])
        return grade.overs_hold_record(graded)

    def test_the_a_tier_is_counted_by_the_board_each_leg_is_graded_on(self):
        block = self.block()
        self.assertEqual([(row["key"], row["label"]) for row in block["rows"]],
                         [("a_before", "A tier before"), ("a_before_overs", "Its overs, on hold now"), ("a_before_rest", "Its unders and TDs"),
                          ("a_since", "A tier since"), ("overs_since", "Overs since, on hold")])
        rows = {row["key"]: row for row in block["rows"]}
        counts = {key: (row["n"], row["w"], row["l"], row["p"], row["voids"]) for key, row in rows.items()}
        self.assertEqual(counts, {"a_before": (5, 4, 1, 0, 0),  # Thanksgiving's four A tier legs, and the over graded on Friday night's board
                                  "a_before_overs": (3, 2, 1, 0, 0), "a_before_rest": (2, 2, 0, 0, 0),
                                  "a_since": (2, 1, 1, 0, 0),  # the under and the touchdown: the held over is not in it
                                  "overs_since": (1, 1, 0, 0, 1)})  # the held over that played, and the one that did not as a void
        win = lambda price: 100 / -price if price < 0 else price / 100  # noqa: E731
        for key, profit in (("a_before", -1 + win(-110) + 1.0 + 1.5 + win(-110)), ("a_before_overs", -1 + 2 * win(-110)), ("a_before_rest", 2.5),
                            ("a_since", -1 + 1.2), ("overs_since", win(-120))):
            self.assertAlmostEqual(rows[key]["profit"], profit, places=3, msg=key)
            self.assertAlmostEqual(rows[key]["roi"], profit / rows[key]["n"], places=3, msg=key)
        self.assertEqual(rows["a_before"]["n"], rows["a_before_overs"]["n"] + rows["a_before_rest"]["n"])  # the parts add up to the whole
        self.assertAlmostEqual(rows["a_before"]["profit"], rows["a_before_overs"]["profit"] + rows["a_before_rest"]["profit"], places=3)

    def test_the_block_says_when_and_what(self):
        block = self.block()
        self.assertEqual(block["from_utc"], grade.OVERS_HELD_UTC)
        self.assertEqual(block["title"], "Every over on hold from Sat Dec 19")
        for words in ("Rush attempts, rush yards and receiving yards overs", "Sat Dec 19, 2026", "receptions overs had been since Dec 7",
                      "B tier at most and in no ticket", "the last board before its kickoff", "whatever the period above"):
            self.assertIn(words, block["note"])

    def test_the_moment_falls_between_friday_nights_board_and_saturday_mornings(self):
        moment = pd.Timestamp(grade.OVERS_HELD_UTC)
        self.assertLess(pd.Timestamp(self.FRIDAY_NIGHT), moment)  # the last board made without the hold
        self.assertLess(moment, pd.Timestamp(self.SATURDAY_MORNING))  # the first made with it
        self.assertEqual(common.az(moment.to_pydatetime()), "Fri Dec 18 10:00 PM MST")
        held = {key for key in model.HELD if key[1] == "over"}  # and it is every over that is held
        self.assertEqual(held, {(market, "over") for market, spec in model.MARKETS.items() if spec["kind"] != "td"})

    def test_with_nothing_graded_the_block_is_there_and_empty(self):
        waiting = boxes(ready=False, why="no snap counts yet")  # the one game is not ready, so no leg is graded
        nothing, _ = grade.grade(frame([leg_row(RUNS[2])]), frame([skip_row(RUNS[2])]), frame([slate_row(RUNS[2])]), waiting)
        self.assertEqual(len(nothing), 0)
        block = grade.overs_hold_record(nothing)
        self.assertEqual([row["key"] for row in block["rows"]], ["a_before", "a_before_overs", "a_before_rest", "a_since", "overs_since"])
        for row in block["rows"]:
            self.assertEqual((row["n"], row["w"], row["l"], row["p"], row["voids"], row["profit"], row["roi"]), (0, 0, 0, 0, 0, 0.0, None))
        self.assertEqual(grade.overs_hold_text(block), " | A tier before every over went on hold 0-0 (its overs 0-0), since 0-0; overs on hold since 0-0")

    def test_one_line_for_the_run_log(self):
        self.assertEqual(grade.overs_hold_text(self.block()),
                         " | A tier before every over went on hold 4-1 (its overs 2-1), since 1-1; overs on hold since 1-0")


class TdBlendTests(unittest.TestCase):
    """The TD blend moved from 25% to 50% with the boards of Sat Dec 19: the TD legs on the boards priced at each weight."""

    FRIDAY_NIGHT, SATURDAY_MORNING = OversHoldTests.FRIDAY_NIGHT, OversHoldTests.SATURDAY_MORNING
    SATURDAY, MISSED = OversHoldTests.SATURDAY, OversHoldTests.MISSED
    ROWS = ["td_25", "td_25_a", "td_50", "td_50_a", "td_none"]

    def boxes(self) -> dict:
        line = lambda **stat: {"carries": 0, "rushing_yards": 0, "receptions": 0, "receiving_yards": 0, "tds": 0, **stat}  # noqa: E731
        return {**boxes(),
                self.SATURDAY["game_id"]: OversHoldTests.box("AAA", "BBB", 15, {"00-1": line(carries=12), "00-3": line(tds=1), "00-5": line(tds=2)}),
                self.MISSED["game_id"]: OversHoldTests.box("CCC", "DDD", 15, {"00-6": line(receiving_yards=45), "00-7": line(tds=1)})}

    def legs(self) -> pd.DataFrame:
        td = lambda run, name, player_id, price, tier="A": leg_row(run, player=name, player_id=player_id, market="anytime TD", side="yes",  # noqa: E731
                                                                   line=None, price=price, tier=tier)
        thanksgiving = [  # a board from November, before any blend: Monangai ran 8 times and scored twice
            td(RUNS[2], "Kyle Monangai", "00-0040001", 150),  # A tier: wins
            leg_row(RUNS[2], player="Kyle Monangai", player_id="00-0040001", market="rush yards", side="under", line=20.5, price=-110)]  # no touchdown leg
        saturday = [{**row, **self.SATURDAY} for row in (
            td(self.FRIDAY_NIGHT, "Scorer", "00-3", 120),  # A tier at 25% on Friday night's board
            td(self.SATURDAY_MORNING, "Scorer", "00-3", 120, "B"),  # and B tier at 50% on the board he is graded on: wins
            td(self.SATURDAY_MORNING, "Back", "00-1", -150),  # A tier at 50%: 12 carries and no touchdown, loses
            td(self.SATURDAY_MORNING, "Scratch", "00-4", 300, "B"),  # did not play: a void
            td(self.FRIDAY_NIGHT, "Dropped", "00-5", 180, "B"))]  # a leg at 25% that the 50% board no longer lists: off the last board
        missed = [{**row, **self.MISSED} for row in (  # only Friday night's board covered this game: priced at 25%
            td(self.FRIDAY_NIGHT, "Early", "00-6", 200, "B"),  # loses
            td(self.FRIDAY_NIGHT, "Other", "00-7", 110))]  # A tier: wins
        return frame(thanksgiving + saturday + missed)

    def block(self) -> dict:
        slates = frame([slate_row(run) for run in RUNS])
        graded, waiting = grade.grade(self.legs(), frame([skip_row(RUNS[2])]), slates, self.boxes())
        self.assertEqual(waiting, [])
        return grade.td_blend_record(graded)

    def test_a_touchdown_leg_is_counted_at_the_weight_its_last_board_was_priced_with(self):
        block = self.block()
        self.assertEqual([(row["key"], row["label"]) for row in block["rows"]],
                         [("td_25", "TD legs at 25%, Dec 1 to Dec 18"), ("td_25_a", "Of those, A tier"), ("td_50", "TD legs at 50%, since"),
                          ("td_50_a", "Of those, A tier"), ("td_none", "TD legs before any blend")])
        rows = {row["key"]: row for row in block["rows"]}
        counts = {key: (row["n"], row["w"], row["l"], row["p"], row["voids"]) for key, row in rows.items()}
        self.assertEqual(counts, {"td_25": (2, 1, 1, 0, 0),  # the two on the game only Friday night's board covered
                                  "td_25_a": (1, 1, 0, 0, 0),
                                  "td_50": (2, 1, 1, 0, 1),  # Scorer at the tier of the board he is graded on, Back, and Scratch as a void
                                  "td_50_a": (1, 0, 1, 0, 0),
                                  "td_none": (1, 1, 0, 0, 0)})  # Thanksgiving's; his rush yards under is in no row
        for key, profit in (("td_25", -1 + 1.1), ("td_25_a", 1.1), ("td_50", 1.2 - 1), ("td_50_a", -1.0), ("td_none", 1.5)):
            self.assertAlmostEqual(rows[key]["profit"], profit, places=3, msg=key)
            self.assertAlmostEqual(rows[key]["roi"], profit / rows[key]["n"], places=3, msg=key)

    def test_the_block_says_when_and_what_and_agrees_with_the_model(self):
        block = self.block()
        self.assertEqual((block["from_utc"], block["title"]), (grade.TD_BLEND_UTC, "TD blend at 50% from Sat Dec 19"))
        self.assertEqual(model.TD_ANCHOR, 0.5)  # the weight the title and the note name: date a new one here when it moves again
        for words in ("25% of the way from Dec 1, 2026", "50% from the boards of Sat Dec 19, 2026", "50% clearly better than 25%",
                      "nothing clearly better than 50%", "fewer are listed and fewer are A tier", "the last board before its kickoff",
                      "whatever the period above"):
            self.assertIn(words, block["note"])

    def test_the_two_moments_fall_between_the_boards_priced_one_way_and_the_other(self):
        first, moved = pd.Timestamp(grade.TD_BLEND_FIRST_UTC), pd.Timestamp(grade.TD_BLEND_UTC)
        self.assertLess(pd.Timestamp("2026-12-01T00:01:00+00:00"), first)  # Mon Nov 30 5:01 PM in Arizona, the last board with no blend
        self.assertLess(first, pd.Timestamp("2026-12-01T13:37:00+00:00"))  # Tue Dec 1 6:37 AM, the first at 25%
        self.assertEqual(common.az(first.to_pydatetime()), "Tue Dec 1 12:00 AM MST")
        self.assertLess(pd.Timestamp(self.FRIDAY_NIGHT), moved)  # the last board at 25%
        self.assertLess(moved, pd.Timestamp(self.SATURDAY_MORNING))  # the first at 50%
        self.assertEqual(grade.TD_BLEND_UTC, grade.OVERS_HELD_UTC)  # both changes began on the same board

    def test_with_nothing_graded_the_block_is_there_and_empty(self):
        waiting = boxes(ready=False, why="no snap counts yet")
        nothing, _ = grade.grade(frame([leg_row(RUNS[2])]), frame([skip_row(RUNS[2])]), frame([slate_row(RUNS[2])]), waiting)
        self.assertEqual(len(nothing), 0)
        block = grade.td_blend_record(nothing)
        self.assertEqual([row["key"] for row in block["rows"]], self.ROWS)
        for row in block["rows"]:
            self.assertEqual((row["n"], row["w"], row["l"], row["p"], row["voids"], row["profit"], row["roi"]), (0, 0, 0, 0, 0, 0.0, None))
        self.assertEqual(grade.td_blend_text(block), " | TD legs at the 25% blend 0-0 (A tier 0-0), at 50% 0-0 (A tier 0-0)")

    def test_one_line_for_the_run_log(self):
        self.assertEqual(grade.td_blend_text(self.block()), " | TD legs at the 25% blend 1-1 (A tier 1-0), at 50% 1-1 (A tier 0-1)")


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


TD_GAME = {"game_id": "2026_13_AAA_BBB", "game": "AAA@BBB", "kickoff_utc": "2026-12-06T18:00+00:00"}


def td_row(player: str, book: str, price: int, fair: float, run: str = "2026-12-06T13:37:00+00:00", snap: float | None = 0.6,
           model_prob: float | None = 0.4, **other) -> dict:
    return {**TD_GAME, "run_utc": run, "player": player, "player_id": player, "team": "BBB", "position": "RB", "book": book,
            "price": price, "fair_prob": fair, "own_prob": 0.4, "model_prob": model_prob, "snap_share": snap, **other}


def td_box(tds: dict[str, int], played: tuple[str, ...] = (), ready: bool = True) -> dict:
    return {"ready": ready, "why": "" if ready else "no snap counts yet", "stats": {player: {"tds": count} for player, count in tds.items()},
            "played": set(played) | set(tds)}


class TdFavouritesTests(unittest.TestCase):
    """The History tab's "TD favourites" line: players priced under +200 to score, against the book's own number."""

    def block(self, rows: list[dict], boxes: dict[str, dict]) -> dict:
        return grade.td_favourites(pd.DataFrame(rows), boxes)

    def period(self, block: dict, key: str) -> dict:
        return next(period for period in block["periods"] if period["key"] == key)

    def test_a_favourite_counts_once_at_his_longest_price_with_the_books_averaged(self):
        rows = [td_row("scorer", "DK", -120, 0.48), td_row("scorer", "FD", -110, 0.46),
                td_row("blank", "DK", 150, 0.36), td_row("blank", "FD", 180, 0.32),
                td_row("edge", "DK", 190, 0.31), td_row("edge", "FD", 200, 0.30)]  # +200 at one book: not under +200
        block = self.block(rows, {TD_GAME["game_id"]: td_box({"scorer": 2, "blank": 0, "edge": 1})})
        since = self.period(block, "since")
        self.assertEqual((since["n"], since["scored"]), (2, 1))
        self.assertAlmostEqual(since["book"], (0.47 + 0.34) / 2)
        self.assertAlmostEqual(since["model"], 0.4)
        self.assertEqual(self.period(block, "before")["n"], 0)
        self.assertEqual((block["under"], [period["key"] for period in block["periods"]]), (200, ["since", "before"]))

    def test_only_the_last_price_before_kickoff_counts(self):
        rows = [td_row("mover", "DK", 150, 0.36, run="2026-12-05T13:37:00+00:00"),
                td_row("mover", "DK", 230, 0.27, run="2026-12-06T17:01:00+00:00"),  # drifted out to +230 by kickoff
                td_row("late", "DK", 400, 0.18, run="2026-12-06T17:01:00+00:00"),
                td_row("late", "DK", -150, 0.55, run="2026-12-06T19:30:00+00:00")]  # a live price after kickoff
        block = self.block(rows, {TD_GAME["game_id"]: td_box({"mover": 1, "late": 1})})
        self.assertEqual(self.period(block, "since")["n"], 0)

    def test_players_the_board_would_not_price_or_who_did_not_play_are_left_out(self):
        rows = [td_row("starter", "DK", 120, 0.40), td_row("part timer", "DK", 150, 0.36, snap=0.30),
                td_row("no snaps known", "DK", 150, 0.36, snap=None), td_row("scratched", "DK", 110, 0.42),
                td_row("no stat line", "DK", 160, 0.34)]
        block = self.block(rows, {TD_GAME["game_id"]: td_box({"starter": 1}, played=("no stat line",))})
        since = self.period(block, "since")
        self.assertEqual((since["n"], since["scored"]), (2, 1))  # the starter, and the one who played and did nothing
        self.assertEqual(grade.TD_SNAP_GATE, model.PART_TIME_SNAPS)  # the same players the board prices a TD for

    def test_a_game_waiting_for_its_stats_is_not_counted_yet(self):
        block = self.block([td_row("starter", "DK", 120, 0.40)], {TD_GAME["game_id"]: td_box({"starter": 1}, ready=False)})
        self.assertEqual(self.period(block, "since")["n"], 0)
        self.assertEqual(self.period(self.block([td_row("starter", "DK", 120, 0.40)], {}), "since")["n"], 0)

    def test_games_from_before_it_was_noticed_are_kept_apart(self):
        thanksgiving = {"game_id": "2026_12_KC_BUF", "game": "KC@BUF", "kickoff_utc": "2026-11-27T01:20+00:00"}
        friday = {"game_id": "2026_12_DEN_PIT", "game": "DEN@PIT", "kickoff_utc": "2026-11-27T20:00+00:00"}
        rows = [td_row("old", "DK", 120, 0.40, run="2026-11-27T01:10:00+00:00", **thanksgiving),
                td_row("new", "DK", 120, 0.40, run="2026-11-27T19:50:00+00:00", **friday)]
        block = self.block(rows, {"2026_12_KC_BUF": td_box({"old": 1}), "2026_12_DEN_PIT": td_box({"new": 0})})
        self.assertEqual((self.period(block, "before")["n"], self.period(block, "before")["scored"]), (1, 1))
        self.assertEqual((self.period(block, "since")["n"], self.period(block, "since")["scored"]), (1, 0))
        self.assertEqual(block["noticed_utc"], "2026-11-27T12:00:00+00:00")

    def test_the_margin_says_how_far_luck_alone_could_move_the_gap(self):
        rows = [td_row(f"p{number}", "DK", 120, 0.40) for number in range(40)]
        box = td_box({f"p{number}": int(number < 20) for number in range(40)})  # 20 of 40 scored: 50% against 40%
        since = self.period(self.block(rows, {TD_GAME["game_id"]: box}), "since")
        self.assertEqual((since["n"], since["scored"], since["book"]), (40, 20, 0.4))
        self.assertAlmostEqual(since["margin"], 1.96 * math.sqrt(0.25 * 40 / 39 / 40), places=4)
        one = self.period(self.block(rows[:1], {TD_GAME["game_id"]: box}), "since")
        self.assertIsNone(one["margin"])  # one player says nothing about luck

    def test_an_empty_log_gives_empty_periods_and_a_missing_one_keeps_the_last_numbers(self):
        block = grade.td_favourites(pd.DataFrame(), {})
        self.assertEqual([(period["n"], period["book"], period["margin"]) for period in block["periods"]], [(0, None, None)] * 2)
        with tempfile.TemporaryDirectory() as folder:
            record = Path(folder) / "record.json"
            with mock.patch.object(grade, "RECORD_FILE", record):
                self.assertIsNone(grade.kept_favourites())
                record.write_text(json.dumps({"td_favourites": {"periods": [{"key": "since", "n": 31, "scored": 9, "book": 0.39}]}}), encoding="utf-8")
                self.assertEqual(grade.kept_favourites()["periods"][0]["n"], 31)
                self.assertIn("9 of 31 scored (29.0%) against the book's 39.0%", grade.favourites_text(grade.kept_favourites()))
        self.assertEqual(grade.favourites_text(None), "")
        self.assertIn("none graded yet", grade.favourites_text(block))

    def test_the_td_log_is_read_from_the_private_folder(self):
        self.assertEqual(grade.TD_LOG, common.PRIVATE_LOGS / "td_log.csv")
        self.assertEqual(grade.TD_LOG, board.TD_LOG)


class MainTests(unittest.TestCase):
    """grade.main() on files in a temporary folder: a night with the private repository checked out, then a night
    when its checkout failed and the board step left a folder of its own making in its place."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.logs, self.private, docs = self.root / "logs", self.root / "private_logs", self.root / "docs"
        for folder in (self.logs, docs, self.private / ".git"):
            folder.mkdir(parents=True)
        paths = {"PICKS_LOG": self.logs / "picks_log.csv", "SKIPS_LOG": self.logs / "skips_log.csv", "SLATE_LOG": self.logs / "slate_log.csv",
                 "SHADOW_LOG": self.logs / "shadow_log.csv", "TICKETS_LOG": self.logs / "tickets_log.csv", "GRADED_FILE": self.logs / "graded.csv",
                 "SHADOW_GRADED_FILE": self.logs / "shadow_graded.csv", "TICKETS_GRADED_FILE": self.logs / "tickets_graded.csv",
                 "RECORD_FILE": docs / "record.json", "TD_LOG": self.private / "td_log.csv", "CLOSING_LOG": self.private / "closing_log.csv",
                 "CLOSING_GRADED_FILE": self.private / "closing_graded.csv", "PRIVATE_CHECKOUT": self.private / ".git"}
        self.record = paths["RECORD_FILE"]
        patches = [mock.patch.object(grade, name, path) for name, path in paths.items()]
        patches += [mock.patch.object(grade, "box_scores", return_value=boxes()),
                    mock.patch.object(grade.nfl, "run_info", return_value={"current_season": 2026}),
                    mock.patch.object(grade.nfl, "load", return_value=pd.DataFrame({"game_id": ["2026_12_CHI_DET"]})),
                    mock.patch.object(sys, "argv", ["grade.py", "--quiet"])]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.legs = [leg_row(RUNS[0]), leg_row(RUNS[2]), leg_row(RUNS[2], player="Late", player_id="00-0000005")]
        frame([skip_row(RUNS[2])]).to_csv(self.logs / "skips_log.csv", index=False)
        frame([slate_row(run) for run in RUNS]).to_csv(self.logs / "slate_log.csv", index=False)
        self.record.write_text(json.dumps({"td_favourites": {"periods": [{"key": "since", "n": 31, "scored": 9, "book": 0.39}]}}), encoding="utf-8")

    def night(self, legs: list[dict]) -> tuple[str, dict]:
        """One nightly grading run on these legs: what it printed and the record it left."""
        frame(legs).to_csv(self.logs / "picks_log.csv", index=False)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            self.assertEqual(grade.main(), 0)
        return said.getvalue(), json.loads(self.record.read_text(encoding="utf-8"))

    def test_the_record_dates_the_overs_hold_and_the_run_log_says_it(self):
        said, record = self.night(self.legs)  # Monangai's A tier over lost on a November board; "Late" did not play
        self.assertEqual(record["overs_hold"]["from_utc"], grade.OVERS_HELD_UTC)
        rows = {row["key"]: (row["n"], row["w"], row["l"], row["voids"]) for row in record["overs_hold"]["rows"]}
        self.assertEqual(rows, {"a_before": (1, 0, 1, 1), "a_before_overs": (1, 0, 1, 1), "a_before_rest": (0, 0, 0, 0),
                                "a_since": (0, 0, 0, 0), "overs_since": (0, 0, 0, 0)})
        self.assertIn(" | A tier before every over went on hold 0-1 (its overs 0-1), since 0-0; overs on hold since 0-0", said)
        again, same = self.night(self.legs)
        self.assertIn("record unchanged", again)  # the block is part of the record, so a night with nothing new rewrites nothing
        self.assertEqual(same, record)

    def test_the_record_dates_the_td_blend_and_the_run_log_says_it(self):
        scored = leg_row(RUNS[2], market="anytime TD", side="yes", line=None, price=150)  # Monangai on a November board, before any blend
        said, record = self.night(self.legs + [scored])
        self.assertEqual((record["td_blend"]["from_utc"], record["td_blend"]["title"]), (grade.TD_BLEND_UTC, grade.TD_BLEND_TITLE))
        rows = {row["key"]: (row["n"], row["w"], row["l"], row["voids"]) for row in record["td_blend"]["rows"]}
        self.assertEqual(rows, {"td_25": (0, 0, 0, 0), "td_25_a": (0, 0, 0, 0), "td_50": (0, 0, 0, 0), "td_50_a": (0, 0, 0, 0), "td_none": (1, 1, 0, 0)})
        self.assertIn(" | TD legs at the 25% blend 0-0 (A tier 0-0), at 50% 0-0 (A tier 0-0)", said)
        self.assertEqual(list(record)[-4:], ["overs_hold", "td_blend", "legs", "skips"])  # written beside the other dated change
        again, same = self.night(self.legs + [scored])
        self.assertIn("record unchanged", again)
        self.assertEqual(same, record)

    def test_a_night_without_the_private_logs_keeps_the_closing_line_and_writes_nothing_private(self):
        frame([close_row(RUNS[2], line=9.5), close_row(RUNS[2], player_id="00-0000005")]).to_csv(self.private / "closing_log.csv", index=False)
        said, first = self.night(self.legs)
        self.assertIn("closing line: toward the model on 1 of the 1 legs that moved (100%), 0 did not move", said)
        self.assertNotIn("::warning::", said)
        self.assertEqual([row["move"] for row in first["closing"]["legs"]], ["toward", "new"])
        self.assertEqual([leg["move"] for leg in first["legs"]], ["toward", "new"])
        kept = pd.read_csv(self.private / "closing_graded.csv")
        self.assertEqual((kept["close_line"].tolist(), kept["close_price"].tolist()), ([9.5, 8.5], [-118, -118]))
        public = "".join(path.read_text(encoding="utf-8") for path in (self.logs / "graded.csv", self.logs / "shadow_graded.csv", self.record))
        self.assertNotIn("close_", public)
        self.assertNotIn("-118", public)  # the closing prices went to the private folder and nowhere else
        self.assertEqual(first["td_favourites"]["periods"][0]["n"], 31)  # no TD log in the folder: the line keeps its last numbers

        # The next night the checkout fails. The board step still writes this run's rows, into a folder it makes itself.
        shutil.rmtree(self.private)
        self.private.mkdir()
        frame([close_row(AFTER, price=-300)]).to_csv(self.private / "closing_log.csv", index=False)
        frame([td_row("Scorer", "DK", 150, 0.38)]).to_csv(self.private / "td_log.csv", index=False)
        again = self.legs + [leg_row(RUNS[0], player="First Time", player_id="00-0000006"), leg_row(RUNS[2], player="First Time", player_id="00-0000006")]
        said, second = self.night(again)
        self.assertIn("::warning::The private closing log could not be read", said)
        self.assertIn("closing line: toward the model on 1 of the 1 legs that moved (100%), 0 did not move", said)  # the card's numbers stand
        self.assertEqual([row["move"] for row in second["closing"]["legs"]], [None, "toward", "new"])  # the leg graded tonight has none yet
        self.assertEqual([(leg["player"], leg["move"]) for leg in second["legs"]], [("First Time", None), ("Kyle Monangai", "toward"), ("Late", "new")])
        self.assertEqual(second["td_favourites"], first["td_favourites"])  # one run's TD prices are not the TD log either
        self.assertFalse((self.private / "closing_graded.csv").exists())  # nothing is written into a folder that is not the repository
        graded = pd.read_csv(self.logs / "graded.csv")
        self.assertEqual(graded[graded["kind"] == "leg"].set_index("player")["move"].dropna().to_dict(), {"Kyle Monangai": "toward", "Late": "new"})

        # The night after, the checkout works again: the log is read and the file of closing prices is written again.
        (self.private / ".git").mkdir()
        frame([close_row(RUNS[2], line=9.5), close_row(RUNS[2], player_id="00-0000005"),
               close_row(RUNS[2], player_id="00-0000006", line=7.5)]).to_csv(self.private / "closing_log.csv", index=False)
        said, third = self.night(again)
        self.assertNotIn("::warning::", said)
        self.assertEqual([(leg["player"], leg["move"]) for leg in third["legs"]], [("First Time", "against"), ("Kyle Monangai", "toward"), ("Late", "new")])
        self.assertEqual(len(pd.read_csv(self.private / "closing_graded.csv")), 3)


if __name__ == "__main__":
    unittest.main()
