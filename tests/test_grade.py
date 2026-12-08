"""Unit tests for the grader, grade.py. No files and no network: made-up logs and box scores.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import json
import math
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
            self.assertEqual(list(pd.read_csv(folder / "graded.csv").columns), grade.GRADED_FIELDS)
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


if __name__ == "__main__":
    unittest.main()
