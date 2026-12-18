"""Unit tests for grade_reads.py, the grader for a pasted list of picks. No files of the project's and no network:
a made-up schedule, box scores and graded record.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import grade  # noqa: E402
import grade_reads as reads  # noqa: E402

SEASON = 2026
MONANGAI, ST_BROWN, SWIFT, SMYTHE, LAPORTA, RAYMOND, SANDERS = (f"00-00400{n:02d}" for n in range(1, 8))
ALLEN_BUF, ALLEN_JAX, BROWN, CHASE, MASON, MCCAFFREY, CORUM, COOK = (f"00-00401{n:02d}" for n in range(1, 9))


def games() -> pd.DataFrame:
    rows = [("2026_12_CHI_DET", 12, "2026-11-26", "CHI", "DET", 39, 35),
            ("2026_12_JAX_BUF", 12, "2026-11-29", "JAX", "BUF", 17, 24),
            ("2026_13_CIN_CLE", 13, "2026-12-06", "CIN", "CLE", 27, 20),
            ("2026_14_MIN_NE", 14, "2026-12-13", "MIN", "NE", 20, 17),  # final and stats in, snap counts not yet
            ("2026_15_SF_LAC", 15, "2026-12-17", "SF", "LAC", None, None),  # not played
            ("2026_18_CLE_CIN", 18, "2027-01-10", "CLE", "CIN", None, None)]  # the same two teams again, the other way round
    return pd.DataFrame([{"game_id": game_id, "season": SEASON, "week": week, "gameday": day, "away_team": away, "home_team": home,
                          "away_score": away_score, "home_score": home_score, "spread_line": -1.5, "total_line": 45.5}
                         for game_id, week, day, away, home, away_score, home_score in rows])


def stat(game_id: str, player_id: str, name: str, team: str, **numbers) -> dict:
    return {"game_id": game_id, "player_id": player_id, "player_display_name": name, "team": team,
            **{column: 0 for column in grade.STAT_COLUMNS[2:]}, **numbers}


def stats() -> pd.DataFrame:
    return pd.DataFrame([
        stat("2026_12_CHI_DET", MONANGAI, "Kyle Monangai", "CHI", carries=8, rushing_yards=15, rushing_tds=2, receptions=1, receiving_yards=14),
        stat("2026_12_CHI_DET", ST_BROWN, "Amon-Ra St. Brown", "DET", receptions=9, receiving_yards=146),
        stat("2026_12_CHI_DET", SWIFT, "D'Andre Swift", "CHI", carries=15, rushing_yards=70, rushing_tds=1),
        stat("2026_12_CHI_DET", RAYMOND, "Kalif Raymond", "DET", special_teams_tds=1),  # a punt return
        stat("2026_12_JAX_BUF", ALLEN_BUF, "Josh Allen", "BUF", carries=6, rushing_yards=31, rushing_tds=1),
        stat("2026_12_JAX_BUF", COOK, "James Cook", "BUF", carries=20, rushing_yards=95),
        stat("2026_13_CIN_CLE", BROWN, "Chase Brown", "CIN", carries=14, rushing_yards=26, receptions=3, receiving_yards=20),
        stat("2026_13_CIN_CLE", CHASE, "Ja'Marr Chase", "CIN", receptions=7, receiving_yards=100),
        stat("2026_14_MIN_NE", MASON, "Jordan Mason", "MIN", carries=12, rushing_yards=41),
    ])


def snaps() -> pd.DataFrame:
    rows = [("2026_12_CHI_DET", "Kyle Monangai", "MonaKy00", "CHI", 40, 0), ("2026_12_CHI_DET", "Amon-Ra St. Brown", "StxxAm00", "DET", 60, 0),
            ("2026_12_CHI_DET", "D'Andre Swift", "SwifDA00", "CHI", 35, 0), ("2026_12_CHI_DET", "Kalif Raymond", "RaymKa00", "DET", 0, 8),
            ("2026_12_CHI_DET", "Durham Smythe", "SmytDu00", "CHI", 22, 4),  # played, and no stat line
            ("2026_12_CHI_DET", "Sam LaPorta", "LaPoSa00", "DET", 0, 0),  # dressed and never took the field
            ("2026_12_JAX_BUF", "Josh Allen", "AlleJo02", "BUF", 61, 0), ("2026_12_JAX_BUF", "James Cook", "CookJa01", "BUF", 40, 0),
            ("2026_13_CIN_CLE", "Chase Brown", "BrowCh00", "CIN", 44, 0), ("2026_13_CIN_CLE", "Ja'Marr Chase", "ChasJa00", "CIN", 58, 0)]
    return pd.DataFrame([{"game_id": game_id, "player": player, "pfr_player_id": pfr, "team": team, "offense_snaps": offense, "st_snaps": special}
                         for game_id, player, pfr, team, offense, special in rows])


def players() -> pd.DataFrame:
    rows = [(MONANGAI, "Kyle Monangai", "CHI", "MonaKy00", 2026), (ST_BROWN, "Amon-Ra St. Brown", "DET", "StxxAm00", 2026),
            (SWIFT, "D'Andre Swift", "CHI", "SwifDA00", 2026), (SMYTHE, "Durham Smythe", "CHI", "SmytDu00", 2026),
            (LAPORTA, "Sam LaPorta", "DET", "LaPoSa00", 2026), (RAYMOND, "Kalif Raymond", "DET", "RaymKa00", 2026),
            (SANDERS, "Barry Sanders", "DET", "SandBa00", 1998),  # his last team is still Detroit in the table
            (ALLEN_BUF, "Josh Allen", "BUF", "AlleJo02", 2026), (ALLEN_JAX, "Josh Allen", "JAX", "AlleJo03", 2026),
            (BROWN, "Chase Brown", "CIN", "BrowCh00", 2026), (CHASE, "Ja'Marr Chase", "CIN", "ChasJa00", 2026),
            (MASON, "Jordan Mason", "MIN", "MasoJo00", 2026), (MCCAFFREY, "Christian McCaffrey", "SF", "McCaCh01", 2026),
            (CORUM, "Blake Corum", "LA", "CoruBl00", 2026), (COOK, "James Cook", "BUF", "CookJa01", 2026)]
    return pd.DataFrame([{"gsis_id": gsis, "display_name": name, "latest_team": team, "pfr_id": pfr, "last_season": last}
                         for gsis, name, team, pfr, last in rows])


def run(text: str, week: int | None = None) -> tuple[pd.DataFrame, list[dict]]:
    return reads.grade_reads(text, games(), stats(), snaps(), players(), week)


def one(text: str, week: int | None = None) -> dict:
    """The one pick a one-line list grades to."""
    picks, problems = run(text, week)
    assert not problems, problems
    assert len(picks) == 1, picks
    return picks.iloc[0].to_dict()


def why(text: str, week: int | None = None) -> str:
    """Why a one-line list was not read."""
    picks, problems = run(text, week)
    assert not len(picks) and len(problems) == 1, (picks, problems)
    return problems[0]["why"]


def model_row(game_id: str, week: int, player_id: str, key: str, side: str, tier: str | None, result: str, price: int, kind: str = "leg",
              final: bool = True) -> dict:
    return {"game_id": game_id, "week": week, "kickoff_utc": f"2026-12-{week:02d}T18:00+00:00", "kind": kind, "on_final_board": final,
            "player_id": player_id, "market_key": key, "side": side, "tier": tier, "price": price, "result": result,
            "profit": grade.profit_of(result, price)}


def model() -> pd.DataFrame:
    """A made-up logs/graded.csv: the last boards for CHI@DET and CIN@CLE, and one more game in week 13."""
    return pd.DataFrame([
        model_row("2026_12_CHI_DET", 12, MONANGAI, "player_rush_attempts", "over", "A", "loss", -112),
        model_row("2026_12_CHI_DET", 12, ST_BROWN, "player_reception_yds", "over", "A", "win", -110),
        model_row("2026_12_CHI_DET", 12, SWIFT, "player_rush_yds", "under", "B", "loss", -115),
        model_row("2026_12_CHI_DET", 12, ST_BROWN, "player_anytime_td", "yes", None, "loss", -145, kind="skip"),
        model_row("2026_12_CHI_DET", 12, RAYMOND, "player_receptions", "over", "A", "win", 120, final=False),  # off the board by kickoff
        model_row("2026_13_CIN_CLE", 13, CHASE, "player_receptions", "under", "B", "push", -105),
        model_row("2026_13_KC_LA", 13, CORUM, "player_rush_attempts", "over", "A", "win", -130),
    ])


LIST = """\
Week 12
Kyle Monangai, rush attempts, over, 8.5, -112, CHI@DET
Kyle Monangai, anytime TD, yes, , +150, CHI@DET
Amon-Ra St. Brown, receiving yards, over, 99.5, -110, CHI@DET
D'Andre Swift, rush yards, over, 60.5, -110, CHI@DET
Durham Smythe, receptions, under, 1.5, -150, CHI@DET
Sam LaPorta, receptions, over, 4.5, -120, CHI@DET
Week 13
Ja'Marr Chase, receptions, over, 7, +100, CIN@CLE
Chase Brown, rush yards, under, 40.5, -110, CIN@CLE
"""


class ReadingTests(unittest.TestCase):
    def test_a_pick_is_six_parts_in_the_order_the_board_lists_them(self):
        pick = reads.read_pick(["Bijan Robinson", "rush attempts", "under", "18.5", "-115", "ATL@NO"], SEASON)
        self.assertEqual(pick, {"player": "Bijan Robinson", "market_key": "player_rush_attempts", "market": "rush attempts", "side": "under",
                                "line": 18.5, "price": -115.0, "teams": ("ATL", "NO"), "away_first": True, "week": None, "day": None})

    def test_commas_tabs_semicolons_and_the_bars_of_a_table_all_split_a_line(self):
        parts = ["Bijan Robinson", "rush attempts", "under", "18.5", "-115", "ATL@NO"]
        for line in ("Bijan Robinson, rush attempts, under, 18.5, -115, ATL@NO", "Bijan Robinson\trush attempts\tunder\t18.5\t-115\tATL@NO",
                     "Bijan Robinson; rush attempts; under; 18.5; -115; ATL@NO", "| Bijan Robinson | rush attempts | under | 18.5 | -115 | ATL@NO |"):
            with self.subTest(line=line):
                self.assertEqual(reads.split_parts(line), parts)
        self.assertEqual(reads.split_parts("A\tB\tC\tD\tE\tF\t\t"), list("ABCDEF"))  # a spreadsheet's empty cells after the last part

    def test_a_suffix_after_a_comma_stays_with_the_name(self):
        self.assertEqual(reads.split_parts("Marvin Harrison, Jr., receptions, over, 4.5, -110, ARI@SEA")[:2], ["Marvin Harrison Jr.", "receptions"])

    def test_bullets_numbers_notes_and_table_rules_are_set_aside(self):
        text = ("# my Thursday read\n\n- Kyle Monangai, rush attempts, over, 8.5, -112, CHI@DET   # liked the matchup\n"
                "2) **Kyle Monangai**, anytime TD, yes, , +150, CHI@DET\n|---|---|---|---|---|---|\n"
                "\u2022 [x] Amon-Ra St. Brown, receiving yards, over, 99.5, -110, CHI@DET\n")
        entries = reads.read_lines(text)
        self.assertEqual([entry["n"] for entry in entries], [3, 4, 6])  # the row of the list each pick came from
        self.assertEqual([entry["parts"][0] for entry in entries], ["Kyle Monangai", "Kyle Monangai", "Amon-Ra St. Brown"])
        self.assertEqual(entries[0]["parts"][5], "CHI@DET")  # the note after the # is gone
        self.assertEqual(entries[0]["text"], "Kyle Monangai, rush attempts, over, 8.5, -112, CHI@DET")

    def test_a_week_heading_sets_the_week_for_the_picks_under_it(self):
        text = "a, b, c, d, e, f\nWeek 12\na, b, c, d, e, f\n## Week 13 (Thursday 6:40 AM read)\na, b, c, d, e, f\n**wk 14:**\na, b, c, d, e, f\n"
        self.assertEqual([entry["week"] for entry in reads.read_lines(text)], [None, 12, 13, 14])
        self.assertEqual([entry["week"] for entry in reads.read_lines(text, week=9)], [9, 12, 13, 14])  # --week, until a heading says otherwise

    def test_a_line_that_only_starts_like_a_week_heading_is_not_one(self):
        for line in ("Week 12, Week 13 reads", "Week 12/13", "Week 12, b, c, d, e, f"):
            with self.subTest(line=line):
                entries = reads.read_lines(f"{line}\na, b, c, d, e, f\n", week=5)
                self.assertEqual(entries[-1]["week"], 5)  # the week was not changed by it
                self.assertEqual(len(entries), 2)  # and it is kept, to be listed as not read

    def test_the_heading_line_is_skipped_and_one_in_another_order_is_said(self):
        self.assertEqual(reads.read_lines("player, market, side, line, price, game\n"), [])
        self.assertEqual(reads.read_lines("| Name | Prop | Pick | Line | Odds | Matchup |\n"), [])  # other words for the same six
        entries = reads.read_lines("player, market, line, side, price, game\n")
        self.assertIn("another order", entries[0]["why"])
        self.assertIn("player, market, side, line, price, game", entries[0]["why"])

    def test_what_notes_carry_becomes_the_plain_character(self):
        text = "Ja\u2019Marr Chase,\u00a0receptions, over, 7, \u2212105, CIN\u2013CLE wk 13\n"
        self.assertEqual(reads.read_lines(text)[0]["parts"], ["Ja'Marr Chase", "receptions", "over", "7", "-105", "CIN-CLE wk 13"])
        self.assertEqual(one(text)["price"], -105.0)
        pasted = "Kyle Monangai, anytime TD, +150, CHI@DET\x1a\r\n"  # Ctrl+Z pressed at the end of the last pick, before Enter
        self.assertEqual(reads.read_lines(pasted)[0]["text"], "Kyle Monangai, anytime TD, +150, CHI@DET")

    def test_text_is_read_whichever_way_it_was_saved(self):
        text = "Ja\u2019Marr Chase, receptions"
        self.assertEqual(reads.decode(text.encode("utf-8")), text)
        self.assertEqual(reads.decode(text.encode("utf-8-sig")), text)  # Notepad's UTF-8 with its mark
        self.assertEqual(reads.decode(text.encode("utf-16")), text)  # Notepad's "Unicode"
        self.assertEqual(reads.decode(text.encode("cp1252")), text)  # an older Windows file

    def test_the_market_by_the_boards_name_a_books_or_the_key(self):
        cases = {"rush attempts": "player_rush_attempts", "Rushing Attempts": "player_rush_attempts", "carries": "player_rush_attempts",
                 "Rush Yds": "player_rush_yds", "rushing yards": "player_rush_yds", "player_rush_yds": "player_rush_yds",
                 "Receptions": "player_receptions", "Total Receptions": "player_receptions", "catches": "player_receptions",
                 "receiving yards": "player_reception_yds", "Rec. Yds": "player_reception_yds", "player_reception_yds": "player_reception_yds",
                 "receiving yards (alt line)": "player_reception_yds", "anytime TD": "player_anytime_td", "Any Time Touchdown": "player_anytime_td",
                 "TD": "player_anytime_td", "Anytime Touchdown Scorer": "player_anytime_td", "Anytime TD Scorer": "player_anytime_td",
                 "To Score a Touchdown": "player_anytime_td"}
        for text, key in cases.items():
            with self.subTest(market=text):
                self.assertEqual(reads.market_of(text), key)
        self.assertEqual(set(reads.MARKET_WORDS), set(grade.STAT_OF))  # the board's five markets, and no other
        for text in ("passing yards", "longest reception", "rush + rec yards", "first TD", "First Touchdown Scorer", "2+ touchdowns", ""):
            with self.subTest(market=text), self.assertRaises(reads.ReadError) as said:
                reads.market_of(text)
            self.assertIn("not one of the board's five", str(said.exception))

    def test_the_side(self):
        self.assertEqual([reads.side_of(word, "player_rush_yds") for word in ("over", "Over", "o", "UNDER", "u")], ["over", "over", "over", "under", "under"])
        self.assertEqual([reads.side_of(word, reads.TD) for word in ("yes", "Y", "", "over", "anytime")], ["yes"] * 5)
        for word, key, part in (("yes", "player_rush_yds", "not over or under"), ("sideways", "player_receptions", "not over or under"),
                                ("no", reads.TD, 'no "no" side'), ("under", reads.TD, 'no "no" side'), ("maybe", reads.TD, "is not yes")):
            with self.subTest(side=word), self.assertRaises(reads.ReadError) as said:
                reads.side_of(word, key)
            self.assertIn(part, str(said.exception))

    def test_the_line(self):
        self.assertEqual(reads.line_of("18.5", "player_rush_attempts"), 18.5)
        self.assertEqual(reads.line_of("7", "player_receptions"), 7.0)
        self.assertEqual([reads.line_of(word, reads.TD) for word in ("", "-", "0.5", "n/a")], [None] * 4)  # a touchdown has none
        for word, key, part in (("abc", "player_rush_yds", "not a number"), ("", "player_rush_yds", "not a number"), ("nan", "player_rush_yds", "not a number"),
                                ("inf", "player_rush_yds", "not a number"), ("-115", "player_rush_yds", "below zero"), ("1.5", reads.TD, "has no line")):
            with self.subTest(line=word), self.assertRaises(reads.ReadError) as said:
                reads.line_of(word, key)
            self.assertIn(part, str(said.exception))

    def test_the_price_is_american_odds(self):
        self.assertEqual([reads.price_of(word) for word in ("-115", "+105", "105", "even", "EV", "-110.0", "+ 250", "-100")],
                         [-115.0, 105.0, 105.0, 100.0, 100.0, -110.0, 250.0, -100.0])
        for word in ("1.91", "-99", "", "abc", "11/10", "-115 DK"):
            with self.subTest(price=word), self.assertRaises(reads.ReadError) as said:
                reads.price_of(word)
            self.assertIn("not American odds", str(said.exception))

    def test_a_character_lost_on_the_way_in_is_said_and_never_read_as_a_sign(self):
        with self.assertRaises(reads.ReadError) as said:
            reads.price_of("?110")  # PowerShell's pipe can turn a real minus sign into this
        self.assertIn("lost on the way in", str(said.exception))
        self.assertIn("lost on the way in", why("Kyle Monangai, rush attempts, over, 8.5, ?112, CHI@DET"))

    def test_a_row_not_read_with_a_lost_character_in_it_says_so(self):
        lost = "a ? stands for a character lost on the way in"
        self.assertIn(lost, why("Chase Brown, rush yards, under, 40.5, -110, CIN?CLE wk 13\n"))  # the long dash between the teams
        self.assertIn("the closest there: Amon-Ra St. Brown", why("Amon?Ra St. Brown, receptions, over, 6.5, -120, CHI@DET\n"))
        self.assertIn(lost, why("Amon?Ra St. Brown, receptions, over, 6.5, -120, CHI@DET\n"))
        self.assertEqual(why("D?Andre Swift, rush yards, over, 60.5, ?110, CHI@DET\n").count(lost), 1)  # said once
        self.assertNotIn(lost, why("Swift over, or the under?\n"))  # a question mark that ends a note is only that
        self.assertNotIn(lost, why("Kyle Monangai, passing yards, over, 8.5, -112, CHI@DET\n"))
        apostrophe = one("D?Andre Swift, rush yards, over, 60.5, -110, CHI@DET\n")  # a name is matched without its apostrophe
        self.assertEqual((apostrophe["player"], apostrophe["result"]), ("D'Andre Swift", "win"))

    def test_a_touchdown_can_leave_out_the_line_or_the_side_too(self):
        want = {"side": "yes", "line": None, "price": 150.0, "teams": ("CHI", "DET")}
        for parts in (["Kyle Monangai", "anytime TD", "yes", "", "+150", "CHI@DET"], ["Kyle Monangai", "anytime TD", "yes", "+150", "CHI@DET"],
                      ["Kyle Monangai", "TD", "+150", "CHI@DET"], ["Kyle Monangai", "anytime TD", "", "+150", "CHI@DET"]):
            with self.subTest(parts=parts):
                pick = reads.read_pick(parts, SEASON)
                self.assertEqual({key: pick[key] for key in want}, want)

    def test_side_and_line_written_as_one_part(self):
        for part, side, line in (("under 18.5", "under", 18.5), ("O60.5", "over", 60.5), ("u 7", "under", 7.0)):
            with self.subTest(part=part):
                pick = reads.read_pick(["Bijan Robinson", "rush attempts", part, "-115", "ATL@NO"], SEASON)
                self.assertEqual((pick["side"], pick["line"], pick["price"]), (side, line, -115.0))

    def test_too_few_parts_or_an_empty_name_is_said(self):
        for parts, part in ((["just a note"], "1 part, not the six"), (["a", "rush yards", "over"], "3 parts, not the six"),
                            (["Bijan Robinson", "rush yards", "over", "60.5", "ATL@NO"], "5 parts, not the six"),
                            (["", "rush yards", "over", "60.5", "-110", "ATL@NO"], "no player is named")):
            with self.subTest(parts=parts), self.assertRaises(reads.ReadError) as said:
                reads.read_pick(parts, SEASON)
            self.assertIn(part, str(said.exception))


class GameTests(unittest.TestCase):
    def test_a_team_by_abbreviation_name_nickname_or_a_city_only_one_team_has(self):
        cases = {"MIN": "MIN", "min": "MIN", "Minnesota Vikings": "MIN", "Vikings": "MIN", "the Vikings": "MIN", "Minnesota": "MIN",
                 "LA": "LA", "LAR": "LA", "Rams": "LA", "LA Rams": "LA", "LAC": "LAC", "Chargers": "LAC", "49ers": "SF", "Niners": "SF",
                 "NYG": "NYG", "NY Giants": "NYG", "New York Jets": "NYJ", "WSH": "WAS", "JAC": "JAX", "Green Bay": "GB", "KC": "KC"}
        for text, team in cases.items():
            with self.subTest(team=text):
                self.assertEqual(reads.team_of(text), team)
        for text in ("New York", "Los Angeles", "NY", "XYZ", "Minnesota Patriots", ""):  # two teams share the city, or no team at all
            with self.subTest(team=text):
                self.assertIsNone(reads.team_of(text))
        self.assertEqual(set(reads.TEAM_WORDS.values()), set(reads.TEAM_ABBR.values()))  # all 32, and nothing else

    def test_an_at_sign_says_which_team_is_away_and_the_others_only_who_plays(self):
        for text, teams, away_first in (("MIN@NE", ("MIN", "NE"), True), ("MIN @ NE", ("MIN", "NE"), True), ("Vikings at Patriots", ("MIN", "NE"), True),
                                        ("MIN vs NE", ("MIN", "NE"), False), ("MIN vs. NE", ("MIN", "NE"), False), ("NE v MIN", ("NE", "MIN"), False),
                                        ("MIN-NE", ("MIN", "NE"), False), ("MIN/NE", ("MIN", "NE"), False), ("MIN NE", ("MIN", "NE"), False),
                                        ("New England Minnesota", ("NE", "MIN"), False), ("Green Bay at Tampa Bay", ("GB", "TB"), True)):
            with self.subTest(game=text):
                game = reads.game_of(text, SEASON)
                self.assertEqual((game["teams"], game["away_first"], game["week"], game["day"]), (teams, away_first, None, None))

    def test_the_week_or_the_date_can_follow_the_teams(self):
        for text, week, day in (("MIN@NE week 14", 14, None), ("MIN@NE wk14", 14, None), ("MIN@NE (W14)", 14, None), ("Week 14: MIN@NE", 14, None),
                                ("MIN@NE week #14", 14, None), ("MIN@NE 12/13", None, "2026-12-13"), ("MIN@NE 12/13/26", None, "2026-12-13"),
                                ("MIN@NE 2026-12-13", None, "2026-12-13"), ("MIN@NE, Dec 13", None, "2026-12-13"),
                                ("MIN@NE December 13th, 2026", None, "2026-12-13"), ("CLE@CIN 1/10", None, "2027-01-10"),  # January is next year
                                ("MIN-NE 2026-12-13 wk 14", 14, "2026-12-13")):
            with self.subTest(game=text):
                game = reads.game_of(text, SEASON)
                self.assertEqual((game["teams"][0] in ("MIN", "CLE"), game["week"], game["day"]), (True, week, day))

    def test_a_game_that_does_not_name_two_teams_is_said(self):
        for text, part in (("MIN@", "does not name two teams"), ("MIN", "does not name two teams"), ("MIN@NE@GB", "does not name two teams"),
                           ("MIN@XYZ", 'no team is read from "xyz"'), ("MIN@MIN", "names MIN twice"), ("MIN@NE lean", 'no team is read from "ne lean"'),
                           ("MIN@NE 13/45", "no date 13/45"), ("", "does not name two teams")):
            with self.subTest(game=text), self.assertRaises(reads.ReadError) as said:
                reads.game_of(text, SEASON)
            self.assertIn(part, str(said.exception))

    def find(self, text: str, week: int | None = None) -> str:
        return reads.find_game(games(), reads.game_of(text, SEASON), week)["game_id"]

    def test_two_teams_that_meet_once_need_nothing_more(self):
        self.assertEqual(self.find("CHI@DET"), "2026_12_CHI_DET")
        self.assertEqual(self.find("DET vs CHI"), "2026_12_CHI_DET")
        self.assertEqual(self.find("DET@CHI"), "2026_12_CHI_DET")  # written the wrong way round: there is only the one game

    def test_two_teams_that_meet_twice_need_the_at_sign_the_week_or_the_date(self):
        self.assertEqual(self.find("CIN@CLE"), "2026_13_CIN_CLE")  # the @ says who is away
        self.assertEqual(self.find("CLE@CIN"), "2026_18_CLE_CIN")
        self.assertEqual(self.find("CIN vs CLE week 18"), "2026_18_CLE_CIN")
        self.assertEqual(self.find("CLE-CIN 12/6"), "2026_13_CIN_CLE")
        self.assertEqual(self.find("CIN vs CLE", week=13), "2026_13_CIN_CLE")  # the week set above the pick
        self.assertEqual(self.find("CIN@CLE week 18", week=13), "2026_18_CLE_CIN")  # the pick's own week first
        self.assertEqual(self.find("CIN@CLE 1/10", week=13), "2026_18_CLE_CIN")  # and its own date
        with self.assertRaises(reads.ReadError) as said:
            self.find("CIN vs CLE")
        self.assertEqual(str(said.exception), "CIN and CLE meet in week 13 (CIN@CLE, 2026-12-06) and week 18 (CLE@CIN, 2027-01-10): "
                                              "add the week or the date")

    def test_a_week_or_date_the_teams_do_not_meet_in_is_never_swapped_for_another(self):
        for text, week, part in (("CHI@DET week 13", None, "do not meet in week 13: they meet in week 12 (CHI@DET, 2026-11-26)"),
                                 ("CHI@DET", 13, "do not meet in week 13"),  # the week set above it does not fit either
                                 ("CHI@DET 11/27", None, "do not meet on 2026-11-27"), ("CHI@DET week 12 11/27", None, "do not meet in week 12 on 2026-11-27"),
                                 ("CHI@NE", None, "CHI and NE do not play each other this season")):
            with self.subTest(game=text), self.assertRaises(reads.ReadError) as said:
                self.find(text, week)
            self.assertIn(part, str(said.exception))


class PlayerTests(unittest.TestCase):
    def test_a_name_matches_whatever_its_capitals_dots_and_suffix(self):
        for name in ("Amon-Ra St. Brown", "amon ra st brown", "AMON-RA ST BROWN", "Amon-Ra St. Brown Jr."):
            with self.subTest(name=name):
                pick = one(f"{name}, receptions, over, 6.5, -110, CHI@DET")
                self.assertEqual((pick["player_id"], pick["player"], pick["team"]), (ST_BROWN, "Amon-Ra St. Brown", "DET"))

    def test_a_player_is_found_by_his_stat_line_his_snaps_or_his_team(self):
        self.assertEqual(one("Kyle Monangai, receptions, over, 0.5, -110, CHI@DET")["player_id"], MONANGAI)  # a stat line
        self.assertEqual(one("Durham Smythe, receptions, over, 0.5, -110, CHI@DET")["player_id"], SMYTHE)  # snaps and no stat line
        self.assertEqual(one("Christian McCaffrey, rush yards, over, 80.5, -110, SF@LAC")["player_id"], MCCAFFREY)  # only on the team

    def test_a_near_miss_is_offered_and_never_taken(self):
        self.assertEqual(why("Kyle Monangay, rush attempts, over, 8.5, -112, CHI@DET"),
                         'no player in CHI@DET is named "Kyle Monangay"; the closest there: Kyle Monangai')
        self.assertEqual(why("Zzyzx Qwerty, rush attempts, over, 8.5, -112, CHI@DET"), 'no player in CHI@DET is named "Zzyzx Qwerty"')

    def test_a_player_of_another_team_is_said_to_be_in_the_wrong_game(self):
        self.assertEqual(why("Blake Corum, rush attempts, over, 8.5, -112, CHI@DET"), "Blake Corum (LA) is not with either team in CHI@DET: check the game")

    def test_a_retired_player_with_the_same_last_team_is_no_one(self):
        self.assertEqual(why("Barry Sanders, rush yards, over, 99.5, -110, CHI@DET"), 'no player in CHI@DET is named "Barry Sanders"')

    def test_two_players_of_one_name_in_the_game_are_not_chosen_between(self):
        self.assertEqual(why("Josh Allen, rush yards, over, 25.5, -110, JAX@BUF"),
                         '2 players in JAX@BUF are named "Josh Allen" (Josh Allen of BUF and Josh Allen of JAX): write the team after the '
                         'name, as in "Josh Allen (BUF)"')

    def test_the_team_after_the_name_says_which(self):
        quarterback = one("Josh Allen (BUF), rush yards, over, 25.5, -110, JAX@BUF")
        self.assertEqual((quarterback["player_id"], quarterback["team"], quarterback["actual"], quarterback["result"]), (ALLEN_BUF, "BUF", 31.0, "win"))
        other = one("Josh Allen (Jaguars), rush yards, over, 25.5, -110, JAX@BUF")
        self.assertEqual((other["player_id"], other["team"], other["result"]), (ALLEN_JAX, "JAX", "void"))  # he has no snap on offense
        self.assertEqual(one("Kyle Monangai (CHI), rush attempts, over, 8.5, -112, CHI@DET")["player_id"], MONANGAI)  # and it does no harm
        self.assertEqual(why("Kyle Monangai (DET), rush attempts, over, 8.5, -112, CHI@DET"), "Kyle Monangai is with CHI in CHI@DET, not DET")
        self.assertEqual(why("Kyle Monangai (Q), rush attempts, over, 8.5, -112, CHI@DET"), '"(Q)" after the name is not a team')


class GradingTests(unittest.TestCase):
    def test_each_pick_is_graded_by_the_boards_rules(self):
        picks, problems = run(LIST)
        self.assertEqual(problems, [])
        self.assertEqual(list(picks["n"]), [2, 3, 4, 5, 6, 7, 9, 10])  # the rows of the list, in its order
        self.assertEqual(list(picks["result"]), ["loss", "win", "win", "win", "win", "void", "push", "win"])
        self.assertEqual([None if pd.isna(value) else value for value in picks["actual"]], [8.0, 2.0, 146.0, 70.0, 0.0, None, 7.0, 26.0])
        self.assertEqual(list(picks["profit"].round(4)), [-1.0, 1.5, 0.9091, 0.9091, 0.6667, 0.0, 0.0, 0.9091])
        self.assertEqual(list(picks["margin_text"]), ["missed by 1 carry", "scored 2", "won by 47 yards", "won by 10 yards", "won by 2 catches",
                                                     "did not play", "push", "won by 15 yards"])
        self.assertEqual(list(picks["week"]), [12] * 6 + [13] * 2)
        self.assertEqual(set(picks["status"]), {"graded"})

    def test_a_return_touchdown_counts_and_a_player_with_snaps_and_no_stats_has_zero(self):
        self.assertEqual(one("Kalif Raymond, TD, +900, CHI@DET")["result"], "win")  # his only score was a punt return
        self.assertEqual(one("Kalif Raymond, TD, +900, CHI@DET")["profit"], 9.0)
        smythe = one("Durham Smythe, anytime TD, yes, , +1200, CHI@DET")
        self.assertEqual((smythe["actual"], smythe["result"], smythe["margin_text"]), (0.0, "loss", "no touchdown"))

    def test_a_player_who_took_no_snap_is_a_void(self):
        laporta = one("Sam LaPorta, receiving yards, under, 44.5, -110, CHI@DET")
        self.assertEqual((laporta["result"], laporta["profit"], laporta["margin_text"]), ("void", 0.0, "did not play"))

    def test_the_rules_are_grades_own_functions(self):
        with mock.patch.object(grade, "result_of", return_value="push") as result_of, mock.patch.object(grade, "profit_of", return_value=0.25) as profit_of:
            pick = one("Kyle Monangai, rush attempts, over, 8.5, -112, CHI@DET")
        self.assertEqual((pick["result"], pick["profit"]), ("push", 0.25))
        result_of.assert_called_once_with("over", 8.5, 8.0)
        profit_of.assert_called_once_with("push", -112.0)
        with mock.patch.object(grade, "actual_of", return_value=99.0) as actual_of:
            self.assertEqual(one("Kyle Monangai, rush attempts, over, 8.5, -112, CHI@DET")["actual"], 99.0)
        self.assertEqual(actual_of.call_args.args[1:], (MONANGAI, "player_rush_attempts"))

    def test_a_game_that_cannot_be_graded_yet_waits_and_says_why(self):
        late = one("Christian McCaffrey, rush attempts, under, 17.5, -115, SF@LAC")
        self.assertEqual((late["status"], late["why"]), ("waiting", "not final"))
        self.assertTrue(pd.isna(late["result"]) and pd.isna(late["profit"]))
        mason = one("Jordan Mason, rush attempts, under, 12.5, -115, MIN@NE")
        self.assertEqual((mason["status"], mason["why"]), ("waiting", "no snap counts yet"))  # the grader waits for them too: a void needs them

    def test_a_row_that_is_not_read_is_listed_with_its_reason_and_left_out(self):
        text = ("Kyle Monangai, rush attempts, over, 8.5, -112, CHI@DET\nKyle Monangai, passing yards, over, 8.5, -112, CHI@DET\n"
                "a stray note\nKyle Monangay, rush attempts, over, 8.5, -112, CHI@DET\nKyle Monangai, rush attempts, over, 8.5, -112, CHI@XYZ\n")
        picks, problems = run(text)
        self.assertEqual(list(picks["n"]), [1])
        self.assertEqual([problem["n"] for problem in problems], [2, 3, 4, 5])  # in the list's order, whichever step turned each away
        self.assertEqual(problems[0]["text"], "Kyle Monangai, passing yards, over, 8.5, -112, CHI@DET")
        self.assertIn("not one of the board's five", problems[0]["why"])
        self.assertIn("1 part", problems[1]["why"])
        self.assertIn("the closest there: Kyle Monangai", problems[2]["why"])
        self.assertIn('no team is read from "xyz"', problems[3]["why"])

    def test_an_empty_list_grades_to_nothing(self):
        picks, problems = run("\n# nothing yet\n")
        self.assertEqual((len(picks), problems), (0, []))
        self.assertIn("result", picks.columns)  # the columns are there all the same


class BoardTests(unittest.TestCase):
    def test_the_models_record_is_the_last_board_before_kickoff(self):
        final = reads.final_board(model())
        self.assertEqual(len(final), 6)
        self.assertNotIn(RAYMOND, set(final["player_id"]))  # listed earlier, off the board by kickoff
        as_text = model().assign(on_final_board=lambda frame: frame["on_final_board"].map(str))  # however the file was read back
        self.assertEqual(len(reads.final_board(as_text)), 6)
        self.assertEqual(len(reads.final_board(pd.DataFrame())), 0)

    def test_where_the_last_board_had_each_pick(self):
        text = ("Kyle Monangai, rush attempts, over, 7.5, -105, CHI@DET\n"  # an A tier leg there, at another line and price
                "D'Andre Swift, rush yards, under, 60.5, -110, CHI@DET\n"  # a B tier leg
                "D'Andre Swift, rush yards, over, 60.5, -110, CHI@DET\n"  # the board had the under
                "Amon-Ra St. Brown, anytime TD, yes, , -145, CHI@DET\n"  # the board said skip it
                "Kyle Monangai, anytime TD, yes, , +150, CHI@DET\n"  # nothing listed for him in this market
                "Kalif Raymond, receptions, over, 0.5, +120, CHI@DET\n")  # a leg that had left the board by kickoff
        picks, problems = run(text)
        self.assertEqual(problems, [])
        self.assertEqual(reads.on_board(picks, reads.final_board(model())), ["A", "B", "other", "skip", "", ""])
        elsewhere = pd.DataFrame([{"game_id": "2026_12_JAX_BUF", "player_id": ALLEN_BUF, "market_key": "player_rush_yds", "side": "over"}])
        self.assertEqual(reads.on_board(elsewhere, reads.final_board(model())), ["none"])  # a game the record does not have
        self.assertEqual(reads.on_board(picks, reads.final_board(pd.DataFrame())), ["none"] * 6)

    def test_the_record_counts_the_way_the_history_tab_does(self):
        rows = pd.DataFrame([{"result": "win", "profit": 1.0, "price": 100}, {"result": "win", "profit": 0.5, "price": -200},
                             {"result": "loss", "profit": -1.0, "price": 100}, {"result": "push", "profit": 0.0, "price": 100},
                             {"result": "void", "profit": 0.0, "price": -1000}])
        record = reads.record_of(rows)
        self.assertEqual((record["n"], record["w"], record["l"], record["p"], record["voids"]), (4, 2, 1, 1, 1))  # the void is left out
        self.assertAlmostEqual(record["profit"], 0.5)
        self.assertAlmostEqual(record["roi"], 0.125)  # over the four that count, the push among them
        self.assertAlmostEqual(record["hit"], 2 / 3)  # of the three that won or lost
        self.assertAlmostEqual(record["breakeven"], 1 / ((2.0 + 1.5 + 2.0 + 2.0) / 4))  # at the average price of the four
        empty = reads.record_of(rows.iloc[0:0])
        self.assertEqual((empty["n"], empty["hit"], empty["breakeven"], empty["roi"]), (0, None, None, None))


class ReportTests(unittest.TestCase):
    def said(self, text: str = LIST, graded: pd.DataFrame | None = None, notes: list[str] | None = None, use_model: bool = True) -> str:
        picks, problems = run(text)
        return reads.report(picks, problems, (model() if graded is None else graded) if use_model else None, notes)

    def line(self, said: str, start: str) -> list[str]:
        found = [line for line in said.splitlines() if line.startswith(start)]
        self.assertEqual(len(found), 1, (start, said))
        return found[0][len(start):].split()

    def test_the_reads_are_set_beside_the_models_a_tier(self):
        said = self.said()
        self.assertEqual(said.splitlines()[0], "YOUR READS | 7 graded, 1 void")
        # 5 wins, a loss and a push; the void is not among the 7
        self.assertEqual(self.line(said, "your reads"), ["7", "5-1-1", "83.3%", "50.8%", "+3.89u", "+55.6%"])
        self.assertEqual(self.line(said, "the model's A tier, the same 2 games"), ["2", "1-1", "50.0%", "52.6%", "-0.09u", "-4.5%"])
        self.assertEqual(self.line(said, "the model's A tier, weeks 12, 13 (3 games)"), ["3", "2-1", "66.7%", "53.8%", "+0.68u", "+22.6%"])
        later = pd.concat([model(), pd.DataFrame([model_row("2026_14_MIN_NE", 14, MASON, "player_rush_attempts", "under", "A", "win", -120)])],
                          ignore_index=True)  # a week the list has no pick in is not one of the same weeks
        self.assertEqual(self.line(self.said(graded=later), "the model's A tier, weeks 12, 13 (3 games)"),
                         ["3", "2-1", "66.7%", "53.8%", "+0.68u", "+22.6%"])

    def row(self, said: str, number: int) -> str:
        found = [line for line in said.splitlines() if line.split()[:1] == [str(number)]]
        self.assertEqual(len(found), 1, (number, said))
        return found[0]

    def test_each_pick_has_its_row_with_what_happened(self):
        said = self.said()
        self.assertEqual(said.splitlines()[2].split(), ["row", "player", "pick", "price", "game", "what", "happened", "units", "board"])
        monangai = self.row(said, 2)
        for part in ("Kyle Monangai (CHI)", "over 8.5 rush attempts", "-112", "CHI@DET wk 12", "8: missed by 1 carry", "-1.00"):
            self.assertIn(part, monangai)
        self.assertEqual((monangai.split()[1], monangai.split()[-1]), ("L", "A"))  # lost, and the board had it as an A tier leg
        touchdown = self.row(said, 3)
        for part in ("Kyle Monangai (CHI)", "anytime TD", "+150", "scored 2", "+1.50"):
            self.assertIn(part, touchdown)
        self.assertNotIn("yes", touchdown)  # a touchdown pick is the market's name and nothing more
        self.assertEqual((touchdown.split()[1], touchdown.split()[-1]), ("W", "-"))  # nothing on the board for him in that market
        void = self.row(said, 7)
        self.assertIn("did not play", void)
        self.assertEqual(void.split()[1], "V")
        self.assertEqual(self.row(said, 9).split()[1], "P")
        self.assertIn("7: push", self.row(said, 9))
        self.assertTrue(self.row(said, 9).endswith("  other side"))  # the board had the under

    def test_the_reads_are_split_by_where_the_last_board_had_them(self):
        said = self.said()
        self.assertIn("YOUR READS BY WHERE THE LAST BOARD BEFORE KICKOFF HAD THEM", said)
        self.assertEqual(self.line(said, "an A tier leg"), ["2", "1-1", "50.0%", "52.6%", "-0.09u", "-4.5%"])  # Monangai's carries, St. Brown's yards
        self.assertEqual(self.line(said, "the other side of a leg"), ["2", "1-0-1", "100.0%", "51.2%", "+0.91u", "+45.5%"])  # Swift over, Chase over
        self.assertEqual(self.line(said, "not on that board"), ["3", "3-0", "100.0%", "49.4%", "+3.08u", "+102.5%"])
        self.assertNotIn("a B tier leg", said)  # a row only for where a pick was
        self.assertNotIn("a skip", said)
        void = self.said("Kyle Monangai, rush attempts, over, 8.5, -112, CHI@DET\nSam LaPorta, receptions, over, 4.5, -120, CHI@DET\n")
        self.assertNotIn("not on that board", void)  # LaPorta did not play: a void is in no row of the split, as in no record

    def test_a_pick_still_waiting_is_shown_and_not_counted(self):
        said = self.said(LIST + "Week 15\nChristian McCaffrey, rush attempts, under, 17.5, -115, SF@LAC\n")
        self.assertEqual(said.splitlines()[0], "YOUR READS | 7 graded, 1 void, 1 waiting")
        waiting = next(line for line in said.splitlines() if "McCaffrey" in line)
        self.assertTrue(waiting.endswith("waiting: not final"))  # no units and no board mark yet
        self.assertEqual(waiting.split()[1], "..")
        self.assertEqual(self.line(said, "your reads"), ["7", "5-1-1", "83.3%", "50.8%", "+3.89u", "+55.6%"])  # as without it
        self.assertIn("the same 2 games", said)  # and its game is not one of the games compared
        only = self.said("Christian McCaffrey, rush attempts, under, 17.5, -115, SF@LAC\n")
        self.assertIn("No pick has a result that counts yet, so there is no record to show.", only)
        void = self.said("Sam LaPorta, receptions, over, 4.5, -120, CHI@DET\n")  # nor when the only pick did not play
        self.assertEqual(void.splitlines()[0], "YOUR READS | 0 graded, 1 void")
        self.assertIn("No pick has a result that counts yet", void)
        self.assertNotIn("RECORD", only)

    def test_rows_that_were_not_read_are_listed_under_the_record(self):
        said = self.said(LIST + "Kyle Monangai, passing yards, over, 8.5, -112, CHI@DET\njust a note\n")
        self.assertEqual(said.splitlines()[0], "YOUR READS | 7 graded, 1 void, 2 not read")
        self.assertIn("NOT READ: 2 rows of the list, left out of everything above. Fix and run again.", said)
        self.assertIn("  row 11: Kyle Monangai, passing yards, over, 8.5, -112, CHI@DET", said)
        self.assertIn("  row 12: just a note", said)
        self.assertLess(said.index("RECORD"), said.index("NOT READ"))
        self.assertEqual(self.line(said, "your reads"), ["7", "5-1-1", "83.3%", "50.8%", "+3.89u", "+55.6%"])

    def test_a_pick_listed_twice_counts_twice_and_is_pointed_out(self):
        said = self.said("Week 12\nKyle Monangai, rush attempts, over, 8.5, -112, CHI@DET\nKyle Monangai, rush attempts, over, 8.5, +100, CHI@DET\n")
        self.assertEqual(self.line(said, "your reads")[:2], ["2", "0-2"])
        self.assertIn("Listed more than once and counted each time: rows 2, 3.", said)
        self.assertNotIn("Listed more than once", self.said())

    def test_a_game_the_models_record_lacks_is_said(self):
        said = self.said("James Cook, rush attempts, over, 15.5, -110, BUF vs JAX\nKyle Monangai, rush attempts, over, 8.5, -110, CHI@DET\n")
        self.assertIn("the model's A tier, the same 2 games (the record has 1 of them)", said)
        self.assertEqual(self.line(said, "a game the model's record does not have"), ["1", "1-0", "100.0%", "52.4%", "+0.91u", "+90.9%"])
        self.assertEqual(self.row(said, 1).split()[-1], "?")
        self.assertEqual(self.row(said, 2).split()[-1], "A")

    def test_without_the_models_record_the_reads_are_graded_alone(self):
        said = self.said(use_model=False, notes=["Box scores: made up."])
        self.assertEqual(self.line(said, "your reads"), ["7", "5-1-1", "83.3%", "50.8%", "+3.89u", "+55.6%"])
        self.assertNotIn("the model's A tier", said)
        self.assertNotIn("board", said.splitlines()[2])  # no column for it either
        self.assertNotIn("YOUR READS BY WHERE", said)
        self.assertTrue(said.endswith("\nBox scores: made up.\n"))


class RunTests(unittest.TestCase):
    """main() with the nflverse files and the graded record swapped for the made-up ones."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.home = Path(self.folder.name)
        # the schedule file holds every season: last year these two teams met in another week, the other way round
        before = games().iloc[:1].assign(game_id="2025_03_DET_CHI", season=SEASON - 1, week=3, gameday="2025-09-21", away_team="DET", home_team="CHI")
        tables = {"schedules": pd.concat([before, games()], ignore_index=True), "player_week": stats(), "snap_counts": snaps(),
                  "players": players()}
        self.asked: list[tuple] = []

        def load(key: str, columns: list[str] | None = None) -> pd.DataFrame:
            self.asked.append((key, tuple(columns or ())))
            return tables[key][columns] if columns else tables[key]

        info = {"current_season": SEASON, "fetched_utc": "2026-12-18T02:23:55+00:00", "last_completed_week": 14}
        for patch in (mock.patch.object(reads.nfl, "load", side_effect=load), mock.patch.object(reads.nfl, "run_info", return_value=info),
                      mock.patch.object(reads.grade, "GRADED_FILE", self.home / "graded.csv")):
            patch.start()
            self.addCleanup(patch.stop)

    def main(self, argv: list[str], piped: bytes | None = None) -> tuple[int, str]:
        out = io.StringIO()
        stdin = mock.Mock(buffer=io.BytesIO(piped or b""), isatty=lambda: False)
        with contextlib.redirect_stdout(out), mock.patch.object(sys, "stdin", stdin):
            code = reads.main(argv)
        return code, out.getvalue()

    def test_a_file_of_picks_is_graded_and_printed(self):
        model().to_csv(self.home / "graded.csv", index=False)
        (self.home / "reads.txt").write_text(LIST, encoding="utf-8")
        code, said = self.main([str(self.home / "reads.txt")])
        self.assertEqual(code, 0)
        self.assertEqual(said.splitlines()[0], "YOUR READS | 7 graded, 1 void")
        self.assertIn("the model's A tier, the same 2 games", said)
        self.assertIn("Box scores: nflverse as fetched 2026-12-18 02:23 UTC, season 2026, complete through week 14.", said)
        self.assertIn("The model's record: logs/graded.csv, 3 games, the last one kicking off 2026-12-13 UTC.", said)
        self.assertEqual({key for key, _ in self.asked}, {"schedules", "player_week", "snap_counts", "players"})  # box scores, and nothing else

    def test_a_pasted_or_piped_list_is_read_from_standard_input(self):
        for argv in ([], ["-"]):
            with self.subTest(argv=argv):
                code, said = self.main(argv, piped="Ja\u2019Marr Chase, receptions, over, 7, \u2212105, CIN@CLE\n".encode("utf-8"))
                self.assertEqual(code, 0)
                self.assertIn("Ja'Marr Chase (CIN)", said)
                self.assertIn("7: push", said)

    def test_a_list_pasted_at_the_keyboard_is_asked_for_and_read(self):
        asked, out = io.StringIO(), io.StringIO()
        typed = b"Kyle Monangai, rush attempts, over, 8.5, -112, CHI@DET\x1a\r\n"  # Ctrl+Z pressed before Enter: it lands in the line
        stdin = mock.Mock(buffer=io.BytesIO(typed), isatty=lambda: True)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(asked), mock.patch.object(sys, "stdin", stdin):
            code = reads.main([])
        self.assertEqual(asked.getvalue(), "Paste the picks, press Enter, then Ctrl+Z and Enter (Ctrl+D on a Mac or Linux).\n")
        self.assertEqual((code, out.getvalue().splitlines()[0]), (0, "YOUR READS | 1 graded"))
        self.assertNotIn("Paste the picks", out.getvalue())  # the asking is not part of what is printed
        asked = io.StringIO()
        with contextlib.redirect_stderr(asked):
            self.main([], piped=typed)
        self.assertEqual(asked.getvalue(), "")  # a piped list is not asked for

    def test_only_this_seasons_games_are_looked_at(self):
        code, said = self.main([], piped=b"Kyle Monangai, rush attempts, over, 8.5, -112, DET vs CHI\n")
        self.assertIn("CHI@DET wk 12", said)  # not last season's game, and not a question of which
        self.assertNotIn("NOT READ", said)

    def test_the_week_can_be_given_for_the_whole_list(self):
        code, said = self.main(["--week", "13"], piped=b"Chase Brown, rush yards, under, 40.5, -110, CIN vs CLE\n")
        self.assertEqual(code, 0)
        self.assertIn("CIN@CLE wk 13", said)
        code, said = self.main([], piped=b"Chase Brown, rush yards, under, 40.5, -110, CIN vs CLE\n")
        self.assertIn("add the week or the date", said)

    def test_without_the_models_record_it_says_so_and_still_grades(self):
        code, said = self.main([], piped=LIST.encode("utf-8"))
        self.assertEqual(code, 0)
        self.assertIn("your reads", said)
        self.assertIn("The model's record (logs/graded.csv) is not here, so nothing is set beside the reads.", said)
        self.assertNotIn("the model's A tier", said)
        model().iloc[0:0].to_csv(self.home / "graded.csv", index=False)  # the file is there with no game in it yet
        self.assertEqual(self.main([], piped=LIST.encode("utf-8"))[1], said)

    def test_nothing_is_written(self):
        model().to_csv(self.home / "graded.csv", index=False)
        (self.home / "reads.txt").write_text(LIST, encoding="utf-8")
        before = {path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in self.home.iterdir()}
        here = os.getcwd()
        os.chdir(self.home)
        try:
            self.main(["reads.txt"])
        finally:
            os.chdir(here)
        self.assertEqual({path.name: (path.stat().st_size, path.stat().st_mtime_ns) for path in self.home.iterdir()}, before)

    def test_a_list_with_no_pick_in_it_and_a_file_that_is_not_there(self):
        code, said = self.main([], piped=b"\n# nothing yet\n")
        self.assertEqual((code, said), (1, "No picks in that. One a line: player, market, side, line, price, game\n"))
        code, said = self.main([str(self.home / "missing.txt")])
        self.assertEqual(code, 1)
        self.assertTrue(said.startswith("Nothing graded: "))

    def test_a_pc_with_no_box_scores_yet_is_told_what_to_run(self):
        with mock.patch.object(reads.nfl, "run_info", side_effect=FileNotFoundError("No nflverse data yet. Run: python src/fetch_nflverse.py")):
            code, said = self.main([], piped=LIST.encode("utf-8"))
        self.assertEqual((code, said), (1, "Nothing graded: No nflverse data yet. Run: python src/fetch_nflverse.py\n"))


class OutOfTheWayTests(unittest.TestCase):
    """The reads grader reads and prints. It prices nothing, fetches nothing, and nothing in a board run uses it."""

    SOURCE = (ROOT / "src" / "grade_reads.py").read_text(encoding="utf-8")

    def test_it_never_reaches_the_network_or_the_odds(self):
        for word in ("requests", "urllib", "fetch_odds", "odds_api", "fetch_all", "fetch_file", "import model", "import board"):
            with self.subTest(word=word):
                self.assertNotIn(word, self.SOURCE)

    def test_it_has_nothing_that_writes_a_file(self):
        for word in (".to_csv(", "write_text", "write_bytes", ".to_parquet(", "open(", "mkdir", "json.dump"):
            with self.subTest(word=word):
                self.assertNotIn(word, self.SOURCE)

    def test_nothing_that_prices_or_publishes_reads_it(self):
        for path in sorted((ROOT / "src").glob("*.py")):
            if path.name != "grade_reads.py":
                with self.subTest(file=path.name):
                    self.assertNotIn("grade_reads", path.read_text(encoding="utf-8"))
        for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
            with self.subTest(file=path.name):
                self.assertNotIn("grade_reads", path.read_text(encoding="utf-8"))


@unittest.skipIf(os.environ.get("GITHUB_ACTIONS") == "true", "a README or .gitignore edit must never stop a board run")
class KeptPrivateTests(unittest.TestCase):
    def test_the_folder_for_saved_lists_is_never_committed(self):
        ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("reads/", ignored)

    def test_the_readme_says_how_to_use_it(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("### Grading a list of your own picks", readme)
        self.assertIn("python src/grade_reads.py reads/week15.txt", readme)
        self.assertIn(", ".join(reads.PARTS), readme)  # the six parts, in the order they are read


if __name__ == "__main__":
    unittest.main()
