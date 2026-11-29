"""Unit tests for the official inactives in fetch_status.py. No network.

    python -m unittest discover -s tests -v

ESPN's answers below are made up in the shape its game-day roster had when read live on 2026-11-28: one entry per
player with an integer playerId, a short displayName and didNotPlay. The ids and names are the real Packers ones
from Wednesday 2026-11-25, when the 4:45 PM run saw Josh Jacobs on the list and the board still said "may return".
"""
from __future__ import annotations

import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fetch_status  # noqa: E402
from common import norm_name  # noqa: E402

KICK = datetime(2026, 11, 26, 1, 0, tzinfo=timezone.utc)  # GB at LA, Wednesday 6:00 PM in Arizona
GAME = SimpleNamespace(kick=KICK, espn="401873079")


def entry(player_id: int, name: str, out: bool) -> dict:
    return {"playerId": player_id, "period": 0, "active": False, "starter": False, "forPlayerId": 0, "jersey": "0", "valid": not out,
            "athlete": {"$ref": f"http://sports.core.api.espn.com/v2/sports/football/leagues/nfl/seasons/2026/athletes/{player_id}"},
            "position": {"$ref": "http://sports.core.api.espn.com/v2/sports/football/leagues/nfl/positions/9"}, "didNotPlay": out,
            "displayName": name}


PACKERS = [entry(4047365, "Jacobs", True), entry(4040761, "Becton", True), entry(4361370, "Love", False),
           entry(5000001, "Newcomer", True)]
RAMS = [entry(3052180, "Shelton", True), entry(3046779, "Stafford", False)]


class FakeContext(fetch_status.Context):
    """The parts of Context the inactives use, without loading nflverse files."""

    def __init__(self, now: datetime):  # noqa: D107 - deliberately does not call Context.__init__
        self.now = now
        self.players = pd.DataFrame([
            {"gsis_id": "00-0035700", "display_name": "Josh Jacobs", "position": "RB", "latest_team": "GB", "espn_id": "4047365"},
            {"gsis_id": "00-0036284", "display_name": "Mekhi Becton", "position": "OT", "latest_team": "GB", "espn_id": "4040761"},
            {"gsis_id": "00-0034114", "display_name": "Coleman Shelton", "position": "C", "latest_team": "LA", "espn_id": "3052180"},
        ])
        self.by_espn = self.players.set_index("espn_id")
        self.by_name = {(norm_name(r.display_name), r.latest_team): r.gsis_id for r in self.players.itertuples()}
        self.by_gsis = self.players.set_index("gsis_id")


def answers(packers=PACKERS, rams=RAMS, missing=False, broken=False):
    """A stand-in for http_json that serves the game-day rosters (GB is ESPN team 9, LA is 14)."""
    asked = []

    def fake(url, tries=3):
        asked.append((url, tries))
        if broken:
            raise fetch_status.EspnError(url)
        if missing:
            raise LookupError(url)
        return {"entries": packers if "/competitors/9/" in url else rams}

    return fake, asked


def read(now: datetime, **kwargs) -> tuple[dict, list[str], list]:
    info = {"espn_team_ids": {"GB": "9", "LA": "14"}, "inactives": {}}
    problems: list[str] = []
    fake, asked = answers(**kwargs)
    with mock.patch.object(fetch_status, "http_json", fake):
        fetch_status.read_inactives(FakeContext(now), GAME, info, problems)
    return info["inactives"], problems, asked


class TimingTests(unittest.TestCase):
    def test_the_stages_of_a_game_day(self):
        stage = lambda minutes_before: fetch_status.inactives_stage(KICK, KICK - timedelta(minutes=minutes_before))  # noqa: E731
        self.assertEqual(stage(200), "early")
        self.assertEqual(stage(180), "working")  # ESPN's working list: logged, not used
        self.assertEqual(stage(91), "working")
        self.assertEqual(stage(90), "due")  # the official list is due 90 minutes before kickoff
        self.assertEqual(stage(75), "due")
        self.assertEqual(stage(1), "due")
        self.assertEqual(stage(0), "kicked off")

    def test_a_run_waits_until_the_list_is_ten_minutes_past_due(self):
        due = KICK - timedelta(minutes=90)
        wait = lambda now, kicks=(KICK,): fetch_status.settle_wait(list(kicks), now)  # noqa: E731
        self.assertEqual(wait(due - timedelta(minutes=1)), timedelta(0))  # not due yet: nothing to wait for
        self.assertEqual(wait(due), timedelta(minutes=10))
        self.assertEqual(wait(due + timedelta(minutes=5)), timedelta(minutes=5))  # a 2:25 PM kickoff read at the 1:00 PM check
        self.assertEqual(wait(due + timedelta(minutes=10)), timedelta(0))
        self.assertEqual(wait(due + timedelta(minutes=15)), timedelta(0))  # the 4:45 PM run for a 6:00 PM kickoff
        later = KICK + timedelta(minutes=10)  # a second kickoff, whose list fell due only five minutes ago: its wait counts
        self.assertEqual(wait(due + timedelta(minutes=15), (KICK, later)), timedelta(minutes=5))
        not_yet = KICK + timedelta(minutes=20)  # one whose list is not due yet adds no wait
        self.assertEqual(wait(due + timedelta(minutes=15), (KICK, not_yet)), timedelta(0))
        self.assertEqual(wait(due, ()), timedelta(0))


class ReadTests(unittest.TestCase):
    def test_once_due_the_did_not_play_flags_are_the_official_list(self):
        found, problems, asked = read(KICK - timedelta(minutes=75))
        self.assertEqual(found["GB"]["list"], "official")
        self.assertEqual(found["GB"]["stage"], "due")
        self.assertEqual(found["GB"]["players"], [{"espn_id": "4047365", "name": "Jacobs"}, {"espn_id": "4040761", "name": "Becton"},
                                                  {"espn_id": "5000001", "name": "Newcomer"}])
        self.assertEqual(found["LA"]["players"], [{"espn_id": "3052180", "name": "Shelton"}])
        self.assertEqual(problems, [])
        self.assertIn("/events/401873079/competitions/401873079/competitors/9/roster?limit=200", asked[0][0])
        self.assertEqual({tries for _, tries in asked}, {3})  # a due list is worth a retry

    def test_before_it_is_due_the_list_is_only_logged(self):
        found, problems, asked = read(KICK - timedelta(minutes=143))  # the 3:37 PM run on Wednesday
        self.assertEqual({team: seen["list"] for team, seen in found.items()}, {"GB": "working", "LA": "working"})
        self.assertEqual(len(found["GB"]["players"]), 3)  # kept for the log
        self.assertEqual(problems, [])
        self.assertEqual({tries for _, tries in asked}, {1})

    def test_too_early_or_after_kickoff_nothing_is_read(self):
        for now in (KICK - timedelta(hours=5), KICK, KICK + timedelta(hours=1)):
            found, problems, asked = read(now)
            self.assertEqual((found, problems, asked), ({}, [], []))

    def test_a_due_list_that_cannot_be_had_is_reported(self):
        for kwargs, said in (({"missing": True}, "not published"), ({"broken": True}, "unreachable"),
                             ({"packers": [entry(4361370, "Love", False)], "rams": []}, "empty")):
            with self.subTest(said=said):
                found, problems, _ = read(KICK - timedelta(minutes=75), **kwargs)
                self.assertEqual(found["GB"]["list"], said)
                self.assertEqual(found["GB"]["players"], [])
                self.assertTrue(any(problem.startswith("GB: the official inactives were due") and f"({said})" in problem for problem in problems))
        found, problems, _ = read(KICK - timedelta(minutes=150), missing=True)  # not published before it is due: normal
        self.assertEqual((found["GB"]["list"], problems), ("not published", []))

    def test_entries_without_an_id_are_skipped(self):
        self.assertEqual(fetch_status.gameday_inactives([{"didNotPlay": True, "displayName": "Ghost"}, entry(1, "Real", True),
                                                        {"playerId": 2, "displayName": "Playing"}]),
                         [{"espn_id": "1", "name": "Real"}])


class MarkTests(unittest.TestCase):
    def setUp(self):
        self.ctx = FakeContext(KICK - timedelta(minutes=75))
        questionable = {"player_key": "00-0035700", "gsis_id": "00-0035700", "espn_id": "4047365", "name": "Josh Jacobs", "team": "GB",
                        "position": "RB", "status": "questionable", "designation": "Questionable", "injury": "Finger",
                        "note_utc": "2026-11-24T18:19+00:00", "source": "espn"}
        self.by_key = {"00-0035700": questionable}
        self.people = {"4047365": {"name": "Josh Jacobs", "position": "RB"}, "4040761": {"name": "Mekhi Becton", "position": "OT"}}

    def test_a_questionable_player_on_the_list_is_marked_out_and_keeps_his_injury(self):
        rec = fetch_status.mark_inactive(self.ctx, self.by_key, "GB", {"espn_id": "4047365", "name": "Jacobs"}, self.people)
        self.assertIs(rec, self.by_key["00-0035700"])
        self.assertEqual({key: rec[key] for key in ("status", "designation", "source", "was", "official_inactive", "injury", "name")},
                         {"status": "out", "designation": "Inactive", "source": "official inactives", "was": "questionable",
                          "official_inactive": True, "injury": "Finger", "name": "Josh Jacobs"})
        self.assertEqual(rec["note_utc"], "2026-11-25T23:45+00:00")  # when the list was read: 4:45 PM in Arizona
        again = fetch_status.mark_inactive(self.ctx, self.by_key, "GB", {"espn_id": "4047365", "name": "Jacobs"}, self.people)
        self.assertEqual(again["was"], "questionable")  # a second pass keeps the status from before the list

    def test_a_player_nobody_had_listed_gets_a_record_with_his_full_name(self):
        rec = fetch_status.mark_inactive(self.ctx, self.by_key, "GB", {"espn_id": "4040761", "name": "Becton"}, self.people)
        self.assertEqual({key: rec[key] for key in ("player_key", "gsis_id", "name", "team", "position", "status", "was", "designation")},
                         {"player_key": "00-0036284", "gsis_id": "00-0036284", "name": "Mekhi Becton", "team": "GB", "position": "OT",
                          "status": "out", "was": "active", "designation": "Inactive"})
        self.assertIn("00-0036284", self.by_key)

    def test_names_come_from_nflverse_when_espn_roster_was_not_read(self):
        rec = fetch_status.mark_inactive(self.ctx, self.by_key, "LA", {"espn_id": "3052180", "name": "Shelton"}, {})
        self.assertEqual((rec["name"], rec["position"], rec["gsis_id"]), ("Coleman Shelton", "C", "00-0034114"))

    def test_an_unknown_player_is_kept_by_his_espn_id(self):
        rec = fetch_status.mark_inactive(self.ctx, self.by_key, "GB", {"espn_id": "5000001", "name": "Newcomer"}, {})
        self.assertEqual((rec["player_key"], rec["gsis_id"], rec["name"], rec["status"]), ("espn:5000001", None, "Newcomer", "out"))


class ClearTests(unittest.TestCase):
    """Once a team's official list is read, its questionable players who are not on it will play."""

    def records(self) -> dict[str, dict]:
        return {
            "q": {"player_key": "q", "name": "Q Player", "team": "GB", "status": "questionable"},
            "rams_q": {"player_key": "rams_q", "name": "Rams Q", "team": "LA", "status": "questionable"},
            "d": {"player_key": "d", "name": "D Player", "team": "GB", "status": "doubtful"},
            "o": {"player_key": "o", "name": "O Player", "team": "GB", "status": "out"},
            "listed": {"player_key": "listed", "name": "On The List", "team": "GB", "status": "out", "official_inactive": True,
                       "was": "questionable"},
        }

    def test_questionable_players_not_on_the_list_become_active_once_it_is_read(self):
        by_key = self.records()
        cleared = fetch_status.clear_questionable(by_key, {"GB"})
        self.assertEqual([rec["name"] for rec in cleared], ["Q Player"])
        self.assertEqual({key: by_key["q"][key] for key in ("status", "was", "cleared_by_inactives")},
                         {"status": "active", "was": "questionable", "cleared_by_inactives": True})
        self.assertEqual(by_key["rams_q"]["status"], "questionable")  # the Rams' list was not read: as it was
        self.assertEqual([by_key[key]["status"] for key in ("d", "o", "listed")], ["doubtful", "out", "out"])
        self.assertNotIn("cleared_by_inactives", by_key["listed"])

    def test_before_any_list_is_read_nothing_changes(self):
        by_key = self.records()
        self.assertEqual(fetch_status.clear_questionable(by_key, set()), [])
        self.assertEqual(by_key["q"]["status"], "questionable")

    def test_a_cleared_player_stays_in_the_status_file_and_a_plain_active_one_does_not(self):
        self.assertTrue(fetch_status.worth_listing({"status": "questionable"}))
        self.assertTrue(fetch_status.worth_listing({"status": "active", "cleared_by_inactives": True}))
        self.assertFalse(fetch_status.worth_listing({"status": "active"}))


if __name__ == "__main__":
    unittest.main()
