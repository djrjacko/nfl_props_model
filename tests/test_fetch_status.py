"""Unit tests for the inactives in fetch_status.py. No network.

    python -m unittest discover -s tests -v

ESPN's answers below are made up in the shape its game-day roster had when read live on 2026-11-28: one entry per
player with an integer playerId, a short displayName and didNotPlay. The ids and names are the real Packers ones
from Wednesday 2026-11-25, when the 4:45 PM run saw Josh Jacobs on the list and the board still said "may return".
SundayTests uses the real lists the 9:45 AM run read on Sunday 2026-11-29, which marked five active players out.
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
    def test_once_due_the_did_not_play_flags_are_read_as_the_game_day_list_but_not_trusted(self):
        found, problems, asked = read(KICK - timedelta(minutes=75))
        self.assertEqual(found["GB"]["list"], "game day")
        self.assertEqual((found["GB"]["stage"], found["GB"]["source"], found["GB"]["trusted"], found["GB"]["used"]),
                         ("due", "ESPN game-day roster", False, False))
        self.assertEqual(fetch_status.TRUSTED_LISTS, frozenset())  # no source of the official list is trusted yet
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

    def test_a_due_list_that_cannot_be_had_is_reported_only_when_its_source_is_trusted(self):
        for kwargs, said in (({"missing": True}, "not published"), ({"broken": True}, "unreachable"),
                             ({"packers": [entry(4361370, "Love", False)], "rams": []}, "empty")):
            with self.subTest(said=said):
                found, problems, _ = read(KICK - timedelta(minutes=75), **kwargs)
                self.assertEqual(found["GB"]["list"], said)
                self.assertEqual(found["GB"]["players"], [])
                self.assertEqual(problems, [])  # an untrusted list is not used anyway; the board says so once
                with mock.patch.object(fetch_status, "TRUSTED_LISTS", frozenset({"ESPN game-day roster"})):
                    found, problems, _ = read(KICK - timedelta(minutes=75), **kwargs)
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


# The lists ESPN's game-day roster gave the 9:45 AM run on Sunday 2026-11-29, 75 minutes before the 11:00 AM
# kickoffs, for the three teams with a false positive: (ESPN id, the roster's short name, full name, position,
# gsis id, on the week 12 injury report with no designation). The five starred were active, per the teams.
SUNDAY = {
    "HOU": [
        ("2976560", "Hunter", "Danielle Hunter", "DE", "00-0031565", False),
        ("3045474", "Teller", "Wyatt Teller", "G", "00-0034399", False),
        ("4242546", "Mills", "Davis Mills", "QB", "00-0036898", False),  # *
        ("4362504", "B. Jordan", "Brevin Jordan", "TE", "00-0036556", False),
        ("4362732", "Andrews", "Jake Andrews", "C", "00-0039030", False),
        ("4428656", "Thomas", "Nate Thomas", "OT", "00-0039422", False),
        ("4429022", "Boutte", "Kayshon Boutte", "WR", "00-0038608", False),
        ("4429059", "Marks", "Woody Marks", "RB", "00-0040583", True),  # *
        ("4432699", "Fisher", "Blake Fisher", "OT", "00-0039857", True),
        ("4432708", "Harrison Jr.", "Marvin Harrison Jr.", "WR", "00-0039849", True),  # *
        ("4839498", "Rutledge", "Keylan Rutledge", "G", "00-0041532", False),
    ],
    "MIN": [
        ("2573079", "Wentz", "Carson Wentz", "QB", "00-0032950", False),
        ("3728281", "Cashman", "Blake Cashman", "LB", "00-0035276", False),
        ("3917315", "Murray", "Kyler Murray", "QB", "00-0035228", True),  # *
        ("4044540", "Rodgers", "Isaiah Rodgers", "CB", "00-0036222", False),
        ("4242436", "T. Jackson", "Theo Jackson", "DB", "00-0037301", False),
        ("4361985", "Darrisaw", "Christian Darrisaw", "OT", "00-0036616", False),
        ("4429205", "Addison", "Jordan Addison", "WR", "00-0038994", False),
        ("4568007", "Ward", "Jay Ward", "SAF", "00-0038578", False),
        ("4573398", "Brosmer", "Max Brosmer", "QB", "00-0040494", False),
    ],
    "ATL": [
        ("14012", "Dalton", "Andy Dalton", "QB", "00-0027973", False),  # *
        ("4037626", "Deablo", "Divine Deablo", "LB", "00-0036990", False),
        ("4361409", "Dotson", "Jahan Dotson", "WR", "00-0037741", False),
        ("4431194", "Bowman Jr.", "Billy Bowman Jr.", "CB", "00-0040156", False),
        ("4567111", "Hellams", "DeMarcco Hellams", "SAF", "00-0038628", False),
        ("4568510", "Bergeron", "Matthew Bergeron", "G", "00-0039048", False),
        ("4575860", "Longerbeam", "Robert Longerbeam", "CB", "00-0040077", False),
        ("4685590", "Williams", "Cameron Williams", "OT", "00-0040687", False),
        ("4870612", "Branch", "Zachariah Branch", "WR", "00-0041044", False),
        ("4870988", "Av. Terrell", "Avieon Terrell", "CB", "00-0041469", False),
        ("5344782", "Strand", "Jack Strand", "QB", "00-0041194", False),
    ],
}
FALSE_POSITIVES = {"Woody Marks", "Marvin Harrison Jr.", "Davis Mills", "Kyler Murray", "Andy Dalton"}
SUNDAY_KICK = datetime(2026, 11, 29, 18, 0, tzinfo=timezone.utc)


class SundayContext(FakeContext):
    def __init__(self, now: datetime):  # noqa: D107 - deliberately does not call Context.__init__
        self.now = now
        self.players = pd.DataFrame([{"gsis_id": gsis, "display_name": name, "position": position, "latest_team": team, "espn_id": espn_id}
                                     for team, rows in SUNDAY.items() for espn_id, _, name, position, gsis, _ in rows])
        self.by_espn = self.players.set_index("espn_id")
        self.by_name = {(norm_name(r.display_name), r.latest_team): r.gsis_id for r in self.players.itertuples()}
        self.by_gsis = self.players.set_index("gsis_id")


class SundayTests(unittest.TestCase):
    """The 9:45 AM run on 2026-11-29 took ESPN's game-day roster for the official inactives and marked Woody Marks,
    Marvin Harrison Jr. and Davis Mills (HOU), Kyler Murray (MIN) and Andy Dalton (ATL) out. All five were active."""

    def setUp(self):
        self.ctx = SundayContext(SUNDAY_KICK - timedelta(minutes=75))
        self.people = {espn_id: {"name": name, "position": position} for rows in SUNDAY.values() for espn_id, _, name, position, _, _ in rows}
        self.undesignated = {team: {gsis for *_, gsis, flag in rows if flag} for team, rows in SUNDAY.items()}
        # each team had a questionable player whose questionable flag must stay
        self.by_key = {f"q-{team}": {"player_key": f"q-{team}", "name": f"{team} Q", "team": team, "status": "questionable"} for team in SUNDAY}

    def games(self, trusted: bool, lists: dict | None = None) -> list[dict]:
        """The status file's two games as the 9:45 AM run built them, with each team's game-day list."""
        if lists is None:
            lists = {team: [{"espn_id": espn_id, "name": short} for espn_id, short, *_ in rows] for team, rows in SUNDAY.items()}

        def seen(players: list[dict]) -> dict:
            return {"stage": "due", "list": "game day", "source": "ESPN game-day roster", "trusted": trusted,
                    "read_utc": "2026-11-29T16:45:00+00:00", "players": players, "used": False}

        return [{"away": away, "home": home, "inactives": {team: seen(lists[team]) for team in (away, home) if team in lists}}
                for away, home in (("BAL", "HOU"), ("ATL", "MIN"))]

    def use(self, games: list[dict]) -> set[str]:
        used = fetch_status.use_inactives(self.ctx, self.by_key, games, self.people, set(SUNDAY), self.undesignated)
        fetch_status.clear_questionable(self.by_key, used)
        return used

    def test_the_five_false_positives_are_not_marked_out_and_nobody_is_cleared(self):
        games = self.games(trusted=False)
        self.assertEqual(self.use(games), set())
        marked = {rec["name"] for rec in self.by_key.values() if rec.get("official_inactive")}
        self.assertEqual(marked, set())
        self.assertFalse(FALSE_POSITIVES & {rec["name"] for rec in self.by_key.values()})  # still active: not even listed
        self.assertEqual({rec["status"] for rec in self.by_key.values()}, {"questionable"})  # nobody cleared either
        lists = {team: seen for game in games for team, seen in game["inactives"].items()}
        self.assertFalse(any(seen["used"] for seen in lists.values()))
        self.assertIn("Marvin Harrison Jr.", [person["player"] for person in lists["HOU"]["players"]])  # full names, for the log

    def test_even_from_a_trusted_source_every_one_of_those_lists_fails_the_checks(self):
        games = self.games(trusted=True)
        self.assertEqual(self.use(games), set())
        self.assertEqual({rec["status"] for rec in self.by_key.values()}, {"questionable"})
        checks = {team: seen["checks"] for game in games for team, seen in game["inactives"].items()}
        self.assertEqual(checks["HOU"], ["11 players (1 QB), more than 8 plus the emergency third QB",
                                         "on the injury report with no designation: Woody Marks, Blake Fisher, Marvin Harrison Jr."])
        self.assertEqual(checks["MIN"], ["on the injury report with no designation: Kyler Murray"])
        self.assertEqual(checks["ATL"], ["11 players (2 QBs), more than 8 plus the emergency third QB"])

    def test_a_trusted_list_that_passes_the_checks_is_used(self):
        # Houston's list as it stood after the game: the five who did not play and carry no blank designation
        clean = [{"espn_id": espn_id, "name": short} for espn_id, short, *_ in SUNDAY["HOU"]
                 if short in ("Hunter", "B. Jordan", "Thomas", "Boutte", "Rutledge")]
        games = self.games(trusted=True, lists={"HOU": clean})
        self.assertEqual(self.use(games), {"HOU"})
        marked = sorted(rec["name"] for rec in self.by_key.values() if rec.get("official_inactive"))
        self.assertEqual(marked, ["Brevin Jordan", "Danielle Hunter", "Kayshon Boutte", "Keylan Rutledge", "Nate Thomas"])
        self.assertEqual((self.by_key["q-HOU"]["status"], self.by_key["q-MIN"]["status"]), ("active", "questionable"))

    def size(self, others: int, qbs: int) -> list[str]:
        """What the size rule says about a list of `others` players and `qbs` quarterbacks."""
        players = [{"espn_id": f"x{i}", "name": f"P{i}"} for i in range(others + qbs)]
        people = {f"x{i}": {"name": f"Player {i}", "position": "QB" if i < qbs else "WR"} for i in range(others + qbs)}
        return [problem for problem in fetch_status.list_problems(self.ctx, "XXX", players, people, set()) if "more than" in problem]

    def test_the_size_rule_allows_eight_plus_the_emergency_third_qb(self):
        size = self.size
        self.assertEqual(size(8, 0), [])
        self.assertEqual(size(8, 1), [])  # the emergency third QB does not count
        self.assertEqual(size(9, 0), ["9 players (0 QBs), more than 8 plus the emergency third QB"])
        self.assertEqual(size(8, 2), ["10 players (2 QBs), more than 8 plus the emergency third QB"])
        self.assertEqual(size(6, 3), [])  # Minnesota's Sunday list: the size rule alone lets it through

    def test_no_designation_reads_the_upcoming_week_of_the_official_report(self):
        report = pd.DataFrame([
            {"season": 2026, "week": 12, "team": "MIN", "gsis_id": "00-0035228", "report_status": None},  # Kyler Murray, full practice
            {"season": 2026, "week": 12, "team": "MIN", "gsis_id": "00-0038994", "report_status": "Out"},  # Jordan Addison
            {"season": 2026, "week": 11, "team": "MIN", "gsis_id": "00-0032950", "report_status": None},  # last week
            {"season": 2025, "week": 12, "team": "HOU", "gsis_id": "00-0040583", "report_status": None},  # last season
            {"season": 2026, "week": 12, "team": "HOU", "gsis_id": None, "report_status": None},
        ])
        ctx = SimpleNamespace(season=2026, next_game={"MIN": {"week": 12}, "HOU": {"week": 12}})
        with mock.patch.object(fetch_status.nfl, "load", return_value=report):
            self.assertEqual(fetch_status.no_designation(ctx), {"MIN": {"00-0035228"}})


if __name__ == "__main__":
    unittest.main()
