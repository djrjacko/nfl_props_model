"""Tests for keeping the price logs out of the public repository: where the board writes them, what the workflow
does with the private repository, src/private_logs.py, and backfill_td.py --to-log. No network and no real git: the
commands are stand-ins and the folders are temporary.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import backfill_td  # noqa: E402
import backfill_volume  # noqa: E402
import board  # noqa: E402
import common  # noqa: E402
import grade  # noqa: E402
import model  # noqa: E402
import private_logs  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "gb_la"
IN_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"
WORKFLOW = (ROOT / ".github" / "workflows" / "run.yml").read_text(encoding="utf-8")


def step(name: str) -> str:
    """One step of run.yml, from its name to the next step."""
    return WORKFLOW.split(f"- name: {name}")[1].split("\n      - ")[0]


class PathTests(unittest.TestCase):
    def test_every_price_log_is_written_to_the_private_folder_not_to_logs(self):
        self.assertEqual(common.PRIVATE_LOGS, ROOT / "private_logs")
        for path in (board.VOLUME_LOG, board.TD_LOG, board.CLOSING_LOG, grade.TD_LOG, grade.CLOSING_LOG, grade.CLOSING_GRADED_FILE):
            self.assertEqual(path.parent, common.PRIVATE_LOGS)
        self.assertEqual((board.VOLUME_LOG.name, board.TD_LOG.name, board.CLOSING_LOG.name, grade.CLOSING_GRADED_FILE.name), private_logs.FILES)
        self.assertEqual(private_logs.FILES, ("volume_log.csv", "td_log.csv", "closing_log.csv", "closing_graded.csv"))
        self.assertEqual(board.PICKS_LOG.parent, ROOT / "logs")  # the board's own picks stay public: the grader and the site need them

    @unittest.skipIf(IN_ACTIONS, "a check of the repository's own files must never stop a board run")
    def test_the_private_folder_can_never_be_committed_to_the_public_repository(self):
        ignored = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
        self.assertIn("private_logs/", ignored)
        try:
            tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True, timeout=30).stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            self.skipTest("git is not available")
        if not tracked:
            self.skipTest("not a git checkout")
        self.assertEqual([name for name in tracked if name.endswith(private_logs.FILES) or name.startswith("private_logs/")], [])

    @unittest.skipIf(IN_ACTIONS, "a check of the repository's own files must never stop a board run")
    def test_the_public_graded_files_say_which_way_a_leg_went_and_hold_no_closing_price(self):
        self.assertIn("move", grade.PUBLIC_FIELDS)
        self.assertFalse(set(grade.CLOSE_PRICES) & set(grade.PUBLIC_FIELDS))
        for name in ("graded.csv", "shadow_graded.csv"):
            path = ROOT / "logs" / name
            if path.exists():
                with open(path, encoding="utf-8") as fh:
                    self.assertEqual(fh.readline().strip().split(","), grade.PUBLIC_FIELDS, name)
        record = ROOT / "docs" / "record.json"
        if record.exists():
            self.assertNotIn('"close_', record.read_text(encoding="utf-8"))


class WorkflowTests(unittest.TestCase):
    def test_the_board_run_checks_the_private_repository_out_with_the_deploy_key(self):
        checkout = step("Check out the private price logs")
        self.assertIn("continue-on-error: true", checkout)  # without it the board is still built
        self.assertIn("repository: ${{ github.repository }}_logs", checkout)  # named after this one: no account name in code
        self.assertIn("ssh-key: ${{ secrets.PRIVATE_LOGS_KEY }}", checkout)
        self.assertIn("path: private_logs", checkout)
        self.assertLess(WORKFLOW.index("- uses: actions/checkout"), WORKFLOW.index("- name: Check out the private price logs"))
        self.assertLess(WORKFLOW.index("- name: Check out the private price logs"), WORKFLOW.index("- name: Build the board"))

    def test_the_key_is_only_ever_handed_to_the_checkout(self):
        self.assertEqual(WORKFLOW.count("PRIVATE_LOGS_KEY"), 2)  # once in the step's comment, once in its "with:"
        for name in ("Push the private price logs", "Build the board", "Commit docs and logs"):
            self.assertNotIn("secrets.", step(name))
        self.assertNotIn("private", (ROOT / ".github" / "workflows" / "pregame.yml").read_text(encoding="utf-8").lower())

    def test_new_rows_are_pushed_to_the_private_repository_and_a_problem_there_cannot_stop_the_board(self):
        push = step("Push the private price logs")
        self.assertIn("continue-on-error: true", push)
        self.assertIn("if [ ! -d private_logs/.git ]; then", push)  # the checkout failed: say so and go on
        self.assertIn("were not kept", push)
        self.assertIn("cd private_logs", push)
        self.assertLess(push.index("cd private_logs"), push.index("git add -A"))
        self.assertIn("git pull --rebase", push)
        self.assertLess(WORKFLOW.index("- name: Build the board"), WORKFLOW.index("- name: Push the private price logs"))
        self.assertLess(WORKFLOW.index("- name: Push the private price logs"), WORKFLOW.index("- name: Commit docs and logs"))

    def test_what_the_grader_writes_privately_is_pushed_in_the_same_run(self):
        self.assertLess(WORKFLOW.index("- name: Grade finished games"), WORKFLOW.index("- name: Push the private price logs"))
        self.assertIn("git add -A", step("Push the private price logs"))  # every file in the folder: the grader's as well as the board's
        self.assertIn("closing_log.csv", step("Check out the private price logs"))  # the step's note names what the folder holds

    def test_the_public_commit_takes_docs_and_logs_and_nothing_else(self):
        public = step("Commit docs and logs")
        self.assertIn("git add docs logs", public)
        self.assertEqual(public.count("git add"), 1)
        self.assertNotIn("private_logs", public)


class Clone(unittest.TestCase):
    """private_logs.py with a temporary folder and a stand-in for git."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.logs = Path(self.folder.name) / "private_logs"
        self.calls: list[list[str]] = []
        self.answers: dict[str, int] = {}

        def run(command, **kwargs):
            self.calls.append([str(part) for part in command])
            verb = next(part for part in command[1:] if not str(part).startswith("-") and part != str(self.logs))
            return SimpleNamespace(returncode=self.answers.get(verb, 0), stdout="", stderr="fatal: could not read from remote\n")

        for patch in (mock.patch.object(private_logs, "PRIVATE_LOGS", self.logs), mock.patch.object(private_logs.subprocess, "run", run),
                      mock.patch.object(private_logs.board, "repo_name", return_value="someone/some-repo"),
                      mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "false"})):
            patch.start()
            self.addCleanup(patch.stop)

    def as_clone(self) -> None:
        (self.logs / ".git").mkdir(parents=True)


class SyncTests(Clone):
    def test_the_private_repository_is_named_after_the_public_one(self):
        self.assertEqual(private_logs.repo(), "someone/some-repo_logs")
        with mock.patch.object(private_logs.board, "repo_name", return_value=None):
            self.assertIsNone(private_logs.repo())

    def test_the_first_time_it_is_cloned(self):
        self.assertEqual(private_logs.sync(), "private logs: cloned someone/some-repo_logs into private_logs/")
        self.assertEqual(self.calls, [["git", "clone", "--quiet", "https://github.com/someone/some-repo_logs.git", str(self.logs)]])

    def test_after_that_it_is_pulled(self):
        self.as_clone()
        self.assertEqual(private_logs.sync(), "private logs: private_logs/ is up to date with someone/some-repo_logs")
        self.assertEqual(self.calls, [["git", "-C", str(self.logs), "pull", "--ff-only", "--quiet"]])

    def test_a_failed_pull_or_clone_is_said_and_never_raised(self):
        self.answers["clone"] = 128
        self.assertEqual(private_logs.sync(), "private logs: could not clone someone/some-repo_logs (fatal: could not read from remote), "
                                              "so there are no logged lines to read")
        self.as_clone()
        self.answers["pull"] = 1
        self.assertIn("could not pull someone/some-repo_logs (fatal: could not read from remote), so the copy on disk is used", private_logs.sync())
        with mock.patch.object(private_logs.subprocess, "run", side_effect=FileNotFoundError("git")):
            self.assertIn("git could not be run (FileNotFoundError)", private_logs.sync())

    def test_a_folder_that_is_not_a_clone_is_left_alone(self):
        self.logs.mkdir()
        (self.logs / "td_log.csv").write_text("run_utc\n", encoding="utf-8")
        self.assertIn("is not a clone of someone/some-repo_logs", private_logs.sync())
        self.assertEqual(self.calls, [])

    def test_in_a_board_run_the_workflow_has_already_checked_it_out(self):
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            self.assertEqual(private_logs.sync(), "private logs: private_logs/ is checked out by the workflow")
        self.assertEqual(self.calls, [])


class PushTests(Clone):
    def test_rows_written_on_this_machine_are_committed_and_pushed(self):
        self.as_clone()
        self.answers["diff"] = 1  # something is staged
        self.assertEqual(private_logs.push("Bought games"), "private logs: pushed")
        self.assertEqual([call[3] for call in self.calls], ["add", "diff", "commit", "pull", "push"])
        self.assertEqual(self.calls[2][3:], ["commit", "--quiet", "-m", "Bought games"])

    def test_nothing_new_means_no_commit(self):
        self.as_clone()
        self.assertEqual(private_logs.push(), "private logs: nothing new to push")
        self.assertEqual([call[3] for call in self.calls], ["add", "diff"])

    def test_without_a_clone_there_is_nothing_to_push(self):
        self.assertIn("is not a clone of the private repository", private_logs.push())
        self.assertEqual(self.calls, [])

    def test_a_refused_push_is_said(self):
        self.as_clone()
        self.answers.update(diff=1, push=1)
        self.assertEqual(private_logs.push(), "private logs: could not push (fatal: could not read from remote)")


class ToLogTests(unittest.TestCase):
    """backfill_td.py --to-log on the cached game (GB at LA, week 12): its TD prices saved the way a bought snapshot
    is, then written out as TD log rows."""

    @classmethod
    def setUpClass(cls):
        read = lambda name: pd.read_parquet(FIXTURE / f"{name}.parquet")  # noqa: E731
        cls.tables = model.build_tables(pbp=read("pbp"), player_week=read("player_week"), snaps=read("snaps"), games=read("games"),
                                        players=read("players"), season=int((FIXTURE / "season.txt").read_text().strip()))
        props = pd.read_csv(FIXTURE / "props.csv")
        td = props[(props["market"] == "player_anytime_td") & (props["side"] == "Yes")]
        cls.event = {"id": "ev-gb-la", "sport_key": "americanfootball_nfl", "commence_time": "2026-11-26T01:00:00Z",
                     "home_team": "Los Angeles Rams", "away_team": "Green Bay Packers",
                     "bookmakers": [{"key": book, "markets": [{"key": "player_anytime_td", "last_update": "2026-11-26T00:50:00Z", "outcomes": [
                         {"name": "Yes", "description": row.player, "price": int(row.price)} for row in listed.itertuples()]}]}
                                    for book, listed in td.groupby("book")]}
        # a live run that saw only the TD prices, as a bought snapshot holds nothing else
        cls.priced = model.price_slate(cls.tables, td, pd.read_csv(FIXTURE / "game_lines.csv"), None)

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root = Path(self.folder.name)
        self.td, self.live, self.log = root / "history" / "td", root / "props", root / "private_logs" / "td_log.csv"
        self.td.mkdir(parents=True)
        self.live.mkdir()
        (self.td / "ev-gb-la.json").write_text(json.dumps({"fetched_utc": "2026-12-01T06:20:00+00:00", "snapshot_utc": "2026-11-26T00:50:38Z",
                                                           "data": self.event}), encoding="utf-8")
        for patch in (mock.patch.object(backfill_td, "TD_DIR", self.td), mock.patch.object(backfill_volume.odds, "PROPS_DIR", self.live),
                      mock.patch.object(board, "TD_LOG", self.log), mock.patch.object(backfill_td.model, "load_tables", return_value=self.tables),
                      mock.patch.object(backfill_td.private_logs, "sync", return_value="private logs: a test"),
                      mock.patch("builtins.print")):  # to_log() says what it wrote; the tests read the file instead
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_bought_game_becomes_the_rows_a_board_run_at_the_snapshot_would_have_logged(self):
        rows = backfill_td.log_rows(self.tables)
        self.assertEqual({row["game_id"] for row in rows}, {"2026_12_GB_LA"})
        self.assertEqual({row["run_utc"] for row in rows}, {"2026-11-26T00:50:38+00:00"})  # stamped with the snapshot, before kickoff
        self.assertEqual({row["run_arizona"] for row in rows}, {"Wed Nov 25 5:50 PM MST"})
        self.assertEqual(set(rows[0]), set(board.TD_LOG_FIELDS))
        live = {(line["player"], line["book"]): line for line in self.priced["td_lines"]}
        self.assertEqual({(row["player"], row["book"]) for row in rows}, set(live))  # the same players a live run matched and projected
        corum = next(row for row in rows if row["player"] == "Blake Corum" and row["book"] == "DK")
        self.assertEqual((corum["price"], corum["position"], corum["team"]), (145, "RB", "LA"))
        self.assertEqual(corum["snap_share"], live[("Blake Corum", "DK")]["snap_share"])
        # the schedule's closing total (43.5) stands in for the books' (44.0), so the numbers are close, not equal
        self.assertAlmostEqual(corum["fair_prob"], live[("Blake Corum", "DK")]["fair_prob"], delta=0.01)
        self.assertAlmostEqual(corum["own_prob"], live[("Blake Corum", "DK")]["own_prob"], delta=0.01)
        self.assertLess(corum["model_prob"], corum["own_prob"])  # moved toward the books, as a leg would be
        self.assertEqual(backfill_td.log_rows(self.tables, skip={"2026_12_GB_LA"}), [])

    def test_to_log_adds_a_game_once(self):
        first = backfill_td.to_log()
        self.assertGreater(first, 30)
        saved = pd.read_csv(self.log, dtype=str, keep_default_na=False)
        self.assertEqual(list(saved.columns), board.TD_LOG_FIELDS)
        self.assertEqual(len(saved), first)
        self.assertEqual(backfill_td.to_log(), 0)  # already in the log: left alone
        self.assertEqual(len(pd.read_csv(self.log)), first)

    def test_the_rows_feed_the_history_tabs_td_favourites_line(self):
        backfill_td.to_log()
        closing = grade.closing_td_prices(grade.read_log(self.log, []))
        corum = closing[closing["player_id"] == next(row["player_id"] for row in backfill_td.log_rows(self.tables) if row["player"] == "Blake Corum")].iloc[0]
        self.assertEqual(corum["price"], 145.0)  # DraftKings +145 is his longest price; FanDuel had +130
        self.assertGreater(corum["snap"], grade.TD_SNAP_GATE)

    def test_the_flag_is_a_separate_free_step(self):
        with mock.patch.object(backfill_td, "to_log", return_value=3) as wrote, \
                mock.patch.object(backfill_volume, "run", side_effect=AssertionError("the purchase was started")):
            self.assertEqual(backfill_td.main(["--to-log"]), 0)
        wrote.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
