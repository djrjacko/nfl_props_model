"""Tests for src/backfill_volume.py (buying historical attempts and receptions lines) and src/backtest_volume.py
(the volume anchor's back-test). No network: The Odds API is a stand-in, and the files are temporary.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import backfill_volume  # noqa: E402
import backtest_volume  # noqa: E402
import board  # noqa: E402
import model  # noqa: E402

KICK = pd.Timestamp("2026-11-13T01:15:00Z")  # WAS at NYG, Thursday 2026-11-12 6:15 PM in Arizona
GAMES = pd.DataFrame([
    {"game_id": "2026_10_WAS_NYG", "season": 2026, "week": 10, "away_team": "WAS", "home_team": "NYG", "kick": KICK},
    {"game_id": "2026_10_NE_DET", "season": 2026, "week": 10, "away_team": "NE", "home_team": "DET",
     "kick": pd.Timestamp("2026-11-15T14:30:00Z")},
])


def event(event_id: str, away: str, home: str, kick: str, markets: tuple[str, ...] = ("player_receptions",)) -> dict:
    return {"id": event_id, "sport_key": "americanfootball_nfl", "commence_time": kick, "home_team": home, "away_team": away,
            "bookmakers": [{"key": "draftkings", "markets": [
                {"key": market, "last_update": kick, "outcomes": [
                    {"name": "Over", "description": "Some Receiver", "price": -120, "point": 4.5},
                    {"name": "Under", "description": "Some Receiver", "price": 100, "point": 4.5}]} for market in markets]}]}


WAS_NYG = event("ev1", "Washington Commanders", "New York Giants", "2026-11-13T01:15:00Z")
NE_DET = event("ev2", "New England Patriots", "Detroit Lions", "2026-11-15T14:30:00Z", ("player_receptions", "player_rush_attempts"))


class Folders(unittest.TestCase):
    """Each test gets its own history folder, live props folder and credit log."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.history, self.live, self.credit_log = root / "history", root / "props", root / "odds_credits.csv"
        self.history.mkdir()
        self.live.mkdir()
        for patch in (mock.patch.object(backfill_volume, "HISTORY_DIR", self.history),
                      mock.patch.object(backfill_volume.odds, "PROPS_DIR", self.live),
                      mock.patch.object(backfill_volume.odds, "CREDIT_LOG", self.credit_log)):
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.folder.cleanup()

    def write(self, folder: Path, name: str, data: dict, **extra) -> None:
        (folder / name).write_text(json.dumps({"fetched_utc": "2026-11-25T17:29:37+00:00", **extra, "data": data}), encoding="utf-8")


class CacheTests(Folders):
    def test_a_game_with_attempts_or_receptions_lines_in_either_folder_is_cached(self):
        self.write(self.history, "ev1.json", WAS_NYG, snapshot_utc="2026-11-13T01:05:00Z")
        self.write(self.live, "ev2.json", NE_DET)
        self.write(self.live, "ev3.json", event("ev3", "Green Bay Packers", "Los Angeles Rams", "2026-11-26T01:00:00Z", ("player_rush_yds",)))
        found = backfill_volume.cached_records()
        self.assertEqual(set(found), {("WAS", "NYG", "2026-11-13"), ("NE", "DET", "2026-11-15")})  # rush yards alone is no use

    def test_history_props_reads_each_game_once_with_the_time_its_lines_are_from(self):
        self.write(self.history, "ev1.json", WAS_NYG, snapshot_utc="2026-11-13T01:05:00Z")
        self.write(self.live, "ev1.json", WAS_NYG)  # the same game in the live cache: the bought snapshot wins
        self.write(self.live, "ev2.json", NE_DET)
        table = backfill_volume.history_props()
        self.assertEqual(sorted(table.groupby("event_id")["snapshot_utc"].first().items()),
                         [("ev1", "2026-11-13T01:05:00Z"), ("ev2", "2026-11-25T17:29:37+00:00")])
        self.assertEqual(len(table), 2 + 4)
        self.assertEqual(set(table["market"]), {"player_receptions", "player_rush_attempts"})


class BuyTests(Folders):
    def fake_api(self, costs: dict[str, int], empty_first: set[str] = frozenset()):
        calls = []

        def api_get(path: str, params: dict, key: str):
            calls.append((path, dict(params)))
            if path.endswith("/events"):
                return {"timestamp": params["date"], "data": [WAS_NYG, NE_DET]}, {"cost": 1, "used": 1, "remaining": 999}
            event_id = path.split("/events/")[1].split("/")[0]
            if event_id in empty_first and sum(1 for p, _ in calls if event_id in p) == 1:
                return {"timestamp": params["date"], "data": {**(WAS_NYG if event_id == "ev1" else NE_DET), "bookmakers": []}}, {"cost": 0}
            data = WAS_NYG if event_id == "ev1" else NE_DET
            return {"timestamp": "2026-11-13T01:05:00Z", "data": data}, {"cost": costs[event_id], "used": 10, "remaining": 990}

        return api_get, calls

    def run_main(self, argv: list[str], api_get) -> tuple[int, str]:
        with mock.patch.object(backfill_volume, "finished_games", return_value=GAMES.copy()), \
                mock.patch.object(backfill_volume.odds, "api_get", api_get), \
                mock.patch.object(backfill_volume.odds, "load_key", return_value=("not-a-real-key", "a test")), \
                mock.patch.object(backfill_volume.time, "sleep"), redirect_stdout(io.StringIO()) as shown:
            code = backfill_volume.main(argv)
        return code, shown.getvalue()

    def test_a_dry_run_spends_nothing(self):
        def refuse(*args):
            raise AssertionError("the dry run called The Odds API")
        code, shown = self.run_main(["--weeks", "10"], refuse)
        self.assertEqual(code, 0)
        self.assertIn("2 games to buy: at most 41 credits (1 for the events lists, 20 per game); cap 800", shown)
        self.assertIn("Dry run: nothing was bought.", shown)
        self.assertFalse(self.credit_log.exists())

    def test_it_buys_the_snapshot_before_kickoff_and_stops_at_the_cap(self):
        api_get, calls = self.fake_api({"ev1": 20, "ev2": 20})
        code, shown = self.run_main(["--weeks", "10", "--buy", "--max-credits", "21"], api_get)
        self.assertEqual(code, 0)
        self.assertEqual([path.split("/")[-1] for path, _ in calls], ["events", "odds"])  # the second game would pass the cap
        self.assertEqual(calls[1][1]["date"], "2026-11-13T01:10:00Z")  # kickoff minus five minutes
        self.assertEqual(calls[1][1]["markets"], "player_rush_attempts,player_receptions")
        self.assertIn("stopping: the next game could take the spend past the cap of 21", shown)
        saved = json.loads((self.history / "ev1.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["snapshot_utc"], saved["data"]["id"]), ("2026-11-13T01:05:00Z", "ev1"))
        log = pd.read_csv(self.credit_log)
        self.assertEqual(log["call"].tolist(), ["historical events", "historical props"])
        self.assertNotIn("not-a-real-key", self.credit_log.read_text(encoding="utf-8") + shown)

    def test_a_first_game_dearer_than_expected_stops_everything(self):
        api_get, calls = self.fake_api({"ev1": 40, "ev2": 20})
        code, shown = self.run_main(["--weeks", "10", "--buy"], api_get)
        self.assertEqual(code, 1)
        self.assertIn("cost 40 credits, more than the 20 expected: stopping to check", shown)
        self.assertEqual(len(calls), 2)

    def test_a_snapshot_with_no_lines_is_asked_again_an_hour_earlier(self):
        api_get, calls = self.fake_api({"ev1": 20, "ev2": 20}, empty_first={"ev1"})
        code, shown = self.run_main(["--weeks", "10", "--buy", "--limit", "1"], api_get)
        self.assertEqual(code, 0)
        dates = [params["date"] for path, params in calls if path.endswith("/odds")]
        self.assertEqual(dates, ["2026-11-13T01:10:00Z", "2026-11-13T00:15:00Z"])
        self.assertTrue((self.history / "ev1.json").exists())
        self.assertIn("bought 1 games", shown)


class DecisionTests(unittest.TestCase):
    """The back-test's rule: beat the current weight on carries and catches, clearly on one, clearly worse on none."""

    @staticmethod
    def found(**by_weight) -> dict:
        out = {}
        for name, measures in by_weight.items():
            w = float(name[1:]) / 100
            for measure, (mean, low, high) in measures.items():
                out[(measure, w)] = (mean, low, high)
        return out

    def test_the_nearest_weight_that_is_clearly_better_is_chosen(self):
        better = {"carries": (-0.2, -0.3, -0.05), "catches": (-0.02, -0.05, 0.01), "td": (-0.001, -0.003, 0.001)}
        found = self.found(w0={"carries": (0.2, 0.1, 0.3), "catches": (0.03, 0.01, 0.05)}, w50=better, w75=better)
        self.assertEqual(backtest_volume.decide(found, 0.25)[0], 0.5)

    def test_a_weight_clearly_worse_on_anything_is_not_chosen(self):
        found = self.found(w50={"carries": (-0.2, -0.3, -0.05), "catches": (-0.02, -0.05, 0.01), "td": (0.004, 0.001, 0.007)})
        self.assertEqual(backtest_volume.decide(found, 0.25), (0.25, "no weight is clearly better than 0.25, so it stays"))

    def test_better_but_not_clearly_better_keeps_the_weight(self):
        found = self.found(w50={"carries": (-0.1, -0.3, 0.1), "catches": (-0.02, -0.05, 0.01)})
        self.assertEqual(backtest_volume.decide(found, 0.25)[0], 0.25)
        found = self.found(w50={"carries": (-0.2, -0.3, -0.05), "catches": (0.01, -0.01, 0.03)})  # worse on catches
        self.assertEqual(backtest_volume.decide(found, 0.25)[0], 0.25)


class LoggedLinesTests(unittest.TestCase):
    def test_each_finished_games_last_lines_before_kickoff_come_from_the_volume_log(self):
        rows = [
            {"run_utc": "2026-11-12T13:37:00+00:00", "game_id": "2026_10_WAS_NYG", "player": "Some Receiver", "player_id": "00-1",
             "market_key": "player_receptions", "book": "DK", "line": 4.5, "over": -110, "under": -110},
            {"run_utc": "2026-11-12T23:50:00+00:00", "game_id": "2026_10_WAS_NYG", "player": "Some Receiver", "player_id": "00-1",
             "market_key": "player_receptions", "book": "DK", "line": 4.5, "over": -125, "under": 105},
            {"run_utc": "2026-11-13T02:00:00+00:00", "game_id": "2026_10_WAS_NYG", "player": "Some Receiver", "player_id": "00-1",
             "market_key": "player_receptions", "book": "DK", "line": 5.5, "over": 100, "under": -120},  # after kickoff
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "volume_log.csv"
            pd.DataFrame([{field: row.get(field, "") for field in board.VOLUME_LOG_FIELDS} for row in rows]).to_csv(path, index=False)
            with mock.patch.object(board, "VOLUME_LOG", path):
                found = backtest_volume.logged_lines(GAMES)
        self.assertEqual(sorted(zip(found["side"], found["line"], found["price"])), [("Over", 4.5, -125), ("Under", 4.5, 105)])
        self.assertEqual(set(found["book"]), {"draftkings"})  # spelled the way The Odds API spells it, like the caches
        self.assertEqual(set(found["market"]), {"player_receptions"})


if __name__ == "__main__":
    unittest.main()
