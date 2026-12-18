"""Unit tests for fetch_odds.py: turning a game-lines response into rows, and a pull that names eight more books for
the private record while the cache the model reads stays what it was. No network: The Odds API is a stand-in, and
the folders are temporary.

    python -m unittest discover -s tests -v

The game-lines response below has the shape The Odds API returned on 2026-11-25 for spreads, totals and h2h (the
moneyline). The numbers are that day's Green Bay at Los Angeles Rams lines.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fetch_odds  # noqa: E402

EVENT = {
    "id": "5b612899d6dcdf998107f2c6c6e49a58", "sport_key": "americanfootball_nfl", "commence_time": "2026-11-26T01:00:00Z",
    "home_team": "Los Angeles Rams", "away_team": "Green Bay Packers",
    "bookmakers": [
        {"key": "draftkings", "title": "DraftKings", "markets": [
            {"key": "spreads", "outcomes": [{"name": "Green Bay Packers", "price": -110, "point": 2.5},
                                            {"name": "Los Angeles Rams", "price": -109, "point": -2.5}]},
            {"key": "totals", "outcomes": [{"name": "Over", "price": -121, "point": 43.5},
                                           {"name": "Under", "price": 101, "point": 43.5}]},
            {"key": "h2h", "outcomes": [{"name": "Green Bay Packers", "price": 121},
                                        {"name": "Los Angeles Rams", "price": -143}]}]},
        {"key": "fanduel", "title": "FanDuel", "markets": [
            {"key": "spreads", "outcomes": [{"name": "Green Bay Packers", "price": -108, "point": 2.5},
                                            {"name": "Los Angeles Rams", "price": -112, "point": -2.5}]}]},
    ],
}


class GameLineTests(unittest.TestCase):
    def test_the_moneyline_is_asked_for_and_has_its_columns(self):
        self.assertEqual(set(fetch_odds.GAME_MARKETS), {"spreads", "totals", "h2h"})
        self.assertTrue({"home_ml", "away_ml"} <= set(fetch_odds.GAME_LINE_COLUMNS))

    def test_one_row_per_book_with_spread_total_and_moneyline(self):
        rows = pd.DataFrame(fetch_odds._game_line_rows([EVENT]), columns=fetch_odds.GAME_LINE_COLUMNS)
        self.assertEqual(list(rows["book"]), ["draftkings", "fanduel"])
        dk = rows.iloc[0]
        self.assertEqual((dk["away"], dk["home"]), ("GB", "LA"))
        self.assertEqual((dk["home_spread"], dk["home_spread_price"], dk["away_spread_price"]), (-2.5, -109, -110))
        self.assertEqual((dk["total"], dk["over_price"], dk["under_price"]), (43.5, -121, 101))
        self.assertEqual((dk["home_ml"], dk["away_ml"]), (-143, 121))  # home is the Rams, away the Packers

    def test_a_book_without_a_market_leaves_it_empty(self):
        fd = pd.DataFrame(fetch_odds._game_line_rows([EVENT]), columns=fetch_odds.GAME_LINE_COLUMNS).iloc[1]
        self.assertEqual(fd["home_spread"], -2.5)
        self.assertTrue(pd.isna(fd["home_ml"]) and pd.isna(fd["away_ml"]) and pd.isna(fd["total"]))


# ------------------------------------------------------------- a whole pull

NOW = datetime(2026, 12, 18, 13, 37, 5, tzinfo=timezone.utc)
TWO = "draftkings,fanduel"
TEN = "draftkings,fanduel,betmgm,williamhill_us,betrivers,fanatics,espnbet,courtside,circasports,betonlineag"
GAMES = [{"id": "ev1", "sport_key": "americanfootball_nfl", "commence_time": "2026-12-19T21:30:00Z",
          "home_team": "Los Angeles Rams", "away_team": "Green Bay Packers"},
         {"id": "ev2", "sport_key": "americanfootball_nfl", "commence_time": "2027-01-03T18:00:00Z",
          "home_team": "Detroit Lions", "away_team": "Chicago Bears"}]
# what each book has up, in the order The Odds API hands the books back (not the order they are named in)
POSTED = {
    "fanduel": {"player_receptions": ("Some Receiver", 4.5, -120, 100), "player_anytime_td": ("Some Receiver", None, 150, None)},
    "betmgm": {"player_rush_attempts": ("Some Back", 16.5, -777, 555), "player_receptions": ("Some Receiver", 5.5, -130, 105)},
    "draftkings": {"player_rush_attempts": ("Some Back", 15.5, -115, -105), "player_receptions": ("Some Receiver", 4.5, -118, -102)},
    "espnbet": {"player_rush_attempts": ("Some Back", 15.5, -777, 555)},
    "betrivers": {"player_anytime_td": ("Some Receiver", None, 555, None)},
}


def props_answer(game: dict, named: str, markets: str, posted: dict | None = None) -> dict:
    """One game's props as The Odds API would answer a call naming the books in `named`."""
    books = []
    for book, lines in (POSTED if posted is None else posted).items():
        if book not in named.split(","):
            continue
        made = []
        for market, (player, line, first, second) in lines.items():
            if market not in markets.split(","):
                continue
            if line is None:
                outcomes = [{"name": "Yes", "description": player, "price": first}]
            else:
                outcomes = [{"name": "Over", "description": player, "price": first, "point": line},
                            {"name": "Under", "description": player, "price": second, "point": line}]
            made.append({"key": market, "last_update": "2026-12-18T13:30:00Z", "outcomes": outcomes})
        if made:
            books.append({"key": book, "title": book.title(), "markets": made})
    return {**game, "bookmakers": books}


class PullTests(unittest.TestCase):
    """Each test gets its own project folder: the odds cache, the credit log and a private folder that is a checkout."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        cache, private = self.root / "data" / "odds", self.root / "private_logs"
        (private / ".git").mkdir(parents=True)
        (self.root / "logs").mkdir()
        self.props_dir, self.books_log, self.credit_log = cache / "props", private / "books", self.root / "logs" / "odds_credits.csv"
        patches = {"ROOT": self.root, "CACHE_DIR": cache, "PROPS_DIR": self.props_dir, "EVENTS_FILE": cache / "events.json",
                   "GAME_LINES_FILE": cache / "game_lines.json", "LAST_PULL_FILE": cache / "last_pull.json",
                   "CREDIT_LOG": self.credit_log, "PRIVATE_LOGS": private, "BOOKS_LOG": self.books_log}
        for name, value in patches.items():
            patch = mock.patch.object(fetch_odds, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        for patch in (mock.patch.object(fetch_odds, "utc_now", return_value=NOW), mock.patch.object(fetch_odds.time, "sleep"),
                      mock.patch.object(fetch_odds, "load_config", return_value={}),
                      mock.patch.dict(os.environ, {"GITHUB_ACTIONS": ""})):
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.folder.cleanup()

    def fake_api(self, fail_with_ten: bool = False, dear_with_ten: bool = False, posted: dict | None = None):
        calls, state = [], {"left": 5000}

        def credits(cost: int) -> dict:
            state["left"] -= cost
            return {"cost": cost, "used": 20000 - state["left"], "remaining": state["left"]}

        def api_get(path: str, params: dict, key: str):
            calls.append((path, dict(params)))
            if path == f"/sports/{fetch_odds.SPORT}/events":
                return [dict(game) for game in GAMES], credits(0)
            if path == f"/sports/{fetch_odds.SPORT}/odds":
                lines = [{**game, "bookmakers": [{"key": "draftkings", "markets": [{"key": "spreads", "outcomes": [
                    {"name": game["away_team"], "price": -110, "point": 2.5}, {"name": game["home_team"], "price": -110, "point": -2.5}]}]}]}
                    for game in GAMES]
                return lines, credits(3)
            game = next(game for game in GAMES if f"/events/{game['id']}/" in path)
            ten = len(params["bookmakers"].split(",")) > 2
            if ten and fail_with_ten:
                raise fetch_odds.OddsApiError(f"{path}: HTTP 422 Invalid bookmakers")
            answer = props_answer(game, params["bookmakers"], params["markets"], posted)
            returned = {market["key"] for book in answer["bookmakers"] for market in book["markets"]}
            return answer, credits(len(returned) * (2 if ten and dear_with_ten else 1))

        return api_get, calls

    def pull(self, api_get, log_more: bool | None = None, max_age: float = 0.0) -> tuple[int, str]:
        with mock.patch.object(fetch_odds, "api_get", api_get), redirect_stdout(io.StringIO()) as shown:
            code = fetch_odds.pull("not-a-real-key", "a test", 400.0, max_age, True, log_more)
        return code, shown.getvalue()

    def cache(self) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in sorted(self.props_dir.glob("*.json"))}

    def kept(self) -> list[str]:
        return sorted(str(path.relative_to(self.books_log)).replace("\\", "/") for path in self.books_log.rglob("*") if path.is_file())

    def props_calls(self, calls) -> list[str]:
        return [params["bookmakers"] for path, params in calls if path.endswith("/odds") and "/events/" in path]

    def test_the_cache_the_model_reads_is_byte_for_byte_what_two_books_alone_give(self):
        api_get, calls = self.fake_api()
        self.assertEqual(self.pull(api_get, log_more=False)[0], 0)
        self.assertEqual(self.props_calls(calls), [TWO, TWO])
        alone, table_alone = self.cache(), fetch_odds.props()
        for path in self.props_dir.glob("*.json"):
            path.unlink()
        api_get, calls = self.fake_api()
        self.assertEqual(self.pull(api_get, log_more=True)[0], 0)
        self.assertEqual(self.props_calls(calls), [TEN, TEN])
        self.assertEqual(self.cache(), alone)  # the files themselves, not just what is read from them
        self.assertEqual(sorted(alone), ["ev1.json", "ev2.json"])
        pd.testing.assert_frame_equal(fetch_odds.props(), table_alone)
        self.assertEqual(sorted(fetch_odds.props()["book"].unique()), ["draftkings", "fanduel"])
        record = json.loads(alone["ev1.json"])
        self.assertEqual(record["params"]["bookmakers"], TWO)
        self.assertEqual([book["key"] for book in record["data"]["bookmakers"]], ["fanduel", "draftkings"])  # the API's order, kept

    def test_the_game_lines_call_still_names_the_two_board_books(self):
        api_get, calls = self.fake_api()
        self.pull(api_get, log_more=True)
        lines = [params for path, params in calls if path == f"/sports/{fetch_odds.SPORT}/odds"]
        self.assertEqual([params["bookmakers"] for params in lines], [TWO])

    def test_the_whole_answer_is_kept_in_the_private_folder_and_no_price_of_theirs_is_printed(self):
        api_get, calls = self.fake_api()
        code, shown = self.pull(api_get, log_more=True)
        self.assertEqual(self.kept(), ["2026/ev1/20261218T133705Z.json.gz", "2026/ev2/20261218T133705Z.json.gz"])  # a January game: season 2026
        record = fetch_odds.read_packed(self.books_log / "2026" / "ev1" / "20261218T133705Z.json.gz")
        self.assertEqual(record["params"]["bookmakers"], TEN)
        self.assertEqual([book["key"] for book in record["data"]["bookmakers"]], ["fanduel", "betmgm", "draftkings", "espnbet", "betrivers"])
        self.assertEqual(record["fetched_utc"], "2026-12-18T13:37:05+00:00")
        self.assertIn("kept for the record, with 3 more books", shown)
        for private in ("-777", "555", "betmgm", "espnbet", "betrivers", "BetMGM"):
            self.assertNotIn(private, shown)
        self.assertNotIn("not-a-real-key", shown + self.credit_log.read_text(encoding="utf-8") + json.dumps(record))
        self.assertNotIn("apiKey", json.dumps(record))

    def test_the_credit_log_counts_the_markets_the_call_was_billed_for(self):
        only_dk_attempts = {**POSTED, "draftkings": {"player_receptions": POSTED["draftkings"]["player_receptions"]}}
        api_get, calls = self.fake_api(posted=only_dk_attempts)  # rush attempts is up at two of the eight and at neither board book
        code, shown = self.pull(api_get, log_more=True)
        log = pd.read_csv(self.credit_log)
        props = log[log["call"] == "props"]
        self.assertEqual(props["markets_returned"].tolist(), [3, 3])  # receptions, anytime TD, and rush attempts at the others
        self.assertEqual(props["cost"].tolist(), [3, 3])
        self.assertIn("got 2, 3 credits", shown)  # the board got two markets; the call was billed for three
        self.assertNotIn("warning", shown)

    def test_a_ten_book_call_that_fails_falls_back_to_the_two_for_the_rest_of_the_run(self):
        api_get, calls = self.fake_api(fail_with_ten=True)
        code, shown = self.pull(api_get, log_more=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.props_calls(calls), [TEN, TWO, TWO])
        self.assertEqual(shown.count("could not be pulled with ten books named"), 1)
        self.assertEqual(sorted(self.cache()), ["ev1.json", "ev2.json"])
        self.assertEqual(self.kept(), [])

    def test_a_ten_book_call_that_costs_more_goes_back_to_the_two(self):
        api_get, calls = self.fake_api(dear_with_ten=True)
        code, shown = self.pull(api_get, log_more=True)
        self.assertEqual(code, 0)
        self.assertEqual(self.props_calls(calls), [TEN, TWO])
        self.assertIn("warning: GB@LA: the props call cost 6 credits for 3 markets with ten books named", shown)
        self.assertEqual(sorted(self.cache()), ["ev1.json", "ev2.json"])

    def test_on_github_the_warning_is_one_its_run_page_shows(self):
        api_get, calls = self.fake_api(fail_with_ten=True)
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            code, shown = self.pull(api_get, log_more=True)
        self.assertIn("::warning::The props could not be pulled with ten books named", shown)

    def test_without_the_private_checkout_the_pull_is_what_it_was(self):
        (self.root / "private_logs" / ".git").rmdir()
        api_get, calls = self.fake_api()
        code, shown = self.pull(api_get, log_more=True)
        self.assertEqual(code, 0)
        self.assertIn("not kept: private_logs/ is not a checkout of the private repository", shown)
        self.assertEqual(sorted(self.cache()), ["ev1.json", "ev2.json"])
        self.assertFalse(self.books_log.exists())

    def test_a_record_that_cannot_be_written_does_not_stop_the_pull(self):
        api_get, calls = self.fake_api()
        with mock.patch.object(fetch_odds, "write_packed", side_effect=OSError("disk full")):
            code, shown = self.pull(api_get, log_more=True)
        self.assertEqual(code, 0)
        self.assertEqual(shown.count("not kept: OSError: disk full"), 2)
        self.assertEqual(sorted(self.cache()), ["ev1.json", "ev2.json"])
        self.assertEqual(len(fetch_odds.props()), 14)  # seven prices a game at the two board books, none from the other two

    def test_config_json_can_go_back_to_naming_two(self):
        api_get, calls = self.fake_api()
        with mock.patch.object(fetch_odds, "load_config", return_value={"log_books": False}):
            self.pull(api_get)
        self.assertEqual(self.props_calls(calls), [TWO, TWO])
        self.assertEqual(self.kept(), [])
        api_get, calls = self.fake_api()
        self.pull(api_get)  # nothing said in config.json: ten are named
        self.assertEqual(self.props_calls(calls), [TEN, TEN])
        self.assertIs(fetch_odds.load_config.return_value.get("log_books"), None)

    def test_a_game_pulled_minutes_ago_is_not_pulled_or_kept_again(self):
        api_get, calls = self.fake_api()
        self.pull(api_get, log_more=True, max_age=10.0)
        before = len(calls)
        code, shown = self.pull(api_get, log_more=True, max_age=10.0)
        self.assertEqual(self.props_calls(calls[before:]), [])
        self.assertIn("reused from cache, 0 credits", shown)
        self.assertEqual(len(self.kept()), 2)


class BooksOnlyTests(unittest.TestCase):
    def test_only_the_board_books_are_left_and_nothing_else_is_touched(self):
        answer = props_answer(GAMES[0], TEN, "player_rush_attempts,player_receptions,player_anytime_td")
        kept = fetch_odds.board_books_only(answer)
        self.assertEqual([book["key"] for book in kept["bookmakers"]], ["fanduel", "draftkings"])
        self.assertEqual(kept, props_answer(GAMES[0], TWO, "player_rush_attempts,player_receptions,player_anytime_td"))
        self.assertEqual(len(answer["bookmakers"]), 5)  # the answer itself is not changed
        self.assertEqual(fetch_odds.board_books_only({"id": "x"}), {"id": "x", "bookmakers": []})

    def test_the_default_config_names_the_eight_and_the_switch_is_a_plain_false(self):
        import common
        self.assertIs(common.DEFAULT_CONFIG["log_books"], True)
        self.assertEqual(len(fetch_odds.LOG_BOOKS), 8)
        self.assertFalse(set(fetch_odds.LOG_BOOKS) & set(fetch_odds.BOOKMAKERS))


if __name__ == "__main__":
    unittest.main()
