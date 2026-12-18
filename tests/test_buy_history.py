"""Tests for src/buy_history.py: buying historical closing lines with ten books named, into the private folder, never
into the reserve. No network: The Odds API is a stand-in, and the folders are temporary.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import buy_history  # noqa: E402
import common  # noqa: E402
import fetch_odds  # noqa: E402

KICK = pd.Timestamp("2025-10-03T00:15:00Z")  # SF at LA, Thursday 2025-10-02 5:15 PM in Arizona
GAMES = pd.DataFrame([
    {"game_id": "2025_05_SF_LA", "season": 2025, "week": 5, "away_team": "SF", "home_team": "LA", "kick": KICK},
    {"game_id": "2025_05_MIN_CLE", "season": 2025, "week": 5, "away_team": "MIN", "home_team": "CLE",
     "kick": pd.Timestamp("2025-10-05T13:30:00Z")},
])
TEN = "draftkings,fanduel,betmgm,williamhill_us,betrivers,fanatics,espnbet,courtside,circasports,betonlineag"


def event(event_id: str, away: str, home: str, kick: str, markets: tuple[str, ...] = ("player_rush_attempts",),
          books: tuple[str, ...] = ("draftkings", "betmgm")) -> dict:
    return {"id": event_id, "sport_key": "americanfootball_nfl", "commence_time": kick, "home_team": home, "away_team": away,
            "bookmakers": [{"key": book, "markets": [
                {"key": market, "last_update": kick, "outcomes": [
                    {"name": "Over", "description": "Some Back", "price": -115, "point": 15.5 + n},
                    {"name": "Under", "description": "Some Back", "price": -105, "point": 15.5 + n}]} for market in markets]}
                for n, book in enumerate(books)]}


SF_LA = event("ev1", "San Francisco 49ers", "Los Angeles Rams", "2025-10-03T00:15:00Z")
MIN_CLE = event("ev2", "Minnesota Vikings", "Cleveland Browns", "2025-10-05T13:30:00Z")
LISTED = {"ev1": SF_LA, "ev2": MIN_CLE}


class Folders(unittest.TestCase):
    """Each test gets its own private store, its own folder of earlier purchases and its own credit log."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.store, self.old, self.credit_log = root / "private_logs" / "history", root / "old", root / "odds_credits.csv"
        (self.old / "td").mkdir(parents=True)
        for patch in (mock.patch.object(buy_history, "STORE", self.store),
                      mock.patch.object(buy_history, "OLD_FOLDERS", (self.old, self.old / "td")),
                      mock.patch.object(buy_history.odds, "CREDIT_LOG", self.credit_log)):
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.folder.cleanup()

    def fake_api(self, balance: int | None = 20000, per_market: int = 10, empty_first: frozenset = frozenset(),
                 always_empty: frozenset = frozenset(), fail: frozenset = frozenset()):
        """A stand-in for fetch_odds.api_get that keeps a balance, and the calls it was sent."""
        calls, state = [], {"left": balance}

        def credits(cost: int) -> dict:
            if state["left"] is None:
                return {"cost": cost, "used": None, "remaining": None}
            state["left"] -= cost
            return {"cost": cost, "used": 20000 - state["left"], "remaining": state["left"]}

        def api_get(path: str, params: dict, key: str):
            calls.append((path, dict(params)))
            if path == f"/sports/{fetch_odds.SPORT}/events":
                return [], credits(0)  # the free list of coming games: only its balance is read
            if path.endswith("/events"):
                return {"timestamp": params["date"], "data": [{**game, "bookmakers": []} for game in LISTED.values()]}, credits(1)
            event_id = path.split("/events/")[1].split("/")[0]
            if event_id in fail:
                raise fetch_odds.OddsApiError(f"{path}: HTTP 422 no such event")
            seen = sum(1 for called, _ in calls if f"/events/{event_id}/" in called)
            if event_id in always_empty or (event_id in empty_first and seen == 1):
                return {"timestamp": params["date"], "data": {**LISTED[event_id], "bookmakers": []}}, credits(0)
            asked = tuple(params["markets"].split(","))
            data = event(event_id, LISTED[event_id]["away_team"], LISTED[event_id]["home_team"], LISTED[event_id]["commence_time"], asked)
            return {"timestamp": "2025-10-03T00:10:00Z", "data": data}, credits(per_market * len(asked))

        return api_get, calls

    def run_main(self, argv: list[str], api_get) -> tuple[int, str]:
        with mock.patch.object(buy_history, "finished_games", return_value=GAMES.copy()), \
                mock.patch.object(buy_history.nfl, "run_info", return_value={"current_season": 2026}), \
                mock.patch.object(buy_history.odds, "api_get", api_get), \
                mock.patch.object(buy_history.odds, "load_key", return_value=("not-a-real-key", "a test")), \
                mock.patch.object(buy_history.time, "sleep"), redirect_stdout(io.StringIO()) as shown:
            code = buy_history.main(argv)
        return code, shown.getvalue()

    def files(self) -> list[str]:
        return sorted(str(path.relative_to(self.store)).replace("\\", "/") for path in self.store.rglob("*") if path.is_file())


class NamingTests(unittest.TestCase):
    def test_ten_books_are_named_and_the_board_s_two_come_first(self):
        self.assertEqual(",".join(buy_history.BOOKS), TEN)
        self.assertEqual(buy_history.BOOKS[:2], fetch_odds.BOOKMAKERS)
        self.assertEqual(len(set(buy_history.BOOKS)), 10)  # ten is one bookmaker group: an eleventh would double every call
        self.assertEqual(set(fetch_odds.BOOK_TITLES), set(buy_history.BOOKS))
        self.assertEqual(fetch_odds.BOOKMAKERS, ("draftkings", "fanduel"))  # what the board is priced on has not changed

    def test_everything_bought_is_kept_in_the_private_folder(self):
        self.assertEqual(buy_history.STORE.parent, common.PRIVATE_LOGS)
        self.assertIn("private_logs/", [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()])

    def test_weeks_and_markets_are_read_strictly(self):
        self.assertEqual(buy_history.parse_weeks(["5-9", "12", "8"]), [5, 6, 7, 8, 9, 12])
        for bad in ("9-5", "five", "5-", "-5", "5-9-12", ""):
            with self.assertRaises(ValueError, msg=bad):
                buy_history.parse_weeks([bad])
        self.assertEqual(buy_history.parse_markets(["attempts"]), ("player_rush_attempts",))
        self.assertEqual(buy_history.parse_markets(["others"]),
                         ("player_rush_yds", "player_receptions", "player_reception_yds", "player_anytime_td"))
        self.assertEqual(buy_history.parse_markets(["td", "attempts"]), ("player_rush_attempts", "player_anytime_td"))
        self.assertEqual(len(buy_history.parse_markets(["all"])), 5)
        with self.assertRaises(ValueError):
            buy_history.parse_markets(["passing"])
        self.assertEqual(buy_history.tag_of(("player_anytime_td", "player_rush_yds")), "ruyd+td")

    def test_a_january_game_belongs_to_the_season_that_started_the_year_before(self):
        self.assertEqual(buy_history.season_of("2026-01-04T18:00:00Z"), 2025)
        self.assertEqual(buy_history.season_of("2025-10-03T00:15:00Z"), 2025)

    def test_bad_weeks_stop_before_anything_is_looked_up(self):
        with redirect_stderr(io.StringIO()) as said, self.assertRaises(SystemExit):
            buy_history.main(["--weeks", "9-5", "--markets", "attempts"])
        self.assertIn("a range of weeks must run upward", said.getvalue())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            buy_history.main(["--weeks", "5"])  # no markets


class BuyTests(Folders):
    def test_a_dry_run_spends_nothing_and_calls_nothing(self):
        def refuse(*args):
            raise AssertionError("the dry run called The Odds API")
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts"], refuse)
        self.assertEqual(code, 0)
        self.assertIn("2 games to buy: at most 21 credits (1 for the weeks' lists of games, 10 a game); reserve 3,000", shown)
        self.assertIn("DraftKings, FanDuel, BetMGM, Caesars, BetRivers, Fanatics, theScore Bet, Courtside, Circa Sports, BetOnline.ag", shown)
        self.assertIn("Dry run: nothing was bought.", shown)
        self.assertFalse(self.credit_log.exists())
        self.assertEqual(self.files(), [])

    def test_it_names_ten_books_and_buys_the_snapshot_before_kickoff_into_the_private_store(self):
        api_get, calls = self.fake_api()
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"], api_get)
        self.assertEqual(code, 0)
        paid = [(path, params) for path, params in calls if path.endswith("/odds")]
        self.assertEqual([path.split("/")[-2] for path, _ in paid], ["ev1", "ev2"])
        self.assertTrue(all(path.startswith("/historical/") for path, _ in paid))
        self.assertEqual({params["bookmakers"] for _, params in paid}, {TEN})
        self.assertEqual(paid[0][1]["date"], "2025-10-03T00:10:00Z")  # kickoff minus five minutes
        self.assertEqual(paid[0][1]["markets"], "player_rush_attempts")
        self.assertEqual(self.files(), ["2025/ev1.att.json.gz", "2025/ev2.att.json.gz", "2025/events/week05.json.gz"])
        saved = buy_history.read_record(self.store / "2025" / "ev1.att.json.gz")
        self.assertEqual((saved["snapshot_utc"], saved["data"]["id"], saved["credits"]["cost"]), ("2025-10-03T00:10:00Z", "ev1", 10))
        self.assertIn("bought 2 games; spent 21 credits; balance 19,979", shown)
        log = pd.read_csv(self.credit_log)
        self.assertEqual(log["call"].tolist(), ["historical events", "historical props", "historical props"])
        self.assertEqual(log["cost"].tolist(), [1, 10, 10])
        everything = shown + self.credit_log.read_text(encoding="utf-8") + json.dumps(saved)
        self.assertNotIn("not-a-real-key", everything)
        self.assertNotIn("apiKey", everything)

    def test_the_reserve_is_never_touched(self):
        # 3,020 credits: the list (1) leaves 3,019, the first game (10) leaves 3,009, and a second would leave 2,999
        api_get, calls = self.fake_api(balance=3020)
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"], api_get)
        self.assertEqual(code, 0)
        self.assertEqual(len([path for path, _ in calls if path.endswith("/odds")]), 1)
        self.assertIn("stopping: the next call could leave 2,999 credits, under the reserve of 3,000", shown)
        self.assertIn("bought 1 games; spent 11 credits; balance 3,009", shown)

    def test_a_call_that_leaves_exactly_the_reserve_is_made(self):
        api_get, calls = self.fake_api(balance=3021)
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"], api_get)
        self.assertEqual(len([path for path, _ in calls if path.endswith("/odds")]), 2)
        self.assertIn("balance 3,000", shown)

    def test_no_room_for_the_list_of_games_buys_nothing(self):
        api_get, calls = self.fake_api(balance=3000)
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"], api_get)
        self.assertEqual([path for path, _ in calls], [f"/sports/{fetch_odds.SPORT}/events"])  # the free balance call only
        self.assertIn("under the reserve of 3,000", shown)
        self.assertEqual(self.files(), [])

    def test_a_reserve_of_one_s_own_choosing_and_a_cap(self):
        api_get, calls = self.fake_api(balance=20000)
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy", "--max-credits", "11"], api_get)
        self.assertEqual(len([path for path, _ in calls if path.endswith("/odds")]), 1)
        self.assertIn("stopping: the next call could take the spend past the cap of 11", shown)
        api_get, calls = self.fake_api(balance=20000)
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy", "--reserve", "19995"], api_get)
        self.assertEqual(len([path for path, _ in calls if path.endswith("/odds")]), 0)  # the list was bought before: 20,000 - 10 < 19,995

    def test_without_a_reported_balance_nothing_is_bought(self):
        api_get, calls = self.fake_api(balance=None)
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"], api_get)
        self.assertEqual(code, 1)
        self.assertEqual(len(calls), 1)
        self.assertIn("did not report the balance", shown)
        self.assertEqual(self.files(), [])

    def test_a_call_dearer_than_ten_a_market_stops_everything(self):
        api_get, calls = self.fake_api(per_market=20)  # as if the ten books counted as two groups
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"], api_get)
        self.assertEqual(code, 1)
        self.assertIn("SF@LA cost 20 credits, more than the 10 expected: stopping to check", shown)
        self.assertEqual(len([path for path, _ in calls if path.endswith("/odds")]), 1)
        self.assertIn("2025/ev1.att.json.gz", self.files())  # it was paid for, so it is kept

    def test_a_snapshot_with_no_lines_is_asked_again_an_hour_earlier(self):
        api_get, calls = self.fake_api(empty_first=frozenset({"ev1"}))
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy", "--limit", "1"], api_get)
        self.assertEqual(code, 0)
        self.assertEqual([params["date"] for path, params in calls if path.endswith("/odds")], ["2025-10-03T00:10:00Z", "2025-10-02T23:15:00Z"])
        self.assertIn("bought 1 games", shown)
        self.assertTrue(buy_history.read_record(self.store / "2025" / "ev1.att.json.gz")["data"]["bookmakers"])

    def test_a_game_with_no_lines_at_all_is_written_down_and_not_asked_again(self):
        api_get, calls = self.fake_api(always_empty=frozenset({"ev1"}))
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"], api_get)
        self.assertIn("no lines for SF@LA", shown)
        self.assertIsNone(buy_history.read_record(self.store / "2025" / "ev1.att.json.gz")["data"])
        api_get, calls = self.fake_api()
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"], api_get)
        self.assertIn("bought, no lines in either snapshot", shown)
        self.assertIn("Nothing to buy.", shown)
        self.assertEqual(calls, [])
        self.assertEqual(len(buy_history.props(2025)), 4)  # the other game's lines; the empty one adds none

    def test_a_second_pass_buys_only_what_is_missing_and_does_not_pay_for_the_list_again(self):
        api_get, calls = self.fake_api()
        self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy", "--limit", "1"], api_get)
        api_get, calls = self.fake_api()
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "all"], api_get)
        self.assertIn("to buy: ruyd, rec, reyd, td", shown)  # SF@LA has its attempts
        self.assertIn("2 games to buy: at most 90 credits (0 for the weeks' lists of games, 50 a game)", shown)
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "all", "--buy"], api_get)
        paid = [(path, params) for path, params in calls if "/historical/" in path]
        self.assertEqual([path.split("/")[-1] for path, _ in paid], ["odds", "odds"])  # no list of games this time
        self.assertEqual(paid[0][1]["markets"], "player_rush_yds,player_receptions,player_reception_yds,player_anytime_td")
        self.assertEqual(paid[1][1]["markets"].count(","), 4)
        self.assertIn("spent 90 credits", shown)
        self.assertEqual(self.files(), ["2025/ev1.att.json.gz", "2025/ev1.ruyd+rec+reyd+td.json.gz",
                                        "2025/ev2.att+ruyd+rec+reyd+td.json.gz", "2025/events/week05.json.gz"])
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "all", "--buy"], api_get)
        self.assertIn("Nothing to buy.", shown)

    def test_a_game_the_list_does_not_have_is_skipped_and_costs_nothing(self):
        games = pd.concat([GAMES, pd.DataFrame([{"game_id": "2025_05_NE_BUF", "season": 2025, "week": 5, "away_team": "NE",
                                                 "home_team": "BUF", "kick": pd.Timestamp("2025-10-06T00:20:00Z")}])], ignore_index=True)
        api_get, calls = self.fake_api()
        with mock.patch.object(buy_history, "finished_games", return_value=games), \
                mock.patch.object(buy_history.odds, "api_get", api_get), \
                mock.patch.object(buy_history.odds, "load_key", return_value=("not-a-real-key", "a test")), \
                mock.patch.object(buy_history.time, "sleep"), redirect_stdout(io.StringIO()) as shown:
            buy_history.main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"])
        self.assertIn("NE@BUF: not in The Odds API's list of games for week 5, skipped", shown.getvalue())
        self.assertIn("not listed: NE@BUF", shown.getvalue())
        self.assertIn("spent 21 credits", shown.getvalue())

    def test_a_game_a_week_from_the_one_listed_is_not_taken_for_it(self):
        late = KICK.to_pydatetime() + pd.Timedelta(days=7)
        self.assertIsNone(buy_history.find_event([SF_LA], "SF", "LA", late))
        self.assertIsNotNone(buy_history.find_event([SF_LA], "SF", "LA", KICK.to_pydatetime() + pd.Timedelta(hours=3)))
        strange = {**SF_LA, "away_team": "NFC All Stars"}  # a listed game between teams the schedule does not know
        self.assertIsNone(buy_history.find_event([strange], "SF", "LA", KICK.to_pydatetime()))

    def test_three_failed_calls_in_a_row_give_up(self):
        three = pd.concat([GAMES] * 2, ignore_index=True)
        api_get, calls = self.fake_api(fail=frozenset({"ev1", "ev2"}))
        with mock.patch.object(buy_history, "finished_games", return_value=three), \
                mock.patch.object(buy_history.odds, "api_get", api_get), \
                mock.patch.object(buy_history.odds, "load_key", return_value=("not-a-real-key", "a test")), \
                mock.patch.object(buy_history.time, "sleep"), redirect_stdout(io.StringIO()) as shown:
            code = buy_history.main(["--season", "2025", "--weeks", "5", "--markets", "attempts", "--buy"])
        self.assertEqual(len([path for path, _ in calls if path.endswith("/odds")]), 3)
        self.assertIn("stopping: 3 calls failed one after another", shown.getvalue())
        self.assertIn("bought 0 games", shown.getvalue())


class GamesTests(Folders):
    SCHEDULE = pd.DataFrame([
        {"game_id": "2025_06_PHI_NYG", "season": 2025, "game_type": "REG", "week": 6, "gameday": "2025-10-09", "gametime": "20:15", "away_team": "PHI", "home_team": "NYG"},
        {"game_id": "2025_05_SF_LA", "season": 2025, "game_type": "REG", "week": 5, "gameday": "2025-10-02", "gametime": "20:15", "away_team": "SF", "home_team": "LA"},
        {"game_id": "2025_05_MIN_CLE", "season": 2025, "game_type": "REG", "week": 5, "gameday": "2025-10-05", "gametime": "09:30", "away_team": "MIN", "home_team": "CLE"},
        {"game_id": "2025_07_PIT_CIN", "season": 2025, "game_type": "REG", "week": 7, "gameday": "2025-10-16", "gametime": "20:15", "away_team": "PIT", "home_team": "CIN"},
        {"game_id": "2026_05_TB_DAL", "season": 2026, "game_type": "REG", "week": 5, "gameday": "2026-10-08", "gametime": "20:15", "away_team": "TB", "home_team": "DAL"},
        {"game_id": "2025_19_GB_PHI", "season": 2025, "game_type": "WC", "week": 5, "gameday": "2025-10-04", "gametime": "16:30", "away_team": "GB", "home_team": "PHI"},
    ])

    def test_only_the_season_s_finished_regular_season_games_in_the_weeks_asked_for_earliest_first(self):
        now = pd.Timestamp("2025-10-10T03:00:00Z").to_pydatetime()  # PHI at NYG kicked off under three hours ago: not over yet
        with mock.patch.object(buy_history.nfl, "load", return_value=self.SCHEDULE.copy()):
            games = buy_history.finished_games(2025, [5, 6], now)
            self.assertEqual(games["game_id"].tolist(), ["2025_05_SF_LA", "2025_05_MIN_CLE"])
            self.assertEqual(games["kick"].iloc[0], pd.Timestamp("2025-10-03T00:15:00Z"))  # 8:15 PM Eastern, in UTC
            later = pd.Timestamp("2025-10-10T04:30:00Z").to_pydatetime()
            self.assertEqual(buy_history.finished_games(2025, [5, 6], later)["game_id"].tolist()[-1], "2025_06_PHI_NYG")
            self.assertEqual(buy_history.finished_games(2026, [5], now).empty, True)  # next season's game has not been played

    def test_the_dry_run_reads_the_balance_from_the_credit_log_and_calls_nothing(self):
        self.credit_log.write_text("time_utc,remaining\n2026-12-18T04:08:38+00:00,5000\n", encoding="utf-8")
        self.assertEqual(buy_history.last_balance(), 5000)
        def refuse(*args):
            raise AssertionError("the dry run called The Odds API")
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "attempts"], refuse)
        self.assertIn("balance on the last logged call: 5,000, so 2,000 can be spent", shown)
        self.credit_log.unlink()
        self.assertIsNone(buy_history.last_balance())


class BudgetTests(unittest.TestCase):
    def test_a_call_that_reports_nothing_is_counted_at_the_most_it_could_cost(self):
        budget = buy_history.Budget(3100, 3000)
        self.assertEqual(budget.took({"cost": None, "remaining": None}, 40), 40)
        self.assertEqual((budget.spent, budget.remaining), (40, 3060))
        self.assertTrue(budget.room(60))
        self.assertFalse(budget.room(61))
        self.assertEqual(budget.took({"cost": 10, "remaining": 3000}, 10), 10)  # the balance the API reports wins
        self.assertEqual(budget.remaining, 3000)
        self.assertFalse(budget.room(1))


class StoreTests(Folders):
    def old_record(self, data: dict, markets: str) -> dict:
        return {"fetched_utc": "2026-11-30T17:29:37+00:00", "snapshot_utc": "2025-10-03T00:05:00Z",
                "params": {"bookmakers": "draftkings,fanduel", "markets": markets}, "credits": {"cost": 10}, "data": data}

    def test_the_earlier_two_book_purchases_are_copied_in_once_as_they_are(self):
        td = event("ev1", "San Francisco 49ers", "Los Angeles Rams", "2025-10-03T00:15:00Z", ("player_anytime_td",), ("draftkings", "fanduel"))
        record = self.old_record(td, "player_anytime_td")
        (self.old / "td" / "ev1.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        (self.old / "ev9.json").write_text(json.dumps({"fetched_utc": "x", "data": {}}), encoding="utf-8")  # nothing in it: left out
        with redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(buy_history.main(["--adopt"]), 0)
        self.assertIn("1 earlier purchases copied", shown.getvalue())
        self.assertEqual(self.files(), ["2025/ev1.td.two.json.gz"])
        self.assertEqual(buy_history.read_record(self.store / "2025" / "ev1.td.two.json.gz"), record)
        before = (self.store / "2025" / "ev1.td.two.json.gz").read_bytes()
        self.assertEqual(buy_history.adopt(), 0)
        self.assertEqual((self.store / "2025" / "ev1.td.two.json.gz").read_bytes(), before)
        self.assertTrue((self.old / "td" / "ev1.json").exists())  # the copy on this PC stays where the older back-tests read it

    def test_a_two_book_purchase_does_not_count_as_bought_with_ten(self):
        td = event("ev1", "San Francisco 49ers", "Los Angeles Rams", "2025-10-03T00:15:00Z", ("player_anytime_td",), ("draftkings", "fanduel"))
        (self.old / "td" / "ev1.json").write_text(json.dumps(self.old_record(td, "player_anytime_td")), encoding="utf-8")
        buy_history.adopt()
        self.assertEqual(buy_history.bought(2025), {})
        api_get, calls = self.fake_api()
        code, shown = self.run_main(["--season", "2025", "--weeks", "5", "--markets", "td", "--buy", "--limit", "1"], api_get)
        self.assertEqual(set(buy_history.bought(2025)[("SF", "LA")]), {"player_anytime_td"})
        table = buy_history.props(2025)
        self.assertEqual(sorted(table["book"].unique()), ["betmgm", "draftkings", "fanduel"])
        # DraftKings is in both purchases: its prices are read once, from the ten-book one (the later snapshot here)
        dk, fd = table[table["book"] == "draftkings"], table[table["book"] == "fanduel"]
        self.assertEqual((len(dk), dk["snapshot_utc"].unique().tolist(), dk["named"].unique().tolist()), (2, ["2025-10-03T00:10:00Z"], [10]))
        # FanDuel is only in the two-book one
        self.assertEqual((fd["snapshot_utc"].unique().tolist(), fd["named"].unique().tolist()), (["2025-10-03T00:05:00Z"], [2]))
        self.assertEqual(table["season"].unique().tolist(), [2025])

    def test_the_same_record_always_makes_the_same_file(self):
        first, second = self.store / "a.json.gz", self.store / "b.json.gz"
        with mock.patch("time.time", return_value=1_700_000_000.0):
            buy_history.write_record(first, {"data": SF_LA})
        with mock.patch("time.time", return_value=1_800_000_000.0):  # a gzip file carries the time it was made unless told not to
            buy_history.write_record(second, {"data": SF_LA})
        self.assertEqual(first.read_bytes(), second.read_bytes())
        self.assertEqual(sorted(path.name for path in self.store.iterdir()), ["a.json.gz", "b.json.gz"])  # no half-written file left

    def test_props_reads_every_season_in_the_store(self):
        buy_history.write_record(self.store / "2025" / "ev1.att.json.gz", {
            "fetched_utc": "x", "snapshot_utc": "2025-10-03T00:10:00Z", "params": {"bookmakers": TEN, "markets": "player_rush_attempts"}, "data": SF_LA})
        later = event("ev7", "Tampa Bay Buccaneers", "Dallas Cowboys", "2026-10-09T00:15:00Z")
        buy_history.write_record(self.store / "2026" / "ev7.att.json.gz", {
            "fetched_utc": "x", "snapshot_utc": "2026-10-09T00:10:00Z", "params": {"bookmakers": TEN, "markets": "player_rush_attempts"}, "data": later})
        buy_history.write_record(self.store / "2026" / "events" / "week05.json.gz", {"data": [later]})  # a list of games is not lines
        table = buy_history.props()
        self.assertEqual(table.groupby("season")["event_id"].unique().map(list).to_dict(), {2025: ["ev1"], 2026: ["ev7"]})
        self.assertEqual(list(table.columns), fetch_odds.PROP_COLUMNS + ["snapshot_utc", "season", "named"])
        self.assertEqual(list(table.columns), buy_history.PROPS_COLUMNS)
        self.assertEqual(set(table["named"]), {10})
        self.assertEqual(len(buy_history.props(2026)), 4)
        self.assertEqual(buy_history.props(2024).empty, True)


if __name__ == "__main__":
    unittest.main()
