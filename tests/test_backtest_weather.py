"""Tests for src/backtest_weather.py, the back-test of wind and rain against team run rate, pass attempts and
receiving yards. A made-up season with a planted rain effect, made-up gamebook lines and temporary files; no network.

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import backtest_weather as bw  # noqa: E402
import fetch_nflverse as nfl  # noqa: E402
import fetch_weather as fw  # noqa: E402

IN_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"
WORKFLOW = (ROOT / ".github" / "workflows" / "run.yml").read_text(encoding="utf-8")
OPEN_AIR = ["BUF00", "GNB00", "CHI98", "CLE00", "PIT00", "KAN00", "DEN00", "SEA00"]  # the home stadiums of T00 to T07
ROOFED = [("DET00", "dome"), ("MIN01", "dome"), ("DAL00", "closed"), ("HOU00", "open")]  # and of T08 to T11
TEAMS = [f"T{number:02d}" for number in range(12)]
#          temp  wind  gust  chance  inches an hour   the gamebook's line
KINDS = {"calm": (60, 6, 12, 5, 0.00, "Sunny Temp: 60° F, Humidity: 40%, Wind: S 7 mph"),
         "wet": (50, 8, 18, 80, 0.05, "Rain Temp: 50° F, Humidity: 90%, Wind: NE 9 mph"),
         "windy": (45, 19, 28, 10, 0.00, "Cloudy Temp: 45° F, Humidity: 50%, Wind: W 21 mph"),
         "storm": (38, 21, 36, 90, 0.10, "Rain Temp: 38° F, Humidity: 95%, Wind: N 23 mph")}
RAIN_YARDS = -30.0  # what rain is made to cost a team's receiving yards in the made-up season


def made_up_season(weeks: int = 14, seed: int = 3) -> SimpleNamespace:
    """Twelve teams, six games a week. Eight teams play at home in the open air, where a game is calm, wet, windy or
    a storm; four play under a roof. Rain costs a team 30 receiving yards and moves four plays from pass to run;
    wind does nothing."""
    rng = np.random.default_rng(seed)
    attack, defence = dict(zip(TEAMS, rng.normal(0, 15, 12))), dict(zip(TEAMS, rng.normal(0, 10, 12)))
    games, hourly, gamebook, team_games, official = [], {}, {}, [], []
    for week in range(1, weeks + 1):
        order = rng.permutation(TEAMS)
        for slot in range(6):
            away, home = order[2 * slot], order[2 * slot + 1]
            number = TEAMS.index(home)
            kick = pd.Timestamp("2026-09-13T17:00:00Z") + pd.Timedelta(days=7 * (week - 1), hours=int(rng.integers(0, 8)))
            game_id = f"2026_{week:02d}_{away}_{home}"
            if number < 8:
                stadium, roof = OPEN_AIR[number], "outdoors"
                kind = str(rng.choice(list(KINDS), p=[0.55, 0.25, 0.12, 0.08]))
                temp, wind, gust, chance, water, line = KINDS[kind]
                first = int(kick.timestamp()) // 3600 * 3600
                hourly.setdefault(stadium, {}).update({first + 3600 * hour: {
                    "temperature_2m": temp, "wind_speed_10m": wind, "wind_gusts_10m": gust, "precipitation_probability": chance,
                    "precipitation": water, "rain": water, "showers": 0.0, "snowfall": 0.0} for hour in range(6)})
                gamebook[game_id] = line
            else:
                (stadium, roof), kind = ROOFED[number - 8], "roof"
                gamebook[game_id] = "Controlled Climate Temp: 68° F, Humidity: 70%, Wind:  mph"
            games.append({"game_id": game_id, "week": week, "away_team": away, "home_team": home, "location": "Home", "stadium_id": stadium,
                          "roof": roof, "kick": kick, "kind": kind})
            spread = float(rng.integers(-9, 10))
            for team, opponent, fav in ((home, away, spread), (away, home, -spread)):
                rained = kind in ("wet", "storm")
                plays = int(rng.integers(56, 69))
                runs = int(round(plays * (0.43 + 0.004 * fav + rng.normal(0, 0.03))) + (4 if rained else 0))
                yards = 235 + attack[team] + defence[opponent] + (RAIN_YARDS if rained else 0.0) + rng.normal(0, 18)
                team_games.append({"game_id": game_id, "team": team, "opponent": opponent, "week": week, "kick": kick, "fav": fav,
                                   "rush_att": runs, "dropbacks": plays - runs, "plays": plays})
                for share in (0.6, 0.4):  # two passers, so the official numbers have to be added up
                    official.append({"game_id": game_id, "team": team, "attempts": (plays - runs - 2) * share, "receiving_yards": yards * share})
    return SimpleNamespace(games=pd.DataFrame(games), hourly=hourly, gamebook=gamebook, official=pd.DataFrame(official),
                           tables=SimpleNamespace(team_games=pd.DataFrame(team_games), season=2026))


SEASON = made_up_season()
WEATHER = bw.game_weather(SEASON.games, SEASON.hourly, SEASON.gamebook)
ROWS = bw.team_rows(SEASON.tables, SEASON.official, WEATHER)
KIND = dict(zip(SEASON.games["game_id"], SEASON.games["kind"]))


class GamebookTests(unittest.TestCase):
    def test_a_full_line_gives_the_description_the_temperature_the_wind_and_whether_it_names_rain(self):
        self.assertEqual(bw.read_gamebook("Rain Temp: 33° F, Humidity: 97%, Wind: NE 19 mph"),
                         {"book_said": "Rain", "book_temp": 33.0, "book_wind": 19.0, "book_wet": True})
        self.assertEqual(bw.read_gamebook("Sunny, Cool, with Crisp Autumn Wind Temp: 49° F, Humidity: 41%, Wind: W 11 mph"),
                         {"book_said": "Sunny, Cool, with Crisp Autumn Wind", "book_temp": 49.0, "book_wind": 11.0, "book_wet": False})

    def test_a_line_with_no_description_names_nothing(self):
        self.assertEqual(bw.read_gamebook("Temp: 46° F, Humidity: 60%, Wind: S 20 mph"),
                         {"book_said": "", "book_temp": 46.0, "book_wind": 20.0, "book_wet": False})

    def test_which_descriptions_count_as_rain_or_snow(self):
        for words, wet in (("Light Rain", True), ("Steady rain from a hurricane", True), ("Drizzle and mild", True), ("Showers", True),
                           ("Snow", True), ("Flurries", True), ("Light Rain Fog/Mist", True), ("Fog/Mist", False), ("Misting", False),
                           ("Cloudy", False), ("Overcast", False), ("Sunny", False)):
            with self.subTest(words=words):
                self.assertIs(bw.read_gamebook(f"{words} Temp: 40° F, Humidity: 80%, Wind: N 5 mph")["book_wet"], wet)

    def test_the_wind_is_read_with_or_without_a_direction_and_calm_is_zero(self):
        for text, wind in (("Clear Temp: 70° F, Wind: 5 mph", 5.0), ("Clear Temp: 70° F, Wind: SSW 12 mph", 12.0),
                           ("Clear Temp: 70° F, Wind: Calm mph", 0.0), ("Clear Temp: 70° F, Wind:  mph", None), ("Clear Temp: 70° F", None)):
            with self.subTest(text=text):
                self.assertEqual(bw.read_gamebook(text)["book_wind"], wind)
        self.assertEqual(bw.read_gamebook("Snow Temp: -3° F, Humidity: 80%, Wind: N 12 mph")["book_temp"], -3.0)

    def test_no_line_is_nothing_known(self):
        for text in (None, "", "   ", float("nan")):
            self.assertEqual(bw.read_gamebook(text), {"book_said": None, "book_temp": None, "book_wind": None, "book_wet": None})

    @unittest.skipIf(IN_ACTIONS, "the workflow fetches the nflverse files after the tests")
    def test_this_seasons_gamebook_lines_can_all_be_read(self):
        try:
            season = nfl.run_info()["current_season"]
            path = nfl.DATA_DIR / nfl.BY_KEY["pbp"].file_for(season)
            lines = pd.read_parquet(path, columns=["game_id", "weather"]).drop_duplicates("game_id")
            games = bw.played_at_home(season)
        except (FileNotFoundError, KeyError):
            self.skipTest("no nflverse play-by-play and schedule on disk")
        outside = games[[fw.venue(row)[0] == fw.OUTDOORS for row in games.to_dict("records")]]
        self.assertGreater(len(outside), 50)
        self.assertEqual(set(games["game_type"]), {"REG"})
        read = [bw.read_gamebook(text) for text in outside[["game_id"]].merge(lines, on="game_id", how="left")["weather"]]
        known = [line for line in read if line["book_said"] is not None]
        self.assertGreater(len(known), 0.9 * len(outside))  # nearly every game's gamebook has a weather line
        self.assertTrue(all(line["book_temp"] is not None and line["book_wind"] is not None for line in known))


class GameWeatherTests(unittest.TestCase):
    def test_each_open_air_game_is_put_in_the_groups_its_weather_belongs_to(self):
        by_kind = WEATHER.assign(kind=WEATHER["game_id"].map(KIND)).groupby("kind")[list(bw.WEATHER_GROUPS)].agg(["min", "max"])
        expected = {"calm": (0, 0, 0, 0, 0, 0), "wet": (0, 0, 1, 1, 0, 1), "windy": (1, 0, 0, 0, 1, 0), "storm": (1, 1, 1, 1, 1, 1),
                    "roof": (0, 0, 0, 0, 0, 0)}
        for kind, groups in expected.items():
            for group, there in zip(bw.WEATHER_GROUPS, groups):
                with self.subTest(kind=kind, group=group):
                    self.assertEqual((int(by_kind.loc[kind, (group, "min")]), int(by_kind.loc[kind, (group, "max")])), (there, there))

    def test_the_source_is_read_the_way_the_game_card_reads_it(self):
        game = SEASON.games[SEASON.games["kind"] == "storm"].iloc[0]
        row = WEATHER[WEATHER["game_id"] == game["game_id"]].iloc[0]
        card = fw.at_kickoff(SEASON.hourly[game["stadium_id"]], game["kick"].to_pydatetime())
        self.assertEqual((row["temp_f"], row["wind_mph"], row["gust_mph"], row["precip_chance"], row["precip_in"]),
                         (card["temp_f"], card["wind_mph"], card["gust_mph"], card["precip_chance"], card["precip_in"]))
        self.assertEqual((row["wind_mph"], row["gust_mph"], row["precip_chance"], row["precip_in"]), (21, 36, 90, 0.4))  # four hours of 0.10
        self.assertEqual(fw.flags(card), ["wind above 15 mph", "rain likely"])  # the groups are the card's own flags
        self.assertEqual((row["book_said"], row["book_temp"], row["book_wind"]), ("Rain", 38.0, 23.0))

    def test_the_lines_are_drawn_where_the_card_draws_them(self):
        def one(wind: float, gust: float, chance: float, water: float, line: str):
            game = SEASON.games[SEASON.games["kind"] == "calm"].iloc[[0]]
            first = int(game["kick"].iloc[0].timestamp()) // 3600 * 3600
            hours = {first + 3600 * hour: {"temperature_2m": 50, "wind_speed_10m": wind, "wind_gusts_10m": gust, "precipitation_probability": chance,
                                           "precipitation": water, "rain": water, "showers": 0.0, "snowfall": 0.0} for hour in range(6)}
            found = bw.game_weather(game, {game["stadium_id"].iloc[0]: hours}, {game["game_id"].iloc[0]: line}).iloc[0]
            return tuple(bool(found[group]) for group in bw.WEATHER_GROUPS)

        dry = "Cloudy Temp: 50° F, Humidity: 50%, Wind: W 15 mph"
        self.assertEqual(one(15.4, 29.4, 49, 0.0, dry), (False, False, False, False, False, False))  # 15 mph is not above 15
        self.assertEqual(one(15.6, 29.6, 50, 0.0025, dry.replace("15", "16")), (True, True, True, True, True, False))  # 0.0025 an hour is 0.01
        self.assertEqual(one(5, 10, 0, 0.0, "Drizzle Temp: 50° F, Humidity: 90%, Wind: W 3 mph"), (False, False, False, False, False, True))

    def test_a_roofed_game_has_no_weather_and_an_open_air_game_without_numbers_is_marked(self):
        roofed = WEATHER[WEATHER["roofed"]]
        self.assertEqual(len(roofed), int((SEASON.games["kind"] == "roof").sum()))
        self.assertEqual(set(roofed["roof"]), {fw.DOME, fw.RETRACTABLE})  # a retractable roof counts as a roof, open or shut
        self.assertFalse(roofed[list(bw.WEATHER_GROUPS)].any().any())
        self.assertTrue((roofed["wind"] == 0).all() and roofed["wind_mph"].isna().all() and roofed["measured"].all())
        self.assertTrue(WEATHER["measured"].all())
        game = SEASON.games[SEASON.games["kind"] == "storm"].iloc[[0]]
        bare = bw.game_weather(game, {}, {}).iloc[0]  # the source has nothing for the stadium yet
        self.assertFalse(bare["measured"])
        self.assertFalse(any(bare[group] for group in bw.WEATHER_GROUPS))

    def test_calm_and_quiet_games(self):
        kinds = WEATHER["game_id"].map(KIND)
        self.assertTrue((bw.calm(WEATHER) == (kinds == "calm")).all())
        self.assertTrue((bw.quiet(WEATHER) == kinds.isin(["calm", "roof"])).all())


class TeamRowTests(unittest.TestCase):
    def test_every_game_gives_two_rows_with_the_models_run_rate_and_the_official_passing_numbers(self):
        self.assertEqual(len(ROWS), 2 * len(SEASON.games))
        row = ROWS.iloc[0]
        plain = SEASON.tables.team_games.iloc[0]
        self.assertEqual((row["game_id"], row["team"]), (plain["game_id"], plain["team"]))
        self.assertAlmostEqual(row["run_rate"], plain["rush_att"] / plain["plays"])
        self.assertAlmostEqual(row["pass_att"], plain["dropbacks"] - 2)  # the two passers' attempts, added up
        self.assertAlmostEqual(row["ypa"], row["rec_yds"] / row["pass_att"])
        self.assertEqual(bool(row["roofed"]), KIND[row["game_id"]] == "roof")

    def test_a_game_that_is_not_in_the_weather_table_is_left_out(self):
        fewer = bw.team_rows(SEASON.tables, SEASON.official, WEATHER.iloc[:10])
        self.assertEqual(set(fewer["game_id"]), set(WEATHER["game_id"].iloc[:10]))


class EffectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found = bw.effect(ROWS, "rec_yds", ["windy", "wet"], resamples=400)

    def test_the_planted_rain_effect_is_found_and_called_firm(self):
        wet = self.found["wet"]
        self.assertEqual(wet.games, int(WEATHER["wet"].sum()))
        self.assertLess(abs(wet.shift - RAIN_YARDS), 8)
        self.assertTrue(wet.low < wet.shift < wet.high < 0)
        self.assertLess(wet.luck, 0.01)
        self.assertEqual(bw.verdict(wet), "FIRM")

    def test_wind_which_does_nothing_here_is_not_called_firm(self):
        windy = self.found["windy"]
        self.assertGreaterEqual(windy.games, bw.MIN_GAMES)
        self.assertLess(abs(windy.shift), 12)
        self.assertTrue(windy.low < 0 < windy.high)
        self.assertGreater(windy.luck, bw.LUCK)
        self.assertEqual(bw.verdict(windy), "not firm")

    def test_the_yardstick_comes_with_every_fit_and_is_about_zero_here(self):
        roofed = self.found["roofed"]
        self.assertIsNone(roofed.luck)  # roofs are not swapped: a stadium has one or it does not
        self.assertEqual(roofed.games, int(WEATHER["roofed"].sum()))
        self.assertEqual(bw.verdict(roofed), "about zero")

    def test_the_shift_is_the_plain_least_squares_answer(self):
        x = np.column_stack([pd.get_dummies(ROWS["team"], dtype=float), pd.get_dummies(ROWS["opponent"], dtype=float).iloc[:, 1:],
                             ROWS[["fav", "week", "roofed", "windy", "wet"]].astype(float)])
        direct = np.linalg.lstsq(x, ROWS["rec_yds"].to_numpy(), rcond=None)[0]
        self.assertAlmostEqual(self.found["roofed"].shift, direct[-3])
        self.assertAlmostEqual(self.found["windy"].shift, direct[-2])
        self.assertAlmostEqual(self.found["wet"].shift, direct[-1])

    def test_the_same_seed_gives_the_same_answer_and_the_run_rate_moves_the_way_it_was_made_to(self):
        again = bw.effect(ROWS, "rec_yds", ["windy", "wet"], resamples=400)
        self.assertEqual(again, self.found)
        rate = bw.effect(ROWS, "run_rate", ["windy", "wet"], resamples=400)["wet"]
        self.assertTrue(0.04 < rate.shift < 0.09)  # four plays of about 62 moved to the run
        self.assertEqual(bw.verdict(rate), "FIRM")

    def test_a_kind_of_weather_no_game_had_is_too_few_games_not_an_error(self):
        none = ROWS.assign(hail=False)
        found = bw.effect(none, "rec_yds", ["hail", "wet"], resamples=50)
        self.assertEqual(found["hail"].games, 0)
        self.assertEqual(bw.verdict(found["hail"]), "too few games")

    def test_a_row_with_no_number_is_left_out(self):
        holed = ROWS.copy()
        holed.loc[holed.index[:4], "ypa"] = np.nan
        self.assertTrue(np.isfinite(bw.effect(holed, "ypa", ["windy", "wet"], resamples=50)["wet"].shift))


class GapTests(unittest.TestCase):
    GAMES = np.repeat([f"g{number}" for number in range(40)], 2)  # two rows a game

    def test_a_clear_gap_between_two_sets_of_games(self):
        rng = np.random.default_rng(1)
        group, rest = np.arange(80) < 20, np.arange(80) >= 20  # the first ten games against the other thirty
        values = rng.normal(0, 1, 80) + np.where(group, 3.0, 0.0)
        found = bw.gap(values, self.GAMES, group, rest, resamples=400)
        self.assertAlmostEqual(found.shift, values[group].mean() - values[rest].mean())
        self.assertEqual(found.games, 10)
        self.assertTrue(2 < found.low < found.shift < found.high < 4)
        self.assertLess(found.luck, 0.01)
        self.assertEqual(bw.verdict(found), "FIRM")

    def test_no_gap_is_not_firm_and_rows_outside_both_sets_do_not_count(self):
        rng = np.random.default_rng(2)
        values = rng.normal(0, 1, 80)
        group, rest = np.arange(80) < 20, (np.arange(80) >= 20) & (np.arange(80) < 60)
        values[60:] = 1000.0  # the last ten games are in neither set
        found = bw.gap(values, self.GAMES, group, rest, resamples=400)
        self.assertLess(abs(found.shift), 1)
        self.assertTrue(found.low < 0 < found.high)
        self.assertEqual(bw.verdict(found), "not firm")

    def test_an_empty_set_is_too_few_games(self):
        nobody = np.zeros(80, dtype=bool)
        found = bw.gap(np.ones(80), self.GAMES, nobody, ~nobody, resamples=10)
        self.assertTrue(np.isnan(found.shift))
        self.assertEqual((found.games, bw.verdict(found)), (0, "too few games"))


class VerdictTests(unittest.TestCase):
    def test_firm_takes_both_the_interval_and_luck(self):
        self.assertEqual(bw.verdict(bw.Found(-30.0, -50.0, -10.0, 0.01, 12)), "FIRM")
        self.assertEqual(bw.verdict(bw.Found(-30.0, -50.0, -10.0, 0.20, 12)), "leaning")  # the interval alone
        self.assertEqual(bw.verdict(bw.Found(-30.0, -70.0, 10.0, 0.01, 12)), "leaning")  # luck alone
        self.assertEqual(bw.verdict(bw.Found(-30.0, -70.0, 10.0, 0.20, 12)), "not firm")
        self.assertEqual(bw.verdict(bw.Found(30.0, 10.0, 50.0, 0.049, 5)), "FIRM")
        self.assertEqual(bw.verdict(bw.Found(30.0, 10.0, 50.0, 0.05, 5)), "leaning")  # 5% is not under 5%

    def test_fewer_than_five_games_are_never_measured(self):
        self.assertEqual(bw.MIN_GAMES, 5)
        self.assertEqual(bw.verdict(bw.Found(-90.0, -95.0, -85.0, 0.001, 4)), "too few games")
        self.assertIn("too few games to measure", bw.table_line("run rate", bw.SOURCE_WIND, bw.Found(-90.0, -95.0, -85.0, 0.001, 1), 100.0, "pts"))
        self.assertEqual(bw.said(bw.Found(-90.0, -95.0, -85.0, 0.001, 1), 1.0, ""), "1 game, too few to measure")

    def test_a_yardstick_is_read_from_its_interval(self):
        self.assertEqual(bw.verdict(bw.Found(3.3, 0.5, 6.0, None, 46)), "not zero")
        self.assertEqual(bw.verdict(bw.Found(1.3, -1.5, 4.1, None, 65)), "about zero")

    def test_a_table_line_carries_the_shift_the_interval_the_luck_and_the_verdict(self):
        line = bw.table_line("run rate", bw.BOOK_WET, bw.Found(0.052, 0.004, 0.100, 0.006, 17), 100.0, "pts")
        self.assertEqual(line.split(), ["run", "rate", "rain", "named", "(gamebook)", "17", "+5.2", "pts", "+0.4", "to", "+10.0", "0.6%", "FIRM"])
        self.assertEqual(len(bw.TABLE_HEAD.split("firm?")[0]), len(line.split("FIRM")[0]))  # the columns line up


class HistoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.asked = []

        def ask(url, places, first_day, last_day, tries=2):
            self.asked.append((url, places, first_day, last_day))
            return [{1765648800: {"temperature_2m": 40.0}}]

        for patch in (mock.patch.object(fw, "WEATHER_DIR", Path(folder.name)), mock.patch.object(fw, "ask", ask),
                      mock.patch.object(bw.time, "sleep", lambda seconds: None)):
            patch.start()
            self.addCleanup(patch.stop)
        self.games = SEASON.games[SEASON.games["roof"] == "outdoors"]

    def test_the_first_run_asks_once_for_each_stadium_and_later_runs_ask_nothing(self):
        hourly, pulled = bw.history(2026, self.games)
        self.assertEqual(len(self.asked), self.games["stadium_id"].nunique())
        self.assertEqual({call[0] for call in self.asked}, {fw.HISTORY_URL})
        self.assertEqual([call[1] for call in self.asked], [[fw.STADIUMS[key][1:]] for key in sorted(set(self.games["stadium_id"]))])
        ends = (self.games["kick"].max() + pd.Timedelta(hours=5)).strftime("%Y-%m-%d")  # the day the last game's four hours are over
        self.assertEqual({call[2:] for call in self.asked}, {("2026-09-13", ends)})
        self.assertEqual(hourly["BUF00"], {1765648800: {"temperature_2m": 40.0}})
        again, pulled_again = bw.history(2026, self.games)
        self.assertEqual(len(self.asked), self.games["stadium_id"].nunique())  # nothing more was asked
        self.assertEqual((again, pulled_again), (hourly, pulled))  # the hours come back as numbers, not as the file's text
        kept = json.loads(bw.history_file(2026).read_text(encoding="utf-8"))
        self.assertEqual((kept["source"], kept["first_day"], kept["last_day"]), ("Open-Meteo", "2026-09-13", ends))

    def test_a_new_game_or_refresh_pulls_again(self):
        bw.history(2026, self.games)
        count = len(self.asked)
        bw.history(2026, self.games, refresh=True)
        self.assertEqual(len(self.asked), 2 * count)
        later = self.games.copy()
        later.loc[later.index[-1], "kick"] = later["kick"].max() + pd.Timedelta(days=7)
        bw.history(2026, later)
        self.assertEqual(len(self.asked), 3 * count)

    def test_the_past_weather_is_kept_where_git_does_not_look(self):
        self.assertEqual(bw.history_file(2026).name, "history_2026.json")
        self.assertIn("data/weather/", (ROOT / ".gitignore").read_text(encoding="utf-8").split())
        self.assertEqual(Path(fw.FORECAST_FILE).parent.name, "weather")

    def test_a_failed_pull_ends_the_back_test_with_a_plain_message(self):
        printed = io.StringIO()
        with mock.patch.object(bw.model, "load_tables", return_value=SimpleNamespace(season=2026)), \
                mock.patch.object(bw, "played_at_home", return_value=SEASON.games), \
                mock.patch.object(fw, "ask", side_effect=fw.WeatherError("HTTP 429: too many requests")), \
                contextlib.redirect_stdout(printed):
            self.assertEqual(bw.main([]), 1)
        self.assertEqual(printed.getvalue().strip(), "The past weather could not be pulled from Open-Meteo: HTTP 429: too many requests")


class ModelSideTests(unittest.TestCase):
    """What happened against what the model projected, with the model's own functions stood in for."""

    PROJECTED = {"run_rate": 0.43, "plays": 62.0, "runs": 26.66}

    def setUp(self):
        self.asked = []

        def project_team(t, team, kick, fav):
            self.asked.append((team, kick, fav))
            return None if team == "T00" else self.PROJECTED

        rng = np.random.default_rng(5)
        players = []
        for game in WEATHER.itertuples():
            rained = bool(game.wet)
            for position, targets in (("WR", 7.0), ("WR", 4.0), ("TE", 3.0), ("WR", 2.9), ("RB", 5.0)):
                projected = 8.0 * targets
                players.append({"week": game.week, "game_id": game.game_id, "position": position, "raw_targets": targets, "p_rec_yds": projected,
                                "a_rec_yds": projected + (-6.0 if rained else 0.0) + rng.normal(0, 4), "p_rec": 0.65 * targets,
                                "a_rec": 0.65 * targets + (-0.7 if rained else 0.0) + rng.normal(0, 0.4)})
        self.players = pd.DataFrame(players)
        for patch in (mock.patch.object(bw.model, "project_team", project_team),
                      mock.patch.object(bw.model, "backtest", lambda t, first_week: self.players[self.players["week"] >= first_week])):
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_teams_miss_is_what_it_did_minus_the_models_projection_from_week_five_on(self):
        misses = bw.team_misses(SEASON.tables, ROWS)
        self.assertEqual(int(misses["week"].min()), bw.FIRST_WEEK)
        self.assertNotIn("T00", set(misses["team"]))  # a team the model cannot project is left out
        row = misses.iloc[0]
        self.assertIn((row["team"], row["kick"], row["fav"]), self.asked)  # asked the way the board asks: the team, the kickoff, the spread
        self.assertAlmostEqual(row["miss_run_rate"], row["run_rate"] - 0.43)
        self.assertAlmostEqual(row["miss_dropbacks"], row["dropbacks"] - (62.0 - 26.66))  # the model projects dropbacks, sacks included

    def test_only_receivers_and_tight_ends_with_a_real_role_are_measured(self):
        receivers = bw.receiver_misses(SEASON.tables, WEATHER)
        self.assertEqual(set(receivers["position"]), {"WR", "TE"})
        self.assertEqual(float(receivers["raw_targets"].min()), 3.0)
        self.assertEqual(len(receivers), 3 * int((WEATHER["week"] >= bw.FIRST_WEEK).sum()))
        self.assertTrue(np.allclose(receivers["miss_rec_yds"], receivers["a_rec_yds"] - receivers["p_rec_yds"]))
        self.assertIn("wet", receivers.columns)  # each row carries its game's weather

    def test_the_weather_is_compared_with_every_game_that_had_none_and_the_yardstick_with_the_calm_ones(self):
        misses, receivers = bw.team_misses(SEASON.tables, ROWS), bw.receiver_misses(SEASON.tables, WEATHER)
        found = bw.against_model(misses, receivers, resamples=300)
        self.assertEqual(list(found), [column for column, *_ in bw.MODEL_MISSES])
        yards = found["miss_rec_yds"]
        base = receivers[bw.quiet(receivers)]
        self.assertAlmostEqual(yards["base"], base["miss_rec_yds"].mean())
        self.assertEqual((yards["base_games"], yards["base_rows"]), (base["game_id"].nunique(), len(base)))
        wet = yards["found"][bw.SOURCE_WET]
        self.assertAlmostEqual(wet.shift, receivers.loc[receivers["wet"], "miss_rec_yds"].mean() - base["miss_rec_yds"].mean())
        self.assertLess(abs(wet.shift + 6.0), 1.5)
        self.assertEqual(bw.verdict(wet), "FIRM")
        self.assertEqual(bw.verdict(found["miss_rec"]["found"][bw.BOOK_WET]), "FIRM")
        yardstick = yards["found"][bw.YARDSTICK]
        self.assertIsNone(yardstick.luck)
        self.assertAlmostEqual(yardstick.shift, receivers.loc[receivers["roofed"], "miss_rec_yds"].mean()
                               - receivers.loc[bw.calm(receivers), "miss_rec_yds"].mean())
        self.assertEqual(bw.verdict(yardstick), "about zero")
        self.assertEqual(bw.verdict(found["miss_run_rate"]["found"][bw.FLAG_WET]), "FIRM")  # the four plays rain moved to the run

    def test_the_report_has_every_section_and_says_what_was_found(self):
        misses, receivers = bw.team_misses(SEASON.tables, ROWS), bw.receiver_misses(SEASON.tables, WEATHER)
        within = bw.within_team(ROWS, int(WEATHER["open_air"].sum()), resamples=60)
        lines = bw.report(2026, WEATHER, ROWS, within, bw.against_model(misses, receivers, resamples=60), "Tue Dec 8 11:55 PM MST", left_out=1)
        text = "\n".join(lines)
        for head in ("WEATHER BACK-TEST | season 2026 | weeks 1-14 | 84 games at a team's own stadium", "1. HOW MANY GAMES HAD WEATHER",
                     "2. THE SOURCE AGAINST THE GAMEBOOK", "3. WHAT TEAMS DID, PLAIN AVERAGES", "4. WITHIN EACH TEAM", "5. AGAINST THE MODEL",
                     "6. THE SHORT VERSION", "left out: 1 open-air game the source has no weather for yet", "pulled Tue Dec 8 11:55 PM MST"):
            with self.subTest(head=head):
                self.assertIn(head, text)
        self.assertEqual(set(within), {measure for measure, *_ in bw.MEASURES})
        self.assertEqual(set(within["rec_yds"]), {*bw.ORDER, bw.SOURCE_SLOPE, bw.BOOK_SLOPE})
        short = text.split("6. THE SHORT VERSION")[1]
        self.assertRegex(short, r"receiving yards\n    rain             by the source: -\d+\.\d \(-\d+\.\d to -\d+\.\d\), \d+ games, FIRM")
        self.assertIn("the yardstick    roofed games, where there is no weather:", short)
        self.assertTrue(text.isascii())  # it prints on any console
        self.assertLess(max(len(line) for line in lines), 200)
        counts = lines[lines.index("1. HOW MANY GAMES HAD WEATHER (open-air games)") + 2].split()
        windy = int(WEATHER["windy"].sum())
        self.assertEqual(counts[-3:], [str(windy), str(windy), str(windy)])  # the made-up source and gamebook agree on the wind


class NoPricingTests(unittest.TestCase):
    def test_nothing_that_prices_or_publishes_reads_the_back_test(self):
        for name in ("model.py", "board.py", "fetch_odds.py", "grade.py", "recalibrate.py", "pregame.py"):
            self.assertFalse("backtest_weather" in (ROOT / "src" / name).read_text(encoding="utf-8"), name)
        self.assertFalse("import backtest_weather" in (ROOT / "src" / "fetch_weather.py").read_text(encoding="utf-8"))  # it only names it
        self.assertFalse("backtest_weather" in WORKFLOW)  # it is run by hand, never by a board run

    def test_the_back_test_writes_nothing_but_the_past_weather(self):
        source = (ROOT / "src" / "backtest_weather.py").read_text(encoding="utf-8")
        self.assertEqual(source.count("write_text("), 1)  # history(): the copy of the past weather
        self.assertNotIn("to_csv", source)
        self.assertNotIn("docs", source.split('"""')[2])  # the code after the opening description never names the site's folder


if __name__ == "__main__":
    unittest.main()
