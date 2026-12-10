"""Tests for src/backtest_weather.py, the back-test of rain, snow and wind against team run rate, pass attempts and
receiving yards and against the model's projections for a player, of the gust level of the game card's wind flag
and of the two rules its rain flag could go by. Two made-up seasons with planted rain and snow effects, made-up gamebook lines and temporary files; no network.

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
#          temp  wind  gust  chance  water and snow an hour   the gamebook's line
KINDS = {"calm": (60, 6, 12, 5, 0.00, 0.0, "Sunny Temp: 60° F, Humidity: 40%, Wind: S 7 mph"),
         "rain": (50, 8, 18, 80, 0.05, 0.0, "Rain Temp: 50° F, Humidity: 90%, Wind: NE 9 mph"),
         "windy": (45, 19, 28, 10, 0.00, 0.0, "Cloudy Temp: 45° F, Humidity: 50%, Wind: W 21 mph"),
         "gusty": (45, 12, 38, 10, 0.00, 0.0, "Cloudy Temp: 45° F, Humidity: 50%, Wind: W 17 mph"),  # the steady wind reads low
         "storm": (38, 21, 36, 90, 0.10, 0.0, "Rain Temp: 38° F, Humidity: 95%, Wind: N 23 mph"),
         "snow": (28, 9, 20, 70, 0.03, 0.3, "Light Snow Temp: 28° F, Humidity: 85%, Wind: NW 10 mph")}
CHANCES = [0.50, 0.22, 0.08, 0.05, 0.07, 0.08]  # how often an open-air game is each kind
RAIN_YARDS, SNOW_YARDS = -30.0, -40.0  # what rain and snow are made to cost a team's receiving yards
SEASONS = (2025, 2026)  # the earlier one's archive has no chance of rain, like the real 2022 and 2023


def made_up_season(season: int, weeks: int = 14) -> SimpleNamespace:
    """Twelve teams, six games a week. Eight teams play at home in the open air, where a game is one of KINDS; four
    play under a roof. Rain costs a team 30 receiving yards and moves four plays from pass to run, snow costs 40
    yards, and wind does nothing."""
    rng = np.random.default_rng(season)
    attack, defence = dict(zip(TEAMS, rng.normal(0, 15, 12))), dict(zip(TEAMS, rng.normal(0, 10, 12)))
    games, hourly, gamebook, team_games, plays = [], {}, {}, [], []
    for week in range(1, weeks + 1):
        order = rng.permutation(TEAMS)
        for slot in range(6):
            away, home = order[2 * slot], order[2 * slot + 1]
            number = TEAMS.index(home)
            kick = pd.Timestamp(f"{season}-09-13T17:00:00Z") + pd.Timedelta(days=7 * (week - 1), hours=int(rng.integers(0, 8)))
            game_id = f"{season}_{week:02d}_{away}_{home}"
            if number < 8:
                stadium, roof = OPEN_AIR[number], "outdoors"
                kind = str(rng.choice(list(KINDS), p=CHANCES))
                temp, wind, gust, chance, water, snow, line = KINDS[kind]
                first = int(kick.timestamp()) // 3600 * 3600
                hourly.setdefault(stadium, {}).update({first + 3600 * hour: {
                    "temperature_2m": temp, "wind_speed_10m": wind, "wind_gusts_10m": gust,
                    "precipitation_probability": chance if season == SEASONS[-1] else None, "precipitation": water,
                    "rain": 0.0 if snow else water, "showers": 0.0, "snowfall": snow} for hour in range(6)})
                gamebook[game_id] = line
            else:
                (stadium, roof), kind = ROOFED[number - 8], "roof"
                gamebook[game_id] = "Controlled Climate Temp: 68° F, Humidity: 70%, Wind:  mph"
            games.append({"game_id": game_id, "season": season, "week": week, "away_team": away, "home_team": home, "location": "Home",
                          "stadium_id": stadium, "roof": roof, "kick": kick, "post": False, "kind": kind})
            spread = float(rng.integers(-9, 10))
            for team, opponent, fav in ((home, away, spread), (away, home, -spread)):
                rained = kind in ("rain", "storm")
                count = int(rng.integers(56, 69))
                runs = int(round(count * (0.43 + 0.004 * fav + rng.normal(0, 0.03))) + (4 if rained else 0))
                yards = float(round(235 + attack[team] + defence[opponent] + (RAIN_YARDS if rained else SNOW_YARDS if kind == "snow" else 0.0)
                                    + rng.normal(0, 18)))
                team_games.append({"game_id": game_id, "team": team, "opponent": opponent, "week": week, "kick": kick, "fav": fav,
                                   "rush_att": runs, "dropbacks": count - runs, "plays": count})
                attempts = count - runs - 2  # two sacks a game
                plays += [  # the play-by-play in three lines: the passes, a two-point try and a play that is nobody's
                    {"game_id": game_id, "posteam": team, "two_point_attempt": 0, "complete_pass": attempts - 12, "incomplete_pass": 11,
                     "interception": 1, "receiving_yards": yards - 5, "lateral_receiving_yards": 5.0},
                    {"game_id": game_id, "posteam": team, "two_point_attempt": 1, "complete_pass": 1, "incomplete_pass": 0, "interception": 0,
                     "receiving_yards": 2.0, "lateral_receiving_yards": None},
                    {"game_id": game_id, "posteam": None, "two_point_attempt": 0, "complete_pass": 1, "incomplete_pass": 0, "interception": 0,
                     "receiving_yards": 50.0, "lateral_receiving_yards": None}]
    return SimpleNamespace(season=season, games=pd.DataFrame(games), hourly=hourly, gamebook=gamebook, plays=pd.DataFrame(plays),
                           tables=SimpleNamespace(team_games=pd.DataFrame(team_games), season=season))


MADE = {season: made_up_season(season) for season in SEASONS}
WEATHERS = {season: bw.game_weather(made.games, made.hourly, made.gamebook) for season, made in MADE.items()}
WEATHER = pd.concat(WEATHERS.values(), ignore_index=True)
ROWS = pd.concat([bw.team_rows(MADE[season].tables, MADE[season].plays, WEATHERS[season]) for season in SEASONS], ignore_index=True)
GAMES = pd.concat([made.games for made in MADE.values()], ignore_index=True)
KIND = dict(zip(GAMES["game_id"], GAMES["kind"]))
BOOK = ["book_rain", "book_snow", "book_windy"]


class GamebookTests(unittest.TestCase):
    def test_a_full_line_gives_the_description_the_temperature_the_wind_and_what_it_names(self):
        self.assertEqual(bw.read_gamebook("Rain Temp: 33° F, Humidity: 97%, Wind: NE 19 mph"),
                         {"book_said": "Rain", "book_temp": 33.0, "book_wind": 19.0, "book_rain": True, "book_snow": False})
        self.assertEqual(bw.read_gamebook("Light Snow Temp: 32° F, Humidity: 92%, Wind: WNW 5 mph"),
                         {"book_said": "Light Snow", "book_temp": 32.0, "book_wind": 5.0, "book_rain": False, "book_snow": True})
        self.assertEqual(bw.read_gamebook("Sunny, Cool, with Crisp Autumn Wind Temp: 49° F, Humidity: 41%, Wind: W 11 mph"),
                         {"book_said": "Sunny, Cool, with Crisp Autumn Wind", "book_temp": 49.0, "book_wind": 11.0, "book_rain": False,
                          "book_snow": False})

    def test_a_line_with_no_description_names_nothing(self):
        self.assertEqual(bw.read_gamebook("Temp: 46° F, Humidity: 60%, Wind: S 20 mph"),
                         {"book_said": "", "book_temp": 46.0, "book_wind": 20.0, "book_rain": False, "book_snow": False})

    def test_which_descriptions_count_as_rain_as_snow_or_as_neither(self):
        for words, rain, snow in (
                ("Light Rain", True, False), ("Steady rain from a hurricane", True, False), ("Drizzle and mild", True, False),
                ("Showers", True, False), ("Light Rain Fog/Mist", True, False), ("Raining, mild with gusty winds expected", True, False),
                ("Snow", False, True), ("Snow Flurries", False, True), ("Wintry Mix", False, True), ("Sleet", False, True),
                ("Snow shower", False, True), ("Rain and snow", False, True),  # a line that names both counts as snow
                ("Cold, getting colder, a few light flakes of snow falling", False, True),
                ("Cloudy, chance of rain, mild", False, False), ("Threat of rain, wind from a tropical storm", False, False),
                ("Cloudy with more rain possible", False, False), ("Mostly cloudy with light rain forecasted", False, False),
                ("Snow expected", False, False),  # a line that only expects it does not count
                ("Fog/Mist", False, False), ("Misting", False, False), ("Cloudy", False, False), ("Frigid", False, False), ("Sunny", False, False)):
            with self.subTest(words=words):
                read = bw.read_gamebook(f"{words} Temp: 40° F, Humidity: 80%, Wind: N 5 mph")
                self.assertEqual((read["book_rain"], read["book_snow"]), (rain, snow))

    def test_the_wind_is_read_with_or_without_a_direction_and_calm_is_zero(self):
        for text, wind in (("Clear Temp: 70° F, Wind: 5 mph", 5.0), ("Clear Temp: 70° F, Wind: SSW 12 mph", 12.0),
                           ("Clear Temp: 70° F, Wind: Calm mph", 0.0), ("Clear Temp: 70° F, Wind:  mph", None), ("Clear Temp: 70° F", None)):
            with self.subTest(text=text):
                self.assertEqual(bw.read_gamebook(text)["book_wind"], wind)
        self.assertEqual(bw.read_gamebook("Snow Temp: -3° F, Humidity: 80%, Wind: N 12 mph")["book_temp"], -3.0)

    def test_no_line_is_nothing_known(self):
        for text in (None, "", "   ", float("nan")):
            self.assertEqual(bw.read_gamebook(text), dict.fromkeys(("book_said", "book_temp", "book_wind", "book_rain", "book_snow")))

    @unittest.skipIf(IN_ACTIONS, "the workflow fetches the nflverse files after the tests")
    def test_this_seasons_gamebook_lines_can_all_be_read(self):
        try:
            season = nfl.run_info()["current_season"]
            path = bw.season_file("pbp", season, season)
            lines = pd.read_parquet(path, columns=["game_id", "weather"]).drop_duplicates("game_id")
            games = bw.played_at_home(nfl.load("schedules"), season)
        except (FileNotFoundError, KeyError):
            self.skipTest("no nflverse play-by-play and schedule on disk")
        outside = games[[fw.venue(row)[0] == fw.OUTDOORS for row in games.to_dict("records")]]
        self.assertGreater(len(outside), 50)
        self.assertEqual(set(games["season"]), {season})
        self.assertEqual(set(games.loc[~games["post"], "game_type"]), {"REG"})  # "post" marks the playoffs and nothing else
        read = [bw.read_gamebook(text) for text in outside[["game_id"]].merge(lines, on="game_id", how="left")["weather"]]
        known = [line for line in read if line["book_said"] is not None]
        self.assertGreater(len(known), 0.9 * len(outside))  # nearly every game's gamebook has a weather line
        self.assertTrue(all(line["book_temp"] is not None and line["book_wind"] is not None for line in known))


class GameWeatherTests(unittest.TestCase):
    def one(self, wind: float, gust: float, chance, water: float, snow: float, line: str) -> pd.Series:
        return self.table(wind, gust, chance, water, snow, line).iloc[0]

    def table(self, wind: float, gust: float, chance, water: float, snow: float, line: str) -> pd.DataFrame:
        """A calm made-up game with these numbers put in for the source and this line for the gamebook."""
        game = MADE[2026].games[MADE[2026].games["kind"] == "calm"].iloc[[0]]
        first = int(game["kick"].iloc[0].timestamp()) // 3600 * 3600
        hours = {first + 3600 * hour: {"temperature_2m": 50, "wind_speed_10m": wind, "wind_gusts_10m": gust, "precipitation_probability": chance,
                                       "precipitation": water, "rain": 0.0 if snow else water, "showers": 0.0, "snowfall": snow} for hour in range(6)}
        return bw.game_weather(game, {game["stadium_id"].iloc[0]: hours}, {game["game_id"].iloc[0]: line})

    def groups(self, found: pd.Series) -> set[str]:
        return {group for group in bw.WEATHER_GROUPS if found[group]}

    def test_each_open_air_game_is_put_in_the_groups_its_weather_belongs_to(self):
        expected = {"calm": set(), "roof": set(), "rain": {"book_rain", "src_rain", "flag_rain", "chance_rain"},
                    "windy": {"book_windy", "windy", "flag_wind"}, "gusty": {"book_windy", "flag_wind"},
                    "storm": {"book_rain", "book_windy", "src_rain", "windy", "flag_wind", "flag_rain", "chance_rain"},
                    "snow": {"book_snow", "src_snow", "flag_snow"}}
        table = WEATHERS[2026].assign(kind=WEATHERS[2026]["game_id"].map(KIND))
        self.assertEqual(set(table["kind"]), set(expected))  # the made-up season has every kind
        for row in table.to_dict("records"):
            self.assertEqual(self.groups(pd.Series(row)), expected[row["kind"]], row["game_id"])

    def test_a_season_whose_archive_has_no_chance_has_no_rain_or_snow_flags(self):
        earlier = WEATHERS[2025]
        self.assertTrue(earlier.loc[earlier["open_air"], "precip_chance"].isna().all())
        self.assertFalse(earlier[["flag_snow", "chance_rain", "chance_on_file"]].any().any())
        self.assertGreater(int(earlier["flag_wind"].sum()), 0)  # the wind flag needs no chance
        self.assertGreater(int(earlier["src_rain"].sum()), 0)
        self.assertEqual(bw.flag_seasons(WEATHER), [2026])
        self.assertEqual(bw.flag_seasons(earlier), [])

    def test_the_source_is_read_the_way_the_game_card_reads_it(self):
        game = MADE[2026].games[MADE[2026].games["kind"] == "storm"].iloc[0]
        row = WEATHER[WEATHER["game_id"] == game["game_id"]].iloc[0]
        card = fw.at_kickoff(MADE[2026].hourly[game["stadium_id"]], game["kick"].to_pydatetime())
        self.assertEqual((row["temp_f"], row["wind_mph"], row["gust_mph"], row["precip_chance"], row["precip_in"]),
                         (card["temp_f"], card["wind_mph"], card["gust_mph"], card["precip_chance"], card["precip_in"]))
        self.assertEqual((row["wind_mph"], row["gust_mph"], row["precip_chance"], row["precip_in"]), (21, 36, 90, 0.4))  # four hours of 0.10
        self.assertEqual(fw.flags(card), ["wind above 15 mph", "rain likely"])  # the flag groups are the card's own flags
        self.assertEqual((bool(row["flag_wind"]), bool(row["flag_rain"]), bool(row["flag_snow"])), (True, True, False))
        self.assertEqual((row["book_said"], row["book_temp"], row["book_wind"], row["season"], row["stadium_id"]),
                         ("Rain", 38.0, 23.0, 2026, game["stadium_id"]))

    def test_the_lines_are_drawn_where_the_card_draws_them(self):
        dry = "Cloudy Temp: 50° F, Humidity: 50%, Wind: W 15 mph"
        self.assertEqual(self.groups(self.one(15.4, 34.4, 49, 0.0, 0.0, dry)), set())  # 15 is not above 15, and 34 is not 35
        self.assertEqual(self.groups(self.one(15.4, 34.6, 49, 0.0, 0.0, dry)), {"flag_wind"})  # gusts of 35 raise the flag on their own
        self.assertEqual(self.groups(self.one(14.4, 20.0, 49, 0.0, 0.0, dry)), set())  # the steady 14 the card held for a day marks nothing now
        self.assertEqual(self.groups(self.one(15.6, 20.0, 49, 0.0, 0.0, dry.replace("15", "16"))), {"windy", "flag_wind", "book_windy"})
        self.assertEqual(self.groups(self.one(5, 10, 49, 0.0, 0.0, dry.replace("15", "16"))), {"book_windy"})  # the gamebook's own line
        self.assertEqual((bw.BOOK_WINDY_MPH, fw.WINDY_MPH, fw.GUST_FLAG_MPH), (15, 15, 35))  # "windy" by the source is above the card's 15 too
        self.assertEqual(self.groups(self.one(5, 10, 50, 0.0025, 0.0, dry)), {"src_rain", "flag_rain", "chance_rain"})  # 0.0025 an hour is 0.01
        self.assertEqual(self.groups(self.one(5, 10, 49, 0.0025, 0.0, dry)), {"src_rain"})  # the amount without the chance raises no flag
        self.assertEqual(self.groups(self.one(5, 10, 50, 0.001, 0.0, dry)), {"flag_rain", "chance_rain"})  # and the chance without the amount does
        self.assertEqual(self.groups(self.one(5, 10, 49, 0.001, 0.0, dry)), set())  # 0.004 over the game: the card would show 0.00
        self.assertEqual(self.groups(self.one(5, 10, 0, 0.0, 0.0, "Drizzle Temp: 50° F, Humidity: 90%, Wind: W 3 mph")), {"book_rain"})
        self.assertEqual(self.groups(self.one(5, 10, 80, 0.02, 0.025, dry)), {"src_snow", "flag_snow"})  # 0.1 inches of snow over the game
        self.assertEqual(self.groups(self.one(5, 10, None, 0.02, 0.0, dry)), {"src_rain"})  # no chance on file: an amount alone, and no flag

    def test_a_gamebook_wind_far_above_the_sources_gusts_is_a_misprint(self):
        misprint = self.one(4, 9, 5, 0.0, 0.0, "Cloudy Temp: 52° F, Humidity: 95%, Wind: N 44 mph")
        self.assertTrue(misprint["misprint"])
        self.assertTrue(np.isnan(misprint["book_wind"]))
        self.assertEqual((self.groups(misprint), misprint["book_wind_mph"]), (set(), 4.0))  # not windy, and the fit of the wind takes the source's
        real = self.one(22, 38, 5, 0.0, 0.0, "Frigid Temp: 6° F, Humidity: 60%, Wind: W 26 mph")
        self.assertFalse(real["misprint"])
        self.assertEqual((real["book_wind"], real["book_wind_mph"]), (26.0, 26.0))
        self.assertFalse(self.one(12, 16, 5, 0.0, 0.0, "Cloudy Temp: 52° F, Humidity: 95%, Wind: N 29 mph")["misprint"])  # under 30 it stands
        self.assertFalse(WEATHER["misprint"].any())

    def test_a_roofed_game_has_no_weather_and_an_open_air_game_without_numbers_is_marked(self):
        roofed = WEATHER[WEATHER["roofed"]]
        self.assertEqual(len(roofed), int((GAMES["kind"] == "roof").sum()))
        self.assertEqual(set(roofed["roof"]), {fw.DOME, fw.RETRACTABLE})  # a retractable roof counts as a roof, open or shut
        self.assertFalse(roofed[list(bw.WEATHER_GROUPS)].any().any())
        self.assertTrue((roofed["wind"] == 0).all() and (roofed["book_wind_mph"] == 0).all() and roofed["wind_mph"].isna().all())
        self.assertTrue(WEATHER["measured"].all())
        game = MADE[2026].games[MADE[2026].games["kind"] == "storm"].iloc[[0]]
        bare = bw.game_weather(game, {}, {}).iloc[0]  # the source has nothing for the stadium yet
        self.assertFalse(bare["measured"])
        self.assertEqual(self.groups(bare), set())

    def test_calm_games_are_the_open_air_games_with_no_weather_by_any_measure(self):
        self.assertTrue((bw.calm(WEATHER) == (WEATHER["game_id"].map(KIND) == "calm")).all())
        dry = "Cloudy Temp: 50° F, Humidity: 50%, Wind: W 12 mph"
        self.assertEqual(bw.calm(self.table(12, 30, 10, 0.0, 0.0, dry)).tolist(), [True])
        self.assertEqual(bw.calm(self.table(14, 30, 10, 0.0, 0.0, dry)).tolist(), [True])  # a steady 14 mph is weather by none of the measures
        self.assertEqual(bw.calm(self.table(12, 36, 10, 0.0, 0.0, dry)).tolist(), [False])  # the card's gust flag alone is weather
        self.assertEqual(bw.calm(self.table(12, 30, 60, 0.0, 0.0, dry)).tolist(), [False])  # and so is a likely chance of rain alone
        self.assertEqual(bw.calm(self.table(12, 30, 10, 0.01, 0.0, dry)).tolist(), [False])  # and an amount of rain alone, whichever the card goes by
        self.assertEqual(bw.calm(self.table(12, 30, 10, 0.0, 0.0, dry.replace("Cloudy", "Drizzle"))).tolist(), [False])  # or the gamebook alone
        self.assertIn("chance_rain", bw.WEATHER_GROUPS)


class TeamRowTests(unittest.TestCase):
    def test_the_official_counts_come_from_the_plays(self):
        made = MADE[2026]
        stats = bw.team_stats(made.plays).set_index(["game_id", "team"])
        self.assertEqual(len(stats), 2 * len(made.games))  # the play that is nobody's makes no row
        plain = made.tables.team_games.iloc[0]
        mine = stats.loc[(plain["game_id"], plain["team"])]
        self.assertEqual(mine["pass_att"], plain["dropbacks"] - 2)  # completions, incompletions and interceptions; not the two-point try
        passes = made.plays[(made.plays["game_id"] == plain["game_id"]) & (made.plays["posteam"] == plain["team"]) & (made.plays["two_point_attempt"] == 0)]
        self.assertEqual(mine["rec_yds"], passes["receiving_yards"].sum() + 5)  # the lateral's five yards count, the two-point try's two do not

    def test_every_game_gives_two_rows_with_the_models_run_rate_and_the_teams_of_the_season(self):
        self.assertEqual(len(ROWS), 2 * len(GAMES))
        row = ROWS.iloc[0]
        plain = MADE[2025].tables.team_games.iloc[0]
        self.assertEqual((row["game_id"], row["team"]), (plain["game_id"], plain["team"]))
        self.assertAlmostEqual(row["run_rate"], plain["rush_att"] / plain["plays"])
        self.assertAlmostEqual(row["ypa"], row["rec_yds"] / row["pass_att"])
        self.assertEqual(bool(row["roofed"]), KIND[row["game_id"]] == "roof")
        self.assertEqual((row["team_season"], row["opp_season"]), (f"{plain['team']} 2025", f"{plain['opponent']} 2025"))
        self.assertEqual(ROWS["team_season"].nunique(), 2 * len(TEAMS))  # a team is a different team each season

    def test_a_game_that_is_not_in_the_weather_table_is_left_out(self):
        fewer = bw.team_rows(MADE[2026].tables, MADE[2026].plays, WEATHERS[2026].iloc[:10])
        self.assertEqual(set(fewer["game_id"]), set(WEATHERS[2026]["game_id"].iloc[:10]))


class EffectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found = bw.effects(ROWS, ["rec_yds", "run_rate"], [BOOK], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=400)[0]

    def test_the_planted_rain_and_snow_effects_are_found_and_called_firm(self):
        rain, snow = self.found["rec_yds"]["book_rain"], self.found["rec_yds"]["book_snow"]
        self.assertEqual((rain.games, snow.games), (int(WEATHER["book_rain"].sum()), int(WEATHER["book_snow"].sum())))
        self.assertLess(abs(rain.shift - RAIN_YARDS), 8)
        self.assertLess(abs(snow.shift - SNOW_YARDS), 12)
        for one in (rain, snow):
            self.assertTrue(one.low < one.shift < one.high < 0)
            self.assertLess(one.luck, 0.01)
            self.assertEqual(bw.verdict(one), "FIRM")

    def test_wind_which_does_nothing_here_is_not_called_firm(self):
        windy = self.found["rec_yds"]["book_windy"]
        self.assertGreaterEqual(windy.games, bw.MIN_GAMES)
        self.assertLess(abs(windy.shift), 12)
        self.assertTrue(windy.low < 0 < windy.high)
        self.assertGreater(windy.luck, bw.LUCK)
        self.assertEqual(bw.verdict(windy), "not firm")

    def test_the_yardstick_comes_with_every_fit_and_is_about_zero_here(self):
        roofed = self.found["rec_yds"]["roofed"]
        self.assertIsNone(roofed.luck)  # roofs are not swapped: a stadium has one or it does not
        self.assertEqual(roofed.games, int(WEATHER["roofed"].sum()))
        self.assertEqual(bw.verdict(roofed), "about zero")

    def test_the_shift_is_the_plain_least_squares_answer_with_a_level_for_each_team_and_opponent_each_season(self):
        x = np.column_stack([pd.get_dummies(ROWS["team_season"], dtype=float), pd.get_dummies(ROWS["opp_season"], dtype=float),
                             ROWS[["fav", "week", "post", "roofed", *BOOK]].astype(float)])
        for measure in ("rec_yds", "run_rate"):
            direct = np.linalg.lstsq(x, ROWS[measure].to_numpy(dtype=float), rcond=None)[0][-4:]
            for term, answer in zip(["roofed", *BOOK], direct):
                with self.subTest(measure=measure, term=term):
                    self.assertAlmostEqual(self.found[measure][term].shift, answer, places=8)

    def test_what_the_fit_within_teams_holds_fixed(self):
        self.assertEqual((bw.TEAM_LEVELS, bw.TEAM_NUMBERS), (("team_season", "opp_season"), ("fav", "week", "post")))
        late = ROWS.assign(post=ROWS["week"] >= 13)  # call the last two weeks the playoffs
        louder = late.assign(rec_yds=late["rec_yds"] + 60.0 * late["post"])  # and give every playoff game 60 more yards
        plain, moved = (bw.effects(rows, ["rec_yds"], [BOOK], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=0)[0]["rec_yds"] for rows in (late, louder))
        for term in BOOK:  # the playoffs have their own level, so what they add is not put down to the weather
            self.assertAlmostEqual(moved[term].shift, plain[term].shift, places=6)

    def test_the_interval_is_the_one_a_plain_refit_of_resampled_games_gives(self):
        rng = np.random.default_rng(11)
        x = np.column_stack([pd.get_dummies(ROWS["team_season"], dtype=float), pd.get_dummies(ROWS["opp_season"], dtype=float),
                             ROWS[["fav", "week", "post", "roofed", *BOOK]].astype(float)])
        y, (codes, names) = ROWS["rec_yds"].to_numpy(dtype=float), pd.factorize(ROWS["game_id"])
        members = [np.flatnonzero(codes == game) for game in range(len(names))]
        draws = []
        for _ in range(300):
            picked = np.concatenate([members[game] for game in rng.integers(0, len(names), len(names))])
            draws.append(np.linalg.lstsq(x[picked], y[picked], rcond=None)[0][-3])  # the rain term
        low, high = np.percentile(draws, [2.5, 97.5])
        rain = self.found["rec_yds"]["book_rain"]
        self.assertLess(abs(rain.low - low), 3.0)  # another stream of draws, so the ends agree to a few yards
        self.assertLess(abs(rain.high - high), 3.0)

    def test_the_same_seed_gives_the_same_answer_and_the_run_rate_moves_the_way_it_was_made_to(self):
        again = bw.effects(ROWS, ["rec_yds", "run_rate"], [BOOK], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=400)[0]
        self.assertEqual(again, self.found)
        rate = self.found["run_rate"]["book_rain"]
        self.assertTrue(0.04 < rate.shift < 0.09)  # four plays of about 62 moved to the run
        self.assertEqual(bw.verdict(rate), "FIRM")

    def test_several_sets_of_terms_are_fitted_in_one_pass_and_each_is_its_own_fit(self):
        source = ["src_rain", "src_snow", "flag_wind"]
        together = bw.effects(ROWS, ["rec_yds"], [BOOK, source], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=50)
        alone = bw.effects(ROWS, ["rec_yds"], [source], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=50)[0]
        self.assertEqual([set(one["rec_yds"]) for one in together], [{"roofed", *BOOK}, {"roofed", *source}])
        self.assertAlmostEqual(together[0]["rec_yds"]["book_rain"].shift, self.found["rec_yds"]["book_rain"].shift, places=8)
        for term in source:
            self.assertAlmostEqual(together[1]["rec_yds"][term].shift, alone["rec_yds"][term].shift, places=8)

    def test_the_weather_is_swapped_among_the_open_air_games_of_its_own_season(self):
        """A season with all the rain and a season with none: within-season swaps can never move rain into the dry
        season, so the dry season's rows never change and luck is still measured."""
        dry = ROWS.copy()
        dry.loc[dry["season"] == 2025, BOOK] = False
        found = bw.effects(dry, ["rec_yds"], [BOOK], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=200)[0]["rec_yds"]["book_rain"]
        self.assertEqual(found.games, int(WEATHERS[2026]["book_rain"].sum()))
        self.assertLess(found.luck, 0.02)
        seen = []
        real = np.random.default_rng

        def watched(seed):
            rng = real(seed)
            permutation = rng.permutation
            rng_like = SimpleNamespace(integers=rng.integers, permutation=lambda pool: seen.append(np.array(pool)) or permutation(pool))
            return rng_like

        with mock.patch.object(bw.np.random, "default_rng", watched):
            bw.effects(ROWS, ["rec_yds"], [BOOK], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=3)
        games = ROWS.drop_duplicates("game_id").reset_index(drop=True)
        for pool in seen:
            self.assertEqual(games.loc[pool, "season"].nunique(), 1)  # one season's games at a time
            self.assertFalse(games.loc[pool, "roofed"].any())  # and only its open-air ones
        self.assertEqual({len(pool) for pool in seen}, {int((games["season"].eq(season) & ~games["roofed"]).sum()) for season in SEASONS})

    def test_a_kind_of_weather_no_game_had_is_too_few_games_not_an_error(self):
        none = ROWS.assign(hail=False)
        found = bw.effects(none, ["rec_yds"], [["hail", "book_rain"]], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=50)[0]["rec_yds"]
        self.assertEqual(found["hail"].games, 0)
        self.assertEqual(bw.verdict(found["hail"]), "too few games")
        self.assertEqual(bw.verdict(found["book_rain"]), "FIRM")  # the other term in the fit is still measured

    def test_a_row_with_no_number_is_left_out(self):
        holed = ROWS.copy()
        holed.loc[holed.index[:4], "ypa"] = np.nan
        self.assertTrue(np.isfinite(bw.effects(holed, ["ypa"], [BOOK], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=50)[0]["ypa"]["book_rain"].shift))

    def test_roofed_can_be_left_out_for_levels_that_already_say_it(self):
        found = bw.effects(ROWS, ["rec_yds"], [BOOK], bw.TEAM_LEVELS + ("stadium_id",), bw.TEAM_NUMBERS, resamples=50, roofed=False)[0]["rec_yds"]
        self.assertEqual(set(found), set(BOOK))
        x = np.column_stack([pd.get_dummies(ROWS[column], dtype=float) for column in ("team_season", "opp_season", "stadium_id")]
                            + [ROWS[["fav", "week", "post", *BOOK]].astype(float)])
        direct = np.linalg.lstsq(x, ROWS["rec_yds"].to_numpy(dtype=float), rcond=None)[0][-3:]
        for term, answer in zip(BOOK, direct):
            self.assertAlmostEqual(found[term].shift, answer, places=8)
        self.assertIsNotNone(found["book_rain"].luck)


class AgainstRoofedTests(unittest.TestCase):
    """Each kind of weather set against roofed games as well as against open-air games without it."""

    FIT = (["rec_yds"], [BOOK], bw.MODEL_LEVELS, bw.MODEL_NUMBERS)

    @classmethod
    def setUpClass(cls):
        cls.plain = bw.effects(ROWS, *cls.FIT, resamples=400)[0]["rec_yds"]
        cls.both = bw.effects(ROWS, *cls.FIT, resamples=400, versus_roofed=True)[0]["rec_yds"]

    def test_it_is_the_terms_shift_minus_the_roofs_and_asking_for_it_changes_nothing_else(self):
        self.assertEqual(set(self.both), {"roofed", *BOOK, *(bw.vs_roofed(term) for term in BOOK)})
        self.assertEqual(set(self.plain), {"roofed", *BOOK})
        self.assertEqual({term: self.both[term] for term in self.plain}, self.plain)
        for term in BOOK:
            against = self.both[bw.vs_roofed(term)]
            with self.subTest(term=term):
                self.assertAlmostEqual(against.shift, self.both[term].shift - self.both["roofed"].shift, places=10)
                self.assertEqual(against.games, self.both[term].games)
                self.assertTrue(against.low < against.shift < against.high)
                self.assertTrue(0 < against.luck <= 1)

    def test_the_planted_rain_shows_against_both_and_wind_against_neither(self):
        for name in ("book_rain", bw.vs_roofed("book_rain")):
            self.assertLess(abs(self.both[name].shift - RAIN_YARDS), 10, name)
            self.assertEqual(bw.verdict(self.both[name]), "FIRM", name)
        for name in ("book_windy", bw.vs_roofed("book_windy")):
            self.assertTrue(self.both[name].low < 0 < self.both[name].high, name)
            self.assertGreater(self.both[name].luck, bw.LUCK, name)

    def test_a_roof_effect_shows_against_roofed_games_and_not_against_open_air_games(self):
        """Every roofed game is given 25 more yards. Wind still does nothing: against open-air games without it there
        is nothing to see, and against roofed games it is 25 yards short, which is the roof and not the wind."""
        lifted = ROWS.assign(rec_yds=ROWS["rec_yds"] + 25.0 * ROWS["roofed"])
        moved = bw.effects(lifted, *self.FIT, resamples=400, versus_roofed=True)[0]["rec_yds"]
        self.assertAlmostEqual(moved["roofed"].shift, self.both["roofed"].shift + 25.0, places=8)
        self.assertEqual((bw.verdict(self.both["roofed"]), bw.verdict(moved["roofed"])), ("about zero", "not zero"))
        for term in BOOK:
            with self.subTest(term=term):
                self.assertAlmostEqual(moved[term].shift, self.both[term].shift, places=8)  # against open air the roof changes nothing
                self.assertEqual(moved[term].luck, self.both[term].luck)
                self.assertAlmostEqual(moved[bw.vs_roofed(term)].shift, self.both[bw.vs_roofed(term)].shift - 25.0, places=8)
        windy = moved[bw.vs_roofed("book_windy")]
        self.assertTrue(windy.high < 0 and windy.luck < bw.LUCK)
        self.assertEqual((bw.verdict(windy), bw.verdict(moved["book_windy"])), ("FIRM", bw.verdict(self.both["book_windy"])))

    def test_its_interval_is_the_one_a_plain_refit_of_resampled_games_gives(self):
        rng = np.random.default_rng(11)
        x = np.column_stack([pd.get_dummies(ROWS["season"], dtype=float), ROWS[["post", "roofed", *BOOK]].astype(float)])
        y, (codes, names) = ROWS["rec_yds"].to_numpy(dtype=float), pd.factorize(ROWS["game_id"])
        members = [np.flatnonzero(codes == game) for game in range(len(names))]
        draws = []
        for _ in range(300):
            picked = np.concatenate([members[game] for game in rng.integers(0, len(names), len(names))])
            fit = np.linalg.lstsq(x[picked], y[picked], rcond=None)[0]
            draws.append(fit[-3] - fit[-4])  # the rain term minus the roofed term
        low, high = np.percentile(draws, [2.5, 97.5])
        rain = self.both[bw.vs_roofed("book_rain")]
        self.assertLess(abs(rain.low - low), 3.0)  # another stream of draws, so the ends agree to a few yards
        self.assertLess(abs(rain.high - high), 3.0)

    def test_its_swaps_are_among_every_game_of_the_season_roofed_or_not(self):
        seen = []
        real = np.random.default_rng

        def watched(seed):
            rng = real(seed)
            return SimpleNamespace(integers=rng.integers, permutation=lambda pool: seen.append(np.array(pool)) or rng.permutation(pool))

        with mock.patch.object(bw.np.random, "default_rng", watched):
            bw.effects(ROWS, *self.FIT, resamples=3, versus_roofed=True)
        games = ROWS.drop_duplicates("game_id").reset_index(drop=True)
        outside, everyone = seen[:6], seen[6:]  # three swaps of two seasons, among the open-air games; then three among all of them
        self.assertEqual(len(everyone), 6)
        for pool in outside:
            self.assertFalse(games.loc[pool, "roofed"].any())
        for pool in everyone:
            self.assertEqual(games.loc[pool, "season"].nunique(), 1)  # still one season's games at a time
            self.assertTrue(games.loc[pool, "roofed"].any())  # with its roofed games among them
        self.assertEqual({len(pool) for pool in everyone}, {int(games["season"].eq(season).sum()) for season in SEASONS})

    def test_its_luck_is_what_swapping_whole_games_by_hand_gives(self):
        """The same swaps done the long way: every game of a season trades its roof and its weather, as one, with
        another game of that season, and the fit is run again from scratch each time."""
        resamples = 60
        found = bw.effects(ROWS, *self.FIT, resamples=resamples, versus_roofed=True)[0]["rec_yds"]
        fixed = np.column_stack([pd.get_dummies(ROWS["season"], dtype=float), ROWS[["post"]].astype(float)])
        y, (codes, names) = ROWS["rec_yds"].to_numpy(dtype=float), pd.factorize(ROWS["game_id"])
        games = ROWS.drop_duplicates("game_id").reset_index(drop=True)
        per_game = games[["roofed", *BOOK]].to_numpy(dtype=float)

        def gaps(weather: np.ndarray) -> np.ndarray:
            fit = np.linalg.lstsq(np.column_stack([fixed, weather[codes]]), y, rcond=None)[0][-4:]
            return fit[1:] - fit[0]  # each kind of weather minus roofed

        rng = np.random.default_rng(7)
        outside = [np.flatnonzero((games["season"] == season) & ~games["roofed"]) for season in SEASONS]
        everyone = [np.flatnonzero(games["season"] == season) for season in SEASONS]
        for _ in range(resamples):
            rng.integers(0, len(names), size=len(names))  # the resampled games are drawn first
        for _ in range(resamples):
            for pool in outside:
                rng.permutation(pool)  # then the swaps among the open-air games
        real, matched = gaps(per_game), np.zeros(len(BOOK))
        for _ in range(resamples):
            order = np.arange(len(names))
            for pool in everyone:
                order[pool] = rng.permutation(pool)
            matched += np.abs(gaps(per_game[order])) >= np.abs(real) - 1e-9
        for term, count in zip(BOOK, matched):
            self.assertAlmostEqual(found[bw.vs_roofed(term)].luck, (count + 1) / (resamples + 1), places=10, msg=term)

    def test_it_needs_roofed_in_the_fit(self):
        with self.assertRaises(ValueError):
            bw.effects(ROWS, ["rec_yds"], [BOOK], bw.TEAM_LEVELS + ("stadium_id",), bw.TEAM_NUMBERS, resamples=0, roofed=False, versus_roofed=True)

    def test_with_no_swaps_run_luck_is_not_claimed(self):
        found = bw.effects(ROWS, *self.FIT, resamples=0, versus_roofed=True)[0]["rec_yds"]
        self.assertEqual((found[bw.vs_roofed("book_rain")].luck, found["book_rain"].luck), (1.0, 1.0))
        self.assertEqual(bw.verdict(found[bw.vs_roofed("book_rain")]), "too few games")  # no interval either: it is not measured


class ShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measures = [measure for measure, *_ in bw.MEASURES]
        cls.within = bw.shifts(ROWS, cls.measures, bw.TEAM_LEVELS, bw.TEAM_NUMBERS, [2026], resamples=80)

    def test_every_measure_gets_every_row_of_the_tables(self):
        self.assertEqual(set(self.within), set(self.measures))
        for measure in self.measures:
            self.assertEqual(set(self.within[measure]), {*bw.ORDER, bw.BOOK_SLOPE, bw.SOURCE_SLOPE})

    def test_rain_snow_and_wind_are_reported_separately_by_the_gamebook_the_source_and_the_cards_flag(self):
        yards = self.within["rec_yds"]
        for name, column in ((bw.RAIN_BOOK, "book_rain"), (bw.SNOW_BOOK, "book_snow"), (bw.WIND_BOOK, "book_windy"), (bw.RAIN_SOURCE, "src_rain"),
                             (bw.SNOW_SOURCE, "src_snow"), (bw.WIND_FLAG, "flag_wind")):
            with self.subTest(name=name):
                self.assertEqual(yards[name].games, int(WEATHER[column].sum()))  # every season
        for name in (bw.RAIN_BOOK, bw.RAIN_SOURCE, bw.SNOW_BOOK, bw.SNOW_SOURCE):
            self.assertEqual(bw.verdict(yards[name]), "FIRM", name)
        self.assertLess(abs(yards[bw.RAIN_SOURCE].shift - RAIN_YARDS), 8)  # rain with the snow and the wind held fixed
        self.assertLess(abs(yards[bw.SNOW_SOURCE].shift - SNOW_YARDS), 12)

    def test_the_cards_rain_and_snow_flags_are_fitted_on_the_seasons_that_have_the_chance(self):
        yards, recent = self.within["rec_yds"], WEATHERS[2026]
        self.assertEqual((yards[bw.RAIN_FLAG].games, yards[bw.SNOW_FLAG].games), (int(recent["flag_rain"].sum()), int(recent["flag_snow"].sum())))
        alone = bw.effects(ROWS[ROWS["season"] == 2026], ["rec_yds"], [["flag_rain", "flag_snow", "flag_wind"]], bw.TEAM_LEVELS, bw.TEAM_NUMBERS,
                           resamples=10)[0]["rec_yds"]
        self.assertAlmostEqual(yards[bw.RAIN_FLAG].shift, alone["flag_rain"].shift, places=8)
        nowhere = bw.shifts(ROWS, ["rec_yds"], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, [], resamples=10)["rec_yds"]
        self.assertNotIn(bw.RAIN_FLAG, nowhere)  # no season has the chance: the rows are not there, and the report says so
        self.assertIn(bw.RAIN_BOOK, nowhere)

    def test_the_wind_as_a_number_is_the_shift_for_each_five_mph_over_every_open_air_game(self):
        slope = self.within["rec_yds"][bw.BOOK_SLOPE]
        raw = bw.effects(ROWS, ["rec_yds"], [["book_rain", "book_snow", "book_wind_mph"]], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=10)[0]
        self.assertAlmostEqual(slope.shift, 5 * raw["rec_yds"]["book_wind_mph"].shift, places=8)
        self.assertEqual(slope.games, int(WEATHER["open_air"].sum()))

    def test_the_yardstick_is_the_roofed_term_of_the_gamebooks_fit(self):
        raw = bw.effects(ROWS, ["rec_yds"], [BOOK], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=10)[0]["rec_yds"]["roofed"]
        self.assertAlmostEqual(self.within["rec_yds"][bw.YARDSTICK].shift, raw.shift, places=8)
        self.assertIsNone(self.within["rec_yds"][bw.YARDSTICK].luck)
        # as the seasons were made, the gamebook's fit and the source's mark the same games and are one fit. With the
        # gusty games' gamebooks taken down to 15 or less they part, and the yardstick is still the gamebook's
        apart = ROWS.assign(book_windy=ROWS["book_windy"] & (ROWS["game_id"].map(KIND) != "gusty"))
        book, source = (bw.effects(apart, ["rec_yds"], [terms], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=0)[0]["rec_yds"]["roofed"].shift
                        for terms in (BOOK, ["src_rain", "src_snow", "flag_wind"]))
        self.assertGreater(abs(book - source), 0.01)
        found = bw.shifts(apart, ["rec_yds"], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, [2026], resamples=10)["rec_yds"]
        self.assertAlmostEqual(found[bw.YARDSTICK].shift, book, places=8)

    def test_the_rows_can_also_be_set_against_roofed_games(self):
        found = bw.shifts(ROWS, ["rec_yds"], bw.MODEL_LEVELS, bw.MODEL_NUMBERS, [2026], resamples=40, versus_roofed=True)["rec_yds"]
        named = [name for name in bw.ORDER if name != bw.YARDSTICK]
        self.assertEqual(set(found), {*bw.ORDER, bw.BOOK_SLOPE, bw.SOURCE_SLOPE, *(bw.vs_roofed(name) for name in named)})
        for name in named:
            self.assertEqual(found[bw.vs_roofed(name)].games, found[name].games, name)
        self.assertAlmostEqual(found[bw.vs_roofed(bw.RAIN_BOOK)].shift, found[bw.RAIN_BOOK].shift - found[bw.YARDSTICK].shift, places=8)
        recent = bw.effects(ROWS[ROWS["season"] == 2026], ["rec_yds"], [["flag_rain", "flag_snow", "flag_wind"]], bw.MODEL_LEVELS, bw.MODEL_NUMBERS,
                            resamples=0)[0]["rec_yds"]  # the card's rain flag is set against the roofed games of its own seasons
        self.assertAlmostEqual(found[bw.vs_roofed(bw.RAIN_FLAG)].shift, recent["flag_rain"].shift - recent["roofed"].shift, places=8)
        self.assertFalse(any("against roofed" in name for name in self.within["rec_yds"]))  # only where it is asked for

    def test_the_three_checks(self):
        checked = bw.checks(ROWS, resamples=60)
        names = [bw.RAIN_BOOK, bw.SNOW_BOOK, bw.WIND_BOOK]
        self.assertEqual(set(checked), {"stadium", "seasons", "flag"})
        self.assertEqual(list(checked["stadium"]), list(bw.MAIN))
        self.assertEqual(list(checked["stadium"]["rec_yds"]), names)
        self.assertEqual(bw.verdict(checked["stadium"]["rec_yds"][bw.RAIN_BOOK]), "FIRM")  # it holds within the stadium
        by_season = checked["seasons"]["rec_yds"][bw.RAIN_BOOK]
        self.assertEqual(list(by_season), list(SEASONS))
        alone = bw.effects(ROWS[ROWS["season"] == 2025], ["rec_yds"], [BOOK], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, resamples=0)[0]["rec_yds"]["book_rain"]
        self.assertAlmostEqual(by_season[2025].shift, alone.shift, places=8)  # each season fitted on its own
        self.assertEqual(by_season[2025].games, int(WEATHERS[2025]["book_rain"].sum()))
        self.assertTrue(all(found.shift < 0 for found in by_season.values()))  # the planted effect is in both seasons
        lines = bw.check_lines(checked)
        self.assertIn("check 1, season by season", lines[0])
        rain = next(line for line in lines if line.startswith("  receiving yards  rain: gamebook"))
        games = [int(WEATHERS[season]["book_rain"].sum()) for season in SEASONS]
        self.assertRegex(rain, rf"2025 +-\d+\.\d \({games[0]:>2}\)   2026 +-\d+\.\d \({games[1]:>2}\)$")  # each season's shift and its games
        self.assertEqual(len({len(line) for line in lines[1:10]}), 1)  # the nine rows line up
        self.assertTrue(any("check 2, within the stadium" in line for line in lines))
        self.assertEqual(bw.check_lines(None), [])

    def test_the_cards_wind_flag_is_checked_in_two_halves_each_way_beside_the_steady_line_that_was_tried(self):
        names = [name for group in bw.FLAG_CHECKS for _, name in group]
        self.assertEqual(names, ["flag up, gamebook above 15 too", "flag up, gamebook 15 or less", "flag up, source above 15",
                                 "flag up, by its gusts alone", "14 mph line: all it marks", "14 mph line, gamebook above 15",
                                 "14 mph line, gamebook 15 or less", "14 mph line, source above 15", "14 mph line, source 15 or less"])
        self.assertTrue(all(len(name) <= 32 for name in names))  # every name fits its column, which is 32 wide
        self.assertEqual(bw.TRIED_LINE_MPH, 14)
        kind = ROWS["game_id"].map(KIND)
        early = (kind == "calm") & (ROWS["week"] <= 3)
        count = {name: int(ROWS.loc[kind == name, "game_id"].nunique()) for name in KINDS}
        steady = int(ROWS.loc[early, "game_id"].nunique())
        self.assertGreater(steady, 4)
        # the gusty games' gamebooks are taken down to 15 or less, so there the flag is up alone; and the calm games of
        # the first three weeks are given a steady 14 mph, which the steady line marks (from 14) and the card's flag,
        # with their gusts of 12, does not
        doctored = ROWS.assign(book_windy=ROWS["book_windy"] & (kind != "gusty"), wind_mph=ROWS["wind_mph"].where(~early, 14.0))
        checked = bw.checks(doctored, resamples=40)
        found = checked["flag"]["rec_yds"]
        self.assertEqual(list(checked["flag"]), list(bw.MAIN))
        self.assertEqual(list(found), names)
        blown = count["windy"] + count["storm"]  # the games the source has above 15: their gamebooks do too
        self.assertEqual([found[name].games for name in names],
                         [blown, count["gusty"],  # the flag by the gamebook
                          blown, count["gusty"],  # and by what raised it: the gusty games' steady 12 is not above 15
                          blown + steady, blown, steady,  # the steady line: the gusty games' 12 is under its 14
                          blown, steady])  # and by the source: the doctored 14 is not above 15
        self.assertEqual(found[names[0]].games + found[names[1]].games, int(WEATHER["flag_wind"].sum()))  # a pair is every flagged game
        line = doctored["wind_mph"] >= 14
        direct = bw.effects(doctored.assign(line_rule=line, flag_high=doctored["flag_wind"] & doctored["windy"],
                                            flag_low=doctored["flag_wind"] & ~doctored["windy"]), ["rec_yds"],
                            [["src_rain", "src_snow", "line_rule"], ["src_rain", "src_snow", "flag_high", "flag_low"]], bw.TEAM_LEVELS,
                            bw.TEAM_NUMBERS, resamples=0)
        self.assertAlmostEqual(found[names[4]].shift, direct[0]["rec_yds"]["line_rule"].shift, places=8)  # each group with the source's rain and snow
        self.assertAlmostEqual(found[names[2]].shift, direct[1]["rec_yds"]["flag_high"].shift, places=8)
        self.assertAlmostEqual(found[names[3]].shift, direct[1]["rec_yds"]["flag_low"].shift, places=8)
        lines = bw.check_lines(checked)
        start = next(place for place, line in enumerate(lines) if "check 3, the card's wind flag" in line)
        self.assertIn("the source's wind at kickoff of 14 mph or more, whatever the gusts", lines[start + 1])
        self.assertEqual(lines[start + 2], bw.TABLE_HEAD)
        self.assertEqual([line[29:61].strip() for line in lines[start + 3:start + 12]], names)  # receiving yards first, a row for each
        self.assertTrue(all(line.startswith("  receiving yards") for line in lines[start + 3:start + 12]))
        whole = bw.checks(ROWS, resamples=10)  # as the seasons were made, neither rule is ever up without the gamebook
        for name in (names[1], names[6], names[8]):
            self.assertEqual((whole["flag"]["rec_yds"][name].games, bw.verdict(whole["flag"]["rec_yds"][name])), (0, "too few games"), name)
        # and there the two ways of halving the flag part: the gusty games are above 15 in the gamebook and raised by their gusts alone
        self.assertEqual([whole["flag"]["rec_yds"][name].games for name in names[:4]], [blown + count["gusty"], 0, blown, count["gusty"]])
        self.assertEqual([whole["flag"]["rec_yds"][name].games for name in names[4:]], [blown, blown, 0, blown, 0])  # the line misses the gusty games
        self.assertIn("too few games to measure", "\n".join(bw.check_lines(whole)))


class WindLevelTests(unittest.TestCase):
    # (the gamebook's wind, the source's wind at kickoff, its strongest gust): the gamebook has the first four above 15
    GAMES = [(20, 18, 30), (18, 14, 36), (17, 13, 33), (16, 9, 24), (8, 16, 34), (7, 14, 12), (9, 10, 20), (6, 4, 10)]

    def outside(self, games: list[tuple]) -> pd.DataFrame:
        """Open-air games from (the gamebook's wind, the source's wind at kickoff, its strongest gust)."""
        table = pd.DataFrame(games, columns=["book_wind", "wind_mph", "gust_mph"]).astype(float)
        return table.assign(book_windy=table["book_wind"] > 15, windy=table["wind_mph"] > 15, season=2025)

    def test_each_gust_level_is_scored_by_the_games_the_flag_and_the_gamebook_both_mark(self):
        table = bw.flag_table(self.outside(self.GAMES)).set_index("level")
        self.assertEqual(list(table.index), list(bw.GUST_LEVELS))
        self.assertEqual((min(bw.GUST_LEVELS), max(bw.GUST_LEVELS)), (20, 45))
        # at 33: the wind above 15 marks games 1 and 5; gusts of 33 or more add games 2 and 3
        self.assertEqual(table.loc[33, ["flagged", "both", "false", "missed"]].tolist(), [4, 3, 1, 1])
        self.assertAlmostEqual(table.loc[33, "match"], 2 * 3 / (4 + 4))
        self.assertEqual(table.loc[45, ["flagged", "both", "false", "missed"]].tolist(), [2, 1, 1, 3])  # the wind above 15 alone
        self.assertEqual(table.loc[24, ["flagged", "both", "false", "missed"]].tolist(), [5, 4, 1, 0])
        self.assertEqual(table.loc[20, ["flagged", "both", "false", "missed"]].tolist(), [6, 4, 2, 0])  # at or above: game 7's 20 counts at 20

    def test_the_best_level_is_the_best_match_and_the_lowest_of_equals(self):
        table = bw.flag_table(self.outside(self.GAMES))
        best = table["match"].max()
        self.assertEqual(bw.best_level(table), int(table.loc[table["match"] == best, "level"].min()))
        self.assertEqual(bw.best_level(table), 21)  # all four of the gamebook's with one false alarm, at every level from 21 to 24
        self.assertEqual(table.set_index("level").loc[21:24, "match"].round(6).nunique(), 1)
        self.assertLess(table.set_index("level").loc[20, "match"], best)  # at 20 the seventh game's gusts of 20 are one false alarm more
        self.assertLess(table.set_index("level").loc[25, "match"], best)  # at 25 the fourth game's gusts of 24 are lost
        self.assertIsNone(bw.best_level(bw.flag_table(self.outside([(8, 6, 34), (7, 5, 12)]))))  # no gamebook wind above 15: nothing to match
        self.assertIsNone(bw.best_level(bw.flag_table(self.outside([]))))

    def test_a_steady_line_with_no_gusts_in_it_is_scored_the_same_way(self):
        table = bw.flag_table(self.outside(self.GAMES), bw.WIND_LEVELS, bw.at_or_above).set_index("level")
        self.assertEqual(list(table.index), list(bw.WIND_LEVELS))
        self.assertEqual((min(bw.WIND_LEVELS), max(bw.WIND_LEVELS)), (10, 20))
        # at 14 the line marks games 1, 2, 5 and 6: two of the gamebook's four, and two that are not
        self.assertEqual(table.loc[14, ["flagged", "both", "false", "missed"]].tolist(), [4, 2, 2, 2])
        self.assertAlmostEqual(table.loc[14, "match"], 2 * 2 / (4 + 4))
        self.assertEqual(table.loc[13, ["flagged", "both", "false", "missed"]].tolist(), [5, 3, 2, 1])  # at or above: game 3's 13 counts at 13
        self.assertEqual(table.loc[10, ["flagged", "both", "false", "missed"]].tolist(), [6, 3, 3, 1])
        self.assertEqual(table.loc[19, ["flagged", "both", "false", "missed"]].tolist(), [0, 0, 0, 4])  # game 2's gusts of 36 mark nothing here
        self.assertEqual(table.loc[19, "match"], 0.0)
        self.assertEqual(bw.best_level(table.reset_index()), 11)  # three of the gamebook's four with two false alarms, at 11, 12 and 13

    def test_the_made_up_seasons_put_the_level_where_their_gusts_are(self):
        earlier = WEATHERS[2025][WEATHERS[2025]["open_air"]]
        table = bw.flag_table(earlier).set_index("level")
        kinds = earlier["game_id"].map(KIND)
        windy, gusty = int(kinds.isin(["windy", "gusty", "storm"]).sum()), int((kinds == "gusty").sum())
        self.assertEqual(table.loc[30, ["flagged", "both", "false", "missed"]].tolist(), [windy, windy, 0, 0])  # the gusty games gust to 38
        self.assertEqual(table.loc[39, "missed"], gusty)  # above their gusts, the flag loses them
        self.assertEqual(table.loc[20, "false"], int((kinds == "snow").sum()))  # the snow games gust to 20
        self.assertEqual(bw.best_level(table.reset_index()), 21)
        self.assertEqual(int(earlier["flag_wind"].sum()), windy)  # the flag column is the card's own rule, at the level it holds
        steady = bw.flag_table(earlier, bw.WIND_LEVELS, bw.at_or_above).set_index("level")
        self.assertEqual(steady.loc[12, ["flagged", "both", "false", "missed"]].tolist(), [windy, windy, 0, 0])  # the gusty games' steady 12
        self.assertEqual(steady.loc[14, ["flagged", "missed"]].tolist(), [windy - gusty, gusty])  # the line that was tried loses them
        self.assertEqual(bw.best_level(steady.reset_index()), 10)  # nothing else here blows at 10 or more

    def test_a_game_one_of_the_two_has_no_wind_for_is_not_scored(self):
        games = self.outside([(20, 18, 30), (np.nan, 20, 40), (18, np.nan, np.nan), (6, 4, 10)])
        self.assertEqual(len(bw.marks(games)), 2)
        self.assertEqual(bw.flag_table(games).set_index("level").loc[30, ["flagged", "both"]].tolist(), [1, 1])
        self.assertEqual(bw.flag_table(games, bw.WIND_LEVELS, bw.at_or_above).set_index("level").loc[14, ["flagged", "both"]].tolist(), [1, 1])

    def test_the_spread_of_the_best_level_over_resampled_games(self):
        earlier = WEATHERS[2025][WEATHERS[2025]["open_air"]]
        low, high = bw.level_spread(earlier, resamples=200)
        self.assertTrue(min(bw.GUST_LEVELS) <= low <= 21 <= high <= max(bw.GUST_LEVELS))
        self.assertEqual((low, high), bw.level_spread(earlier, resamples=200))  # the same seed, the same answer
        self.assertIsNone(bw.level_spread(self.outside([(8, 6, 34), (7, 5, 12)])))
        line = bw.level_spread(earlier, bw.WIND_LEVELS, bw.at_or_above, resamples=50)
        self.assertTrue(min(bw.WIND_LEVELS) <= line[0] <= line[1] <= max(bw.WIND_LEVELS))

    def test_the_report_says_whether_the_card_holds_the_level_found(self):
        with mock.patch.object(fw, "GUST_FLAG_MPH", 21):
            text = "\n".join(bw.wind_lines(WEATHER, 2026, resamples=50))
        for part in ("3. THE GUST LEVEL FOR THE CARD'S WIND FLAG", "found on 2025:", "the best match is at a gust of 21 mph or more",
                     "checked on 2026, which the level was not found on", "fetch_weather.GUST_FLAG_MPH is 21: it holds the level found here",
                     "a steady line with no gusts in it, for comparison", "the steady line matches best at 10 mph or more",
                     "match 1.000 against the gust rule's 1.000", "check 3 sets the"):
            with self.subTest(part=part):
                self.assertIn(part, text)
        rows = [line for line in text.splitlines() if line.split() and line.split()[0].isdigit()]
        self.assertEqual([int(line.split()[0]) for line in rows], [*bw.GUST_LEVELS, *bw.WIND_LEVELS])  # the gust levels, then the steady lines
        gusts, steady = rows[:len(bw.GUST_LEVELS)], rows[len(bw.GUST_LEVELS):]
        self.assertTrue(next(line for line in gusts if line.split()[0] == "21").endswith("0%   1.000   <- best"))  # no false alarm at 21
        snowy = int((WEATHERS[2025]["game_id"].map(KIND) == "snow").sum())
        self.assertEqual(next(line for line in gusts if line.split()[0] == "20").split()[3], str(snowy))  # its false alarms
        self.assertTrue(next(line for line in steady if line.split()[0] == "10").endswith("0%   1.000   <- best"))
        self.assertTrue(next(line for line in steady if line.split()[0] == "14").endswith("the line the card held for part of 2026-12-09"))
        self.assertTrue(next(line for line in steady if line.split()[0] == "16").endswith("the gamebook's own line, above 15 mph"))
        this = WEATHERS[2026][WEATHERS[2026]["open_air"]]
        tried = this["wind_mph"] >= 14
        self.assertIn(f"the flag marks {int(this['flag_wind'].sum())}, {int((this['flag_wind'] & this['book_windy']).sum())} of them right "
                      f"(the steady 14 mph line: {int(tried.sum())}, {int((tried & this['book_windy']).sum())} right)", text)
        self.assertLess(int(tried.sum()), int(this["flag_wind"].sum()))  # the line misses this season's gusty games
        self.assertIn("fetch_weather.GUST_FLAG_MPH is 35: CHANGE IT to 21", "\n".join(bw.wind_lines(WEATHER, 2026, resamples=50)))
        # four games in which the line that was tried is also the best one: at 13 and under, the third game is a false alarm
        both = self.outside([(20, 14, 30), (18, 14, 22), (6, 13, 10), (6, 4, 10)]).assign(open_air=True)
        self.assertIn("<- best, the line the card held for part of 2026-12-09", "\n".join(bw.wind_lines(both, 2026, resamples=20)))
        alone = "\n".join(bw.wind_lines(WEATHERS[2026], 2026, resamples=50))  # no earlier season on this machine
        self.assertIn("python src/backtest_weather.py --download", alone)
        self.assertNotIn("CHANGE IT", alone)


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
        self.assertEqual(bw.verdict(bw.NOTHING), "too few games")
        self.assertIn("too few games to measure", bw.table_line("run rate", bw.SNOW_FLAG, bw.Found(-90.0, -95.0, -85.0, 0.001, 1), 100.0, "pts"))
        self.assertEqual(bw.said(bw.Found(-90.0, -95.0, -85.0, 0.001, 1), 1.0, ""), "1 game, too few to measure")

    def test_a_yardstick_is_read_from_its_interval(self):
        self.assertEqual(bw.verdict(bw.Found(8.8, 1.1, 16.7, None, 441)), "not zero")
        self.assertEqual(bw.verdict(bw.Found(-0.1, -1.1, 0.7, None, 441)), "about zero")

    def test_a_table_line_carries_the_shift_the_interval_the_luck_and_the_verdict(self):
        line = bw.table_line("run rate", bw.RAIN_BOOK, bw.Found(0.025, 0.005, 0.043, 0.001, 62), 100.0, "pts")
        self.assertEqual(line.split(), ["run", "rate", "rain:", "gamebook", "62", "+2.5", "pts", "+0.5", "to", "+4.3", "0.1%", "FIRM"])
        self.assertEqual(len(bw.TABLE_HEAD.split("firm?")[0]), len(line.split("FIRM")[0]))  # the columns line up
        self.assertTrue(all(len(name) <= 32 for name in (*bw.ORDER, bw.BOOK_SLOPE, bw.SOURCE_SLOPE, *bw.RAIN_ROWS)))  # every name fits its column

    def test_a_row_of_the_models_table_sets_the_weather_against_roofed_games_and_against_open_air_games(self):
        self.assertEqual(bw.vs_roofed(bw.RAIN_BOOK), "rain: gamebook, against roofed")
        found = {bw.RAIN_BOOK: bw.Found(-6.0, -10.1, -1.8, 0.006, 46), bw.vs_roofed(bw.RAIN_BOOK): bw.Found(-7.0, -11.0, -2.6, 0.001, 46)}
        line = bw.pair_line("receiving yards, a player", bw.RAIN_BOOK, found, 1.0, "")
        self.assertEqual(line.split(), ["receiving", "yards,", "a", "player", "rain:", "gamebook", "46", "|", "-7.0", "-11.0", "to", "-2.6", "0.1%",
                                        "FIRM", "|", "-6.0", "-10.1", "to", "-1.8", "0.6%", "FIRM"])  # against roofed games first
        bars = [place for place, letter in enumerate(line) if letter == "|"]
        for head in bw.MODEL_HEAD:  # the two halves line up under their headings
            self.assertEqual([place for place, letter in enumerate(head) if letter == "|"], bars)
        self.assertEqual(bw.MODEL_HEAD[0].split("|")[1].strip(), "against roofed games")
        self.assertEqual(bw.MODEL_HEAD[0].split("|")[2].strip(), "against open-air games without that weather")
        rate = {bw.SNOW_BOOK: bw.Found(0.047, 0.002, 0.095, 0.015, 12), bw.vs_roofed(bw.SNOW_BOOK): bw.Found(0.041, -0.005, 0.090, 0.037, 12)}
        self.assertEqual(bw.pair_line("team run rate", bw.SNOW_BOOK, rate, 100.0, "pts").split("|")[1].split(),
                         ["+4.1", "pts", "-0.5", "to", "+9.0", "3.7%", "leaning"])
        few = bw.pair_line("receiving yards, a player", bw.SNOW_FLAG, {bw.SNOW_FLAG: bw.Found(-9.0, -9.5, -8.5, 0.001, 3)}, 1.0, "")
        self.assertTrue(few.endswith(" 3 |   too few games to measure"))
        self.assertIn("too few games to measure", bw.pair_line("receiving yards, a player", bw.RAIN_BOOK, {bw.RAIN_BOOK: found[bw.RAIN_BOOK]}, 1.0, ""))

    def test_seasons_are_written_as_a_span_when_they_are_one(self):
        self.assertEqual((bw.years([2026]), bw.years([2024, 2025, 2026]), bw.years([2022, 2026])), ("2026", "2024-2026", "2022, 2026"))


class FileTests(unittest.TestCase):
    """Where each season's nflverse files are kept, and the one-time download of the earlier seasons."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data = Path(folder.name) / "nflverse"
        self.past = self.data / "past"
        self.data.mkdir()
        self.asked = []
        for patch in (mock.patch.object(nfl, "DATA_DIR", self.data), mock.patch.object(bw, "PAST_DIR", self.past),
                      mock.patch.object(bw.requests, "get", self.get)):
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def parquet() -> bytes:
        buffer = io.BytesIO()
        pd.DataFrame({"game_id": ["2022_01_AAA_BBB"], "weather": ["Sunny Temp: 70° F, Humidity: 40%, Wind: S 5 mph"]}).to_parquet(buffer)
        return buffer.getvalue()

    def get(self, url, **more):
        self.asked.append((url, more))
        body = b"<html>not a parquet file</html>" if "2023" in url else self.parquet()

        class Reply:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def raise_for_status(self):
                if "2024" in url:
                    raise bw.requests.HTTPError("404 Client Error: Not Found")

            def iter_content(self, chunk_size):
                yield body

        return Reply()

    def test_this_seasons_files_are_the_ones_every_run_fetches_and_an_earlier_seasons_are_kept_apart(self):
        self.assertEqual(bw.season_file("pbp", 2026, 2026), self.data / "play_by_play_2026.parquet")
        self.assertEqual(bw.season_file("pbp", 2023, 2026), self.past / "play_by_play_2023.parquet")
        self.assertEqual(bw.season_file("snap_counts", 2023, 2026), self.past / "snap_counts_2023.parquet")
        self.assertEqual(bw.season_file("player_week", 2023, 2026), self.past / "stats_player_week_2023.parquet")

    def test_a_season_is_measured_only_when_its_play_by_play_is_here(self):
        self.assertEqual(bw.seasons_here(2026), [2026])
        self.past.mkdir()
        for season in (2022, 2024):
            (self.past / f"play_by_play_{season}.parquet").write_bytes(self.parquet())
        self.assertEqual(bw.seasons_here(2026), [2022, 2024, 2026])
        self.assertEqual(bw.seasons_here(2024), [2022, 2024])  # never a season after the one being played
        self.assertEqual(bw.PAST_SEASONS[0], 2022)  # the source's archive of forecasts starts there

    def test_the_download_fetches_what_is_missing_and_keeps_only_what_opens(self):
        self.past.mkdir()
        (self.past / "play_by_play_2022.parquet").write_bytes(self.parquet())  # already here
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            failed = bw.download(bw.PLAYS, 2026)
        self.assertEqual(failed, 2)  # 2023 came back as a web page and 2024 was not found
        self.assertEqual([url for url, _ in self.asked], [f"{nfl.BASE_URL}/pbp/play_by_play_{season}.parquet" for season in (2023, 2024, 2025)])
        self.assertTrue(all(more.get("stream") and more.get("timeout") for _, more in self.asked))
        self.assertEqual(sorted(path.name for path in self.past.iterdir()), ["play_by_play_2022.parquet", "play_by_play_2025.parquet"])
        said = printed.getvalue().splitlines()
        self.assertTrue(said[0].split() == ["have", "play_by_play_2022.parquet"])
        self.assertTrue(said[1].startswith("  NOT FETCHED play_by_play_2023.parquet:"))
        self.assertTrue(said[2].startswith("  NOT FETCHED play_by_play_2024.parquet: HTTPError"))
        self.assertTrue(said[3].startswith("  downloaded  play_by_play_2025.parquet"))

    def test_the_player_files_are_asked_for_by_name_and_never_for_this_season(self):
        with contextlib.redirect_stdout(io.StringIO()):
            bw.download(bw.PLAYER_FILES, 2024)
        self.assertEqual([url for url, _ in self.asked],
                         [f"{nfl.BASE_URL}/{tag}/{name}_{season}.parquet" for season in (2022, 2023)
                          for tag, name in (("stats_player", "stats_player_week"), ("snap_counts", "snap_counts"))])

    def test_the_earlier_seasons_are_kept_where_git_does_not_look(self):
        self.assertIn("data/nflverse/", (ROOT / ".gitignore").read_text(encoding="utf-8").split())
        source = (ROOT / "src" / "backtest_weather.py").read_text(encoding="utf-8")
        self.assertIn('PAST_DIR = nfl.DATA_DIR / "past"', source)

    def test_a_season_without_its_player_files_still_gives_the_teams(self):
        self.past.mkdir()
        plays = pd.DataFrame({column: [1] for column in bw.PLAY_COLUMNS})
        plays.to_parquet(self.past / "play_by_play_2023.parquet")
        built = []

        def build_tables(**given):
            built.append(given)
            return "tables"

        with mock.patch.object(bw.model, "build_tables", build_tables):
            tables, read, whole = bw.season_tables(2023, 2026, "games", "players")
            self.assertEqual((tables, whole, list(read.columns)), ("tables", False, bw.PLAY_COLUMNS))
            given = built[0]
            self.assertEqual((given["season"], given["games"], given["players"]), (2023, "games", "players"))
            self.assertEqual((list(given["player_week"].columns), len(given["player_week"])), (bw.model.PLAYER_WEEK_COLUMNS, 0))
            self.assertEqual((list(given["snaps"].columns), len(given["snaps"])), (bw.model.SNAP_COLUMNS, 0))
            pd.DataFrame({column: [1] for column in bw.model.PLAYER_WEEK_COLUMNS}).to_parquet(self.past / "stats_player_week_2023.parquet")
            self.assertFalse(bw.season_tables(2023, 2026, "games", "players")[2])  # one of the two is not enough
            pd.DataFrame({column: [1] for column in bw.model.SNAP_COLUMNS}).to_parquet(self.past / "snap_counts_2023.parquet")
            self.assertTrue(bw.season_tables(2023, 2026, "games", "players")[2])
            self.assertEqual((len(built[-1]["player_week"]), len(built[-1]["snaps"])), (1, 1))


class EarlierSeasonTests(unittest.TestCase):
    """The real files of an earlier season, on the machine that downloaded them."""

    def earlier(self, with_players: bool) -> tuple:
        """(an earlier season, this season, the schedule, the players): the first earlier season whose play-by-play
        is on this machine, and its snap counts and weekly stats too when they are asked for."""
        try:
            current = nfl.run_info()["current_season"]
            season = next(one for one in bw.PAST_SEASONS if one < current and bw.season_file("pbp", one, current).exists()
                          and (not with_players or all(bw.season_file(key, one, current).exists() for key in bw.PLAYER_FILES)))
            return season, current, nfl.load("schedules"), nfl.load("players", bw.model.PLAYER_COLUMNS)
        except (FileNotFoundError, KeyError, StopIteration):
            self.skipTest("no earlier season's files on disk")

    @unittest.skipIf(IN_ACTIONS, "the earlier seasons are only on the machine that downloaded them")
    def test_the_model_projects_a_team_from_an_earlier_seasons_plays_alone(self):
        season, current, schedule, players = self.earlier(with_players=False)
        real, nowhere = bw.season_file, Path("no such folder")
        with mock.patch.object(bw, "season_file", lambda key, one, now: nowhere / key if key in bw.PLAYER_FILES else real(key, one, now)):
            tables, plays, whole = bw.season_tables(season, current, schedule, players)  # as on a machine without the player files
        self.assertFalse(whole)
        self.assertEqual(len(tables.player_games), 0)
        self.assertGreater(len(tables.team_games), 500)  # two rows a game
        game = tables.team_games[tables.team_games["week"] == 10].iloc[0]
        projected = bw.model.project_team(tables, game["team"], game["kick"], 0.0 if pd.isna(game["fav"]) else game["fav"])
        self.assertTrue(40 < projected["plays"] < 85 and 0.2 < projected["run_rate"] < 0.7)
        stats = bw.team_stats(plays)
        self.assertTrue(stats["pass_att"].between(5, 80).all() and stats["rec_yds"].between(-20, 600).all())

    @unittest.skipIf(IN_ACTIONS, "the earlier seasons are only on the machine that downloaded them")
    def test_the_model_projects_the_players_of_an_earlier_season_from_its_own_files(self):
        season, current, schedule, players = self.earlier(with_players=True)
        tables, _, whole = bw.season_tables(season, current, schedule, players)
        self.assertTrue(whole)
        self.assertGreater(len(tables.player_games), 3000)
        self.assertEqual(int(tables.season), season)
        games = bw.played_at_home(schedule, season)
        weather = bw.game_weather(games, {}, {})  # where each game was played is all this needs
        found = bw.player_misses(tables, weather, first_week=16)  # the model's own back-test, on the last weeks to keep it quick
        self.assertGreaterEqual(int(found["week"].min()), 16)
        self.assertTrue(set(found["game_id"]) <= set(games["game_id"]))
        self.assertTrue(found["roofed"].any() and found["open_air"].any())
        for column, stat, positions, raw, role in bw.PLAYER_ROLES:
            with self.subTest(column=column):
                measured = found[found[column].notna()]
                self.assertGreater(len(measured), 40)
                self.assertTrue(set(measured["position"]) <= set(positions))
                self.assertGreaterEqual(float(measured[raw].min()), bw.model.MIN_ROLE[role])
                self.assertTrue(np.allclose(measured[column], measured[f"a_{stat}"] - measured[f"p_{stat}"]))
                self.assertLess(abs(measured[column].mean()), {"rec_yds": 12.0, "rec": 1.0, "rush_att": 3.0}[stat])  # a miss, not a total
                others = found[found[column].isna()]
                self.assertFalse((others["position"].isin(positions) & (others[raw] >= bw.model.MIN_ROLE[role])).any())


class GatherTests(unittest.TestCase):
    """gather() with the files stood in for: every season on the machine, the players only where their files are."""

    def gathered(self, hourly_2026: dict | None = None, refresh: bool = False, whole: tuple[int, ...] = (2026,)) -> bw.Gathered:
        """What gather() makes of the two made-up seasons, with the player files on hand for the seasons in `whole`."""
        self.outside, self.refreshed = {}, []

        def history(season, outside, refresh):
            self.outside[season] = outside
            self.refreshed.append(refresh)
            return (hourly_2026 if season == 2026 and hourly_2026 is not None else MADE[season].hourly), f"{season}-12-09T08:23:00+00:00"

        def season_tables(season, current, schedule, players):
            made = MADE[season]
            return made.tables, made.plays.assign(weather=made.plays["game_id"].map(made.gamebook)), season in whole

        def backtest(t, first_week):
            games = WEATHERS[t.season]
            return pd.DataFrame([{"week": game.week, "game_id": game.game_id, "position": position, "raw_targets": targets, "raw_rush_att": carries,
                                  "p_rec_yds": 50.0, "a_rec_yds": 44.0, "p_rec": 4.0, "a_rec": 3.0, "p_rush_att": 12.0, "a_rush_att": 14.0}
                                 for game in games.itertuples() if game.week >= first_week
                                 for position, targets, carries in (("WR", 6.0, 0.0), ("RB", 1.0, 12.0), ("QB", 0.0, 4.0))])

        stand_ins = ((bw.nfl, "load", lambda key, columns=None: key), (bw, "seasons_here", lambda current: list(SEASONS)),
                     (bw, "played_at_home", lambda schedule, season: MADE[season].games), (bw, "history", history),
                     (bw, "season_tables", season_tables), (bw.model, "backtest", backtest),
                     (bw.model, "project_team", lambda t, team, kick, fav: {"run_rate": 0.43, "plays": 62.0, "runs": 26.66}))
        with contextlib.ExitStack() as stack:
            for where, name, stand_in in stand_ins:
                stack.enter_context(mock.patch.object(where, name, stand_in))
            return bw.gather(2026, refresh)

    def test_every_season_on_the_machine_is_gathered(self):
        found = self.gathered()
        self.assertEqual((len(found.weather), len(found.rows)), (len(GAMES), 2 * len(GAMES)))
        self.assertEqual(list(found.weather["game_id"]), list(WEATHER["game_id"]))
        self.assertEqual(list(found.weather["book_rain"]), list(WEATHER["book_rain"]))  # each game's gamebook line came from its plays
        self.assertEqual(set(found.misses["season"]), set(SEASONS))
        self.assertEqual(int(found.misses["week"].min()), bw.FIRST_WEEK)
        self.assertEqual((found.left_out, found.pulled), (0, "2026-12-09T08:23:00+00:00"))  # the newest pull of the seasons
        self.assertEqual(self.refreshed, [False, False])
        for season in SEASONS:  # the past weather is asked for the open-air games only
            self.assertEqual(set(self.outside[season]["game_id"]), set(MADE[season].games.loc[MADE[season].games["roof"] == "outdoors", "game_id"]))
        self.assertEqual(self.gathered(refresh=True).pulled, "2026-12-09T08:23:00+00:00")
        self.assertEqual(self.refreshed, [True, True])

    def test_the_players_are_gathered_only_for_the_seasons_that_have_their_files(self):
        found = self.gathered()
        games = int((WEATHERS[2026]["week"] >= bw.FIRST_WEEK).sum())
        self.assertEqual(set(found.players["season"]), {2026})
        self.assertEqual(len(found.players), 2 * games)  # the receiver and the back: the quarterback has no role that is measured
        receivers, backs = (found.players[found.players["position"] == position] for position in ("WR", "RB"))
        self.assertEqual((len(receivers), len(backs)), (games, games))
        self.assertTrue((receivers["miss_rec_yds"] == -6.0).all() and (receivers["miss_rec"] == -1.0).all())
        self.assertTrue(receivers["miss_rush_att"].isna().all())  # no carries to speak of: not measured on them
        self.assertTrue((backs["miss_rush_att"] == 2.0).all() and backs["miss_rec_yds"].isna().all() and backs["miss_rec"].isna().all())
        self.assertEqual(set(self.gathered(whole=SEASONS).players["season"]), set(SEASONS))
        self.assertIsNone(self.gathered(whole=()).players)  # no season has the player files

    def test_an_open_air_game_the_source_has_nothing_for_is_left_out_and_counted(self):
        home = int((MADE[2026].games["stadium_id"] == "BUF00").sum())
        found = self.gathered({key: hours for key, hours in MADE[2026].hourly.items() if key != "BUF00"})
        self.assertGreater(home, 0)
        self.assertEqual(found.left_out, home)
        self.assertEqual(len(found.weather), len(GAMES) - home)
        self.assertEqual(len(found.rows), 2 * (len(GAMES) - home))
        self.assertTrue(found.weather["measured"].all())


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
        self.games = MADE[2026].games[MADE[2026].games["roof"] == "outdoors"]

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

    def test_a_copy_that_covers_the_games_is_enough_and_a_new_game_or_refresh_pulls_again(self):
        bw.history(2026, self.games)
        count = len(self.asked)
        bw.history(2026, self.games.iloc[5:-5])  # fewer games, inside the days already on disk
        self.assertEqual(len(self.asked), count)
        bw.history(2026, self.games, refresh=True)
        self.assertEqual(len(self.asked), 2 * count)
        later = self.games.copy()
        later.loc[later.index[-1], "kick"] = later["kick"].max() + pd.Timedelta(days=7)
        bw.history(2026, later)
        self.assertEqual(len(self.asked), 3 * count)

    def test_each_season_has_its_own_copy_kept_where_git_does_not_look(self):
        self.assertEqual((bw.history_file(2026).name, bw.history_file(2022).name), ("history_2026.json", "history_2022.json"))
        self.assertIn("data/weather/", (ROOT / ".gitignore").read_text(encoding="utf-8").split())
        self.assertEqual(Path(fw.FORECAST_FILE).parent.name, "weather")


class ModelSideTests(unittest.TestCase):
    """What happened against what the model projected, with the model's own functions stood in for."""

    PROJECTED = {"run_rate": 0.43, "plays": 62.0, "runs": 26.66}
    #          position, projected targets, projected carries
    ROSTER = (("WR", 7.0, 0.0), ("WR", 4.0, 0.2), ("TE", 3.0, 0.0), ("WR", 2.9, 0.0), ("RB", 5.0, 14.0), ("RB", 1.0, 6.0), ("RB", 2.9, 5.9),
              ("QB", 0.0, 7.0))

    def setUp(self):
        self.asked = []

        def project_team(t, team, kick, fav):
            self.asked.append((t.season, team, kick, fav))
            return None if team == "T00" else self.PROJECTED

        rng = np.random.default_rng(5)
        played = []
        for game in WEATHERS[2026].itertuples():
            rained = bool(game.src_rain)  # rain costs every player 6 receiving yards and 0.7 catches, and gives him 2 more carries
            for position, targets, carries in self.ROSTER:
                played.append({"week": game.week, "game_id": game.game_id, "position": position, "raw_targets": targets, "raw_rush_att": carries,
                               "p_rec_yds": 8.0 * targets, "a_rec_yds": 8.0 * targets + (-6.0 if rained else 0.0) + rng.normal(0, 4),
                               "p_rec": 0.65 * targets, "a_rec": 0.65 * targets + (-0.7 if rained else 0.0) + rng.normal(0, 0.4),
                               "p_rush_att": carries, "a_rush_att": carries + (2.0 if rained else 0.0) + rng.normal(0, 1.5)})
        self.played = pd.DataFrame(played)
        for patch in (mock.patch.object(bw.model, "project_team", project_team),
                      mock.patch.object(bw.model, "backtest", lambda t, first_week: self.played[self.played["week"] >= first_week])):
            patch.start()
            self.addCleanup(patch.stop)
        self.misses = pd.concat([bw.team_misses(MADE[season].tables, ROWS[ROWS["season"] == season]) for season in SEASONS], ignore_index=True)
        self.players = bw.player_misses(MADE[2026].tables, WEATHERS[2026])

    def test_a_teams_miss_is_what_it_did_minus_the_models_projection_from_week_five_on(self):
        self.assertEqual(int(self.misses["week"].min()), bw.FIRST_WEEK)
        self.assertNotIn("T00", set(self.misses["team"]))  # a team the model cannot project is left out
        self.assertEqual(set(self.misses["season"]), set(SEASONS))
        row = self.misses.iloc[0]
        self.assertIn((2025, row["team"], row["kick"], row["fav"]), self.asked)  # the season's own tables, the team, the kickoff, the spread
        self.assertAlmostEqual(row["miss_run_rate"], row["run_rate"] - 0.43)
        self.assertAlmostEqual(row["miss_dropbacks"], row["dropbacks"] - (62.0 - 26.66))  # the model projects dropbacks, sacks included

    def test_a_player_is_measured_on_what_the_model_gives_him_a_real_role_for(self):
        self.assertEqual(bw.PLAYER_ROLES, (("miss_rec_yds", "rec_yds", ("WR", "TE"), "raw_targets", "targets"),
                                           ("miss_rec", "rec", ("RB", "WR", "TE"), "raw_targets", "targets"),
                                           ("miss_rush_att", "rush_att", ("RB",), "raw_rush_att", "carries")))
        self.assertEqual(bw.model.MIN_ROLE, {"carries": 6.0, "targets": 3.0})  # the model's own floors, which its back-test reads by
        games = int((WEATHERS[2026]["week"] >= bw.FIRST_WEEK).sum())
        yards, catches, carries = (self.players[self.players[column].notna()] for column in ("miss_rec_yds", "miss_rec", "miss_rush_att"))
        self.assertEqual((set(yards["position"]), float(yards["raw_targets"].min()), len(yards)), ({"WR", "TE"}, 3.0, 3 * games))
        self.assertEqual((set(catches["position"]), float(catches["raw_targets"].min()), len(catches)), ({"RB", "WR", "TE"}, 3.0, 4 * games))
        self.assertEqual((set(carries["position"]), float(carries["raw_rush_att"].min()), len(carries)), ({"RB"}, 6.0, 2 * games))
        # of the eight on the roster, the receiver under 3 targets, the back under both floors and the quarterback are measured on nothing
        self.assertEqual(len(self.players), 5 * games)
        self.assertTrue(np.allclose(yards["miss_rec_yds"], yards["a_rec_yds"] - yards["p_rec_yds"]))
        self.assertTrue(np.allclose(catches["miss_rec"], catches["a_rec"] - catches["p_rec"]))
        self.assertTrue(np.allclose(carries["miss_rush_att"], carries["a_rush_att"] - carries["p_rush_att"]))
        self.assertIn("src_rain", self.players.columns)  # each row carries its game's weather
        self.assertEqual((set(self.players["season"]), int(self.players["week"].min())), ({2026}, bw.FIRST_WEEK))

    def test_a_back_test_with_nobody_in_it_gives_no_players(self):
        with mock.patch.object(bw.model, "backtest", lambda t, first_week: self.played.iloc[:0]):
            nobody = bw.player_misses(MADE[2026].tables, WEATHERS[2026])
        self.assertTrue(nobody.empty)
        found = bw.against_model(self.misses, nobody, [2026], resamples=10)
        self.assertEqual([found[column] for column, *_ in bw.PLAYER_ROLES], [None, None, None])
        self.assertIsNotNone(found["miss_run_rate"])

    def test_each_kind_of_weather_is_set_against_roofed_games_and_against_the_open_air_games_without_it(self):
        found = bw.against_model(self.misses, self.players, [2026], resamples=300)
        self.assertEqual(list(found), [column for column, *_ in bw.MODEL_MISSES])
        self.assertEqual(list(found), ["miss_rec_yds", "miss_rec", "miss_rush_att", "miss_run_rate", "miss_dropbacks"])  # what was asked about first
        yards = found["miss_rec_yds"]
        measured = self.players.dropna(subset=["miss_rec_yds"])
        plain, under = measured[bw.calm(measured)], measured[measured["roofed"]]
        self.assertAlmostEqual(yards["base"], plain["miss_rec_yds"].mean())
        self.assertAlmostEqual(yards["roofed"], under["miss_rec_yds"].mean())
        self.assertEqual((yards["base_games"], yards["base_rows"], yards["seasons"]), (plain["game_id"].nunique(), len(plain), [2026]))
        self.assertEqual((yards["roofed_games"], yards["roofed_rows"]), (under["game_id"].nunique(), len(under)))
        self.assertEqual((yards["games"], yards["rows"]), (measured["game_id"].nunique(), len(measured)))
        for column, *_ in bw.PLAYER_ROLES:  # each miss on the players who have the role for it, and on nobody else
            self.assertEqual(found[column]["rows"], int(self.players[column].notna().sum()), column)
        named = [name for name in bw.ORDER if name != bw.YARDSTICK]
        self.assertEqual(set(yards["found"]), {*bw.ORDER, bw.BOOK_SLOPE, bw.SOURCE_SLOPE, *(bw.vs_roofed(name) for name in named)})
        for column, planted, room in (("miss_rec_yds", -6.0, 2.5), ("miss_rec", -0.7, 0.25), ("miss_rush_att", 2.0, 1.2)):
            for name in (bw.RAIN_SOURCE, bw.vs_roofed(bw.RAIN_SOURCE)):  # the planted rain shows against both
                with self.subTest(column=column, name=name):
                    self.assertLess(abs(found[column]["found"][name].shift - planted), room)
                    self.assertEqual(bw.verdict(found[column]["found"][name]), "FIRM")
        self.assertEqual(bw.verdict(found["miss_rec"]["found"][bw.RAIN_BOOK]), "FIRM")
        wind, snow = yards["found"][bw.WIND_BOOK], yards["found"][bw.SNOW_SOURCE]
        blown = WEATHERS[2026][(WEATHERS[2026]["week"] >= bw.FIRST_WEEK) & WEATHERS[2026]["book_windy"]]
        self.assertEqual(wind.games, len(blown))
        self.assertGreaterEqual(wind.games, bw.MIN_GAMES)
        for name in (bw.WIND_BOOK, bw.vs_roofed(bw.WIND_BOOK)):  # wind costs these made-up players nothing, against either
            self.assertLess(abs(yards["found"][name].shift), 3.0, name)
            self.assertNotEqual(bw.verdict(yards["found"][name]), "FIRM", name)
        self.assertEqual((snow.games, bw.verdict(snow)), (1, "too few games"))  # one snow game from week 5 on: counted, not measured
        self.assertEqual(bw.verdict(yards["found"][bw.vs_roofed(bw.SNOW_SOURCE)]), "too few games")
        yardstick = yards["found"][bw.YARDSTICK]
        self.assertIsNone(yardstick.luck)
        self.assertEqual(bw.verdict(yardstick), "about zero")
        teams = found["miss_run_rate"]
        self.assertEqual(teams["seasons"], list(SEASONS))  # the teams are measured on every season
        self.assertEqual(bw.verdict(teams["found"][bw.RAIN_BOOK]), "FIRM")  # the four plays rain moved to the run
        self.assertEqual(teams["found"][bw.RAIN_FLAG].games, int((WEATHERS[2026]["flag_rain"] & (WEATHERS[2026]["week"] >= bw.FIRST_WEEK)).sum()))

    def test_a_miss_that_belongs_to_the_roof_is_not_put_down_to_the_weather(self):
        """Every receiver under a roof is given 5 yards more than his projection. Wind still costs nothing: it shows
        against roofed games, where the 5 yards are, and not against the open-air games without it."""
        nobody = self.misses.iloc[:0]  # the teams are not needed here
        lifted = self.players.assign(miss_rec_yds=self.players["miss_rec_yds"] + 5.0 * self.players["roofed"])
        plain, moved = (bw.against_model(nobody, players, [2026], resamples=300)["miss_rec_yds"] for players in (self.players, lifted))
        self.assertAlmostEqual(moved["roofed"], plain["roofed"] + 5.0)
        self.assertAlmostEqual(moved["base"], plain["base"])
        self.assertEqual((bw.verdict(plain["found"][bw.YARDSTICK]), bw.verdict(moved["found"][bw.YARDSTICK])), ("about zero", "not zero"))
        for name in (bw.RAIN_BOOK, bw.WIND_BOOK, bw.WIND_FLAG):
            with self.subTest(name=name):
                self.assertAlmostEqual(moved["found"][name].shift, plain["found"][name].shift, places=8)
                self.assertAlmostEqual(moved["found"][bw.vs_roofed(name)].shift, plain["found"][bw.vs_roofed(name)].shift - 5.0, places=8)
        self.assertEqual(bw.verdict(moved["found"][bw.vs_roofed(bw.WIND_BOOK)]), "FIRM")  # the roof, seen from the windy games
        self.assertNotEqual(bw.verdict(moved["found"][bw.WIND_BOOK]), "FIRM")  # and nothing where the roof cannot be the reason
        text = "\n".join(bw.model_lines({"miss_rec_yds": moved}))
        self.assertRegex(text, r"the roof itself, roofed games against open-air games without weather: \+\d\.\d \(\+\d\.\d to \+\d\.\d\), not zero")
        self.assertRegex(text, r"The model's average miss: \+\d\.\d in roofed games \(\d+ games\), [-+]\d\.\d in open-air games without weather \(\d+ games\)")
        short = bw.short_lines({measure: {} for measure in bw.MAIN}, {"miss_rec_yds": moved})  # the short version: each shift by its own baseline
        line = next(line for line in short if line.startswith("    wind  by the gamebook:") and "against roofed games" in line)
        under, outside = moved["found"][bw.vs_roofed(bw.WIND_BOOK)], moved["found"][bw.WIND_BOOK]
        self.assertNotEqual(bw.signed(under.shift), bw.signed(outside.shift))
        self.assertTrue(line.endswith(f"{outside.games} games; against roofed games {bw.signed(under.shift)} ({bw.span(under)}), FIRM; "
                                      f"against open air without it {bw.signed(outside.shift)} ({bw.span(outside)}), {bw.verdict(outside)}"), line)

    def test_the_fit_of_a_miss_has_each_seasons_own_average_and_no_team_levels(self):
        found = bw.against_model(self.misses, None, [2026], resamples=20)
        x = np.column_stack([pd.get_dummies(self.misses["season"], dtype=float), self.misses[["roofed", *BOOK]].astype(float)])
        roofed, *direct = np.linalg.lstsq(x, self.misses["miss_run_rate"].to_numpy(dtype=float), rcond=None)[0][-4:]
        for name, answer in zip((bw.RAIN_BOOK, bw.SNOW_BOOK, bw.WIND_BOOK), direct):
            self.assertAlmostEqual(found["miss_run_rate"]["found"][name].shift, answer, places=8)
            self.assertAlmostEqual(found["miss_run_rate"]["found"][bw.vs_roofed(name)].shift, answer - roofed, places=8)
        self.assertAlmostEqual(found["miss_run_rate"]["found"][bw.YARDSTICK].shift, roofed, places=8)

    def test_without_player_files_the_players_are_not_measured_and_the_report_says_why(self):
        found = bw.against_model(self.misses, None, [2026], resamples=20)
        self.assertEqual([found[column] for column, *_ in bw.PLAYER_ROLES], [None, None, None])
        self.assertIsNotNone(found["miss_run_rate"])
        text = "\n".join(bw.model_lines(found))
        short = "\n".join(bw.short_lines(bw.shifts(ROWS, [measure for measure, *_ in bw.MEASURES], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, [2026],
                                                   resamples=10), found))
        for label in ("receiving yards", "receptions", "rush attempts"):
            with self.subTest(label=label):
                self.assertIn(f"{label}, a player: not measured. The model projects a player from the season's snap counts and weekly player stats,", text)
                self.assertIn(f"{label}, a player: not measured (no player files)", short)
        self.assertIn("team run rate: seasons 2025-2026", text)  # the teams need no player files

    def test_the_report_has_every_section_and_says_what_was_found(self):
        within = bw.shifts(ROWS, [measure for measure, *_ in bw.MEASURES], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, [2026], resamples=60)
        against = bw.against_model(self.misses, self.players, [2026], resamples=60)
        lines = bw.report(WEATHER, ROWS, within, against, 2026, "Wed Dec 9 1:23 AM MST", left_out=1, missing=[2022, 2023, 2024],
                          checked=bw.checks(ROWS, resamples=20), resamples=40, rain=bw.rain_rules(self.players, [2026], resamples=40))
        text = "\n".join(lines)
        for head in ("WEATHER BACK-TEST | seasons 2025-2026 (2026 through week 14) | 168 games at a team's own stadium, playoffs included:",
                     "1. HOW MANY GAMES HAD WEATHER", "2. THE SOURCE AGAINST THE GAMEBOOK", "3. THE GUST LEVEL FOR THE CARD'S WIND FLAG",
                     "4. WHAT TEAMS DID, PLAIN AVERAGES", "5. WITHIN EACH TEAM", "check 1, season by season", "check 2, within the stadium",
                     "check 3, the card's wind flag", "6. AGAINST THE MODEL", "7. THE CARD'S RAIN FLAG: BY THE CHANCE OR BY THE AMOUNT",
                     "8. THE SHORT VERSION",
                     "the card's wind flag: wind at kickoff above 15 mph, or a gust of 35 mph or more during the game",
                     "left out: 1 open-air game the source has no weather for yet",
                     "last pulled Wed Dec 9 1:23 AM MST",
                     "not on this machine: the play-by-play of 2022-2024. Fetch it with: python src/backtest_weather.py --download",
                     "the chance of rain or snow is in the source's archive for 2026, so the rain and snow flags are counted and checked there only"):
            with self.subTest(head=head):
                self.assertIn(head, text)
        short = text.split("8. THE SHORT VERSION")[1]
        self.assertRegex(short, r"receiving yards\n    rain  by the gamebook:    -\d+\.\d \(-\d+\.\d to -\d+\.\d\), \d+ games, FIRM")
        self.assertRegex(short, r"    snow  by the gamebook:    -\d+\.\d \(-\d+\.\d to -\d+\.\d\), \d+ games, FIRM")
        self.assertRegex(short, r"    wind  by the gamebook:    [-+]\d+\.\d \(-\d+\.\d to \+\d+\.\d\), \d+ games, not firm")
        self.assertIn("the yardstick, roofed games:", short)
        both = r"against roofed games -\d+\.\d \(-\d+\.\d to -\d+\.\d\), FIRM; against open air without it -\d+\.\d \(-\d+\.\d to -\d+\.\d\), FIRM"
        self.assertRegex(short, r"receiving yards, a player \(2026\)\n    rain  by the gamebook:    \d+ games; " + both)
        self.assertRegex(short, r"receptions, a player \(2026\)\n    rain  by the gamebook:    \d+ games; " + both)
        self.assertRegex(short, r"rush attempts, a player \(2026\)\n    rain  by the gamebook:    \d+ games; " + both.replace("-", r"\+"))
        self.assertRegex(short, r"    snow  by the gamebook:    1 game, too few to measure\n")  # a player's snow: one game from week 5 on
        self.assertEqual(short.count("the roof itself, roofed games against open-air games without weather:"), len(bw.MODEL_MISSES))
        model = text.split("6. AGAINST THE MODEL")[1].split("7. THE CARD'S RAIN FLAG")[0]
        self.assertTrue(model.index("receiving yards, a player:") < model.index("receptions, a player:") < model.index("rush attempts, a player:")
                        < model.index("team run rate:"))  # the three that were asked about, then the teams
        self.assertEqual(model.count(bw.MODEL_HEAD[1]), len(bw.MODEL_MISSES))
        self.assertTrue(short.index("receiving yards") < short.index("run rate") < short.index("pass attempts"))  # the order they were asked in
        self.assertTrue(text.isascii())  # it prints on any console
        self.assertLess(max(len(line) for line in lines), 200)
        counts = lines[lines.index("1. HOW MANY GAMES HAD WEATHER (open-air games; a game can be in more than one column)") + 3].split()
        earlier = WEATHERS[2025]
        self.assertEqual(counts[:2], ["2025", str(int(earlier["open_air"].sum()))])
        self.assertEqual(counts[3:6], [str(int(earlier[column].sum())) for column in ("book_windy", "book_rain", "book_snow")])
        self.assertEqual(counts[-2:], ["-", "-"])  # no chance on file that season: its rain and snow flags are not counted


class RainRuleTests(unittest.TestCase):
    """The two rules the card's rain flag could go by, set against each other on the model's misses for a player. Rain
    costs every made-up player 6 receiving yards and 0.7 catches and gives him 2 more carries, in the games whose
    gamebook names it. One rule is made to mark those games and the other a set that says nothing about rain."""

    #          position, projected targets, projected carries
    ROSTER = (("WR", 8.0, 0.0), ("WR", 6.0, 0.0), ("WR", 4.0, 0.0), ("TE", 5.0, 0.0), ("RB", 4.0, 14.0), ("RB", 3.0, 8.0))
    PLANTED = (("miss_rec_yds", -6.0, 2.5), ("miss_rec", -0.7, 0.3), ("miss_rush_att", 2.0, 1.2))  # the miss, what rain does to it, the room
    NOW = SEASONS[-1]  # the season whose chance of rain is on file
    FIRM = bw.Found(-6.0, -9.0, -3.0, 0.01, 20)
    LUCKY = bw.Found(-6.0, -12.5, 0.5, 0.01, 20)  # leaning: luck does not match it, but its interval has zero in it
    CLEAR = bw.Found(-6.0, -9.0, -3.0, 0.2, 20)  # leaning the other way round
    LOOSE = bw.Found(-2.0, -8.0, 4.0, 0.5, 20)

    @staticmethod
    def every_other(marked: pd.Series) -> pd.Series:
        return marked & (marked.cumsum() % 2 == 1)

    @classmethod
    def world(cls, rains_by: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """The weather of the made-up seasons, and the players' misses in it. In the season whose chance is on file the
        rule named by `rains_by` marks the games it rained in, and the other rule marks half of those and half of the
        open-air games with no rain or snow: a set that says nothing about rain. With "both", each marks the rain."""
        weather = WEATHER.copy()
        now, rained = weather["season"] == cls.NOW, weather["book_rain"].astype(bool)
        other = cls.every_other(rained & now) | cls.every_other(weather["open_air"] & ~rained & ~weather["src_snow"] & now)
        if rains_by != "both":
            mine, others = ("src_rain", "chance_rain") if rains_by == "amount" else ("chance_rain", "src_rain")
            weather.loc[now, mine], weather.loc[now, others] = rained[now], other[now]
        rng = np.random.default_rng(11)
        played = pd.DataFrame([
            {"season": game.season, "week": game.week, "game_id": game.game_id, "position": position, "raw_targets": targets,
             "raw_rush_att": carries, "p_rec_yds": 8.0 * targets, "a_rec_yds": 8.0 * targets + (-6.0 if game.book_rain else 0.0) + rng.normal(0, 4),
             "p_rec": 0.65 * targets, "a_rec": 0.65 * targets + (-0.7 if game.book_rain else 0.0) + rng.normal(0, 0.4),
             "p_rush_att": carries, "a_rush_att": carries + (2.0 if game.book_rain else 0.0) + rng.normal(0, 1.5)}
            for game in weather.itertuples() for position, targets, carries in cls.ROSTER])

        def backtest(t, first_week):
            return played[(played["season"] == t.season) & (played["week"] >= first_week)].drop(columns="season")

        with mock.patch.object(bw.model, "backtest", backtest):
            players = pd.concat([bw.player_misses(MADE[season].tables, weather[weather["season"] == season]) for season in SEASONS],
                                ignore_index=True)
        return weather, players

    @classmethod
    def setUpClass(cls):
        cls.worlds = {rains_by: cls.world(rains_by) for rains_by in ("amount", "chance", "both")}
        cls.found = {rains_by: bw.rain_rules(players, [cls.NOW], resamples=300) for rains_by, (_, players) in cls.worlds.items()}

    def direct(self, table: pd.DataFrame, column: str, terms: list[str]) -> dict[str, float]:
        """Each term's shift in a plain least-squares fit of `column` on each season's own level, roofed and `terms`."""
        table = table.dropna(subset=[column])
        x = np.column_stack([pd.get_dummies(table["season"], dtype=float), table[["roofed", *terms]].astype(float)])
        return dict(zip(["roofed", *terms], np.linalg.lstsq(x, table[column].to_numpy(dtype=float), rcond=None)[0][-len(terms) - 1:]))

    def scored(self, plain: bw.Found, roofed: bw.Found, book: bw.Found | None = FIRM) -> int:
        found = {"a rule": plain, bw.vs_roofed("a rule"): roofed, **({} if book is None else {bw.RAIN_BOOK: book})}
        return bw.score(found, "a rule")

    def test_the_chance_rule_is_the_cards_chance_and_its_word(self):
        plain = {"temp_f": 50, "wind_mph": 5, "gust_mph": 9, "wind_avg_mph": 5, "precip_in": 0.0, "snow_in": 0.0}
        for chance, word, marked in ((50, "rain", True), (100, "rain", True), (49, "rain", False), (None, "rain", False),
                                     (90, "snow", False), (90, "rain or snow", False)):
            with self.subTest(chance=chance, word=word):
                forecast = {**plain, "precip_chance": chance, "precip": word}
                self.assertEqual(bw.rain_by_chance(forecast), marked)
                wet = fw.wet_flag(forecast)
                self.assertEqual(bool(wet and "snow" not in wet), marked)  # and it is what the card's own flag says of the forecast
        self.assertEqual((fw.LIKELY_CHANCE, bw.WET_INCHES, bw.SNOW_INCHES), (50, 0.01, 0.1))
        self.assertEqual(bw.RAIN_RULES, (("chance", "chance_rain", "rain by the chance"), ("amount", "src_rain", "rain by the amount")))

    def test_which_rule_the_cards_rain_flag_goes_by_is_found_by_asking_it(self):
        self.assertEqual(bw.rain_flag_held(), "chance")  # the rule the card holds

        def by_amount(forecast):
            return "rain forecast" if forecast["precip_in"] >= 0.01 else None

        for stand_in, held in ((by_amount, "amount"), (lambda forecast: None, "another rule"), (lambda forecast: "rain likely", "another rule")):
            with mock.patch.object(fw, "wet_flag", stand_in):
                self.assertEqual(bw.rain_flag_held(), held)

        def said() -> str:  # the count section's line on it
            return next(line for line in bw.count_lines(WEATHER, [2026]) if line.startswith("  the card's rain flag goes by "))

        self.assertEqual(said(), "  the card's rain flag goes by the chance (section 7 sets the chance and the amount side by side)")
        for held, words in (("amount", "the amount"), ("another rule", "another rule")):
            with mock.patch.object(bw, "rain_flag_held", return_value=held):  # it says what it finds, not what it was written with
                self.assertEqual(said(), f"  the card's rain flag goes by {words} (section 7 sets the chance and the amount side by side)")

    def test_a_rule_scores_two_when_firm_against_both_baselines_and_one_when_leaning_or_better_against_both(self):
        self.assertEqual([bw.verdict(one) for one in (self.FIRM, self.LUCKY, self.CLEAR, self.LOOSE)], ["FIRM", "leaning", "leaning", "not firm"])
        for plain, roofed, points in ((self.FIRM, self.FIRM, 2), (self.FIRM, self.LUCKY, 1), (self.CLEAR, self.FIRM, 1), (self.LUCKY, self.CLEAR, 1),
                                      (self.FIRM, self.LOOSE, 0), (self.LOOSE, self.FIRM, 0), (self.LOOSE, self.LOOSE, 0)):
            with self.subTest(plain=plain, roofed=roofed):
                self.assertEqual(self.scored(plain, roofed), points)
        self.assertEqual(bw.SCORES, {2: "FIRM against both", 1: "leaning or better against both", 0: "neither"})

    def test_a_rule_scores_nothing_on_too_few_games_or_when_it_points_the_other_way_from_the_gamebooks_rain(self):
        few = self.FIRM._replace(games=bw.MIN_GAMES - 1)
        self.assertEqual((self.scored(few, self.FIRM), self.scored(self.FIRM, few)), (0, 0))
        self.assertEqual(bw.score({bw.RAIN_BOOK: self.FIRM, "a rule": self.FIRM}, "a rule"), 0)  # no row against roofed games
        self.assertEqual(bw.score({bw.RAIN_BOOK: self.FIRM}, "a rule"), 0)  # and no row at all
        up = bw.Found(6.0, 3.0, 9.0, 0.01, 20)
        self.assertEqual(bw.verdict(up), "FIRM")
        self.assertEqual(self.scored(up, up), 0)  # firm, and the wrong way: the gamebook's rain cost yards
        self.assertEqual(self.scored(up, up, book=up), 2)  # the same shifts where the gamebook's rain added carries
        self.assertEqual(self.scored(self.FIRM, self.FIRM, book=up), 0)
        self.assertEqual((self.scored(self.FIRM, up), self.scored(up, self.FIRM)), (0, 0))  # one of the two the wrong way is enough, firm or not
        self.assertEqual(self.scored(self.FIRM, bw.Found(0.5, -3.0, 4.0, 0.8, 20)), 0)
        self.assertEqual(self.scored(self.FIRM, self.FIRM, book=None), 2)  # no gamebook rain to go by: nothing is ruled out
        self.assertEqual(self.scored(self.FIRM, self.FIRM, book=bw.NOTHING), 2)
        yardstick = self.FIRM._replace(luck=None)  # no swaps were run for it, so it is not FIRM or leaning
        self.assertEqual((bw.verdict(yardstick), self.scored(yardstick, yardstick)), ("not zero", 0))

    def test_a_rule_is_firmer_when_it_scores_higher_on_one_stat_and_lower_on_none(self):
        def scores(*pairs: tuple[int, int]) -> dict:
            return {f"stat {number}": {"chance": chance, "amount": amount} for number, (chance, amount) in enumerate(pairs)}

        for pairs, answer in ((((0, 1), (2, 2), (0, 0)), "amount"), (((1, 2), (0, 2), (1, 2)), "amount"), (((1, 0), (2, 2), (0, 0)), "chance"),
                              (((2, 1), (2, 0), (1, 0)), "chance"), (((0, 0), (0, 0), (0, 0)), "neither"), (((2, 2), (1, 1), (0, 0)), "neither"),
                              (((0, 1), (1, 0), (0, 0)), "mixed"), (((2, 0), (0, 2), (2, 0)), "mixed"), ((), "neither")):
            with self.subTest(pairs=pairs):
                self.assertEqual(bw.firmer(scores(*pairs)), answer)

    def test_the_made_up_rules_mark_what_they_are_meant_to(self):
        for rains_by, mine, others in (("amount", "src_rain", "chance_rain"), ("chance", "chance_rain", "src_rain")):
            weather, players = self.worlds[rains_by]
            now = weather[(weather["season"] == self.NOW) & (weather["week"] >= bw.FIRST_WEEK)]
            rained, other = now["book_rain"].astype(bool), now[others].astype(bool)
            with self.subTest(rains_by=rains_by):
                self.assertTrue((now[mine].astype(bool) == rained).all())  # this rule marks the rain
                self.assertGreaterEqual(int((other & rained).sum()), bw.MIN_GAMES)  # the other marks enough of it to be measured,
                self.assertGreaterEqual(int((rained & ~other).sum()), bw.MIN_GAMES)  # misses enough of it,
                self.assertGreaterEqual(int((other & ~rained).sum()), bw.MIN_GAMES)  # and marks enough games it did not rain in
                self.assertLessEqual(abs(int((other & rained).sum()) - int((rained & ~other).sum())), 1)  # half of each, so it says nothing
                self.assertFalse((other & ~now["open_air"]).any())
                earlier = weather[weather["season"] != self.NOW]
                self.assertTrue((earlier["src_rain"] == WEATHER.loc[earlier.index, "src_rain"]).all() and not earlier["chance_rain"].any())
                self.assertEqual(set(players["season"]), set(SEASONS))
        weather, _ = self.worlds["both"]
        self.assertTrue(weather.equals(WEATHER))
        now = weather[weather["season"] == self.NOW]
        self.assertTrue((now["src_rain"] == now["chance_rain"]).all() and (now["src_rain"] == now["book_rain"]).all())

    def test_the_rule_that_marks_the_rain_comes_out_firmer(self):
        for rains_by, loser in (("amount", "chance"), ("chance", "amount")):
            found = self.found[rains_by]
            names = {rule: name for rule, _, name in bw.RAIN_RULES}
            self.assertEqual((found["seasons"], found["earlier"], found["firmer"]), ([self.NOW], [SEASONS[0]], rains_by))
            self.assertEqual(list(found["misses"]), [column for column, *_ in bw.PLAYER_ROLES])
            for column, planted, room in self.PLANTED:
                part = found["misses"][column]
                with self.subTest(rains_by=rains_by, column=column):
                    self.assertEqual(part["scores"], {rains_by: 2, loser: 0})
                    for name in (names[rains_by], bw.vs_roofed(names[rains_by]), bw.RAIN_BOOK, bw.vs_roofed(bw.RAIN_BOOK)):
                        self.assertLess(abs(part["found"][name].shift - planted), room, name)
                        self.assertEqual(bw.verdict(part["found"][name]), "FIRM", name)
                    for name in (names[loser], bw.vs_roofed(names[loser])):  # half the rain is in its games and half outside them
                        self.assertLess(abs(part["found"][name].shift), room, name)
                    self.assertEqual(part["scores"], {rule: bw.score(part["found"], name) for rule, name in names.items()})
        self.assertEqual(bw.firmer({column: part["scores"] for column, part in self.found["amount"]["misses"].items()}), "amount")

    def test_two_rules_that_mark_the_same_games_score_the_same(self):
        found = self.found["both"]
        self.assertEqual(found["firmer"], "neither")
        for column, planted, room in self.PLANTED:
            part = found["misses"][column]
            with self.subTest(column=column):
                self.assertEqual(part["scores"], {"chance": 2, "amount": 2})
                self.assertAlmostEqual(part["found"][bw.RAIN_CHANCE].shift, part["found"][bw.RAIN_AMOUNT].shift, places=8)
                self.assertLess(abs(part["found"][bw.RAIN_BOTH].shift - planted), room)
                for name in (bw.AMOUNT_ALONE, bw.CHANCE_ALONE):  # nothing is marked by one rule alone
                    self.assertEqual((part["found"][name].games, bw.verdict(part["found"][name])), (0, "too few games"))

    def test_each_row_is_the_fit_it_is_said_to_be(self):
        _, players = self.worlds["amount"]
        found = self.found["amount"]
        recent, older = players[players["season"] == self.NOW], players[players["season"] != self.NOW]
        chance, amount = recent["chance_rain"].astype(bool), recent["src_rain"].astype(bool)
        split = recent.assign(rain_both=chance & amount, rain_amount=amount & ~chance, rain_chance=chance & ~amount)
        fits = ((["book_rain", "book_snow", "book_windy"], {"book_rain": bw.RAIN_BOOK}),
                (["chance_rain", "flag_snow", "flag_wind"], {"chance_rain": bw.RAIN_CHANCE}),  # the two rules differ in the rain term alone
                (["src_rain", "flag_snow", "flag_wind"], {"src_rain": bw.RAIN_AMOUNT}),
                (["rain_both", "rain_amount", "rain_chance", "flag_snow", "flag_wind"],
                 {"rain_both": bw.RAIN_BOTH, "rain_amount": bw.AMOUNT_ALONE, "rain_chance": bw.CHANCE_ALONE}))
        self.assertEqual([(list(fit.terms), dict(zip(fit.terms, fit.names))) for fit in bw.RAIN_FITS],
                         [(terms, {term: names.get(term) for term in terms}) for terms, names in fits])
        self.assertEqual((bw.EARLIER_FIT.terms, bw.EARLIER_FIT.names), (("src_rain", "src_snow", "flag_wind"), (bw.RAIN_AMOUNT, None, None)))
        for column, planted, room in self.PLANTED:
            part = found["misses"][column]
            measured = split.dropna(subset=[column])
            with self.subTest(column=column):
                self.assertEqual((part["rows"], part["games"]), (len(measured), measured["game_id"].nunique()))
                self.assertEqual(set(part["found"]), {*bw.RAIN_ROWS, *(bw.vs_roofed(name) for name in bw.RAIN_ROWS)})
                for terms, names in fits:
                    answer = self.direct(split, column, terms)
                    for term, name in names.items():
                        self.assertAlmostEqual(part["found"][name].shift, answer[term], places=8, msg=name)
                        self.assertAlmostEqual(part["found"][bw.vs_roofed(name)].shift, answer[term] - answer["roofed"], places=8, msg=name)
                        self.assertEqual(part["found"][name].games, int(measured.loc[measured[term].astype(bool), "game_id"].nunique()), name)
                # the games split three ways: the rain is in the games both rules mark and in the ones the amount alone marks
                for name, there in ((bw.RAIN_BOTH, planted), (bw.AMOUNT_ALONE, planted), (bw.CHANCE_ALONE, 0.0)):
                    self.assertLess(abs(part["found"][name].shift - there), 1.5 * room, name)
                before = self.direct(older, column, ["src_rain", "src_snow", "flag_wind"])  # the amount rule where no chance is on file
                self.assertEqual(set(part["earlier"]), {bw.RAIN_AMOUNT, bw.vs_roofed(bw.RAIN_AMOUNT)})
                self.assertAlmostEqual(part["earlier"][bw.RAIN_AMOUNT].shift, before["src_rain"], places=8)
                self.assertAlmostEqual(part["earlier"][bw.vs_roofed(bw.RAIN_AMOUNT)].shift, before["src_rain"] - before["roofed"], places=8)
                self.assertLess(abs(part["earlier"][bw.RAIN_AMOUNT].shift - planted), room)
                self.assertEqual(bw.verdict(part["earlier"][bw.RAIN_AMOUNT]), "FIRM")

    def test_while_the_card_goes_by_the_chance_its_own_row_against_the_model_is_the_chance_rules_row(self):
        _, players = self.worlds["both"]
        against = bw.against_model(players.iloc[:0], players, [self.NOW], resamples=20)
        rules = bw.rain_rules(players, [self.NOW], resamples=20)
        for column, *_ in bw.PLAYER_ROLES:
            card, rule = against[column]["found"][bw.RAIN_FLAG], rules["misses"][column]["found"][bw.RAIN_CHANCE]
            self.assertAlmostEqual(card.shift, rule.shift, places=8)
            self.assertEqual(card.games, rule.games)

    def test_with_nobody_to_measure_or_no_season_with_the_chance_there_is_nothing(self):
        _, players = self.worlds["amount"]
        self.assertIsNone(bw.rain_rules(None, [self.NOW]))
        self.assertIsNone(bw.rain_rules(players.iloc[:0], [self.NOW]))
        self.assertIsNone(bw.rain_rules(players, []))  # no season has the chance on file
        self.assertIsNone(bw.rain_rules(players[players["season"] != self.NOW], [self.NOW]))  # the players are of other seasons
        alone = bw.rain_rules(players[players["season"] == self.NOW], [self.NOW], resamples=20)  # no earlier season with players
        self.assertEqual(alone["earlier"], [])
        self.assertTrue(all(part["earlier"] is None for part in alone["misses"].values()))
        self.assertFalse(any("which has no chance on file" in line or "which have no chance on file" in line
                             for line in bw.rain_lines(alone, self.worlds["amount"][0])))

    def test_a_stat_nobody_has_the_role_for_is_left_out_of_the_comparison(self):
        weather, players = self.worlds["amount"]
        receivers = players[players["position"] != "RB"]
        found = bw.rain_rules(receivers, [self.NOW], resamples=300)
        self.assertIsNone(found["misses"]["miss_rush_att"])
        self.assertEqual(found["firmer"], "amount")  # on the two that were measured
        lines = bw.rain_lines(found, weather)
        self.assertIn("  rush attempts, a player: nobody has the role for it in those seasons", lines)
        scores = [line for line in lines if "; by the amount " in line]
        self.assertEqual([line.split("  by the chance")[0].strip() for line in scores], ["receiving yards, a player", "receptions, a player"])
        short = bw.short_lines({measure: {} for measure in bw.MAIN}, {}, found)
        block = short[short.index(f"  the card's rain flag, by the chance or by the amount (section 7, {self.NOW}):"):]
        self.assertEqual([line for line in block if line.endswith("a player")], ["  receiving yards, a player", "  receptions, a player"])

    def test_each_rules_games_are_counted_against_the_gamebooks_rain(self):
        weather, _ = self.worlds["chance"]
        outside = weather[weather["open_air"] & (weather["season"] == self.NOW)]
        truth, chance, amount = (set(outside.loc[outside[column].astype(bool), "game_id"]) for column in ("book_rain", "chance_rain", "src_rain"))
        match = bw.rain_match(weather, [self.NOW])
        self.assertEqual((match["games"], match["named"]), (len(outside), len(truth)))
        self.assertEqual(match["rules"]["chance"], {"flagged": len(truth), "both": len(truth), "false": 0, "missed": 0, "match": 1.0})
        both = len(amount & truth)
        self.assertEqual(match["rules"]["amount"], {"flagged": len(amount), "both": both, "false": len(amount) - both, "missed": len(truth) - both,
                                                    "match": 2 * both / (len(amount) + len(truth))})
        self.assertTrue(0 < both < len(truth) and len(amount) > both)  # it marks some of the rain, misses some and has false alarms
        self.assertEqual((match["both"], match["amount"], match["chance"]), (len(chance & amount), len(amount - chance), len(chance - amount)))
        self.assertEqual(match["named_in"], {"both": len(chance & amount & truth), "amount": len((amount - chance) & truth),
                                             "chance": len((chance - amount) & truth)})
        self.assertEqual(match["named_in"], {"both": match["both"], "amount": 0, "chance": match["chance"]})  # here the chance marks the rain
        self.assertEqual(sum(match["named_in"].values()), match["named"])  # and no rain game is missed by both
        self.assertEqual(match["both"] + match["chance"], len(truth))
        self.assertEqual(list(match["rules"]), ["chance", "amount"])
        earlier = bw.rain_match(weather, [SEASONS[0]])  # a season with no chance on file: the amount rule alone marks anything
        self.assertEqual((earlier["rules"]["chance"]["flagged"], earlier["rules"]["chance"]["match"], earlier["both"], earlier["chance"]), (0, 0.0, 0, 0))
        self.assertEqual(earlier["named_in"], {"both": 0, "amount": earlier["rules"]["amount"]["both"], "chance": 0})
        self.assertEqual(earlier["rules"]["amount"]["flagged"], earlier["amount"])
        nothing = bw.rain_match(weather, [1999])
        self.assertEqual((nothing["games"], nothing["named"], nothing["rules"]["amount"]["match"]), (0, 0, 0.0))

    def test_the_section_prints_both_rules_the_split_the_scores_and_the_result(self):
        weather, players = self.worlds["amount"]
        found = self.found["amount"]
        lines = bw.rain_lines(found, weather)
        match = bw.rain_match(weather, [self.NOW])
        self.assertEqual(lines[0], "7. THE CARD'S RAIN FLAG: BY THE CHANCE OR BY THE AMOUNT")
        for line in (f"  (seasons {self.NOW}: the ones whose chance of rain is on file, so both rules are read on the same games)",
                     "  by the chance: the chance of rain or snow reached 50% in one of the game's hours, and the forecast's amounts were rain",
                     "  by the amount: the forecast had at least 0.01 inches of water over the game, and under 0.1 inches of snow",
                     f"  against the gamebook, every week: {match['games']} open-air games, {match['named']} whose gamebook names rain",
                     f"  {'by the amount':<16}{match['named']:>9}{match['named']:>6}{0:>14}{0:>8}{'0%':>19}{1.0:>8.3f}",
                     f"  both rules mark {match['both']} games (the gamebook names rain in {match['both']}), the amount alone {match['amount']} "
                     f"({match['amount']}), the chance alone {match['chance']} (0)",
                     f"  the amount rule on {SEASONS[0]}, which has no chance on file (fitted with the source's snow and the card's wind flag):",
                     "    receiving yards, a player  by the chance 0 (neither); by the amount 2 (FIRM against both)",
                     "    receptions, a player       by the chance 0 (neither); by the amount 2 (FIRM against both)",
                     "    rush attempts, a player    by the chance 0 (neither); by the amount 2 (FIRM against both)",
                     "  result: the amount rule is firmer", "  fetch_weather's rain flag goes by the chance: CHANGE IT to the amount"):
            with self.subTest(line=line):
                self.assertIn(line, lines)
        chance = match["rules"]["chance"]
        self.assertIn(f"  {'by the chance':<16}{chance['flagged']:>9}{chance['both']:>6}{chance['false']:>14}{chance['missed']:>8}"
                      f"{format(chance['false'] / chance['flagged'], '.0%'):>19}{chance['match']:>8.3f}", lines)
        self.assertEqual(sum(line == bw.MODEL_HEAD[1] for line in lines), 2)  # the two rules' table, and the earlier seasons'
        for _, label, *_ in bw.MODEL_MISSES[:3]:
            rows = [line for line in lines if line.startswith(f"  {label:<27}")]
            self.assertEqual([line[29:61].strip() for line in rows], [*bw.RAIN_ROWS, bw.RAIN_AMOUNT], label)  # the six rows, then the earlier seasons'
            self.assertTrue(all(" FIRM " in line and line.rstrip().endswith("FIRM") for line in (rows[0], rows[2], rows[-1])), label)
        yards = found["misses"]["miss_rec_yds"]["found"]
        self.assertIn(bw.pair_line("receiving yards, a player", bw.RAIN_AMOUNT, yards, 1.0, ""), lines)
        self.assertIn("written into this file before the numbers were run", "\n".join(lines))
        self.assertTrue("\n".join(lines).isascii())
        self.assertLess(max(len(line) for line in lines), 200)
        self.assertEqual(lines[-1], "")
        self.assertEqual(bw.rain_lines(None, weather), [
            "7. THE CARD'S RAIN FLAG: BY THE CHANCE OR BY THE AMOUNT",
            "  not measured: this needs a season that has both its player files and the chance of rain in the source's archive", ""])
        same = bw.rain_lines(self.found["both"], self.worlds["both"][0])
        self.assertEqual(sum("too few games to measure" in line for line in same), 6)  # the two "alone" rows of each of the three
        self.assertEqual(same[-3:], ["  result: neither rule is firmer: the two score the same on all three",
                                     "  fetch_weather's rain flag goes by the chance: nothing here says to change it", ""])

    def test_the_result_says_whether_the_card_holds_the_firmer_rule(self):
        told = {"amount": "CHANGE IT to the amount", "chance": "it holds the firmer rule", "neither": "nothing here says to change it",
                "mixed": "nothing here says to change it"}
        results = {"amount": "the amount rule is firmer", "chance": "the chance rule is firmer",
                   "neither": "neither rule is firmer: the two score the same on all three",
                   "mixed": "mixed: each rule scores higher on a different one of the three"}
        self.assertEqual(bw.RESULTS, results)
        for found, tail in told.items():
            self.assertEqual(bw.rain_verdict({"firmer": found}), [f"  result: {results[found]}", f"  fetch_weather's rain flag goes by the chance: {tail}"])
        with mock.patch.object(bw, "rain_flag_held", return_value="amount"):  # the card after a switch to the amount
            self.assertEqual([bw.rain_verdict({"firmer": found})[1].split(": ")[1] for found in told],
                             ["it holds the firmer rule", "CHANGE IT to the chance", "nothing here says to change it", "nothing here says to change it"])
            self.assertTrue(bw.rain_verdict({"firmer": "amount"})[1].startswith("  fetch_weather's rain flag goes by the amount: "))
        with mock.patch.object(bw, "rain_flag_held", return_value="another rule"):
            self.assertEqual([bw.rain_verdict({"firmer": found})[1] for found in ("amount", "neither")],
                             ["  fetch_weather's rain flag goes by another rule: CHANGE IT to the amount",
                              "  fetch_weather's rain flag goes by another rule: nothing here says to change it"])

    def test_the_short_version_carries_each_rule_and_the_result(self):
        found = self.found["chance"]
        short = bw.short_lines({measure: {} for measure in bw.MAIN}, {}, found)
        start = short.index(f"  the card's rain flag, by the chance or by the amount (section 7, {self.NOW}):")
        block = short[start:start + 12]
        self.assertEqual([block[1], block[4], block[7]], ["  receiving yards, a player", "  receptions, a player", "  rush attempts, a player"])
        yards = found["misses"]["miss_rec_yds"]["found"]
        for line, name in ((block[2], bw.RAIN_CHANCE), (block[3], bw.RAIN_AMOUNT)):
            plain, roofed = yards[name], yards[bw.vs_roofed(name)]
            rule = "chance" if name == bw.RAIN_CHANCE else "amount"
            self.assertEqual(line, f"    {'by the ' + rule + ':':<20}{plain.games} games; against roofed games {bw.signed(roofed.shift)} ({bw.span(roofed)}), "
                                   f"{bw.verdict(roofed)}; against open air without it {bw.signed(plain.shift)} ({bw.span(plain)}), {bw.verdict(plain)}")
        self.assertTrue(block[2].endswith("FIRM") and "FIRM; against open air" in block[2])
        self.assertEqual(block[10:], ["  result: the chance rule is firmer", "  fetch_weather's rain flag goes by the chance: it holds the firmer rule"])
        self.assertEqual(short[start + 12], "")  # then how to read it
        self.assertFalse(any("the card's rain flag, by the chance" in line for line in bw.short_lines({measure: {} for measure in bw.MAIN}, {})))
        few = {"seasons": [self.NOW], "firmer": "neither", "misses": {
            "miss_rec_yds": {"found": {bw.RAIN_CHANCE: self.FIRM._replace(games=3), bw.vs_roofed(bw.RAIN_CHANCE): self.FIRM._replace(games=3),
                                       bw.RAIN_AMOUNT: self.LOOSE, bw.vs_roofed(bw.RAIN_AMOUNT): self.LOOSE}}, "miss_rec": None, "miss_rush_att": None}}
        short = bw.short_lines({measure: {} for measure in bw.MAIN}, {}, few)
        self.assertIn("    by the chance:      3 games, too few to measure", short)
        self.assertIn("    by the amount:      20 games; against roofed games -2.0 (-8.0 to +4.0), not firm; against open air without it "
                      "-2.0 (-8.0 to +4.0), not firm", short)


class MainTests(unittest.TestCase):
    def run_main(self, argv: list[str], **patches) -> tuple[int, str]:
        printed = io.StringIO()
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(bw.nfl, "run_info", return_value={"current_season": 2026}))
            for name, value in patches.items():
                stack.enter_context(mock.patch.object(bw, name, value))
            stack.enter_context(contextlib.redirect_stdout(printed))
            return bw.main(argv), printed.getvalue()

    def test_a_failed_pull_ends_the_back_test_with_a_plain_message(self):
        code, said = self.run_main([], gather=mock.Mock(side_effect=fw.WeatherError("HTTP 429: too many requests")))
        self.assertEqual((code, said.strip()), (1, "The past weather could not be pulled from Open-Meteo: HTTP 429: too many requests"))

    def test_a_download_that_fails_stops_before_anything_is_measured(self):
        gather, download = mock.Mock(), mock.Mock(return_value=1)
        code, said = self.run_main(["--download"], gather=gather, download=download)
        self.assertEqual(code, 1)
        download.assert_called_once_with(bw.PLAYS, 2026)
        gather.assert_not_called()
        self.assertIn("nflverse files of the seasons before 2026", said)

    def test_the_player_files_are_only_fetched_when_asked_for_by_name(self):
        for argv, keys in ((["--download"], bw.PLAYS), (["--download", "plays"], bw.PLAYS), (["--download", "players"], bw.PLAYER_FILES)):
            download = mock.Mock(return_value=1)
            self.run_main(argv, gather=mock.Mock(), download=download)
            download.assert_called_once_with(keys, 2026)
        download = mock.Mock()
        self.run_main([], gather=mock.Mock(side_effect=fw.WeatherError("stop here")), download=download)
        download.assert_not_called()  # a plain run downloads nothing from nflverse
        self.assertEqual((bw.PLAYS, bw.PLAYER_FILES), (("pbp",), ("player_week", "snap_counts")))

    @staticmethod
    def quick(real, spot: int):
        """`real` with its count of resamples, its argument number `spot`, cut to 30 however it is passed."""
        def stand_in(*given, **more):
            if len(given) > spot:
                given = (*given[:spot], min(given[spot], 30), *given[spot + 1:])
            else:
                more["resamples"] = min(more.get("resamples", 30), 30)
            return real(*given, **more)
        return stand_in

    def test_a_run_gathers_measures_and_prints_the_report(self):
        with mock.patch.object(bw.model, "project_team", lambda t, team, kick, fav: {"run_rate": 0.43, "plays": 62.0, "runs": 26.66}):
            misses = pd.concat([bw.team_misses(MADE[season].tables, ROWS[ROWS["season"] == season]) for season in SEASONS], ignore_index=True)
        gather = mock.Mock(return_value=bw.Gathered(WEATHER, ROWS, misses, None, "2026-12-09T08:23:00+00:00", 0))
        code, said = self.run_main(["--refresh"], gather=gather, effects=self.quick(bw.effects, 6), level_spread=self.quick(bw.level_spread, 4))
        self.assertEqual(code, 0)
        gather.assert_called_once_with(2026, True)
        lines = said.splitlines()
        self.assertTrue(lines[0].startswith("WEATHER BACK-TEST | seasons 2025-2026 (2026 through week 14) | 168 games"))
        for part in ("last pulled Wed Dec 9 1:23 AM MST", "3. THE GUST LEVEL FOR THE CARD'S WIND FLAG", "check 2, within the stadium",
                     "check 3, the card's wind flag", "8. THE SHORT VERSION", "not on this machine: the play-by-play of 2022-2024",
                     "7. THE CARD'S RAIN FLAG: BY THE CHANCE OR BY THE AMOUNT\n  not measured: this needs a season that has both its player files",
                     "receiving yards, a player: not measured", "rush attempts, a player: not measured"):
            with self.subTest(part=part):
                self.assertIn(part, said)


    def test_a_run_with_player_files_sets_the_two_rain_rules_side_by_side(self):
        weather, players = RainRuleTests.world("amount")
        with mock.patch.object(bw.model, "project_team", lambda t, team, kick, fav: {"run_rate": 0.43, "plays": 62.0, "runs": 26.66}):
            misses = pd.concat([bw.team_misses(MADE[season].tables, ROWS[ROWS["season"] == season]) for season in SEASONS], ignore_index=True)
        gather = mock.Mock(return_value=bw.Gathered(weather, ROWS, misses, players, "2026-12-09T08:23:00+00:00", 0))
        rules = mock.Mock(side_effect=bw.rain_rules)
        code, said = self.run_main([], gather=gather, effects=self.quick(bw.effects, 6), level_spread=self.quick(bw.level_spread, 4), rain_rules=rules)
        self.assertEqual(code, 0)
        gather.assert_called_once_with(2026, False)
        (given, seasons), _ = rules.call_args
        self.assertTrue(given is players and seasons == [2026])  # the players, on the seasons whose chance of rain is on file
        section = said.split("7. THE CARD'S RAIN FLAG: BY THE CHANCE OR BY THE AMOUNT")[1].split("8. THE SHORT VERSION")[0]
        self.assertIn("  (seasons 2026: the ones whose chance of rain is on file, so both rules are read on the same games)", section)
        self.assertIn("  the amount rule on 2025, which has no chance on file", section)
        self.assertEqual(said.count("  result: the amount rule is firmer"), 2)  # in its section and in the short version
        self.assertEqual(said.count("  fetch_weather's rain flag goes by the chance: CHANGE IT to the amount"), 2)


class NoPricingTests(unittest.TestCase):
    def test_nothing_that_prices_or_publishes_reads_the_back_test(self):
        for name in ("model.py", "board.py", "fetch_odds.py", "grade.py", "recalibrate.py", "pregame.py"):
            self.assertFalse("backtest_weather" in (ROOT / "src" / name).read_text(encoding="utf-8"), name)
        self.assertFalse("import backtest_weather" in (ROOT / "src" / "fetch_weather.py").read_text(encoding="utf-8"))  # it only names it
        self.assertFalse("backtest_weather" in WORKFLOW)  # it is run by hand, never by a board run

    def test_the_gust_level_and_the_rain_rule_reach_the_card_only_through_the_flag(self):
        for name in ("model.py", "fetch_odds.py", "grade.py", "recalibrate.py", "pregame.py"):
            source = (ROOT / "src" / name).read_text(encoding="utf-8")
            self.assertFalse(any(word in source for word in ("fetch_weather", "GUST_FLAG", "wet_flag", "wind_flag")), name)  # nothing that prices reads the weather
        board = (ROOT / "src" / "board.py").read_text(encoding="utf-8")  # the board takes the flag's words as they come
        self.assertFalse(any(word in board for word in ("GUST_FLAG", "WINDY_MPH", "LIKELY_CHANCE", "wet_flag", "wind_flag")))

    def test_the_back_test_writes_only_the_past_weather_and_the_files_it_was_told_to_download(self):
        source = (ROOT / "src" / "backtest_weather.py").read_text(encoding="utf-8")
        self.assertEqual(source.count("write_text("), 1)  # history(): the copy of the past weather
        self.assertEqual(source.count("open("), 1)  # download(): an earlier season's file, into data/nflverse/past/
        self.assertNotIn("to_csv", source)
        self.assertNotIn("docs", source.split('"""')[2])  # the code after the opening description never names the site's folder


if __name__ == "__main__":
    unittest.main()
