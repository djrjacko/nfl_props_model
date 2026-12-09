"""Tests for src/backtest_weather.py, the back-test of rain, snow and wind against team run rate, pass attempts and
receiving yards, and of the gust level of the game card's wind flag. Two made-up seasons with planted rain and snow
effects, made-up gamebook lines and temporary files; no network.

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
        expected = {"calm": set(), "roof": set(), "rain": {"book_rain", "src_rain", "flag_rain"},
                    "windy": {"book_windy", "windy", "flag_wind"}, "gusty": {"book_windy", "flag_wind"},
                    "storm": {"book_rain", "book_windy", "src_rain", "windy", "flag_wind", "flag_rain"},
                    "snow": {"book_snow", "src_snow", "flag_snow"}}
        table = WEATHERS[2026].assign(kind=WEATHERS[2026]["game_id"].map(KIND))
        self.assertEqual(set(table["kind"]), set(expected))  # the made-up season has every kind
        for row in table.to_dict("records"):
            self.assertEqual(self.groups(pd.Series(row)), expected[row["kind"]], row["game_id"])

    def test_a_season_whose_archive_has_no_chance_has_no_rain_or_snow_flags(self):
        earlier = WEATHERS[2025]
        self.assertTrue(earlier.loc[earlier["open_air"], "precip_chance"].isna().all())
        self.assertFalse(earlier[["flag_rain", "flag_snow", "chance_on_file"]].any().any())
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
        self.assertEqual(self.groups(self.one(15.6, 20.0, 49, 0.0, 0.0, dry.replace("15", "16"))), {"windy", "flag_wind", "book_windy"})
        self.assertEqual(self.groups(self.one(5, 10, 50, 0.0025, 0.0, dry)), {"src_rain", "flag_rain"})  # 0.0025 an hour is 0.01 over the game
        self.assertEqual(self.groups(self.one(5, 10, 49, 0.001, 0.0, dry)), set())  # 0.004 over the game: the card would show 0.00
        self.assertEqual(self.groups(self.one(5, 10, 0, 0.0, 0.0, "Drizzle Temp: 50° F, Humidity: 90%, Wind: W 3 mph")), {"book_rain"})
        self.assertEqual(self.groups(self.one(5, 10, 80, 0.02, 0.025, dry)), {"src_snow", "flag_snow"})  # 0.1 inches of snow over the game
        self.assertEqual(self.groups(self.one(5, 10, None, 0.02, 0.0, dry)), {"src_rain"})  # no chance on file: an amount, and no flag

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
        self.assertEqual(bw.calm(self.table(12, 36, 10, 0.0, 0.0, dry)).tolist(), [False])  # the card's gust flag alone is weather
        self.assertEqual(bw.calm(self.table(12, 30, 60, 0.0, 0.0, dry)).tolist(), [False])  # and so is its rain flag alone
        self.assertEqual(bw.calm(self.table(12, 30, 10, 0.0, 0.0, dry.replace("Cloudy", "Drizzle"))).tolist(), [False])  # or the gamebook alone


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

    def test_the_two_checks_on_the_gamebooks_rows(self):
        checked = bw.checks(ROWS, resamples=60)
        names = [bw.RAIN_BOOK, bw.SNOW_BOOK, bw.WIND_BOOK]
        self.assertEqual(set(checked), {"stadium", "seasons"})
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


class GustLevelTests(unittest.TestCase):
    def outside(self, games: list[tuple]) -> pd.DataFrame:
        """Open-air games from (the gamebook's wind, the source's wind at kickoff, its strongest gust)."""
        table = pd.DataFrame(games, columns=["book_wind", "wind_mph", "gust_mph"]).astype(float)
        return table.assign(book_windy=table["book_wind"] > 15, windy=table["wind_mph"] > 15, season=2025)

    def test_each_level_is_scored_by_the_games_the_flag_and_the_gamebook_both_mark(self):
        games = self.outside([(20, 18, 30), (18, 12, 36), (17, 11, 33), (16, 9, 24), (8, 6, 34), (7, 5, 12), (9, 16, 20), (6, 4, 10)])
        table = bw.gust_table(games).set_index("level")
        self.assertEqual(list(table.index), list(bw.GUST_LEVELS))
        # at 33: the steady wind marks games 1 and 7; the gusts add games 2, 3 and 5. The gamebook has games 1 to 4.
        self.assertEqual(table.loc[33, ["flagged", "both", "false", "missed"]].tolist(), [5, 3, 2, 1])
        self.assertAlmostEqual(table.loc[33, "match"], 2 * 3 / (5 + 4))
        self.assertEqual(table.loc[45, ["flagged", "both", "false", "missed"]].tolist(), [2, 1, 1, 3])  # the steady wind alone
        self.assertEqual(table.loc[24, ["flagged", "both", "false", "missed"]].tolist(), [6, 4, 2, 0])

    def test_the_best_level_is_the_best_match_and_the_lowest_of_equals(self):
        games = self.outside([(20, 18, 30), (18, 12, 36), (17, 11, 33), (16, 9, 24), (8, 6, 34), (7, 5, 12), (9, 16, 20), (6, 4, 10)])
        table = bw.gust_table(games)
        best = table["match"].max()
        self.assertEqual(bw.gust_level(table), int(table.loc[table["match"] == best, "level"].min()))
        self.assertEqual(bw.gust_level(table), 20)  # 4 of 4 with two false alarms, at every level from 20 to 24
        self.assertEqual(table.set_index("level").loc[20:24, "match"].round(6).nunique(), 1)
        self.assertLess(table.set_index("level").loc[25, "match"], best)  # at 25 the fourth game's gusts of 24 no longer count
        self.assertIsNone(bw.gust_level(bw.gust_table(self.outside([(8, 6, 34), (7, 5, 12)]))))  # no gamebook wind above 15: nothing to match
        self.assertIsNone(bw.gust_level(bw.gust_table(self.outside([]))))

    def test_the_made_up_seasons_put_the_level_where_their_gusts_are(self):
        earlier = WEATHERS[2025][WEATHERS[2025]["open_air"]]
        table = bw.gust_table(earlier).set_index("level")
        kinds = earlier["game_id"].map(KIND)
        windy = int(kinds.isin(["windy", "gusty", "storm"]).sum())
        self.assertEqual(table.loc[30, ["flagged", "both", "false", "missed"]].tolist(), [windy, windy, 0, 0])  # the gusty games gust to 38
        self.assertEqual(table.loc[39, "missed"], int((kinds == "gusty").sum()))  # above their gusts, the flag loses them
        self.assertEqual(table.loc[20, "false"], int((kinds == "snow").sum()))  # the snow games gust to 20
        self.assertEqual(bw.gust_level(table.reset_index()), 21)

    def test_a_game_one_of_the_two_has_no_wind_for_is_not_scored(self):
        games = self.outside([(20, 18, 30), (np.nan, 20, 40), (18, np.nan, np.nan), (6, 4, 10)])
        self.assertEqual(len(bw.marks(games)), 2)
        self.assertEqual(bw.gust_table(games).set_index("level").loc[30, ["flagged", "both"]].tolist(), [1, 1])

    def test_the_spread_of_the_best_level_over_resampled_games(self):
        earlier = WEATHERS[2025][WEATHERS[2025]["open_air"]]
        low, high = bw.gust_spread(earlier, resamples=200)
        self.assertTrue(min(bw.GUST_LEVELS) <= low <= high <= max(bw.GUST_LEVELS))
        self.assertEqual((low, high), bw.gust_spread(earlier, resamples=200))  # the same seed, the same answer
        self.assertIsNone(bw.gust_spread(self.outside([(8, 6, 34), (7, 5, 12)])))

    def test_the_report_says_whether_the_card_holds_the_level_found(self):
        with mock.patch.object(fw, "GUST_FLAG_MPH", 21):
            text = "\n".join(bw.gust_lines(WEATHER, 2026, resamples=50))
        self.assertIn("found on 2025:", text)
        self.assertIn("the best match is at 21 mph", text)
        self.assertIn("checked on 2026, which the level was not found on", text)
        self.assertIn("fetch_weather.GUST_FLAG_MPH is 21: it holds the level found here", text)
        with mock.patch.object(fw, "GUST_FLAG_MPH", 35):
            self.assertIn("fetch_weather.GUST_FLAG_MPH is 35: CHANGE IT to 21", "\n".join(bw.gust_lines(WEATHER, 2026, resamples=50)))
        alone = "\n".join(bw.gust_lines(WEATHERS[2026], 2026, resamples=50))  # no earlier season on this machine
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
        self.assertTrue(all(len(name) < 32 for name in (*bw.ORDER, bw.BOOK_SLOPE, bw.SOURCE_SLOPE)))  # every name fits its column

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

    @unittest.skipIf(IN_ACTIONS, "the earlier seasons are only on the machine that downloaded them")
    def test_the_model_projects_a_team_from_an_earlier_seasons_plays_alone(self):
        try:
            current = nfl.run_info()["current_season"]
            season = next(one for one in bw.PAST_SEASONS if one < current and bw.season_file("pbp", one, current).exists()
                          and not bw.season_file("snap_counts", one, current).exists())
            schedule, players = nfl.load("schedules"), nfl.load("players", bw.model.PLAYER_COLUMNS)
        except (FileNotFoundError, KeyError, StopIteration):
            self.skipTest("no earlier season's play-by-play on disk without its player files")
        tables, plays, whole = bw.season_tables(season, current, schedule, players)
        self.assertFalse(whole)
        self.assertEqual(len(tables.player_games), 0)
        self.assertGreater(len(tables.team_games), 500)  # two rows a game
        game = tables.team_games[tables.team_games["week"] == 10].iloc[0]
        projected = bw.model.project_team(tables, game["team"], game["kick"], 0.0 if pd.isna(game["fav"]) else game["fav"])
        self.assertTrue(40 < projected["plays"] < 85 and 0.2 < projected["run_rate"] < 0.7)
        stats = bw.team_stats(plays)
        self.assertTrue(stats["pass_att"].between(5, 80).all() and stats["rec_yds"].between(-20, 600).all())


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
            return pd.DataFrame([{"week": game.week, "game_id": game.game_id, "position": "WR", "raw_targets": 6.0, "p_rec_yds": 50.0,
                                  "a_rec_yds": 44.0, "p_rec": 4.0, "a_rec": 3.0} for game in games.itertuples() if game.week >= first_week])

        with mock.patch.object(bw.nfl, "load", lambda key, columns=None: key), mock.patch.object(bw, "seasons_here", lambda current: list(SEASONS)),                 mock.patch.object(bw, "played_at_home", lambda schedule, season: MADE[season].games), mock.patch.object(bw, "history", history),                 mock.patch.object(bw, "season_tables", season_tables), mock.patch.object(bw.model, "backtest", backtest),                 mock.patch.object(bw.model, "project_team", lambda t, team, kick, fav: {"run_rate": 0.43, "plays": 62.0, "runs": 26.66}):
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
        self.assertEqual(set(found.receivers["season"]), {2026})
        self.assertEqual(len(found.receivers), int((WEATHERS[2026]["week"] >= bw.FIRST_WEEK).sum()))
        self.assertTrue((found.receivers["miss_rec_yds"] == -6.0).all())
        self.assertEqual(set(self.gathered(whole=SEASONS).receivers["season"]), set(SEASONS))
        self.assertIsNone(self.gathered(whole=()).receivers)  # no season has the player files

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

    def setUp(self):
        self.asked = []

        def project_team(t, team, kick, fav):
            self.asked.append((t.season, team, kick, fav))
            return None if team == "T00" else self.PROJECTED

        rng = np.random.default_rng(5)
        players = []
        for game in WEATHERS[2026].itertuples():
            rained = bool(game.src_rain)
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
        self.misses = pd.concat([bw.team_misses(MADE[season].tables, ROWS[ROWS["season"] == season]) for season in SEASONS], ignore_index=True)
        self.receivers = bw.receiver_misses(MADE[2026].tables, WEATHERS[2026])

    def test_a_teams_miss_is_what_it_did_minus_the_models_projection_from_week_five_on(self):
        self.assertEqual(int(self.misses["week"].min()), bw.FIRST_WEEK)
        self.assertNotIn("T00", set(self.misses["team"]))  # a team the model cannot project is left out
        self.assertEqual(set(self.misses["season"]), set(SEASONS))
        row = self.misses.iloc[0]
        self.assertIn((2025, row["team"], row["kick"], row["fav"]), self.asked)  # the season's own tables, the team, the kickoff, the spread
        self.assertAlmostEqual(row["miss_run_rate"], row["run_rate"] - 0.43)
        self.assertAlmostEqual(row["miss_dropbacks"], row["dropbacks"] - (62.0 - 26.66))  # the model projects dropbacks, sacks included

    def test_only_receivers_and_tight_ends_with_a_real_role_are_measured(self):
        self.assertEqual(set(self.receivers["position"]), {"WR", "TE"})
        self.assertEqual(float(self.receivers["raw_targets"].min()), 3.0)
        self.assertEqual(len(self.receivers), 3 * int((WEATHERS[2026]["week"] >= bw.FIRST_WEEK).sum()))
        self.assertTrue(np.allclose(self.receivers["miss_rec_yds"], self.receivers["a_rec_yds"] - self.receivers["p_rec_yds"]))
        self.assertIn("src_rain", self.receivers.columns)  # each row carries its game's weather
        self.assertEqual(set(self.receivers["season"]), {2026})

    def test_each_kind_of_weather_is_set_against_the_open_air_games_without_it(self):
        found = bw.against_model(self.misses, self.receivers, [2026], resamples=300)
        self.assertEqual(list(found), [column for column, *_ in bw.MODEL_MISSES])
        yards = found["miss_rec_yds"]
        plain = self.receivers[bw.calm(self.receivers)]
        self.assertAlmostEqual(yards["base"], plain["miss_rec_yds"].mean())
        self.assertEqual((yards["base_games"], yards["base_rows"], yards["seasons"]), (plain["game_id"].nunique(), len(plain), [2026]))
        self.assertEqual(yards["games"], self.receivers["game_id"].nunique())
        self.assertEqual(set(yards["found"]), {*bw.ORDER, bw.BOOK_SLOPE, bw.SOURCE_SLOPE})
        rain = yards["found"][bw.RAIN_SOURCE]
        self.assertLess(abs(rain.shift + 6.0), 1.5)
        self.assertEqual(bw.verdict(rain), "FIRM")
        self.assertEqual(bw.verdict(found["miss_rec"]["found"][bw.RAIN_BOOK]), "FIRM")
        wind, snow = yards["found"][bw.WIND_BOOK], yards["found"][bw.SNOW_SOURCE]
        self.assertEqual((wind.games, bw.verdict(wind)), (7, "not firm"))  # wind costs these made-up receivers nothing
        self.assertEqual((snow.games, bw.verdict(snow)), (1, "too few games"))  # one snow game from week 5 on: counted, not measured
        yardstick = yards["found"][bw.YARDSTICK]
        self.assertIsNone(yardstick.luck)
        self.assertEqual(bw.verdict(yardstick), "about zero")
        teams = found["miss_run_rate"]
        self.assertEqual(teams["seasons"], list(SEASONS))  # the teams are measured on every season
        self.assertEqual(bw.verdict(teams["found"][bw.RAIN_BOOK]), "FIRM")  # the four plays rain moved to the run
        self.assertEqual(teams["found"][bw.RAIN_FLAG].games, int((WEATHERS[2026]["flag_rain"] & (WEATHERS[2026]["week"] >= bw.FIRST_WEEK)).sum()))

    def test_the_fit_of_a_miss_has_each_seasons_own_average_and_no_team_levels(self):
        found = bw.against_model(self.misses, None, [2026], resamples=20)
        x = np.column_stack([pd.get_dummies(self.misses["season"], dtype=float), self.misses[["roofed", *BOOK]].astype(float)])
        direct = np.linalg.lstsq(x, self.misses["miss_run_rate"].to_numpy(dtype=float), rcond=None)[0][-3:]
        for name, answer in zip((bw.RAIN_BOOK, bw.SNOW_BOOK, bw.WIND_BOOK), direct):
            self.assertAlmostEqual(found["miss_run_rate"]["found"][name].shift, answer, places=8)

    def test_without_player_files_the_players_are_not_measured_and_the_report_says_why(self):
        found = bw.against_model(self.misses, None, [2026], resamples=20)
        self.assertIsNone(found["miss_rec_yds"])
        self.assertIsNone(found["miss_rec"])
        self.assertIsNotNone(found["miss_run_rate"])
        text = "\n".join(bw.model_lines(found))
        self.assertIn("receiving yards, a player: not measured. The model projects a player from the season's snap counts and weekly player stats,", text)
        self.assertIn("receptions, a player: not measured (no player files)", "\n".join(bw.short_lines(
            bw.shifts(ROWS, [measure for measure, *_ in bw.MEASURES], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, [2026], resamples=10), found)))

    def test_the_report_has_every_section_and_says_what_was_found(self):
        within = bw.shifts(ROWS, [measure for measure, *_ in bw.MEASURES], bw.TEAM_LEVELS, bw.TEAM_NUMBERS, [2026], resamples=60)
        against = bw.against_model(self.misses, self.receivers, [2026], resamples=60)
        lines = bw.report(WEATHER, ROWS, within, against, 2026, "Wed Dec 9 1:23 AM MST", left_out=1, missing=[2022, 2023, 2024],
                          checked=bw.checks(ROWS, resamples=20), resamples=40)
        text = "\n".join(lines)
        for head in ("WEATHER BACK-TEST | seasons 2025-2026 (2026 through week 14) | 168 games at a team's own stadium, playoffs included:",
                     "1. HOW MANY GAMES HAD WEATHER", "2. THE SOURCE AGAINST THE GAMEBOOK", "3. THE GUST LEVEL FOR THE CARD'S WIND FLAG",
                     "4. WHAT TEAMS DID, PLAIN AVERAGES", "5. WITHIN EACH TEAM", "check 1, season by season", "check 2, within the stadium",
                     "6. AGAINST THE MODEL", "7. THE SHORT VERSION", "left out: 1 open-air game the source has no weather for yet",
                     "last pulled Wed Dec 9 1:23 AM MST",
                     "not on this machine: the play-by-play of 2022-2024. Fetch it with: python src/backtest_weather.py --download",
                     "the chance of rain or snow is in the source's archive for 2026, so the rain and snow flags are counted and checked there only"):
            with self.subTest(head=head):
                self.assertIn(head, text)
        short = text.split("7. THE SHORT VERSION")[1]
        self.assertRegex(short, r"receiving yards\n    rain  by the gamebook:    -\d+\.\d \(-\d+\.\d to -\d+\.\d\), \d+ games, FIRM")
        self.assertRegex(short, r"    snow  by the gamebook:    -\d+\.\d \(-\d+\.\d to -\d+\.\d\), \d+ games, FIRM")
        self.assertRegex(short, r"    wind  by the gamebook:    [-+]\d+\.\d \(-\d+\.\d to \+\d+\.\d\), \d+ games, not firm")
        self.assertIn("the yardstick, roofed games:", short)
        self.assertTrue(short.index("receiving yards") < short.index("run rate") < short.index("pass attempts"))  # the order they were asked in
        self.assertTrue(text.isascii())  # it prints on any console
        self.assertLess(max(len(line) for line in lines), 200)
        counts = lines[lines.index("1. HOW MANY GAMES HAD WEATHER (open-air games; a game can be in more than one column)") + 3].split()
        earlier = WEATHERS[2025]
        self.assertEqual(counts[:2], ["2025", str(int(earlier["open_air"].sum()))])
        self.assertEqual(counts[3:6], [str(int(earlier[column].sum())) for column in ("book_windy", "book_rain", "book_snow")])
        self.assertEqual(counts[-2:], ["-", "-"])  # no chance on file that season: its rain and snow flags are not counted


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
        code, said = self.run_main(["--refresh"], gather=gather, effects=self.quick(bw.effects, 6), gust_spread=self.quick(bw.gust_spread, 3))
        self.assertEqual(code, 0)
        gather.assert_called_once_with(2026, True)
        lines = said.splitlines()
        self.assertTrue(lines[0].startswith("WEATHER BACK-TEST | seasons 2025-2026 (2026 through week 14) | 168 games"))
        for part in ("last pulled Wed Dec 9 1:23 AM MST", "3. THE GUST LEVEL FOR THE CARD'S WIND FLAG", "check 2, within the stadium",
                     "7. THE SHORT VERSION", "not on this machine: the play-by-play of 2022-2024",
                     "receiving yards, a player: not measured"):
            with self.subTest(part=part):
                self.assertIn(part, said)


class NoPricingTests(unittest.TestCase):
    def test_nothing_that_prices_or_publishes_reads_the_back_test(self):
        for name in ("model.py", "board.py", "fetch_odds.py", "grade.py", "recalibrate.py", "pregame.py"):
            self.assertFalse("backtest_weather" in (ROOT / "src" / name).read_text(encoding="utf-8"), name)
        self.assertFalse("import backtest_weather" in (ROOT / "src" / "fetch_weather.py").read_text(encoding="utf-8"))  # it only names it
        self.assertFalse("backtest_weather" in WORKFLOW)  # it is run by hand, never by a board run

    def test_the_gust_level_reaches_the_card_only_through_the_flag(self):
        for name in ("model.py", "fetch_odds.py", "grade.py", "recalibrate.py", "pregame.py"):
            source = (ROOT / "src" / name).read_text(encoding="utf-8")
            self.assertFalse("fetch_weather" in source or "GUST_FLAG" in source, name)  # nothing that prices reads the weather
        self.assertNotIn("GUST_FLAG", (ROOT / "src" / "board.py").read_text(encoding="utf-8"))  # the board takes the flag's words as they come

    def test_the_back_test_writes_only_the_past_weather_and_the_files_it_was_told_to_download(self):
        source = (ROOT / "src" / "backtest_weather.py").read_text(encoding="utf-8")
        self.assertEqual(source.count("write_text("), 1)  # history(): the copy of the past weather
        self.assertEqual(source.count("open("), 1)  # download(): an earlier season's file, into data/nflverse/past/
        self.assertNotIn("to_csv", source)
        self.assertNotIn("docs", source.split('"""')[2])  # the code after the opening description never names the site's folder


if __name__ == "__main__":
    unittest.main()
