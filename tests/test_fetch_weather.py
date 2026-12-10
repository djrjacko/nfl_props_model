"""Unit tests for fetch_weather.py: which games get a forecast, what is read from Open-Meteo's hourly numbers,
when a game is flagged, and what happens when the service cannot be reached. No network.

    python -m unittest discover -s tests -v

The replies below have the shape Open-Meteo returned on 2026-12-08: an object for one place and a list for
several, each with "hourly_units" and "hourly", and an object with "error" and "reason" for a refused call.
"""
from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fetch_nflverse as nfl  # noqa: E402
import fetch_weather as fw  # noqa: E402

IN_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"
WORKFLOWS = ROOT / ".github" / "workflows"
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)
FIELDS = ("temperature_2m", "wind_speed_10m", "wind_gusts_10m", "precipitation_probability", "precipitation", "rain", "showers",
          "snowfall")


def hourly(start: str, rows: list[tuple]) -> dict[int, dict]:
    """A stadium's forecast from `start` (UTC, on the hour), one row per hour in FIELDS' order."""
    first = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())
    return {first + 3600 * place: dict(zip(FIELDS, row)) for place, row in enumerate(rows)}


#           temp  wind  gust  chance  water  rain  showers  snow
COLD = [(33.5, 15.5, 22.0, 10, 0.00, 0.00, 0.00, 0.0),   # 21:00, the hour a 21:25 kickoff falls in
        (33.0, 14.0, 25.0, 20, 0.00, 0.00, 0.00, 0.0),   # 22:00: its gust, chance and amounts are the game's first hour
        (32.0, 12.0, 31.4, 55, 0.05, 0.01, 0.00, 0.3),
        (31.0, 10.5, 28.0, 40, 0.02, 0.00, 0.00, 0.1),
        (30.0, 9.0, 20.0, 10, 0.00, 0.00, 0.00, 0.0),    # 01:00: the game's fourth hour
        (29.0, 30.0, 60.0, 99, 9.00, 9.00, 0.00, 9.0)]   # 02:00: after the game, never read
KICK = datetime(2026, 12, 13, 21, 25, tzinfo=timezone.utc)


def reply(places: int = 1, **changes):
    """What Open-Meteo sends for `places` places, three hours each, as requests would hand it over."""
    one = {"latitude": 42.1, "longitude": -71.2, "elevation": 84.0, "timezone": "GMT",
           "hourly_units": {"time": "unixtime", **fw.UNITS},
           "hourly": {"time": [1765648800, 1765652400, 1765656000], **{field: [1.0, 2.0, 3.0] for field in fw.UNITS}}}
    one = {**one, **changes}
    return mock.Mock(status_code=200, json=mock.Mock(return_value=one if places == 1 else [dict(one, location_id=n) for n in range(places)]))


def row(game_id: str, home: str, stadium_id: str, roof: str, day: str = "2026-12-13", time: str = "13:00", location: str = "Home") -> dict:
    return {"game_id": game_id, "away_team": "AAA", "home_team": home, "gameday": day, "gametime": time, "location": location,
            "stadium_id": stadium_id, "stadium": f"{home} Park", "roof": roof}


SCHEDULE = pd.DataFrame([
    row("g_old", "NE", "BOS00", "outdoors", day="2026-12-06"),          # already played
    row("g_ne", "NE", "BOS00", "outdoors"),                              # 18:00 UTC, open air
    row("g_det", "DET", "DET00", "dome"),
    row("g_ari", "ARI", "PHO00", "", time="16:25"),                     # a retractable roof, not yet decided
    row("g_gb", "GB", "GNB00", "outdoors", time="20:20"),                # 01:20 UTC the next day
    row("g_far", "BUF", "BUF00", "outdoors", day="2026-12-20"),          # past the window
])


class VenueTests(unittest.TestCase):
    def test_a_home_game_takes_its_roof_from_the_stadium_table(self):
        self.assertEqual(fw.venue(row("g", "NE", "BOS00", "outdoors")), (fw.OUTDOORS, None))
        self.assertEqual(fw.venue(row("g", "DET", "DET00", "dome")), (fw.DOME, None))
        for listed in ("", "open", "closed"):  # blank before the game, one of the other two after it
            self.assertEqual(fw.venue(row("g", "ARI", "PHO00", listed)), (fw.RETRACTABLE, None))
        self.assertEqual(fw.venue(row("g", "NE", "BOS00", None)), (fw.OUTDOORS, None))  # no roof listed: the table decides

    def test_a_neutral_site_an_unknown_stadium_or_a_roof_that_disagrees_is_not_known(self):
        self.assertEqual(fw.venue(row("g", "JAX", "JAX00", "outdoors", location="Neutral")), (fw.NOT_KNOWN, "neutral site"))
        self.assertEqual(fw.venue(row("g", "TEN", "NAS99", "dome"))[0], fw.NOT_KNOWN)
        roof, why = fw.venue(row("g", "TEN", "NAS00", "dome"))  # the table has Nashville as open air
        self.assertEqual(roof, fw.NOT_KNOWN)
        self.assertIn("dome", why)
        self.assertEqual(fw.venue(None)[0], fw.NOT_KNOWN)
        self.assertEqual(fw.venue({"game_id": "g"})[0], fw.NOT_KNOWN)  # a schedule without the venue columns

    def test_the_table_gives_coordinates_to_open_air_stadiums_only(self):
        self.assertEqual(len(fw.STADIUMS), 30)
        for key, (roof, latitude, longitude) in fw.STADIUMS.items():
            with self.subTest(stadium=key):
                self.assertIn(roof, fw.SCHEDULE_ROOF)
                if roof == fw.OUTDOORS:
                    self.assertTrue(24 < latitude < 49 and -125 < longitude < -66, "not in the continental United States")
                else:
                    self.assertEqual((latitude, longitude), (None, None))
        self.assertEqual(sum(1 for roof, _, _ in fw.STADIUMS.values() if roof == fw.OUTDOORS), 20)

    @unittest.skipIf(IN_ACTIONS, "the tests run before the schedule is fetched")
    def test_every_home_stadium_in_this_seasons_schedule_is_in_the_table_with_the_same_roof(self):
        try:
            games = nfl.load("schedules")
            games = games[(games["season"] == nfl.run_info()["current_season"]) & (games["location"] == "Home")]
        except (FileNotFoundError, KeyError):
            self.skipTest("no nflverse schedule with venue columns on disk")
        self.assertGreater(len(games), 200)
        unknown = sorted({(game["stadium_id"], game["stadium"], fw.venue(game)[1]) for game in games.to_dict("records")
                          if fw.venue(game)[0] == fw.NOT_KNOWN})
        self.assertEqual(unknown, [])


class KickoffTests(unittest.TestCase):
    def test_kickoff_reads_its_own_hour_and_the_game_reads_the_four_hours_from_it(self):
        self.assertEqual(fw.at_kickoff(hourly("2026-12-13T21:00", COLD), KICK),
                         {"temp_f": 34, "wind_mph": 16, "gust_mph": 31, "wind_avg_mph": 13, "precip_chance": 55,
                          "precip_in": 0.07, "snow_in": 0.4, "precip": "rain or snow"})

    def test_a_kickoff_on_the_hour_reads_that_hour(self):
        found = fw.at_kickoff(hourly("2026-12-13T21:00", COLD), KICK.replace(minute=0))
        self.assertEqual((found["temp_f"], found["wind_mph"], found["gust_mph"]), (34, 16, 31))
        later = fw.at_kickoff(hourly("2026-12-13T21:00", COLD), KICK.replace(hour=22, minute=0))
        self.assertEqual((later["temp_f"], later["wind_mph"], later["gust_mph"], later["precip_chance"]), (33, 14, 60, 99))

    def test_halves_round_up(self):
        self.assertEqual([fw.whole(value) for value in (14.5, 15.5, 16.49, -0.5, 0.4)], [15, 16, 16, 0, 0])

    def test_the_word_is_rain_snow_or_both_from_the_amounts_and_from_the_temperature_when_there_are_none(self):
        def word(temp, rain, showers, snow):
            rows = [(temp, 5.0, 8.0, 30, rain + showers, rain, showers, snow)] * 5
            return fw.at_kickoff(hourly("2026-12-13T21:00", rows), KICK)["precip"]
        self.assertEqual(word(45.0, 0.02, 0.0, 0.0), "rain")
        self.assertEqual(word(45.0, 0.0, 0.02, 0.0), "rain")  # showers are rain too
        self.assertEqual(word(30.0, 0.0, 0.0, 0.2), "snow")
        self.assertEqual(word(33.0, 0.02, 0.0, 0.2), "rain or snow")
        self.assertEqual(word(45.0, 0.0, 0.0, 0.0), "rain")  # a dry forecast: the chance is of rain above freezing
        self.assertEqual(word(32.0, 0.0, 0.0, 0.0), "snow")  # and of snow at freezing or below
        self.assertEqual(word(40.0, 0.001, 0.0, 0.01), "rain")  # amounts too small to show do not choose the word

    def test_no_numbers_for_the_kickoff_hour_is_no_forecast_and_a_short_game_leaves_its_numbers_empty(self):
        self.assertIsNone(fw.at_kickoff(hourly("2026-12-13T22:00", COLD), KICK))  # the forecast starts an hour late
        self.assertIsNone(fw.at_kickoff({}, KICK))
        gap = hourly("2026-12-13T21:00", [(33.5, None, 22.0, 10, 0.0, 0.0, 0.0, 0.0)] + COLD[1:])
        self.assertIsNone(fw.at_kickoff(gap, KICK))  # an hour that is there but has no wind
        short = fw.at_kickoff(hourly("2026-12-13T21:00", COLD[:3]), KICK)  # the forecast ends two hours into the game
        self.assertEqual((short["temp_f"], short["wind_mph"]), (34, 16))
        self.assertEqual([short[key] for key in ("gust_mph", "wind_avg_mph", "precip_chance", "precip_in", "snow_in")], [None] * 5)


class FlagTests(unittest.TestCase):
    def forecast(self, **changes) -> dict:
        return {"temp_f": 40, "wind_mph": 8, "gust_mph": 12, "wind_avg_mph": 8, "precip_chance": 5, "precip_in": 0.0, "snow_in": 0.0,
                "precip": "rain", **changes}

    def test_wind_is_flagged_above_15_mph_and_not_at_15(self):
        self.assertEqual(fw.flags(self.forecast(wind_mph=15)), [])
        self.assertEqual(fw.flags(self.forecast(wind_mph=16)), ["wind above 15 mph"])
        self.assertEqual(fw.flags(self.forecast(wind_mph=8, gust_mph=34, wind_avg_mph=20)), [])  # the steady wind over the game does not count

    def test_gusts_raise_the_wind_flag_from_35_mph(self):
        self.assertEqual(fw.GUST_FLAG_MPH, 35)  # the level backtest_weather.py found on 2022 to 2025; it prints the one to hold
        self.assertEqual(fw.flags(self.forecast(wind_mph=8, gust_mph=34)), [])
        self.assertEqual(fw.flags(self.forecast(wind_mph=8, gust_mph=35)), ["gusts of 35 mph or more"])
        self.assertEqual(fw.flags(self.forecast(wind_mph=15, gust_mph=44, precip_chance=67)), ["gusts of 35 mph or more", "rain likely"])
        self.assertEqual(fw.flags(self.forecast(wind_mph=17, gust_mph=44)), ["wind above 15 mph"])  # one reason for the wind, the steady wind first
        self.assertEqual(fw.flags(self.forecast(wind_mph=8, gust_mph=None)), [])  # a forecast with no gusts is not flagged for them

    def test_a_steady_wind_of_14_or_15_mph_raises_no_flag(self):
        """The card held a steady line of 14 mph or more for part of 2026-12-09. Its games did not show the drop in
        receiving yards, and the rule above was put back."""
        self.assertEqual((fw.WINDY_MPH, fw.GUST_FLAG_MPH), (15, 35))
        self.assertFalse(hasattr(fw, "WIND_FLAG_MPH"))
        for wind in (13, 14, 15):
            self.assertEqual(fw.flags(self.forecast(wind_mph=wind, gust_mph=34)), [], wind)

    def test_the_wind_and_the_gust_that_are_flagged_are_the_whole_numbers_the_card_shows(self):
        def read(wind: float, gust: float) -> dict:
            first, second = (33.5, wind, 22.0, 10, 0.0, 0.0, 0.0, 0.0), (33.0, 14.0, gust, 20, 0.0, 0.0, 0.0, 0.0)
            return fw.at_kickoff(hourly("2026-12-13T21:00", [first, second] + COLD[2:]), KICK)

        under, over = read(15.49, 25.0), read(15.5, 25.0)
        self.assertEqual((under["wind_mph"], fw.wind_flag(under)), (15, None))
        self.assertEqual((over["wind_mph"], fw.wind_flag(over)), (16, "wind above 15 mph"))
        self.assertIn("wind 16 mph", fw.describe(over))
        calm, gusty = read(9.0, 34.49), read(9.0, 34.5)
        self.assertEqual((calm["gust_mph"], fw.wind_flag(calm)), (34, None))
        self.assertEqual((gusty["gust_mph"], fw.wind_flag(gusty)), (35, "gusts of 35 mph or more"))
        self.assertIn("(gusts 35)", fw.describe(gusty))

    def test_the_wind_flag_and_the_rain_flag_can_be_asked_for_one_at_a_time(self):
        storm = self.forecast(wind_mph=9, gust_mph=41, precip_chance=80, precip="snow")
        self.assertEqual((fw.wind_flag(storm), fw.wet_flag(storm)), ("gusts of 35 mph or more", "snow likely"))
        self.assertEqual((fw.wind_flag(self.forecast()), fw.wet_flag(self.forecast())), (None, None))
        self.assertEqual(fw.flags(storm), [fw.wind_flag(storm), fw.wet_flag(storm)])

    def test_rain_or_snow_is_flagged_from_a_50_percent_chance(self):
        self.assertEqual(fw.flags(self.forecast(precip_chance=49)), [])
        self.assertEqual(fw.flags(self.forecast(precip_chance=50)), ["rain likely"])
        self.assertEqual(fw.flags(self.forecast(precip_chance=80, precip="snow")), ["snow likely"])
        self.assertEqual(fw.flags(self.forecast(precip_chance=None)), [])
        self.assertEqual(fw.flags(self.forecast(wind_mph=22, precip_chance=90, precip="rain or snow")),
                         ["wind above 15 mph", "rain or snow likely"])

    def test_the_words_give_temperature_wind_and_the_chance_with_gusts_from_20_and_an_amount_when_there_is_one(self):
        self.assertEqual(fw.describe(self.forecast()), "40°F · wind 8 mph · rain 5%")
        self.assertEqual(fw.describe(self.forecast(gust_mph=19)), "40°F · wind 8 mph · rain 5%")
        self.assertEqual(fw.describe(self.forecast(wind_mph=18, gust_mph=31, precip_chance=70, precip_in=0.25)),
                         "40°F · wind 18 mph (gusts 31) · rain 70%, 0.25 in")
        snowy = self.forecast(temp_f=28, precip="snow", precip_chance=60, precip_in=0.1, snow_in=1.2)
        self.assertEqual(fw.describe(snowy), "28°F · wind 8 mph · snow 60%, 1.2 in")  # inches of snow, not of water
        self.assertEqual(fw.describe(snowy, ", ", "F"), "28F, wind 8 mph, snow 60%, 1.2 in")
        self.assertTrue(fw.describe(snowy, ", ", "F").isascii())
        self.assertEqual(fw.describe(self.forecast(gust_mph=None, precip_chance=None)), "40°F · wind 8 mph")


class AskTests(unittest.TestCase):
    def test_one_place_comes_back_as_one_forecast_and_several_in_the_order_asked(self):
        with mock.patch.object(fw.requests, "get", return_value=reply()) as get:
            one = fw.ask(fw.FORECAST_URL, [(42.091, -71.264)], "2026-12-13", "2026-12-14")
        self.assertEqual(len(one), 1)
        self.assertEqual(one[0][1765652400], dict.fromkeys(fw.UNITS, 2.0))
        asked = get.call_args.kwargs["params"]
        self.assertEqual((asked["latitude"], asked["longitude"], asked["start_date"], asked["end_date"]),
                         ("42.0910", "-71.2640", "2026-12-13", "2026-12-14"))
        self.assertEqual(asked["hourly"].split(","), list(fw.UNITS))
        self.assertEqual({key: asked[key] for key in fw.ASKED_IN}, {"temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
                                                                    "precipitation_unit": "inch", "timeformat": "unixtime"})
        with mock.patch.object(fw.requests, "get", return_value=reply(places=3)):
            self.assertEqual(len(fw.ask(fw.FORECAST_URL, [(1.0, 2.0)] * 3, "2026-12-13", "2026-12-13")), 3)

    def test_a_reply_in_other_units_or_of_another_shape_is_refused(self):
        metric = {"time": "unixtime", **fw.UNITS, "wind_speed_10m": "km/h"}
        cases = {"units": reply(hourly_units=metric), "count": reply(places=2), "no hourly": reply(hourly=None),
                 "ragged": reply(hourly={"time": [1, 2], **{field: [1.0] for field in fw.UNITS}})}
        for name, answer in cases.items():
            with self.subTest(case=name), mock.patch.object(fw.requests, "get", return_value=answer):
                with self.assertRaises(fw.WeatherError) as caught:
                    fw.ask(fw.FORECAST_URL, [(1.0, 2.0)], "2026-12-13", "2026-12-13")
                if name == "units":
                    self.assertIn("km/h", str(caught.exception))

    def test_a_refused_call_is_not_repeated_and_gives_the_services_reason(self):
        refused = mock.Mock(status_code=400, json=mock.Mock(return_value={"error": True, "reason": "Invalid value"}))
        with mock.patch.object(fw.requests, "get", return_value=refused) as get, mock.patch.object(fw.time, "sleep") as sleep:
            with self.assertRaises(fw.WeatherError) as caught:
                fw.ask(fw.FORECAST_URL, [(1.0, 2.0)], "2026-12-13", "2026-12-13")
        self.assertEqual((get.call_count, sleep.call_count), (1, 0))
        self.assertEqual(str(caught.exception), "HTTP 400: Invalid value")

    def test_a_busy_service_or_a_dropped_line_is_tried_once_more(self):
        busy = mock.Mock(status_code=429, json=mock.Mock(return_value={"error": True, "reason": "Minutely API request limit exceeded"}))
        for first in (busy, requests.ConnectionError("no route")):
            with self.subTest(first=type(first).__name__), mock.patch.object(fw.time, "sleep") as sleep, \
                    mock.patch.object(fw.requests, "get", side_effect=[first, reply()]) as get:
                self.assertEqual(len(fw.ask(fw.FORECAST_URL, [(1.0, 2.0)], "2026-12-13", "2026-12-13")), 1)
                self.assertEqual((get.call_count, sleep.call_count), (2, 1))
        with mock.patch.object(fw.time, "sleep"), mock.patch.object(fw.requests, "get", side_effect=requests.Timeout("slow")) as get:
            with self.assertRaises(fw.WeatherError) as caught:
                fw.ask(fw.FORECAST_URL, [(1.0, 2.0)], "2026-12-13", "2026-12-13")
        self.assertEqual(get.call_count, 2)
        self.assertIn("Timeout", str(caught.exception))


class BuildTests(unittest.TestCase):
    """One run: fetch_weather.build() with a made-up schedule and Open-Meteo stood in for."""

    def run_build(self, schedule: pd.DataFrame = SCHEDULE, hours: float = 60, **asked) -> tuple[dict, mock.Mock]:
        answer = {"side_effect": lambda url, places, first, last: [hourly("2026-12-13T00:00", [(40.0 + n, 8.0, 12.0, 5, 0.0, 0.0, 0.0, 0.0)
                                                                                              for n in range(72)])] * len(places)}
        with mock.patch.object(nfl, "load", return_value=schedule), mock.patch.object(fw, "ask", **(asked or answer)) as ask:
            return fw.build(hours, NOW), ask

    def test_every_game_in_the_window_is_listed_and_only_the_open_air_ones_get_a_forecast(self):
        pulled, ask = self.run_build()
        self.assertEqual([game["game_id"] for game in pulled["games"]], ["g_ne", "g_det", "g_ari", "g_gb"])
        self.assertEqual([game["roof"] for game in pulled["games"]], [fw.OUTDOORS, fw.DOME, fw.RETRACTABLE, fw.OUTDOORS])
        self.assertEqual([game["kickoff_utc"] for game in pulled["games"]],
                         ["2026-12-13T18:00+00:00", "2026-12-13T18:00+00:00", "2026-12-13T21:25+00:00", "2026-12-14T01:20+00:00"])
        self.assertEqual([None if game["forecast"] is None else game["forecast"]["temp_f"] for game in pulled["games"]],
                         [58, None, None, 65])  # 18:00 is hour 18 of the forecast and 01:20 is hour 25
        self.assertEqual((pulled["problem"], pulled["source"], pulled["window_hours"]), (None, "Open-Meteo", 60))
        self.assertEqual(pulled["pulled_utc"], "2026-12-12T12:00:00+00:00")
        url, places, first, last = ask.call_args.args
        self.assertEqual(url, fw.FORECAST_URL)
        self.assertEqual(places, [fw.STADIUMS["BOS00"][1:], fw.STADIUMS["GNB00"][1:]])  # one call, the two open-air stadiums
        self.assertEqual((first, last), ("2026-12-13", "2026-12-14"))  # through the end of the last game

    def test_two_games_in_one_stadium_ask_for_it_once(self):
        double = pd.concat([SCHEDULE, pd.DataFrame([row("g_ne2", "NE", "BOS00", "outdoors", day="2026-12-14", time="20:15")])])
        pulled, ask = self.run_build(double, hours=96)
        self.assertEqual(ask.call_args.args[1], [fw.STADIUMS["BOS00"][1:], fw.STADIUMS["GNB00"][1:]])
        self.assertEqual({game["game_id"]: game["forecast"]["temp_f"] for game in pulled["games"] if game["forecast"]},
                         {"g_ne": 58, "g_gb": 65, "g_ne2": 65 + 24})

    def test_a_slate_with_no_open_air_game_asks_for_nothing(self):
        pulled, ask = self.run_build(SCHEDULE[SCHEDULE["game_id"].isin(["g_det", "g_ari"])])
        ask.assert_not_called()
        self.assertEqual([game["forecast"] for game in pulled["games"]], [None, None])
        self.assertIsNone(pulled["problem"])
        empty, ask = self.run_build(hours=0.01)
        ask.assert_not_called()
        self.assertEqual(empty["games"], [])

    def test_a_service_that_cannot_be_reached_leaves_the_games_without_a_forecast_and_says_why(self):
        pulled, _ = self.run_build(side_effect=fw.WeatherError("HTTP 429: Daily API request limit exceeded"))
        self.assertEqual(pulled["problem"], "HTTP 429: Daily API request limit exceeded")
        self.assertEqual(len(pulled["games"]), 4)
        self.assertTrue(all(game["forecast"] is None for game in pulled["games"]))

    def test_a_forecast_that_stops_before_kickoff_says_so_for_that_game(self):
        pulled, _ = self.run_build(return_value=[hourly("2026-12-13T00:00", [(40.0, 8.0, 12.0, 5, 0.0, 0.0, 0.0, 0.0)] * 20)] * 2)
        by_id = {game["game_id"]: game for game in pulled["games"]}
        self.assertEqual(by_id["g_ne"]["forecast"]["temp_f"], 40)
        self.assertIsNone(by_id["g_gb"]["forecast"])
        self.assertEqual(by_id["g_gb"]["note"], "the forecast has no numbers for the kickoff hour")

    def test_a_neutral_site_is_listed_with_the_reason_it_has_no_forecast(self):
        abroad = pd.DataFrame([row("g_lon", "JAX", "JAX00", "outdoors", location="Neutral")])
        pulled, ask = self.run_build(abroad)
        ask.assert_not_called()
        self.assertEqual((pulled["games"][0]["roof"], pulled["games"][0]["note"]), (fw.NOT_KNOWN, "neutral site"))


class BoardSideTests(unittest.TestCase):
    """fetch_weather.for_game(): what board.py puts on a game from the schedule row and the pulled file."""

    FORECAST = {"temp_f": 28, "wind_mph": 18, "gust_mph": 31, "wind_avg_mph": 17, "precip_chance": 70, "precip_in": 0.1, "snow_in": 1.2,
                "precip": "snow"}
    OPEN, KICKOFF = row("g_ne", "NE", "BOS00", "outdoors"), "2026-12-13T18:00+00:00"

    def pulled(self, minutes_ago: float = 5, **changes) -> dict:
        game = {"game_id": "g_ne", "game": "AAA@NE", "kickoff_utc": self.KICKOFF, "stadium": "NE Park", "stadium_id": "BOS00",
                "roof": fw.OUTDOORS, "note": None, "forecast": dict(self.FORECAST), **changes}
        return {"pulled_utc": (NOW - timedelta(minutes=minutes_ago)).isoformat(timespec="seconds"), "source": "Open-Meteo",
                "window_hours": 60, "problem": None, "games": [game]}

    def test_an_open_air_game_carries_the_forecast_its_words_and_its_flag(self):
        found = fw.for_game(self.pulled(), self.OPEN, self.KICKOFF, NOW)
        self.assertEqual({key: found[key] for key in self.FORECAST}, self.FORECAST)
        self.assertEqual((found["roof"], found["line"], found["flag"], found["note"]),
                         (fw.OUTDOORS, "28°F · wind 18 mph (gusts 31) · snow 70%, 1.2 in", "wind above 15 mph, snow likely", None))
        self.assertEqual(found["pulled_utc"], "2026-12-12T11:55:00+00:00")
        calm = fw.for_game(self.pulled(forecast={**self.FORECAST, "wind_mph": 9, "gust_mph": 12, "precip_chance": 10}), self.OPEN, self.KICKOFF, NOW)
        self.assertEqual((calm["line"], calm["flag"]), ("28°F · wind 9 mph · snow 10%, 1.2 in", None))

    def test_a_kickoff_given_to_the_minute_or_with_seconds_still_matches_its_hour(self):
        for kickoff in ("2026-12-13T18:00:00+00:00", "2026-12-13T18:25+00:00", "2026-12-13T11:05-07:00"):
            with self.subTest(kickoff=kickoff):
                self.assertEqual(fw.for_game(self.pulled(), self.OPEN, kickoff, NOW)["temp_f"], 28)

    def test_a_roof_needs_no_forecast_and_a_retractable_one_says_so(self):
        every = set(fw.for_game(self.pulled(), self.OPEN, self.KICKOFF, NOW))
        for stadium, home, listed, line in (("DET00", "DET", "dome", None), ("PHO00", "ARI", "", "retractable roof")):
            found = fw.for_game(self.pulled(), row("g_ne", home, stadium, listed), self.KICKOFF, NOW)
            self.assertEqual(set(found), every)  # the same keys whatever the roof, so the site and the log can rely on them
            self.assertEqual((found["line"], found["flag"], found["temp_f"], found["wind_mph"], found["note"]), (line, None, None, None, None))
        abroad = fw.for_game(self.pulled(), row("g_ne", "JAX", "JAX00", "outdoors", location="Neutral"), self.KICKOFF, NOW)
        self.assertEqual((abroad["roof"], abroad["line"], abroad["flag"], abroad["note"]), (fw.NOT_KNOWN, None, None, "neutral site"))

    def test_an_open_air_game_without_a_usable_forecast_has_no_numbers_and_says_why(self):
        cases = {
            "no file": (None, "no forecast was pulled for this game"),
            "another game": ({**self.pulled(), "games": []}, "no forecast was pulled for this game"),
            "service down": ({**self.pulled(forecast=None), "problem": "HTTP 429: too many"}, "no forecast: HTTP 429: too many"),
            "no numbers": (self.pulled(forecast=None, note="the forecast has no numbers for the kickoff hour"),
                           "the forecast has no numbers for the kickoff hour"),
            "old": (self.pulled(minutes_ago=4 * 60), "the forecast on file was pulled 4 hours ago"),
            "from the future": (self.pulled(minutes_ago=-90), "the forecast on file was pulled -2 hours ago"),
            "moved": (self.pulled(kickoff_utc="2026-12-13T21:25+00:00"), "the forecast on file is for another kickoff time"),
            "broken": ({"games": [{"game_id": "g_ne"}]}, "no forecast was pulled for this game"),
        }
        for name, (pulled, why) in cases.items():
            with self.subTest(case=name):
                found = fw.for_game(pulled, self.OPEN, self.KICKOFF, NOW)
                self.assertEqual((found["roof"], found["line"], found["flag"], found["temp_f"], found["pulled_utc"]),
                                 (fw.OUTDOORS, None, None, None, None))
                self.assertEqual(found["note"], why)


class WorkflowTests(unittest.TestCase):
    def test_every_board_run_pulls_the_forecast_after_the_schedule_and_before_the_board(self):
        text = (WORKFLOWS / "run.yml").read_text(encoding="utf-8")
        places = [text.index(f"- name: {name}") for name in ("Fetch nflverse data", "Fetch the weather forecast", "Build the board")]
        self.assertEqual(places, sorted(places))  # the schedule says where each game is played; the board reads the forecast
        step = text.split("- name: Fetch the weather forecast")[1].split("\n      - ")[0]
        self.assertIn("continue-on-error: true", step)  # a forecast that cannot be pulled never stops a board
        self.assertIn('run: python src/fetch_weather.py --hours "$HOURS"', step)  # the same window as the board
        self.assertNotIn("secrets.", step)  # the service takes no key
        self.assertEqual(text.count("fetch_weather.py"), 1)

    def test_the_pregame_check_pulls_nothing_itself(self):
        self.assertNotIn("weather", (WORKFLOWS / "pregame.yml").read_text(encoding="utf-8").lower())  # it only starts a board run


if __name__ == "__main__":
    unittest.main()
