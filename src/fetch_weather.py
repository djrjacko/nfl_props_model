"""The weather forecast for each game's kickoff, from Open-Meteo.

    python src/fetch_weather.py              # games kicking off in the next 36 hours
    python src/fetch_weather.py --hours 60   # what the automatic runs use

Weather is shown and logged, and nothing more: no price, probability or tier on the board reads it.

For every game in the window that is played in an open-air stadium, this asks Open-Meteo (https://open-meteo.com,
free, no key and no sign-up) for the hourly forecast at the stadium and keeps these numbers for the game:

    temp_f         air temperature at kickoff, in Fahrenheit
    wind_mph       wind speed at kickoff, in miles an hour: the steady wind 10 metres above the ground, not the gusts
    gust_mph       the strongest gust forecast during the game
    wind_avg_mph   the steady wind averaged over the game
    precip_chance  the chance of rain or snow during the game, in percent: the highest of the game's hours
    precip_in      rain and melted snow forecast during the game, in inches of water
    snow_in        snow forecast during the game, in inches of snow
    precip         "rain", "snow" or "rain or snow": which of them that chance is of

"At kickoff" is the hour kickoff falls in. Open-Meteo forecasts by the hour, so a 4:25 kickoff reads the 4:00 numbers.
"During the game" is the four hours from the start of that hour, which holds every game from kickoff to the end.

A game is flagged for wind when the wind at kickoff is above 15 mph, or when the strongest gust forecast during the
game is 35 mph or more. The gusts count because the forecast's steady wind reads lower than the wind a stadium
records: over the 2022 to 2025 seasons the gamebooks had wind above 15 mph in 45 open-air games and the forecast's
steady wind was above 15 in 16 of them. 35 mph is the gust level at which the flag matched those games best
(backtest_weather.py finds it and prints the level this file should hold). A lower steady line with no gusts in it,
14 mph or more, matches the gamebooks' wind better still, and the card held it for part of 2026-12-09. It was taken
off again because the games that line marks did not show the drop in receiving yards that this rule's games show
(README, "The weather").

A game is flagged for rain or snow when it is likely: a chance of 50% or more in one of the game's hours. Open-Meteo
counts an hour as wet from 0.1 mm of rain (0.004 inches), so "likely" says that some rain is expected, not how much;
the amount is beside it. A rain flag by the amount instead, at least 0.01 inches of water forecast over the game, was
set against this one on the 2024 to 2026 seasons, with the model's projections for a player as the measure. Neither
rule's games showed a firm miss, so the flag stays by the chance (backtest_weather.py prints the comparison and names
the rule this file should hold; README, "The rain flag: by the chance or by the amount").

Only open-air stadiums get a forecast. A fixed roof needs none. A retractable roof (Arizona, Atlanta, Dallas, Houston
and Indianapolis) is opened or closed on game day and nothing here knows which, so those games say "retractable
roof" and are never flagged. A game at a neutral site, or in a stadium that is not in STADIUMS below, gets no
forecast either: add the stadium to the table to give it one.

The result goes to data/weather/forecast.json, which board.py reads. If Open-Meteo cannot be reached, the file says
so and the board is built without weather: this script never stops a run.

Open-Meteo's terms (read on 2026-12-08): the free service is for non-commercial use, under 10,000 calls a day (a run
here makes one), and its data is licensed CC BY 4.0, which asks for a credit and a link wherever the data is shown.
The site's Games tab, board.txt and the README carry that credit.

Every field name and unit below was read from Open-Meteo's live replies and its documentation on 2026-12-08.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

import fetch_nflverse as nfl
from common import ROOT, az, utc_now

WEATHER_DIR = ROOT / "data" / "weather"
FORECAST_FILE = WEATHER_DIR / "forecast.json"
DEFAULT_HOURS = 36.0
SOURCE = "Open-Meteo"
CREDIT = "Weather data by Open-Meteo.com"  # the wording its licence page asks for, beside a link to the address below
CREDIT_LINK = "https://open-meteo.com/"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# The same fields for days gone by: Open-Meteo's archive of its own forecasts, from 2022 on. backtest_weather.py uses it.
HISTORY_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

WINDY_MPH = 15  # a game is flagged when the wind at kickoff is above this
# or when the strongest gust forecast during the game is this or more. It is the level at which the flag matched the
# gamebooks' "wind above 15 mph" best over the 2022 to 2025 seasons; backtest_weather.py prints the level to hold here.
GUST_FLAG_MPH = 35
LIKELY_CHANCE = 50  # and when the chance of rain or snow in one of its hours is this or more
GUSTS_SHOWN = 20  # the card names the gusts from this speed up
GAME_HOURS = 4  # the hours from the start of the kickoff hour that count as "during the game"
FRESH_HOURS = 3.0  # board.py leaves out a forecast pulled longer ago than this

# What is asked for, and the unit each must come back in. Open-Meteo's documentation gives temperature and wind
# speed as the value at the hour, and the other five as the hour before it: the gust is that hour's strongest, the
# three amounts are its total, and the chance is the chance of more than 0.1 mm in it.
UNITS = {"temperature_2m": "°F", "wind_speed_10m": "mp/h", "wind_gusts_10m": "mp/h", "precipitation_probability": "%",
         "precipitation": "inch", "rain": "inch", "showers": "inch", "snowfall": "inch"}
ASKED_IN = {"temperature_unit": "fahrenheit", "wind_speed_unit": "mph", "precipitation_unit": "inch", "timeformat": "unixtime"}

OUTDOORS, DOME, RETRACTABLE, NOT_KNOWN = "outdoors", "dome", "retractable roof", "not known"
# What the schedule's own roof column may say for each kind of stadium. A stadium whose game says anything else
# (a team that has moved, say) is treated as not known instead of being given the wrong forecast.
SCHEDULE_ROOF = {OUTDOORS: {"outdoors"}, DOME: {"dome"}, RETRACTABLE: {"open", "closed"}}

# The schedule's stadium_id -> (roof, latitude, longitude). The ids and roofs are the 2026 schedule's, read on
# 2026-12-08. The coordinates are Wikipedia's for each stadium, read the same day and rounded to four places (about
# ten metres; the forecast's own grid is a few kilometres wide). Buffalo's are the stadium that opened in 2026.
STADIUMS: dict[str, tuple[str, float | None, float | None]] = {
    "BAL00": (OUTDOORS, 39.2781, -76.6228),  # M&T Bank Stadium, Baltimore
    "BOS00": (OUTDOORS, 42.0910, -71.2640),  # Gillette Stadium, New England
    "BUF00": (OUTDOORS, 42.7731, -78.7922),  # Highmark Stadium, Buffalo
    "CAR00": (OUTDOORS, 35.2258, -80.8528),  # Bank of America Stadium, Carolina
    "CHI98": (OUTDOORS, 41.8623, -87.6167),  # Soldier Field, Chicago
    "CIN00": (OUTDOORS, 39.0950, -84.5160),  # Paycor Stadium, Cincinnati
    "CLE00": (OUTDOORS, 41.5061, -81.6994),  # Huntington Bank Field, Cleveland
    "DEN00": (OUTDOORS, 39.7439, -105.0200),  # Empower Field at Mile High, Denver
    "GNB00": (OUTDOORS, 44.5014, -88.0622),  # Lambeau Field, Green Bay
    "JAX00": (OUTDOORS, 30.3239, -81.6375),  # EverBank Stadium, Jacksonville
    "KAN00": (OUTDOORS, 39.0489, -94.4839),  # Arrowhead Stadium, Kansas City
    "MIA00": (OUTDOORS, 25.9581, -80.2389),  # Hard Rock Stadium, Miami (a canopy over the seats, none over the field)
    "NAS00": (OUTDOORS, 36.1664, -86.7714),  # Nissan Stadium, Tennessee
    "NYC01": (OUTDOORS, 40.8136, -74.0744),  # MetLife Stadium, the Giants and the Jets
    "PHI00": (OUTDOORS, 39.9008, -75.1675),  # Lincoln Financial Field, Philadelphia
    "PIT00": (OUTDOORS, 40.4467, -80.0158),  # Acrisure Stadium, Pittsburgh
    "SEA00": (OUTDOORS, 47.5952, -122.3316),  # Lumen Field, Seattle
    "SFO01": (OUTDOORS, 37.4030, -121.9700),  # Levi's Stadium, San Francisco
    "TAM00": (OUTDOORS, 27.9758, -82.5033),  # Raymond James Stadium, Tampa Bay
    "WAS00": (OUTDOORS, 38.9078, -76.8644),  # Northwest Stadium, Washington
    "ATL97": (RETRACTABLE, None, None),  # Mercedes-Benz Stadium, Atlanta
    "DAL00": (RETRACTABLE, None, None),  # AT&T Stadium, Dallas
    "HOU00": (RETRACTABLE, None, None),  # NRG Stadium, Houston (the schedule still calls it Reliant Stadium)
    "IND00": (RETRACTABLE, None, None),  # Lucas Oil Stadium, Indianapolis
    "PHO00": (RETRACTABLE, None, None),  # State Farm Stadium, Arizona
    "DET00": (DOME, None, None),  # Ford Field, Detroit
    "LAX01": (DOME, None, None),  # SoFi Stadium, the Rams and the Chargers
    "MIN01": (DOME, None, None),  # U.S. Bank Stadium, Minnesota
    "NOR00": (DOME, None, None),  # Caesars Superdome, New Orleans
    "VEG00": (DOME, None, None),  # Allegiant Stadium, Las Vegas
}


class WeatherError(RuntimeError):
    """Open-Meteo could not be reached, refused the call, or answered in a shape this script does not know."""


# ------------------------------------------------------------------ the venue


def _text(value) -> str:
    return "" if value is None or (not isinstance(value, str) and pd.isna(value)) else str(value).strip()


def venue(row: dict | None) -> tuple[str, str | None]:
    """(roof, why not) for one row of the schedule: the roof is OUTDOORS, DOME, RETRACTABLE or NOT_KNOWN, and the
    second value says why when it is not known. Only a home game in a stadium in STADIUMS is known."""
    if not row:
        return NOT_KNOWN, "the game is not in the schedule"
    place = _text(row.get("location"))
    if place != "Home":
        return NOT_KNOWN, "neutral site" if place else "the schedule does not say where the game is played"
    stadium = STADIUMS.get(_text(row.get("stadium_id")))
    if stadium is None:
        return NOT_KNOWN, "the stadium is not in the table"
    listed = _text(row.get("roof"))
    if listed and listed not in SCHEDULE_ROOF[stadium[0]]:
        return NOT_KNOWN, f"the schedule says \"{listed}\" for a stadium the table has as {stadium[0]}"
    return stadium[0], None


# --------------------------------------------------------------- the forecast


def whole(value: float) -> int:
    """Rounded to a whole number with halves going up (Python's own round() sends a half to the even number)."""
    return int(math.floor(value + 0.5))


def ask(url: str, places: list[tuple[float, float]], first_day: str, last_day: str, tries: int = 2) -> list[dict[int, dict]]:
    """The hourly numbers for each (latitude, longitude), in the order asked, for the UTC days first_day to last_day
    ("YYYY-MM-DD"). Each is {the hour, in seconds since 1970 UTC: {field: value}}. One call for every place.
    WeatherError when the service cannot be reached, refuses, or answers in another unit or shape."""
    params = {"latitude": ",".join(f"{lat:.4f}" for lat, _ in places), "longitude": ",".join(f"{lon:.4f}" for _, lon in places),
              "hourly": ",".join(UNITS), "start_date": first_day, "end_date": last_day, **ASKED_IN}
    problem = "no reply"
    for attempt in range(1, tries + 1):
        try:
            reply = requests.get(url, params=params, timeout=30)
            body = reply.json()
            if reply.status_code == 200:
                return _read(body, len(places))
            reason = body.get("reason") if isinstance(body, dict) else None
            problem = f"HTTP {reply.status_code}" + (f": {str(reason)[:200]}" if reason else "")
            if reply.status_code < 500 and reply.status_code != 429:
                break  # the call itself was refused, and asking again would not change that
        except (requests.RequestException, ValueError) as error:
            problem = f"{type(error).__name__}: {str(error)[:200]}"
        if attempt < tries:
            time.sleep(3 * attempt)
    raise WeatherError(problem)


def _read(body, count: int) -> list[dict[int, dict]]:
    """Open-Meteo's reply as one {hour: {field: value}} per place. One place comes back as an object, several as a
    list in the order they were asked for."""
    replies = body if isinstance(body, list) else [body]
    if len(replies) != count or not all(isinstance(place, dict) and isinstance(place.get("hourly"), dict) for place in replies):
        raise WeatherError(f"asked for {count} places and the reply does not hold {count} hourly forecasts")
    out = []
    for place in replies:
        units, hourly = place.get("hourly_units") or {}, place["hourly"]
        wrong = [f"{field} in {units.get(field)!r}" for field, unit in {**UNITS, "time": "unixtime"}.items() if units.get(field) != unit]
        if wrong:
            raise WeatherError("the reply is not in the units asked for: " + ", ".join(wrong))
        if any(len(hourly.get(field) or []) != len(hourly["time"]) for field in UNITS):
            raise WeatherError("the reply's fields are not all the same length")
        out.append({int(hour): {field: hourly[field][spot] for field in UNITS} for spot, hour in enumerate(hourly["time"])})
    return out


def at_kickoff(hourly: dict[int, dict], kickoff: datetime) -> dict | None:
    """One game's numbers from a stadium's hourly forecast (see the top of this file for each), or None when the
    forecast has no temperature or wind for the kickoff hour. A number whose hours are not all there is None."""
    first = int(kickoff.timestamp()) // 3600 * 3600

    def values(field: str, hours) -> list[float] | None:
        found = [hourly.get(first + 3600 * hour, {}).get(field) for hour in hours]
        return None if any(value is None for value in found) else [float(value) for value in found]

    temp, wind = values("temperature_2m", [0]), values("wind_speed_10m", [0])
    if temp is None or wind is None:
        return None
    after = range(1, GAME_HOURS + 1)  # a gust, an amount or a chance given at an hour is the hour before it
    winds, gusts = values("wind_speed_10m", range(GAME_HOURS)), values("wind_gusts_10m", after)
    chance, water, snow = values("precipitation_probability", after), values("precipitation", after), values("snowfall", after)
    rain, showers = values("rain", after), values("showers", after)
    snow_in = None if snow is None else round(sum(snow), 1)
    liquid = round(sum(rain or []) + sum(showers or []), 2)
    if snow_in and liquid:
        precip = "rain or snow"
    elif snow_in:
        precip = "snow"
    elif liquid:
        precip = "rain"
    else:  # nothing in the forecast amounts, so the temperature decides which word the chance carries
        precip = "snow" if temp[0] <= 32 else "rain"
    return {"temp_f": whole(temp[0]), "wind_mph": whole(wind[0]), "gust_mph": None if gusts is None else whole(max(gusts)),
            "wind_avg_mph": None if winds is None else whole(sum(winds) / len(winds)),
            "precip_chance": None if chance is None else whole(max(chance)),
            "precip_in": None if water is None else round(sum(water), 2), "snow_in": snow_in, "precip": precip}


def wind_flag(forecast: dict) -> str | None:
    """Why a game's card is flagged for wind, or None: the wind at kickoff is above WINDY_MPH, or failing that the
    strongest gust during the game is GUST_FLAG_MPH or more."""
    if forecast["wind_mph"] > WINDY_MPH:
        return f"wind above {WINDY_MPH} mph"
    gust = forecast.get("gust_mph")
    if gust is not None and gust >= GUST_FLAG_MPH:
        return f"gusts of {GUST_FLAG_MPH} mph or more"
    return None


def wet_flag(forecast: dict) -> str | None:
    """Why a game's card is flagged for rain or snow, or None: the chance in one of its hours is LIKELY_CHANCE or more."""
    if forecast["precip_chance"] is not None and forecast["precip_chance"] >= LIKELY_CHANCE:
        return f"{forecast['precip']} likely"
    return None


def flags(forecast: dict) -> list[str]:
    """Why a game's card is flagged: for wind (wind_flag), for rain or snow (wet_flag), or both."""
    return [flag for flag in (wind_flag(forecast), wet_flag(forecast)) if flag]


def describe(forecast: dict, between: str = " · ", degrees: str = "°F") -> str:
    """A forecast in words: '37°F · wind 18 mph (gusts 31) · snow 70%, 1.2 in'. The amount is inches of snow when
    the word is snow and inches of water otherwise, and is left out when the forecast has none."""
    gust = forecast["gust_mph"]
    parts = [f"{forecast['temp_f']}{degrees}",
             f"wind {forecast['wind_mph']} mph" + (f" (gusts {gust})" if gust is not None and gust >= GUSTS_SHOWN else "")]
    if forecast["precip_chance"] is not None:
        amount = forecast["snow_in"] if forecast["precip"] == "snow" else forecast["precip_in"]
        parts.append(f"{forecast['precip']} {forecast['precip_chance']}%" + (f", {amount:g} in" if amount else ""))
    return between.join(parts)


# -------------------------------------------------------------------- one run


def upcoming(games: pd.DataFrame, now: datetime, hours: float) -> list[dict]:
    """The schedule's rows for the games kicking off after `now` and within `hours`, earliest first, each with its
    kickoff as a UTC datetime under "kick"."""
    kicks = nfl.kickoff_arizona(games).dt.tz_convert("UTC")
    window = games.assign(kick=kicks)[(kicks > now) & (kicks <= now + timedelta(hours=hours))].sort_values("kick", kind="stable")
    return [{**row, "kick": row["kick"].to_pydatetime()} for row in window.to_dict("records")]


def build(hours: float, now: datetime | None = None) -> dict:
    """What forecast.json holds: every game in the window with its roof, and a forecast for the open-air ones."""
    now = now or utc_now()
    out = {"pulled_utc": now.isoformat(timespec="seconds"), "source": SOURCE, "window_hours": hours, "problem": None, "games": []}
    for row in upcoming(nfl.load("schedules"), now, hours):
        roof, why = venue(row)
        out["games"].append({"game_id": row["game_id"], "game": f"{row['away_team']}@{row['home_team']}",
                             "kickoff_utc": row["kick"].isoformat(timespec="minutes"), "stadium": _text(row.get("stadium")) or None,
                             "stadium_id": _text(row.get("stadium_id")) or None, "roof": roof, "note": why, "forecast": None})
    outside = [game for game in out["games"] if game["roof"] == OUTDOORS]
    if not outside:
        return out
    kicks = [datetime.fromisoformat(game["kickoff_utc"]) for game in outside]
    days = min(kicks).strftime("%Y-%m-%d"), (max(kicks) + timedelta(hours=GAME_HOURS + 1)).strftime("%Y-%m-%d")
    stadiums = sorted({game["stadium_id"] for game in outside})
    try:
        hourly = dict(zip(stadiums, ask(FORECAST_URL, [STADIUMS[key][1:] for key in stadiums], *days)))
    except WeatherError as error:
        out["problem"] = str(error)
        return out
    for game, kick in zip(outside, kicks):
        game["forecast"] = at_kickoff(hourly[game["stadium_id"]], kick)
        if game["forecast"] is None:
            game["note"] = "the forecast has no numbers for the kickoff hour"
    return out


def load() -> dict | None:
    """forecast.json as this script last wrote it, or None when it is not there or cannot be read."""
    try:
        return json.loads(FORECAST_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def for_game(pulled: dict | None, row: dict | None, kickoff_utc: str, now: datetime) -> dict:
    """What the board carries for one game: its roof, the forecast's numbers when there is one, the words the
    game card shows ("line") and why the card is flagged ("flag", None when it is not).

    The roof comes from the schedule row. The forecast comes from `pulled` (load()), and only when it was pulled
    in the last FRESH_HOURS for this game and for the hour this kickoff falls in.
    """
    roof, why = venue(row)
    out = {"roof": roof, "line": RETRACTABLE if roof == RETRACTABLE else None, "flag": None, "pulled_utc": None,
           **dict.fromkeys(("temp_f", "wind_mph", "gust_mph", "wind_avg_mph", "precip_chance", "precip_in", "snow_in", "precip")),
           "note": why}
    if roof != OUTDOORS:
        return out

    def hour(text: str) -> int:
        return int(datetime.fromisoformat(text).timestamp()) // 3600

    try:
        entry = next(game for game in pulled["games"] if game["game_id"] == row["game_id"])
        forecast, age = entry["forecast"], (now - datetime.fromisoformat(pulled["pulled_utc"])).total_seconds() / 3600
        if pulled.get("problem"):
            out["note"] = f"no forecast: {pulled['problem']}"
        elif forecast is None:
            out["note"] = entry.get("note") or "no forecast"
        elif not 0 <= age <= FRESH_HOURS:
            out["note"] = f"the forecast on file was pulled {age:.0f} hours ago"
        elif hour(entry["kickoff_utc"]) != hour(kickoff_utc):
            out["note"] = "the forecast on file is for another kickoff time"
        else:
            out.update(forecast, line=describe(forecast), flag=", ".join(flags(forecast)) or None, pulled_utc=pulled["pulled_utc"])
    except (StopIteration, KeyError, TypeError, ValueError):
        out["note"] = "no forecast was pulled for this game"
    return out


def report(pulled: dict) -> None:
    print(f"WEATHER | {SOURCE} forecast for each kickoff, pulled {az(datetime.fromisoformat(pulled['pulled_utc']))} | "
          f"games kicking off in the next {pulled['window_hours']:g} hours: {len(pulled['games'])}")
    for game in pulled["games"]:
        forecast = game["forecast"]
        said = describe(forecast, ", ", "F") if forecast else game["roof"] if game["roof"] in (DOME, RETRACTABLE) else "no forecast"
        marks = "".join(f"  [{flag}]" for flag in (flags(forecast) if forecast else []))
        why = f"  ({game['note']})" if game["note"] else ""
        print(f"  {game['game']:<9}{az(datetime.fromisoformat(game['kickoff_utc'])):<25}{(game['stadium'] or '?'):<33}{said}{marks}{why}")
    if pulled["problem"]:
        print(f"::warning::The weather forecast could not be pulled, so this board shows none: {pulled['problem']}")
    print(f"saved to {FORECAST_FILE.relative_to(ROOT)}. {CREDIT} ({CREDIT_LINK})")


def main() -> int:
    parser = argparse.ArgumentParser(description="The weather forecast for each open-air game's kickoff, from Open-Meteo.")
    parser.add_argument("--hours", type=float, default=DEFAULT_HOURS, help="look-ahead window in hours (default 36)")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    pulled = build(args.hours)
    WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    FORECAST_FILE.write_text(json.dumps(pulled, indent=1), encoding="utf-8", newline="\n")
    report(pulled)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
