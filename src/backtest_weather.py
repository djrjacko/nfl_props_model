"""Back-test: did rain, snow or wind shift a team's run rate, pass attempts and receiving yards, and did the model's
projections for a player miss in that weather?

    python src/backtest_weather.py                      # every season on this machine; past weather is pulled once
    python src/backtest_weather.py --download           # first, once: the 2022 to 2025 play-by-play files, about 85 MB
    python src/backtest_weather.py --download players   # and those seasons' snap counts and weekly stats, about 4 MB
    python src/backtest_weather.py --refresh            # pull the past weather again

Nothing here changes pricing or any file the board reads. The weather is not used in pricing: this is the evidence
for deciding whether it should be. It also finds the gust level of the game card's wind flag (section 3) and sets
the two rules its rain flag could go by against each other (section 7).

The games. Every game played at a team's own stadium, regular season and playoffs, in this season and in each
earlier season from 2022 whose play-by-play file is on this machine (2022 is where the source's archive starts).
Games at neutral sites are left out. A game is "open air" when its stadium has no roof (fetch_weather.STADIUMS);
every other game, under a fixed roof or a retractable one whether it was open or shut, is "roofed" and counts as
having no weather.

The weather, measured three ways so that each can check the others:

  the gamebook     what the home team wrote down for the official gamebook before kickoff, which nflverse carries
                   in its play-by-play file as one line of text: a description, the temperature and the wind. It is
                   what was seen at the stadium, so it is the measure of what the weather was.
  the source       Open-Meteo's archive of its own forecasts, the same service and the same fields the board's game
                   cards use, read with the same code (fetch_weather.at_kickoff): wind and temperature for the hour
                   kickoff fell in, gusts and rain or snow for the four hours from it.
  the card's flag  what the game card would have been flagged for, by the card's own rules (fetch_weather.flags).
                   The archive holds the chance of rain or snow from the 2024 season on, so the rain and snow flags
                   can only be checked from there; the wind flag needs no chance and is checked on every season.

Which games count as what:

  rain   gamebook: its description names rain, drizzle or showers, and no snow. A line that only expects it
         ("chance of rain", "rain possible") does not count, and neither does a gamebook with no description.
         source: at least 0.01 inches of water during the game and no snow.
         flag: the card's own rain rule (fetch_weather.wet_flag). Section 7 says which of two it is.
  snow   gamebook: its description names snow, flurries, sleet or a wintry mix.
         source: at least 0.1 inches of snow during the game.
         flag: the chance reached 50% and the forecast's amounts were snow, or rain and snow.
  wind   gamebook: its wind was above 15 mph.
         flag: the source's wind at kickoff was above 15 mph, or its strongest gust during the game was at or above
         fetch_weather.GUST_FLAG_MPH. There is no separate "source" row for wind: the flag is the source's wind.

What is measured, for each team in each game (so every game gives two rows), all from the play-by-play:

  run rate          rush attempts / (rush attempts + dropbacks), the model's own definition (model.build_tables)
  pass attempts     completions, incompletions and interceptions: the official count
  receiving yards   the team's receiving yards, laterals included, as the props are graded
  and, to help read those three: plays, and receiving yards per pass attempt

Two comparisons:

  1. Within each team. A straight-line fit with a level for every team in every season (its offence that year),
     for every opponent in every season (its defence that year), the point spread (game script), the week, whether
     the game was a playoff, whether it was roofed, and the weather. Rain, snow and wind go in together, so each is
     read with the other two held fixed. A weather term is a team's games in that weather against its own open-air
     games without it that season. This is the plain answer to "did the weather shift it".
  2. Against the model. What happened minus what the model projected from earlier games of the same season, weeks
     5 on, in a fit with each season's own average miss, roofed, and the same three kinds of weather. Each kind is
     set against two things: roofed games, and open-air games without it. A weather game is an open-air game, so
     the second comparison cannot be a roof's doing; the first shows whether the miss is also there against the
     games that have no weather at all. The gap between the two baselines, the roof itself, is printed with them.
     For a player (model.backtest) this needs the season's snap counts and weekly player stats, so it covers the
     seasons that have those files here, and a player counts only where the model's own back-test gives him a
     real role: receiving yards for receivers and tight ends projected for 3 or more targets, receptions for
     those and for running backs with 3 or more, rush attempts for running backs projected for 6 or more carries.
     For the team (model.project_team) it needs only the play-by-play. This is the answer that matters for
     pricing: it is the miss a weather term would remove.

How firm, two ways that have to agree:

  the interval  the 2.5th to 97.5th percentile of the shift over 2,000 resamplings of whole games, the way the other
                back-tests do it (both teams in a game share its weather, so they are drawn together)
  by luck       the open-air games of each season swap their weather at random 2,000 times; this is how often a
                swap shows a shift at least as big as the real one. Against roofed games the swaps are among every
                game of the season, roofed or not, each trading its roof and its weather with another

A shift is FIRM when the interval does not include zero and luck matches it less than 5% of the time, "leaning" when
only one of the two says so, and not firm otherwise. A group of fewer than 5 games is not measured at all.

The yardstick. Roofed games against open-air games with none of that weather. Neither has rain, snow or wind above
15 mph, so the shift between the two shows how big a shift can be without any of them. A roof also takes away the
light wind and the cold of an ordinary day, so it need not be exactly zero. It is printed beside every measure: a
weather shift no bigger than the yardstick is not evidence.

Three checks on the first comparison:

  season by season    the gamebook's rows with each season fitted on its own: a shift that is real should point the
                      same way in most of them
  within the stadium  the same fit with each stadium's own level taken out as well, so a team's games at one stadium
                      are compared with and without the weather: a shift that belongs to the place and not to the
                      weather would go away
  the wind flag       the games the card's wind flag marks, in two halves each way: the ones the gamebook also had
                      above 15 mph against the ones it did not, and the ones the source's steady wind marks
                      against the ones the gusts add. A flag worth having shows the shift in what it adds as well.
                      Beside it, the same for the steady line the card held for part of 2026-12-09, which had no
                      gusts in it: the source's wind at kickoff of 14 mph or more

The gust level. The source's steady wind reads lower than the wind the gamebook records, so the card's wind flag
also fires on gusts. The level is found on the seasons before this one and checked on this one: for every level from
20 to 45 mph, the flag (wind at kickoff above 15 mph, or a gust at or above the level) is compared with the
gamebook's wind above 15 mph, and the level with the best match wins, the lowest of equals. The match is twice the
games both mark, divided by the games the flag marks plus the games the gamebook marks: 1 when they mark the same
games, 0 when they share none. fetch_weather.GUST_FLAG_MPH should hold the level this prints. A steady line with no
gusts in it (the source's wind at kickoff at or above a level from 10 to 20 mph) is scored the same way beside it.
It matches the gamebook better than the gust rule does, and the third check is why the card does not hold it: a
better match with the gamebook's wind is not a bigger shift in what teams did.

The rain flag's rule. The card can be flagged for rain two ways:

  by the chance  the chance of rain or snow reached 50% in one of the game's hours, and the forecast's amounts were
                 rain
  by the amount  the forecast had at least 0.01 inches of water over the game, and under 0.1 inches of snow (the
                 "source" rows above)

Both are read on the seasons whose archive holds the chance, so on the same games. Each is set against the model's
projections for a player (receiving yards, receptions, rush attempts), fitted with the card's snow flag and wind
flag, against roofed games and against open-air games without it. Beside them: the gamebook's own rain on those
seasons, the games split three ways (both rules mark it, the amount alone, the chance alone), how well each rule
matches the gamebook's rain, and the amount rule on the seasons that have no chance on file. How the two are
compared was written here before the numbers were run: for each of the three a rule scores 2 when its shift is FIRM
against both baselines, 1 when it is at least leaning against both, and 0 otherwise, and it scores 0 when the shift
points the other way from the gamebook's rain on those seasons. A rule is firmer when it scores higher on at least
one of the three and lower on none. fetch_weather.wet_flag should go by the firmer rule; when neither is firmer, or
each is on a different one of the three, nothing here says to change it.

The files. This season's nflverse files are the ones every run fetches. An earlier season's are kept in
data/nflverse/past/, and the past weather in data/weather/ (one call per stadium per season); neither is committed.
The weather is Open-Meteo's data: Weather data by Open-Meteo.com, https://open-meteo.com/, licence CC BY 4.0.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from datetime import datetime, timedelta
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import requests

import fetch_nflverse as nfl
import fetch_weather
import model
from common import az, utc_now

RESAMPLES = 2000
MIN_GAMES = 5  # a group with fewer games than this is counted and not measured
LUCK = 0.05  # a shift that random swaps match less often than this counts as beating luck
WET_INCHES = 0.01  # the source's water over the game from which a game counts as rain
SNOW_INCHES = 0.1  # and its snow over the game from which a game counts as snow
RAIN_WORDS = ("rain", "drizzle", "shower")  # in the gamebook's description
SNOW_WORDS = ("snow", "flurr", "sleet", "wintry")
# a description that only expects rain or snow: "chance of rain", "threat of rain", "rain possible", "light rain forecasted"
EXPECTED = re.compile(r"(?:chance|threat) of|(?:rain|showers?|snow)\s+(?:is\s+)?(?:possible|forecast\w*|expected|likely)")
MISPRINT_MPH = 30  # a gamebook wind this high that is more than double the source's strongest gust is taken as a misprint
FIRST_WEEK = 5  # the model's own back-test projects from week 5 on (model.backtest)
BOOK_WINDY_MPH = 15  # a game was windy when the gamebook's wind was above this: what the card's wind flag is matched to
GUST_LEVELS = range(20, 46)  # the gust levels tried for the card's wind flag
WIND_LEVELS = range(10, 21)  # and the lines tried for a steady line with no gusts in it: the source's wind at or above each
TRIED_LINE_MPH = 14  # the steady line the card held for part of 2026-12-09, kept here to show why it was taken off

PAST_SEASONS = (2022, 2023, 2024, 2025)  # the earlier seasons the source's archive of forecasts covers
PAST_DIR = nfl.DATA_DIR / "past"  # their nflverse files, fetched once by --download; nothing else is kept there
PLAYS, PLAYER_FILES = ("pbp",), ("player_week", "snap_counts")
PLAY_COLUMNS = sorted({*model.PBP_COLUMNS, "complete_pass", "incomplete_pass", "interception", "receiving_yards",
                       "lateral_receiving_yards", "weather"})

WEATHER_GROUPS = ("book_rain", "book_snow", "book_windy", "src_rain", "src_snow", "windy", "flag_wind", "flag_rain", "flag_snow",
                  "chance_rain")
MEASURES = (("run_rate", "run rate", 100.0, "pts"), ("pass_att", "pass attempts", 1.0, ""), ("rec_yds", "receiving yards", 1.0, ""),
            ("plays", "plays", 1.0, ""), ("ypa", "rec yards per attempt", 1.0, ""))
MAIN = ("rec_yds", "run_rate", "pass_att")  # the three that were asked about; the other two help read them
RAIN_BOOK, RAIN_SOURCE, RAIN_FLAG = "rain: gamebook", "rain: source", "rain: the card's flag"
SNOW_BOOK, SNOW_SOURCE, SNOW_FLAG = "snow: gamebook", "snow: source", "snow: the card's flag"
WIND_BOOK, WIND_FLAG = "wind above 15 mph: gamebook", "wind: the card's flag"
BOOK_SLOPE, SOURCE_SLOPE = "each 5 mph of wind: gamebook", "each 5 mph of wind: source"
YARDSTICK = "yardstick: roofed, no weather"
ORDER = (RAIN_BOOK, RAIN_SOURCE, RAIN_FLAG, SNOW_BOOK, SNOW_SOURCE, SNOW_FLAG, WIND_BOOK, WIND_FLAG, YARDSTICK)  # a table's rows
KINDS = (("rain", (RAIN_BOOK, RAIN_SOURCE, RAIN_FLAG)), ("snow", (SNOW_BOOK, SNOW_SOURCE, SNOW_FLAG)), ("wind", (WIND_BOOK, None, WIND_FLAG)))
WIND_NUMBERS = ("book_wind_mph", "wind")  # terms that are a speed in mph, printed as the shift for each 5 mph


class Fit(NamedTuple):
    terms: tuple[str, ...]  # fitted together, with "roofed"
    names: tuple[str | None, ...]  # what each term's row is called in the tables; None for one that is not printed
    flags: bool = False  # True for a fit that needs the chance of rain or snow, which only some seasons have


FITS = (Fit(("book_rain", "book_snow", "book_windy"), (RAIN_BOOK, SNOW_BOOK, WIND_BOOK)),
        Fit(("src_rain", "src_snow", "flag_wind"), (RAIN_SOURCE, SNOW_SOURCE, WIND_FLAG)),
        Fit(("book_rain", "book_snow", "book_wind_mph"), (None, None, BOOK_SLOPE)),
        Fit(("src_rain", "src_snow", "wind"), (None, None, SOURCE_SLOPE)),
        Fit(("flag_rain", "flag_snow", "flag_wind"), (RAIN_FLAG, SNOW_FLAG, None), True))
TEAM_LEVELS, TEAM_NUMBERS = ("team_season", "opp_season"), ("fav", "week", "post")  # what the fit within teams holds fixed
MODEL_LEVELS, MODEL_NUMBERS = ("season",), ("post",)  # and the fit of the model's misses
MODEL_MISSES = (("miss_rec_yds", "receiving yards, a player", 1.0, "", "players"), ("miss_rec", "receptions, a player", 1.0, "", "players"),
                ("miss_rush_att", "rush attempts, a player", 1.0, "", "players"),
                ("miss_run_rate", "team run rate", 100.0, "pts", "teams"), ("miss_dropbacks", "team dropbacks", 1.0, "", "teams"))
# who each player miss is measured on: the stat, the positions, and the projected role with its floor in model.MIN_ROLE.
# They are the groups the model's own back-test reads its projections on (model.print_backtest).
PLAYER_ROLES = (("miss_rec_yds", "rec_yds", ("WR", "TE"), "raw_targets", "targets"),
                ("miss_rec", "rec", ("RB", "WR", "TE"), "raw_targets", "targets"),
                ("miss_rush_att", "rush_att", ("RB",), "raw_rush_att", "carries"))
# the third check: the card's wind flag in two halves each way, and the steady line it was tried against, whole and
# in halves each way. Each group of (term, the row's name) is fitted together, with the source's rain and snow
FLAG_CHECKS = ((("flag_book", f"flag up, gamebook above {BOOK_WINDY_MPH} too"), ("flag_alone", f"flag up, gamebook {BOOK_WINDY_MPH} or less")),
               (("flag_high", f"flag up, source above {BOOK_WINDY_MPH}"), ("flag_low", "flag up, by its gusts alone")),
               (("line_rule", f"{TRIED_LINE_MPH} mph line: all it marks"),),
               (("line_book", f"{TRIED_LINE_MPH} mph line, gamebook above {BOOK_WINDY_MPH}"),
                ("line_alone", f"{TRIED_LINE_MPH} mph line, gamebook {BOOK_WINDY_MPH} or less")),
               (("line_high", f"{TRIED_LINE_MPH} mph line, source above {BOOK_WINDY_MPH}"),
                ("line_low", f"{TRIED_LINE_MPH} mph line, source {BOOK_WINDY_MPH} or less")))
# The two rules the card's rain flag could go by (section 7): the game's column for each, and what its row is called.
# The gamebook's rain on the same seasons is printed first, and the games split three ways after them.
RAIN_CHANCE, RAIN_AMOUNT = "rain by the chance", "rain by the amount"
RAIN_BOTH, AMOUNT_ALONE, CHANCE_ALONE = "both rules mark it", "the amount alone marks it", "the chance alone marks it"
RAIN_RULES = (("chance", "chance_rain", RAIN_CHANCE), ("amount", "src_rain", RAIN_AMOUNT))
RAIN_ROWS = (RAIN_BOOK, RAIN_CHANCE, RAIN_AMOUNT, RAIN_BOTH, AMOUNT_ALONE, CHANCE_ALONE)
# each rule is fitted with the card's snow flag and wind flag, so that the rain rule is all that differs between them
RAIN_FITS = (Fit(("book_rain", "book_snow", "book_windy"), (RAIN_BOOK, None, None)),
             Fit(("chance_rain", "flag_snow", "flag_wind"), (RAIN_CHANCE, None, None)),
             Fit(("src_rain", "flag_snow", "flag_wind"), (RAIN_AMOUNT, None, None)),
             Fit(("rain_both", "rain_amount", "rain_chance", "flag_snow", "flag_wind"), (RAIN_BOTH, AMOUNT_ALONE, CHANCE_ALONE, None, None)))
EARLIER_FIT = Fit(("src_rain", "src_snow", "flag_wind"), (RAIN_AMOUNT, None, None))  # the seasons with no chance on file
SCORES = {2: "FIRM against both", 1: "leaning or better against both", 0: "neither"}  # what a rule scores on one stat


class Found(NamedTuple):
    shift: float
    low: float  # the 2.5th percentile of the shift over resampled games
    high: float  # the 97.5th
    luck: float | None  # how often random swaps showed a shift at least this big; None when none were run
    games: int  # the games the shift is measured on


NOTHING = Found(float("nan"), float("nan"), float("nan"), None, 0)  # a row there is nothing to measure for


def vs_roofed(name: str) -> str:
    """What a term's or a row's shift is called when it is set against roofed games instead of open-air games
    without that weather."""
    return f"{name}, against roofed"


# ------------------------------------------------------------------- the files


def season_file(key: str, season: int, current: int) -> Path:
    """Where a season's nflverse file is kept: this season's with the files every run fetches, an earlier season's
    in a folder of its own."""
    return (nfl.DATA_DIR if season == current else PAST_DIR) / nfl.BY_KEY[key].file_for(season)


def seasons_here(current: int) -> list[int]:
    """The seasons that can be measured: each earlier one whose play-by-play is on this machine, then this one."""
    return [season for season in PAST_SEASONS if season < current and season_file("pbp", season, current).exists()] + [current]


def download(keys: tuple[str, ...], current: int) -> int:
    """Fetch from nflverse the earlier seasons' files of `keys` that are not on this machine yet, and say what was
    done with each. A download is opened as a parquet file before it is kept. Returns how many could not be fetched."""
    PAST_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    for season in (season for season in PAST_SEASONS if season < current):
        for key in keys:
            dest = season_file(key, season, current)
            if dest.exists() and not nfl.unreadable(dest):
                print(f"  have        {dest.name}")
                continue
            part = dest.with_name(dest.name + ".part")
            try:
                with requests.get(f"{nfl.BASE_URL}/{nfl.BY_KEY[key].tag}/{dest.name}", stream=True, timeout=(15, 180)) as reply:
                    reply.raise_for_status()
                    with open(part, "wb") as handle:
                        for chunk in reply.iter_content(chunk_size=1 << 20):
                            handle.write(chunk)
                problem = nfl.unreadable(part)
            except (requests.RequestException, OSError) as error:
                problem = f"{type(error).__name__}: {str(error)[:120]}"
            if problem:
                part.unlink(missing_ok=True)
                failed += 1
                print(f"  NOT FETCHED {dest.name}: {problem}")
            else:
                part.replace(dest)
                print(f"  downloaded  {dest.name}  {dest.stat().st_size / 1048576:.1f} MB")
    return failed


def season_tables(season: int, current: int, games: pd.DataFrame, players: pd.DataFrame) -> tuple[model.Tables, pd.DataFrame, bool]:
    """(the model's tables for one season, the season's plays, whether the tables hold the players). The teams need
    only the play-by-play. The players also need the season's weekly stats and snap counts; without those two files
    the tables have no players, and the model can still project the teams."""
    plays = pd.read_parquet(season_file("pbp", season, current), columns=PLAY_COLUMNS)
    stats, snaps = (season_file(key, season, current) for key in PLAYER_FILES)
    whole = stats.exists() and snaps.exists()
    tables = model.build_tables(
        pbp=plays, games=games, players=players, season=season,
        player_week=pd.read_parquet(stats, columns=model.PLAYER_WEEK_COLUMNS) if whole else pd.DataFrame(columns=model.PLAYER_WEEK_COLUMNS),
        snaps=pd.read_parquet(snaps, columns=model.SNAP_COLUMNS) if whole else pd.DataFrame(columns=model.SNAP_COLUMNS))
    return tables, plays, whole


def played_at_home(games: pd.DataFrame, season: int) -> pd.DataFrame:
    """The season's games played so far at a team's own stadium, regular season and playoffs, with their kickoffs
    ("kick") and whether each was a playoff ("post")."""
    games = games[(games["season"] == season) & games["home_score"].notna()]
    games = games.assign(kick=nfl.kickoff_arizona(games).dt.tz_convert("UTC"),
                         post=(games["game_type"] != "REG") if "game_type" in games.columns else False)
    return games[[fetch_weather.venue(row)[0] != fetch_weather.NOT_KNOWN for row in games.to_dict("records")]]


# ------------------------------------------------------------- the past weather


def history_file(season: int):
    return fetch_weather.WEATHER_DIR / f"history_{season}.json"


def history(season: int, games: pd.DataFrame, refresh: bool = False) -> tuple[dict[str, dict[int, dict]], str]:
    """Each open-air stadium's hourly weather over the season's games, {stadium_id: {hour: {field: value}}}, and
    when it was pulled: from the copy in data/weather/ when it covers these games, from Open-Meteo otherwise."""
    first = games["kick"].min().strftime("%Y-%m-%d")
    last = (games["kick"].max() + timedelta(hours=fetch_weather.GAME_HOURS + 1)).strftime("%Y-%m-%d")
    stadiums = sorted(set(games["stadium_id"]))
    path = history_file(season)
    if not refresh and path.exists():
        kept = json.loads(path.read_text(encoding="utf-8"))
        if kept.get("first_day", "9") <= first and kept.get("last_day", "") >= last and set(stadiums) <= set(kept.get("stadiums", {})):
            return {key: {int(hour): values for hour, values in hours.items()} for key, hours in kept["stadiums"].items()}, kept["pulled_utc"]
    pulled = {}
    for key in stadiums:
        pulled[key] = fetch_weather.ask(fetch_weather.HISTORY_URL, [fetch_weather.STADIUMS[key][1:]], first, last, tries=3)[0]
        time.sleep(1.5)  # a season of hours counts as several calls, and the service allows 600 a minute
    when = utc_now().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pulled_utc": when, "source": fetch_weather.SOURCE, "first_day": first, "last_day": last,
                                "stadiums": pulled}), encoding="utf-8", newline="\n")
    return pulled, when


def read_gamebook(text) -> dict:
    """The gamebook's weather line, 'Rain Temp: 33° F, Humidity: 97%, Wind: NE 19 mph', as its description, its
    temperature, its wind in mph (0 for "calm") and whether the description names rain or names snow. Whatever the
    line does not say is None. A line with no description names neither; one that names both counts as snow."""
    if not isinstance(text, str) or not text.strip():
        return {"book_said": None, "book_temp": None, "book_wind": None, "book_rain": None, "book_snow": None}
    said_ = re.split(r"\s*Temp:", text, maxsplit=1)[0].strip() if "Temp:" in text else text.strip()
    temp = re.search(r"Temp:\s*(-?\d+)", text)
    wind = re.search(r"Wind:\s*[A-Za-z]*\s*(\d+)", text)
    still = re.search(r"Wind:\s*calm", text, flags=re.IGNORECASE)
    words = said_.lower()
    falling = not EXPECTED.search(words)
    snow = falling and any(word in words for word in SNOW_WORDS)
    return {"book_said": said_, "book_temp": float(temp.group(1)) if temp else None,
            "book_wind": float(wind.group(1)) if wind else 0.0 if still else None,
            "book_rain": falling and not snow and any(word in words for word in RAIN_WORDS), "book_snow": snow}


def rain_by_chance(source: dict) -> bool:
    """The rain flag by the chance: the chance of rain or snow reached fetch_weather.LIKELY_CHANCE in one of the
    game's hours, and the forecast's amounts were rain. `source` is fetch_weather.at_kickoff()'s answer. (The rain
    flag by the amount is the "src_rain" column: WET_INCHES of water or more, and under SNOW_INCHES of snow.)"""
    chance = source.get("precip_chance")
    return chance is not None and chance >= fetch_weather.LIKELY_CHANCE and "snow" not in source["precip"]


def rain_flag_held() -> str:
    """Which of the two rules fetch_weather's rain flag goes by: "chance", "amount", or "another rule" when it is
    neither. Found by asking it about two forecasts that only one of the rules marks."""
    plain = {"temp_f": 50, "wind_mph": 5, "gust_mph": 9, "wind_avg_mph": 5, "snow_in": 0.0, "precip": "rain"}
    likely_and_dry = bool(fetch_weather.wet_flag({**plain, "precip_chance": 90, "precip_in": 0.0}))
    wet_and_unlikely = bool(fetch_weather.wet_flag({**plain, "precip_chance": 10, "precip_in": 0.25}))
    return "chance" if likely_and_dry and not wet_and_unlikely else "amount" if wet_and_unlikely and not likely_and_dry else "another rule"


def game_weather(games: pd.DataFrame, hourly: dict[str, dict[int, dict]], gamebook: dict[str, str]) -> pd.DataFrame:
    """One row per game: where it was played (open air or roofed), the source's numbers and the gamebook's, and the
    groups it falls in. `games` are schedule rows with "kick"; a roofed game has no weather and is in no group. An
    open-air game the source has no numbers for has "measured" False and is in no group either: leave it out."""
    rows = []
    for game in games.to_dict("records"):
        roof = fetch_weather.venue(game)[0]
        row = {"game_id": game["game_id"], "season": int(game.get("season", 0) or 0), "week": game["week"], "post": bool(game.get("post", False)),
               "stadium_id": game.get("stadium_id"), "open_air": roof == fetch_weather.OUTDOORS, "roof": roof}
        if row["open_air"]:
            source = fetch_weather.at_kickoff(hourly.get(game["stadium_id"], {}), game["kick"].to_pydatetime())
            wet = fetch_weather.wet_flag(source) if source else None
            row.update(source or {}, **read_gamebook(gamebook.get(game["game_id"])), flag_wind=bool(source and fetch_weather.wind_flag(source)),
                       flag_snow=bool(wet and "snow" in wet), flag_rain=bool(wet and "snow" not in wet),
                       chance_rain=bool(source and rain_by_chance(source)))
        rows.append(row)
    table = pd.DataFrame(rows)
    for column in ("temp_f", "wind_mph", "gust_mph", "wind_avg_mph", "precip_chance", "precip_in", "snow_in", "book_temp", "book_wind"):
        table[column] = pd.to_numeric(table[column], errors="coerce") if column in table else np.nan
    for column in ("book_said", "book_rain", "book_snow", "flag_wind", "flag_rain", "flag_snow", "chance_rain", "precip"):
        if column not in table:
            table[column] = None
    outside = table["open_air"]

    def named(column: str) -> pd.Series:
        return outside & table[column].map(lambda value: isinstance(value, (bool, np.bool_)) and bool(value))

    table["measured"] = ~outside | table["wind_mph"].notna()
    # one line of the five seasons says "Wind: N 44 mph" on a day the source had 4 mph and gusts of 9
    table["misprint"] = outside & (table["book_wind"] >= MISPRINT_MPH) & (table["book_wind"] > 2 * table["gust_mph"])
    table.loc[table["misprint"], "book_wind"] = np.nan
    table["windy"] = outside & (table["wind_mph"] > BOOK_WINDY_MPH)
    table["src_snow"] = outside & (table["snow_in"] >= SNOW_INCHES)
    table["src_rain"] = outside & (table["precip_in"] >= WET_INCHES) & ~table["src_snow"]
    table["book_windy"] = outside & (table["book_wind"] > BOOK_WINDY_MPH)
    for column in ("book_rain", "book_snow", "flag_wind", "flag_rain", "flag_snow", "chance_rain"):
        table[column] = named(column)
    table["chance_on_file"] = outside & table["precip_chance"].notna()
    table["roofed"] = ~outside
    table["wind"] = table["wind_mph"].where(outside, 0.0).fillna(0.0)  # mph at kickoff; a roofed game has none
    # the gamebook's wind as a number; the few open-air games whose gamebook has none to read take the source's
    table["book_wind_mph"] = table["book_wind"].fillna(table["wind_mph"]).where(outside, 0.0).fillna(0.0)
    return table


def calm(table: pd.DataFrame) -> pd.Series:
    """The open-air games with no rain, snow or wind by any of the measures."""
    return table["open_air"] & ~table[list(WEATHER_GROUPS)].any(axis=1)


def flag_seasons(weather: pd.DataFrame) -> list[int]:
    """The seasons whose open-air games all have a chance of rain or snow on file: where the card's rain and snow
    flags can be checked."""
    outside = weather[weather["open_air"]]
    return sorted(int(season) for season, part in outside.groupby("season") if part["chance_on_file"].all())


# ---------------------------------------------------------------- the measures


def team_stats(plays: pd.DataFrame) -> pd.DataFrame:
    """Each team's pass attempts and receiving yards in each game, from the plays: the official counts (they match
    nflverse's weekly player file, which is where the props are graded from)."""
    kept = plays[(plays["two_point_attempt"] == 0) & plays["posteam"].notna()]
    kept = kept.assign(attempt=kept[["complete_pass", "incomplete_pass", "interception"]].fillna(0).sum(axis=1),
                       yards=kept["receiving_yards"].fillna(0) + kept["lateral_receiving_yards"].fillna(0))
    return kept.groupby(["game_id", "posteam"], as_index=False).agg(pass_att=("attempt", "sum"), rec_yds=("yards", "sum")).rename(
        columns={"posteam": "team"})


def team_rows(t: model.Tables, plays: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game in `weather`: what the team did, the spread, and the game's weather."""
    rows = t.team_games.merge(team_stats(plays), on=["game_id", "team"], how="left").merge(weather.drop(columns="week"), on="game_id")
    rows["run_rate"] = rows["rush_att"] / rows["plays"]
    rows["ypa"] = rows["rec_yds"] / rows["pass_att"]
    rows["fav"] = rows["fav"].fillna(0.0)
    rows["team_season"] = rows["team"] + " " + rows["season"].astype(str)
    rows["opp_season"] = rows["opponent"] + " " + rows["season"].astype(str)
    return rows


def effects(rows: pd.DataFrame, measures: list[str], term_sets: list[list[str]], levels: tuple[str, ...], numbers: tuple[str, ...],
            seed: int = 7, resamples: int = RESAMPLES, roofed: bool = True, versus_roofed: bool = False) -> list[dict[str, dict[str, Found]]]:
    """How much each of `measures` moved with each term of each set in `term_sets`, and with "roofed" (the
    yardstick), which every set is fitted with. One straight-line fit per set and measure: a level for every value
    of each column in `levels`, a slope for each column in `numbers`, roofed, and the set's terms. The answer is one
    {measure: {term: Found}} per set. Each shift comes with its interval over resampled games; each term also with
    how often it is matched when the open-air games of a season swap their weather at random. A row without a
    number for one of the measures is left out of all of them. `roofed` False leaves roofed out of the fit: for
    `levels` that already say which games are roofed, such as the stadium. `versus_roofed` True also sets each term
    against roofed games, under the name vs_roofed(term): its shift minus roofed's, with an interval over the same
    resampled games and a luck of its own, from swaps in which every game of a season, roofed or not, trades its
    roof and its weather with another."""
    if versus_roofed and not roofed:
        raise ValueError("a term can only be set against roofed games in a fit that has roofed in it")
    rows = rows.dropna(subset=measures).reset_index(drop=True)
    first = ["roofed"] if roofed else []
    moving = first + list(dict.fromkeys(term for chosen in term_sets for term in chosen))
    spots = [list(range(len(first))) + [moving.index(term) for term in chosen] for chosen in term_sets]
    fixed = np.column_stack([pd.get_dummies(rows[column], dtype=float).to_numpy() for column in levels] + [rows[list(numbers)].to_numpy(dtype=float)])
    # the fixed columns overlap (every row is one team's and faces one opponent) and only what they span matters,
    # so they are swapped for a set of columns that spans the same and does not overlap
    basis, sizes, _ = np.linalg.svd(fixed, full_matrices=False)
    basis = basis[:, sizes > sizes.max() * 1e-9]
    y, m = rows[measures].to_numpy(dtype=float), rows[moving].to_numpy(dtype=float)
    both, count = np.column_stack([y, m]), len(measures)

    def answers(cross: np.ndarray) -> list[np.ndarray]:
        """Each set's shifts, a row per term (roofed first) and a column per measure, from the cross-products of
        the measures and the terms once the fixed columns have been taken out of both."""
        out = []
        for chosen in spots:
            index = [count + spot for spot in chosen]
            out.append(np.linalg.lstsq(cross[np.ix_(index, index)], cross[index, :count], rcond=None)[0])
        return out

    def taken_out(weights: np.ndarray) -> np.ndarray:
        weighted = basis * weights[:, None]
        held = weighted.T @ both
        return (both * weights[:, None]).T @ both - held.T @ np.linalg.solve(weighted.T @ basis, held)

    fitted = answers(taken_out(np.ones(len(rows))))
    codes, names = pd.factorize(rows["game_id"])
    size, rng = len(names), np.random.default_rng(seed)

    # resampling whole games: a game drawn twice counts twice, one not drawn does not count
    carried = np.zeros((size, len(moving)))
    np.add.at(carried, codes, np.abs(m))
    draws = [[] for _ in spots]
    for _ in range(resamples):
        times = np.bincount(rng.integers(0, size, size=size), minlength=size).astype(float)
        try:
            found = answers(taken_out(times[codes]))
        except np.linalg.LinAlgError:
            continue  # a draw that leaves a team or an opponent with no game cannot be fitted
        there = times @ carried > 0  # a draw with no game of a kind cannot measure that kind
        for kept, one, chosen in zip(draws, found, spots):
            kept.append(np.where(there[chosen][:, None], one, np.nan))

    # the swaps: the open-air games of each season trade their weather among themselves, everything else stays
    y_out = y - basis @ (basis.T @ y)  # what the fixed columns do not explain
    per_game, season, outside = np.zeros((size, len(moving))), np.zeros(size, dtype=object), np.zeros(size, dtype=bool)
    per_game[codes] = m  # both teams in a game have the same weather
    season[codes] = rows["season"].to_numpy() if "season" in rows else 0
    outside[codes] = rows["roofed"].to_numpy() == 0
    pools = [np.flatnonzero(outside & (season == value)) for value in pd.unique(season)]
    matched = [np.zeros(one.shape) for one in fitted]
    for _ in range(resamples):
        order = np.arange(size)
        for pool in pools:
            order[pool] = rng.permutation(pool)
        spread = per_game[order][codes]
        cross = np.column_stack([y_out, spread - basis @ (basis.T @ spread)])
        for tally, one, real in zip(matched, answers(cross.T @ cross), fitted):
            tally += np.abs(one) >= np.abs(real) - 1e-12

    # against roofed games: each term's shift minus roofed's. These swaps are among every game of a season, roofed or
    # not: each trades its roof and its weather with another
    apart = [np.zeros((len(chosen) - 1, count)) if versus_roofed else None for chosen in spots]
    if versus_roofed:
        everyone = [np.flatnonzero(season == value) for value in pd.unique(season)]
        for _ in range(resamples):
            order = np.arange(size)
            for pool in everyone:
                order[pool] = rng.permutation(pool)
            spread = per_game[order][codes]
            cross = np.column_stack([y_out, spread - basis @ (basis.T @ spread)])
            for tally, one, real in zip(apart, answers(cross.T @ cross), fitted):
                tally += np.abs(one[1:] - one[0]) >= np.abs(real[1:] - real[0]) - 1e-12

    out = []
    for chosen, real, kept, tally, gap in zip(spots, fitted, draws, matched, apart):
        held = np.array(kept) if kept else np.full((1, *real.shape), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a kind of weather no game had has no draws to rank
            low, high = np.nanpercentile(held, [2.5, 97.5], axis=0)
            if versus_roofed:
                low_gap, high_gap = np.nanpercentile(held[:, 1:] - held[:, :1], [2.5, 97.5], axis=0)
        luck = (tally + 1) / (resamples + 1)
        games = [int(rows.loc[rows[moving[spot]] != 0, "game_id"].nunique()) for spot in chosen]
        one = {}
        for column, measure in enumerate(measures):
            one[measure] = {moving[spot]: Found(float(real[position, column]), float(low[position, column]), float(high[position, column]),
                                                None if moving[spot] == "roofed" else float(luck[position, column]), games[position])
                            for position, spot in enumerate(chosen)}
            if versus_roofed:
                one[measure].update({vs_roofed(moving[spot]): Found(
                    float(real[position, column] - real[0, column]), float(low_gap[position - 1, column]), float(high_gap[position - 1, column]),
                    float((gap[position - 1, column] + 1) / (resamples + 1)), games[position]) for position, spot in enumerate(chosen) if position})
        out.append(one)
    return out


def shifts(rows: pd.DataFrame, measures: list[str], levels: tuple[str, ...], numbers: tuple[str, ...], seasons: list[int],
           seed: int = 7, resamples: int = RESAMPLES, versus_roofed: bool = False) -> dict[str, dict[str, Found]]:
    """For each measure, every row of the tables: {measure: {name: Found}} for the names in ORDER and the two wind
    slopes. The fits that need the card's rain and snow flags are run on the rows of `seasons` only (flag_seasons);
    the others on every row. The yardstick is the first fit's roofed term. `versus_roofed` True adds each kind of
    weather against roofed games, under vs_roofed(name)."""
    out = {measure: {} for measure in measures}
    flagged = rows[rows["season"].isin(seasons)] if "season" in rows else rows
    for fits, part in (([fit for fit in FITS if not fit.flags], rows), ([fit for fit in FITS if fit.flags], flagged)):
        if part.empty or not fits:
            continue
        outside = int(part.loc[part["roofed"] == 0, "game_id"].nunique())
        for fit, found in zip(fits, effects(part, measures, [list(fit.terms) for fit in fits], levels, numbers, seed, resamples,
                                            versus_roofed=versus_roofed)):
            for measure in measures:
                for term, name in zip(fit.terms, fit.names):
                    one = found[measure][term]
                    if name and term in WIND_NUMBERS:  # a speed: the shift for each 5 mph, over every open-air game
                        out[measure][name] = Found(one.shift * 5, one.low * 5, one.high * 5, one.luck, outside)
                    elif name:
                        out[measure][name] = one
                        if versus_roofed:
                            out[measure][vs_roofed(name)] = found[measure][vs_roofed(term)]
                if fit is FITS[0]:
                    out[measure][YARDSTICK] = found[measure]["roofed"]
    return out


def checks(rows: pd.DataFrame, seed: int = 7, resamples: int = RESAMPLES) -> dict:
    """Three checks for the three measures asked about. "stadium": the gamebook's fit with each stadium's own level
    taken out as well, {measure: {name: Found}}. "seasons": the gamebook's fit with each season fitted on its own,
    {measure: {name: {season: Found}}}, the shift and its games only. "flag": the card's wind flag in two halves
    each way, and the steady line it was tried against, whole and in halves each way (FLAG_CHECKS), each group
    fitted with the source's rain and snow, {measure: {name: Found}}."""
    fit, measures = FITS[0], list(MAIN)
    found = effects(rows, measures, [list(fit.terms)], TEAM_LEVELS + ("stadium_id",), TEAM_NUMBERS, seed, resamples, roofed=False)[0]
    stadium = {measure: {name: found[measure][term] for term, name in zip(fit.terms, fit.names)} for measure in measures}
    seasons = {measure: {name: {} for name in fit.names} for measure in measures}
    for season, part in rows.groupby("season"):
        alone = effects(part, measures, [list(fit.terms)], TEAM_LEVELS, TEAM_NUMBERS, seed, 0)[0]
        for measure in measures:
            for term, name in zip(fit.terms, fit.names):
                seasons[measure][name][int(season)] = alone[measure][term]
    up, there, high = (rows[column].astype(bool) for column in ("flag_wind", "book_windy", "windy"))
    line = rows["wind_mph"] >= TRIED_LINE_MPH  # a roofed game has no wind on file and is never marked
    marked = rows.assign(flag_book=up & there, flag_alone=up & ~there, flag_high=up & high, flag_low=up & ~high,
                         line_rule=line, line_book=line & there, line_alone=line & ~there, line_high=line & high, line_low=line & ~high)
    split = effects(marked, measures, [["src_rain", "src_snow", *(term for term, _ in group)] for group in FLAG_CHECKS], TEAM_LEVELS,
                    TEAM_NUMBERS, seed, resamples)
    flag = {measure: {name: found[measure][term] for group, found in zip(FLAG_CHECKS, split) for term, name in group} for measure in measures}
    return {"stadium": stadium, "seasons": seasons, "flag": flag}


def verdict(found: Found) -> str:
    """FIRM when the interval leaves zero out and luck matches the shift less than 5% of the time, "leaning" when
    only one of the two says so. A yardstick (no swaps are run for it) is read from its interval alone."""
    if found.games < MIN_GAMES or np.isnan(found.shift) or np.isnan(found.low):
        return "too few games"
    clear = found.low > 0 or found.high < 0
    if found.luck is None:
        return "not zero" if clear else "about zero"
    lucky = found.luck < LUCK
    return "FIRM" if clear and lucky else "leaning" if clear or lucky else "not firm"


# ---------------------------------------------------------- against the model


def team_misses(t: model.Tables, rows: pd.DataFrame, first_week: int = FIRST_WEEK) -> pd.DataFrame:
    """`rows` from `first_week` on with what happened minus what the model projected for the team from its earlier
    games: its run rate and its dropbacks (pass attempts plus sacks, which is what the model projects)."""
    out = []
    for row in rows[rows["week"] >= first_week].to_dict("records"):
        projected = model.project_team(t, row["team"], row["kick"], row["fav"])
        if projected is None:
            continue
        out.append({**row, "miss_run_rate": row["run_rate"] - projected["run_rate"],
                    "miss_dropbacks": row["dropbacks"] - (projected["plays"] - projected["runs"])})
    return pd.DataFrame(out)


def player_misses(t: model.Tables, weather: pd.DataFrame, first_week: int = FIRST_WEEK) -> pd.DataFrame:
    """Every player the model's back-test projects with a real role, from `first_week` on, with his game's weather:
    what he did minus his projection for each stat of PLAYER_ROLES he has the role for, and no number for the rest."""
    played = model.backtest(t, first_week)
    if played.empty:
        return played
    kept = played.merge(weather.drop(columns="week"), on="game_id")
    for column, stat, positions, raw, role in PLAYER_ROLES:
        has_role = kept["position"].isin(positions) & (kept[raw] >= model.MIN_ROLE[role])
        kept[column] = (kept[f"a_{stat}"] - kept[f"p_{stat}"]).where(has_role)
    return kept[kept[[column for column, *_ in PLAYER_ROLES]].notna().any(axis=1)].reset_index(drop=True)


def against_model(misses: pd.DataFrame, players: pd.DataFrame | None, seasons: list[int], seed: int = 7,
                  resamples: int = RESAMPLES) -> dict[str, dict | None]:
    """For each of the model's misses: its average in roofed games and in open-air games without weather, and how
    far each kind of weather moved it from each of those two, with each season's own average miss taken out. A
    player's miss is measured on the players who have the role for it (player_misses). `players` is None when no
    season has its player files, and a miss with nothing to measure it on is None."""
    out = {}
    for column, *_, which in MODEL_MISSES:
        table = misses if which == "teams" else players
        if table is None or table.empty or column not in table or not table[column].notna().any():
            out[column] = None
            continue
        table = table.dropna(subset=[column]).reset_index(drop=True)
        plain, under = calm(table), table["roofed"].astype(bool)
        out[column] = {"base": float(table.loc[plain, column].mean()), "base_games": int(table.loc[plain, "game_id"].nunique()),
                       "base_rows": int(plain.sum()), "roofed": float(table.loc[under, column].mean()),
                       "roofed_games": int(table.loc[under, "game_id"].nunique()), "roofed_rows": int(under.sum()),
                       "seasons": sorted(int(season) for season in table["season"].unique()), "games": int(table["game_id"].nunique()),
                       "rows": len(table),
                       "found": shifts(table, [column], MODEL_LEVELS, MODEL_NUMBERS, seasons, seed, resamples, versus_roofed=True)[column]}
    return out


# ------------------------------------------------------- the rain flag's rule


def score(found: dict[str, Found], name: str) -> int:
    """What a rain rule scores on one stat, from its row `name` in `found`: 2 when its shift is FIRM against roofed
    games and against open-air games without it, 1 when it is at least leaning against both, 0 otherwise. A shift
    that points the other way from the gamebook's rain on the same seasons (the RAIN_BOOK row) scores 0."""
    plain, roofed = found.get(name, NOTHING), found.get(vs_roofed(name), NOTHING)
    toward = found.get(RAIN_BOOK, NOTHING).shift
    if any(one.shift * toward < 0 for one in (plain, roofed)):  # no gamebook rain to go by: nothing is ruled out
        return 0
    marks_ = [verdict(one) for one in (plain, roofed)]
    return 2 if marks_ == ["FIRM", "FIRM"] else 1 if all(mark in ("FIRM", "leaning") for mark in marks_) else 0


def firmer(scores: dict[str, dict[str, int]]) -> str:
    """Which rain rule is firmer over the stats of `scores`, {stat: {"chance": its score, "amount": its score}}:
    "amount" or "chance" when that rule scores higher on at least one stat and lower on none, "neither" when the
    two score the same on every stat, "mixed" when each scores higher on a different one."""
    ahead = {rule: any(one[rule] > one[other] for one in scores.values()) for rule, other in (("amount", "chance"), ("chance", "amount"))}
    return "mixed" if all(ahead.values()) else "amount" if ahead["amount"] else "chance" if ahead["chance"] else "neither"


def rain_rules(players: pd.DataFrame | None, seasons: list[int], seed: int = 7, resamples: int = RESAMPLES) -> dict | None:
    """The two rules the card's rain flag could go by, against the model's misses for a player, on `seasons` (the
    ones whose chance of rain is on file, so both rules are read on the same games). None when no player was
    measured in those seasons. Otherwise "seasons", "earlier" (the other seasons with players), "firmer" (firmer())
    and "misses": for each stat of PLAYER_ROLES its "rows" and "games", "found" (a Found for every row of RAIN_ROWS
    and for vs_roofed() of it: the gamebook's rain, each rule fitted with the card's snow flag and wind flag, and
    the games split three ways in one fit), "earlier" (the amount rule on the other seasons, or None when there
    are none) and "scores" (score() for each rule). A stat nobody has the role for is None."""
    if players is None or players.empty or not seasons:
        return None
    recent, older = players[players["season"].isin(seasons)], players[~players["season"].isin(seasons)]
    if recent.empty:
        return None
    chance, amount = recent["chance_rain"].astype(bool), recent["src_rain"].astype(bool)
    recent = recent.assign(rain_both=chance & amount, rain_amount=amount & ~chance, rain_chance=chance & ~amount)
    out = {"seasons": sorted(int(season) for season in recent["season"].unique()),
           "earlier": sorted(int(season) for season in older["season"].unique()), "misses": {}}
    for column, *_ in PLAYER_ROLES:
        table, before = (part.dropna(subset=[column]).reset_index(drop=True) for part in (recent, older))
        if table.empty:
            out["misses"][column] = None
            continue
        found = {}
        for fit, one in zip(RAIN_FITS, effects(table, [column], [list(fit.terms) for fit in RAIN_FITS], MODEL_LEVELS, MODEL_NUMBERS, seed,
                                               resamples, versus_roofed=True)):
            for term, name in zip(fit.terms, fit.names):
                if name:
                    found[name], found[vs_roofed(name)] = one[column][term], one[column][vs_roofed(term)]
        earlier = None
        if not before.empty:
            one = effects(before, [column], [list(EARLIER_FIT.terms)], MODEL_LEVELS, MODEL_NUMBERS, seed, resamples, versus_roofed=True)[0][column]
            earlier = {RAIN_AMOUNT: one["src_rain"], vs_roofed(RAIN_AMOUNT): one[vs_roofed("src_rain")]}
        out["misses"][column] = {"rows": len(table), "games": int(table["game_id"].nunique()), "found": found, "earlier": earlier,
                                 "scores": {rule: score(found, name) for rule, _, name in RAIN_RULES}}
    out["firmer"] = firmer({column: part["scores"] for column, part in out["misses"].items() if part})
    return out


def rain_match(weather: pd.DataFrame, seasons: list[int]) -> dict:
    """How each rain rule's games line up with the gamebook's rain over the open-air games of `seasons`: "games",
    "named" (the games whose gamebook names rain), for each rule under "rules" what flag_table() gives a wind level
    (flagged, both, false, missed, match), how many games "both" rules mark, the "amount" alone, the "chance"
    alone, and under "named_in" how many of each of those three the gamebook names rain in."""
    outside = weather[weather["open_air"] & weather["season"].isin(seasons)]
    truth = outside["book_rain"].to_numpy(dtype=bool)
    there = int(truth.sum())
    flags_ = {rule: outside[column].to_numpy(dtype=bool) for rule, column, _ in RAIN_RULES}
    groups = {"both": flags_["chance"] & flags_["amount"], "amount": flags_["amount"] & ~flags_["chance"],
              "chance": flags_["chance"] & ~flags_["amount"]}
    out = {"games": len(outside), "named": there, "rules": {}, **{group: int(marked.sum()) for group, marked in groups.items()},
           "named_in": {group: int((marked & truth).sum()) for group, marked in groups.items()}}
    for rule, flag in flags_.items():
        both, flagged = int((flag & truth).sum()), int(flag.sum())
        out["rules"][rule] = {"flagged": flagged, "both": both, "false": flagged - both, "missed": there - both,
                              "match": 2 * both / (flagged + there) if flagged + there else 0.0}
    return out


# --------------------------------------------------------- the wind flag's level


def marks(outside: pd.DataFrame) -> pd.DataFrame:
    """The open-air games both the gamebook and the source have a wind for."""
    return outside.dropna(subset=["book_wind", "wind_mph", "gust_mph"])


def with_gusts(known: pd.DataFrame, level: float) -> np.ndarray:
    """The card's wind flag at a gust level: the source's wind above the gamebook's line, or a gust at or above the
    level."""
    return known["windy"].to_numpy(dtype=bool) | (known["gust_mph"].to_numpy(dtype=float) >= level)


def at_or_above(known: pd.DataFrame, level: float) -> np.ndarray:
    """A steady line with no gusts in it: the source's wind at kickoff at or above the level."""
    return known["wind_mph"].to_numpy(dtype=float) >= level


def flag_table(outside: pd.DataFrame, levels=GUST_LEVELS, marked=with_gusts) -> pd.DataFrame:
    """For each level: the games a wind flag would mark at that level (`marked`: the card's own rule unless another
    is given), the ones of those the gamebook also has above 15 mph, the false alarms, the gamebook's windy games it
    misses, and the match: twice the games both mark over the games either marks, counted once for each."""
    known = marks(outside)
    truth = known["book_windy"].to_numpy(dtype=bool)
    rows = []
    for level in levels:
        flag = marked(known, level)
        both, flagged, there = int((flag & truth).sum()), int(flag.sum()), int(truth.sum())
        rows.append({"level": int(level), "flagged": flagged, "both": both, "false": flagged - both, "missed": there - both,
                     "match": 2 * both / (flagged + there) if flagged + there else 0.0})
    return pd.DataFrame(rows)


def best_level(table: pd.DataFrame) -> int | None:
    """The level whose flag matches the gamebook best, the lowest of equals. None when no level matched anything."""
    if table.empty or table["match"].max() <= 0:
        return None
    return int(table.loc[table["match"].idxmax(), "level"])


def level_spread(outside: pd.DataFrame, levels=GUST_LEVELS, marked=with_gusts, seed: int = 7,
                 resamples: int = RESAMPLES) -> tuple[float, float] | None:
    """The 5th and 95th percentile of the best level over resampled games: how well the games pin the level down."""
    known = marks(outside)
    if known.empty or not known["book_windy"].any():
        return None
    truth = known["book_windy"].to_numpy(dtype=float)
    flag = np.array([marked(known, level) for level in levels], dtype=float)
    rng, best = np.random.default_rng(seed), []
    for _ in range(resamples):
        times = np.bincount(rng.integers(0, len(known), size=len(known)), minlength=len(known)).astype(float)
        flagged, both = flag @ times, flag @ (times * truth)
        match = np.divide(2 * both, flagged + times @ truth, out=np.zeros(len(flagged)), where=flagged + times @ truth > 0)
        best.append(list(levels)[int(match.argmax())])
    return float(np.percentile(best, 5)), float(np.percentile(best, 95))


# ------------------------------------------------------------------ the report


def signed(value: float, scale: float = 1.0, unit: str = "") -> str:
    return f"{value * scale:+.1f}" + (f" {unit}" if unit else "")


def span(found: Found, scale: float = 1.0) -> str:
    return f"{signed(found.low, scale)} to {signed(found.high, scale)}"


TABLE_HEAD = f"  {'measure':<27}{'weather':<32}{'games':>6}{'shift':>11}{'95% interval':>18}{'by luck':>9}   firm?"


def table_line(label: str, name: str, found: Found, scale: float, unit: str) -> str:
    start = f"  {label:<27}{name:<32}{found.games:>6}"
    if verdict(found) == "too few games":
        return start + "   too few games to measure"
    luck = "" if found.luck is None else f"{found.luck:.1%}"
    return f"{start}{signed(found.shift, scale, unit):>11}{span(found, scale):>18}{luck:>9}   {verdict(found)}"


def said(found: Found, scale: float, unit: str) -> str:
    if verdict(found) == "too few games":
        return f"{found.games} game{'' if found.games == 1 else 's'}, too few to measure"
    return f"{signed(found.shift, scale, unit)} ({span(found, scale)}), {found.games} games, {verdict(found)}"


def years(seasons: list[int]) -> str:
    seasons = sorted(seasons)
    return str(seasons[0]) if len(seasons) == 1 else f"{seasons[0]}-{seasons[-1]}" if seasons == list(range(seasons[0], seasons[-1] + 1)) \
        else ", ".join(str(season) for season in seasons)


def count_lines(weather: pd.DataFrame, flagged: list[int]) -> list[str]:
    outside = weather[weather["open_air"]]
    out = ["1. HOW MANY GAMES HAD WEATHER (open-air games; a game can be in more than one column)",
           f"  {'':<8}{'':>6} | {'the gamebook':^23} | {'the source':^23} | {'the card would be flagged for':^29}",
           f"  {'season':<8}{'games':>6} | {'wind>15':>8}{'rain':>7}{'snow':>7} | {'wind>15':>8}{'rain':>7}{'snow':>7} | {'wind':>8}{'rain':>10}{'snow':>10}"]
    for name, part, checked in [(str(season), part, season in flagged) for season, part in outside.groupby("season")] + [("all", outside, bool(flagged))]:
        flags_ = "".join(f"{int(part.loc[part['season'].isin(flagged), column].sum()):>10}" if checked else f"{'-':>10}" for column in ("flag_rain", "flag_snow"))
        out.append(f"  {name:<8}{len(part):>6} | {int(part['book_windy'].sum()):>8}{int(part['book_rain'].sum()):>7}{int(part['book_snow'].sum()):>7} | "
                   f"{int(part['windy'].sum()):>8}{int(part['src_rain'].sum()):>7}{int(part['src_snow'].sum()):>7} | {int(part['flag_wind'].sum()):>8}{flags_}")
    out.append(f"  the card's wind flag: wind at kickoff above {fetch_weather.WINDY_MPH} mph, or a gust of {fetch_weather.GUST_FLAG_MPH} mph or more "
               "during the game")
    held = rain_flag_held()
    out.append("  the card's rain flag goes by " + (f"the {held}" if held != "another rule" else held) + " (section 7 sets the chance and the amount "
               "side by side)")
    out.append("  the chance of rain or snow is in the source's archive for " + (years(flagged) if flagged else "no season here")
               + ", so the rain and snow flags are counted and checked there only")
    out.append(f"  no rain, snow or wind by any of these (calm): {int(calm(outside).sum())} games; "
               f"{int((outside['book_said'].fillna('') == '').sum())} gamebooks give no description and count as naming neither")
    for row in outside[outside["misprint"]].itertuples():
        out.append(f"  left out as a misprint: the gamebook's wind for {row.game_id}, where the source had {row.wind_mph:.0f} mph and gusts of {row.gust_mph:.0f}")
    return out + [""]


def source_lines(weather: pd.DataFrame, flagged: list[int]) -> list[str]:
    outside = weather[weather["open_air"]]
    both = outside.dropna(subset=["wind_mph", "book_wind"])
    out = ["2. THE SOURCE AGAINST THE GAMEBOOK (open-air games)"]
    if len(both) > 2 and both["wind_mph"].nunique() > 1:
        slope, start = np.polyfit(both["wind_mph"], both["book_wind"], 1)
        out += [f"  temperature: correlation {outside['temp_f'].corr(outside['book_temp']):.2f}; the source averages {outside['temp_f'].mean():.0f}F "
                f"and the gamebook {outside['book_temp'].mean():.0f}F, so the hours are lined up right",
                f"  wind: correlation {both['wind_mph'].corr(both['book_wind']):.2f}; the source averages {both['wind_mph'].mean():.1f} mph and the "
                f"gamebook {both['book_wind'].mean():.1f}. On average the gamebook reads {start:.1f} + {slope:.2f} x the source"]
    blowy = outside[outside["book_windy"]]
    if len(blowy):
        out.append(f"  the {len(blowy)} games the gamebook had above 15 mph averaged {blowy['book_wind'].mean():.1f} mph there and "
                   f"{blowy['wind_mph'].mean():.1f} by the source, with gusts of {blowy['gust_mph'].mean():.1f}; the source had "
                   f"{int(blowy['windy'].sum())} of them above 15 mph")
    wet, named = outside["src_rain"] | outside["src_snow"], outside["book_rain"] | outside["book_snow"]
    out.append(f"  rain or snow: the gamebook names it in {int(named.sum())} games and the source had {int((named & wet).sum())} of those as wet; "
               f"the source had {int(wet.sum())} games as wet and the gamebook names it in {int((named & wet).sum())} of those")
    recent = outside[outside["season"].isin(flagged)]
    if len(recent):
        marked, there = recent["flag_rain"] | recent["flag_snow"], recent["book_rain"] | recent["book_snow"]
        out.append(f"  the card's rain or snow flag ({years(flagged)}): it would have fired in {int(marked.sum())} games, {int((marked & there).sum())} of "
                   f"them among the {int(there.sum())} where the gamebook names rain or snow")
    snowed = outside[outside["book_snow"]]
    out.append(f"  snow: the gamebook names it in {len(snowed)} games, and the source had snow in {int(snowed['src_snow'].sum())} of those"
               + (f"; in {years(flagged)} the card's snow flag would have fired in {int((snowed['flag_snow'] & snowed['season'].isin(flagged)).sum())} "
                  f"of the gamebook's {int(snowed['season'].isin(flagged).sum())}" if flagged else ""))
    snowy = outside[outside["book_snow"] | outside["src_snow"] | outside["flag_snow"]]
    out += ["", f"  the {len(snowy)} games with snow by the gamebook, the source or the card's flag:",
            f"  {'game':<17}{'gamebook: temp':>15}{'wind':>6}  {'said':<28}{'source: temp':>13}{'wind':>6}{'gusts':>7}{'chance':>8}{'water':>7}{'snow':>6}  flag"]
    for row in snowy.sort_values("game_id").itertuples():
        chance = f"{row.precip_chance:.0f}%" if not np.isnan(row.precip_chance) else "-"
        out.append(f"  {row.game_id:<17}{row.book_temp:>14.0f}F{row.book_wind:>6.0f}  {(row.book_said or '(nothing)')[:26]:<28}{row.temp_f:>12.0f}F"
                   f"{row.wind_mph:>6.0f}{row.gust_mph:>7.0f}{chance:>8}{row.precip_in:>7.2f}{row.snow_in:>6.1f}  "
                   f"{'snow' if row.flag_snow else 'rain' if row.flag_rain else '-'}")
    return out + [""]


def wind_lines(weather: pd.DataFrame, current: int, seed: int = 7, resamples: int = RESAMPLES) -> list[str]:
    outside = weather[weather["open_air"]]
    earlier, this = outside[outside["season"] < current], outside[outside["season"] == current]
    out = ["3. THE GUST LEVEL FOR THE CARD'S WIND FLAG"]
    table = flag_table(earlier)
    level = best_level(table)
    if level is None:
        return out + [f"  This needs earlier seasons with wind above {BOOK_WINDY_MPH} mph in the gamebook. Fetch them first:",
                      "  python src/backtest_weather.py --download", ""]
    known = marks(earlier)
    there, steady = int(known["book_windy"].sum()), int(known["windy"].sum())
    head = f"  {'level':>12}{'flagged':>9}{'both':>6}{'false alarms':>14}{'missed':>8}{'false alarm share':>19}{'match':>8}"

    def scored(row, note: str) -> str:
        share = f"{row.false / row.flagged:.0%}" if row.flagged else "-"
        return f"  {row.level:>12}{row.flagged:>9}{row.both:>6}{row.false:>14}{row.missed:>8}{share:>19}{row.match:>8.3f}" + (f"   {note}" if note else "")

    out += [f"  found on {years(sorted(int(season) for season in earlier['season'].unique()))}: {len(known)} open-air games, {there} with gamebook wind "
            f"above {BOOK_WINDY_MPH} mph",
            f"  the flag = wind at kickoff above {fetch_weather.WINDY_MPH} mph (it alone marks {steady} games, "
            f"{int((known['windy'] & known['book_windy']).sum())} of them right), or a gust during the game at or above the level", head]
    out += [scored(row, "<- best" if row.level == level else "") for row in table.itertuples()]
    best = table[table["level"] == level].iloc[0]
    near = table.loc[table["match"] >= best["match"] - 0.02, "level"]
    out.append(f"  the best match is at a gust of {level} mph or more: the flag marks {int(best['flagged'])} games against the gamebook's {there}, "
               f"and {int(best['both'])} are the same games")
    out.append(f"  levels within 0.02 of that match: {', '.join(str(int(one)) for one in near)}")
    spread = level_spread(earlier, seed=seed, resamples=resamples)
    if spread:
        out.append(f"  resampling the games puts the best level between {spread[0]:.0f} and {spread[1]:.0f} mph nine times in ten")
    only = known[(known["gust_mph"] >= level) & ~known["windy"]]
    if len(only):
        out.append(f"  the {len(only)} games the gusts add at that level: the gamebook's wind averaged {only['book_wind'].mean():.1f} mph and was above "
                   f"{BOOK_WINDY_MPH} in {int(only['book_windy'].sum())}")
    lines = flag_table(earlier, WIND_LEVELS, at_or_above)
    line = best_level(lines)
    out += ["", "  a steady line with no gusts in it, for comparison: the source's wind at kickoff, a whole number of mph, at or above the level", head]
    for row in lines.itertuples():
        notes = (["<- best"] if row.level == line else []) + (["the line the card held for part of 2026-12-09"] if row.level == TRIED_LINE_MPH else []) \
            + ([f"the gamebook's own line, above {BOOK_WINDY_MPH} mph"] if row.level == BOOK_WINDY_MPH + 1 else [])
        out.append(scored(row, ", ".join(notes)))
    if line is not None:
        row = lines[lines["level"] == line].iloc[0]
        out.append(f"  the steady line matches best at {line} mph or more: {int(row['flagged'])} flagged, {int(row['both'])} right, match {row['match']:.3f} "
                   f"against the gust rule's {best['match']:.3f}. A match with the gamebook's wind is not a shift in what teams did: check 3 sets the")
        out.append("  games of the two rules side by side")
    checked = marks(this)
    if len(checked):
        flag, tried, truth = with_gusts(checked, level), at_or_above(checked, TRIED_LINE_MPH), checked["book_windy"].to_numpy(dtype=bool)
        out.append(f"  checked on {current}, which the level was not found on: {len(checked)} open-air games, {int(truth.sum())} with gamebook wind "
                   f"above {BOOK_WINDY_MPH} mph; the flag marks {int(flag.sum())}, {int((flag & truth).sum())} of them right "
                   f"(the steady {TRIED_LINE_MPH} mph line: {int(tried.sum())}, {int((tried & truth).sum())} right)")
    held = fetch_weather.GUST_FLAG_MPH
    out.append(f"  fetch_weather.GUST_FLAG_MPH is {held}: " + ("it holds the level found here" if held == level else f"CHANGE IT to {level}"))
    return out + [""]


def average_lines(rows: pd.DataFrame, flagged: list[int]) -> list[str]:
    recent = rows["season"].isin(flagged)
    groups = (("open air, calm", calm(rows)), ("roofed", rows["roofed"]), (RAIN_BOOK, rows["book_rain"]), (RAIN_SOURCE, rows["src_rain"]),
              (RAIN_FLAG, rows["flag_rain"] & recent), (SNOW_BOOK, rows["book_snow"]), (SNOW_SOURCE, rows["src_snow"]),
              (SNOW_FLAG, rows["flag_snow"] & recent), (WIND_BOOK, rows["book_windy"]), (WIND_FLAG, rows["flag_wind"]))
    out = ["4. WHAT TEAMS DID, PLAIN AVERAGES (no adjustment: different teams play in different weather)",
           f"  {'group':<34}{'games':>6}{'run rate':>10}{'pass att':>10}{'rec yards':>11}{'plays':>8}{'yds/att':>9}"]
    for name, mask in groups:
        part = rows[mask]
        out.append(f"  {name:<34}{part['game_id'].nunique():>6}" + ("" if part.empty else
                   f"{part['run_rate'].mean():>10.1%}{part['pass_att'].mean():>10.1f}{part['rec_yds'].mean():>11.1f}{part['plays'].mean():>8.1f}"
                   f"{part['rec_yds'].sum() / part['pass_att'].sum():>9.2f}"))
    return out + [""]


def check_lines(checked: dict | None) -> list[str]:
    if not checked:
        return []
    labels = {measure: (label, scale, unit) for measure, label, scale, unit in MEASURES}
    out = ["  check 1, season by season: the gamebook's rows with each season fitted on its own (games in brackets)"]
    for measure in MAIN:
        label, scale, unit = labels[measure]
        for name, by_season in checked["seasons"][measure].items():
            each = "   ".join(f"{season} {signed(found.shift, scale) if found.games else '-':>6} ({found.games:>2})"
                              for season, found in sorted(by_season.items()))
            out.append(f"  {label:<17}{name:<29}{each}")
    for key, title in (("stadium", ["check 2, within the stadium: the gamebook's fit with each stadium's own level taken out as well"]),
                       ("flag", ["check 3, the card's wind flag: the games it marks in two halves each way, and beside them the steady line the card held for",
                                 f"  part of 2026-12-09 (the source's wind at kickoff of {TRIED_LINE_MPH} mph or more, whatever the gusts), whole and in "
                                 "halves each way. Each group is fitted with the source's rain and snow"])):
        if checked.get(key):
            out += ["", *(f"  {line}" for line in title), TABLE_HEAD]
            for measure in MAIN:
                label, scale, unit = labels[measure]
                out += [table_line(label, name, found, scale, unit) for name, found in checked[key][measure].items()]
    return out + [""]


def within_lines(within: dict, flagged: list[int]) -> list[str]:
    out = ["5. WITHIN EACH TEAM: a team's games in the weather against its own open-air games without it that season",
           "  (each team's level and each opponent's level that season, the spread, the week and the playoffs are taken out;",
           "   rain, snow and wind are fitted together, so each row is that kind of weather with the other two held fixed;",
           f"   the card's rain and snow flags are fitted on {years(flagged) if flagged else 'no season'} only, where the chance is on file)",
           TABLE_HEAD]
    for measure, label, scale, unit in MEASURES:
        out += [table_line(label, name, within[measure].get(name, NOTHING), scale, unit) for name in ORDER] + [""]
    out += ["  the wind as a number instead of a line at 15 mph (every open-air game counts, so this has more to go on):", TABLE_HEAD]
    for measure, label, scale, unit in MEASURES:
        out += [table_line(label, name, within[measure].get(name, NOTHING), scale, unit) for name in (BOOK_SLOPE, SOURCE_SLOPE)]
    return out + [""]


MODEL_HEAD = (f"  {'':<65} | {'against roofed games':<50}| against open-air games without that weather",
              f"  {'measure':<27}{'weather':<32}{'games':>6} |{'shift':>10}{'95% interval':>17}{'by luck':>9}  {'firm?':<13}|"
              f"{'shift':>10}{'95% interval':>17}{'by luck':>9}  firm?")


def half(found: Found, scale: float, unit: str) -> str:
    return f"{signed(found.shift, scale, unit):>10}{span(found, scale):>17}{found.luck:>9.1%}  {verdict(found):<13}"


def pair_line(label: str, name: str, found: dict, scale: float, unit: str) -> str:
    """A row of the model's table: one kind of weather against roofed games, and against open-air games without it."""
    plain, roofed = found.get(name, NOTHING), found.get(vs_roofed(name), NOTHING)
    start = f"  {label:<27}{name:<32}{plain.games:>6} |"
    if "too few games" in (verdict(plain), verdict(roofed)):
        return start + "   too few games to measure"
    return f"{start}{half(roofed, scale, unit)}|{half(plain, scale, unit)}".rstrip()


def model_lines(against: dict) -> list[str]:
    out = [f"6. AGAINST THE MODEL: what happened minus what the model projected from earlier games (weeks {FIRST_WEEK} on)",
           "  (each row is how far that kind of weather moved the model's miss, with each season's own average miss taken out and the",
           "   three kinds fitted together. It is set against two things: roofed games, and open-air games without that weather. A",
           "   weather game is an open-air game, so the second cannot be a roof's doing. \"The roof itself\" is the gap between the two.)"]
    for column, label, scale, unit, which in MODEL_MISSES:
        part = against.get(column)
        if not part:
            out += ["", f"  {label}: not measured. The model projects a player from the season's snap counts and weekly player stats,",
                    "  and no season here has both files."]
            continue
        yardstick = part["found"].get(YARDSTICK, NOTHING)
        out += ["", f"  {label}: seasons {years(part['seasons'])}, {part['games']} games, {part['rows']:,} rows. The model's average miss: "
                    f"{signed(part['roofed'], scale, unit)} in roofed games ({part['roofed_games']} games), {signed(part['base'], scale, unit)} in open-air "
                    f"games without weather ({part['base_games']} games)",
                f"  the roof itself, roofed games against open-air games without weather: {signed(yardstick.shift, scale, unit)} "
                f"({span(yardstick, scale)}), {verdict(yardstick)}", *MODEL_HEAD]
        out += [pair_line(label, name, part["found"], scale, unit) for name in ORDER if name != YARDSTICK]
    return out + [""]


RESULTS = {"amount": "the amount rule is firmer", "chance": "the chance rule is firmer",
           "neither": "neither rule is firmer: the two score the same on all three", "mixed": "mixed: each rule scores higher on a different one of the three"}


def rain_verdict(rain: dict) -> list[str]:
    """Which rain rule came out firmer, and whether fetch_weather's rain flag goes by it."""
    held, found = rain_flag_held(), rain["firmer"]
    tail = "it holds the firmer rule" if held == found else f"CHANGE IT to the {found}" if found in ("amount", "chance") \
        else "nothing here says to change it"
    return [f"  result: {RESULTS[found]}", "  fetch_weather's rain flag goes by " + (f"the {held}" if held != "another rule" else held) + f": {tail}"]


def rain_lines(rain: dict | None, weather: pd.DataFrame) -> list[str]:
    out = ["7. THE CARD'S RAIN FLAG: BY THE CHANCE OR BY THE AMOUNT"]
    if not rain:
        return out + ["  not measured: this needs a season that has both its player files and the chance of rain in the source's archive", ""]
    match = rain_match(weather, rain["seasons"])
    out += [f"  (seasons {years(rain['seasons'])}: the ones whose chance of rain is on file, so both rules are read on the same games)",
            f"  by the chance: the chance of rain or snow reached {fetch_weather.LIKELY_CHANCE}% in one of the game's hours, and the forecast's amounts "
            "were rain",
            f"  by the amount: the forecast had at least {WET_INCHES} inches of water over the game, and under {SNOW_INCHES} inches of snow", "",
            f"  against the gamebook, every week: {match['games']} open-air games, {match['named']} whose gamebook names rain",
            f"  {'rule':<16}{'flagged':>9}{'both':>6}{'false alarms':>14}{'missed':>8}{'false alarm share':>19}{'match':>8}"]
    for rule, _, _ in RAIN_RULES:
        row = match["rules"][rule]
        share = f"{row['false'] / row['flagged']:.0%}" if row["flagged"] else "-"
        out.append(f"  {'by the ' + rule:<16}{row['flagged']:>9}{row['both']:>6}{row['false']:>14}{row['missed']:>8}{share:>19}{row['match']:>8.3f}")
    named = match["named_in"]
    out += [f"  both rules mark {match['both']} games (the gamebook names rain in {named['both']}), the amount alone {match['amount']} "
            f"({named['amount']}), the chance alone {match['chance']} ({named['chance']})", "",
            f"  against the model's projection for a player, weeks {FIRST_WEEK} on. Each rule is fitted with the card's snow flag and wind flag, and the",
            "  three rows after them are the same games split three ways in one fit. The gamebook's row is its own rain on these seasons.", *MODEL_HEAD]
    measured = [(column, label, scale, unit) for column, label, scale, unit, which in MODEL_MISSES if which == "players"]
    for column, label, scale, unit in measured:
        part = rain["misses"].get(column)
        out += [pair_line(label, name, part["found"], scale, unit) for name in RAIN_ROWS] + [""] if part \
            else [f"  {label}: nobody has the role for it in those seasons", ""]
    if rain["earlier"]:
        out += [f"  the amount rule on {years(rain['earlier'])}, which {'has' if len(rain['earlier']) == 1 else 'have'} no chance on file "
                "(fitted with the source's snow and the card's wind flag):",
                *MODEL_HEAD]
        out += [pair_line(label, RAIN_AMOUNT, (rain["misses"].get(column) or {}).get("earlier") or {}, scale, unit)
                for column, label, scale, unit in measured] + [""]
    out += ["  how the two are compared (written into this file before the numbers were run): on each of the three a rule scores 2 when its shift",
            "  is FIRM against both roofed games and open-air games without it, 1 when it is at least leaning against both, and 0 otherwise, or",
            "  when it points the other way from the gamebook's rain on these seasons. A rule is firmer when it scores higher on at least one",
            "  of the three and lower on none."]
    for column, label, _, _ in measured:
        part = rain["misses"].get(column)
        if part:
            out.append(f"    {label:<27}" + "; ".join(f"by the {rule} {part['scores'][rule]} ({SCORES[part['scores'][rule]]})" for rule, _, _ in RAIN_RULES))
    return out + rain_verdict(rain) + [""]


def short_lines(within: dict, against: dict, rain: dict | None = None) -> list[str]:
    hows = ("by the gamebook", "by the source", "by the card's flag")

    def brief(found: Found, scale: float, unit: str) -> str:
        return f"{signed(found.shift, scale, unit)} ({span(found, scale)}), {verdict(found)}"

    def kinds(found: dict, scale: float, unit: str) -> list[str]:
        lines = []
        for kind, names in KINDS:
            for start, name, how in zip((f"    {kind:<6}", " " * 10, " " * 10), names, hows):
                if name:
                    lines.append(f"{start}{how + ':':<20}{said(found.get(name, NOTHING), scale, unit)}")
        yardstick = found.get(YARDSTICK, NOTHING)
        return lines + [f"    the yardstick, roofed games:  {signed(yardstick.shift, scale, unit)} ({span(yardstick, scale)}), {verdict(yardstick)}"]

    def pairs(found: dict, scale: float, unit: str) -> list[str]:
        lines = []
        for kind, names in KINDS:
            for start, name, how in zip((f"    {kind:<6}", " " * 10, " " * 10), names, hows):
                plain, roofed = found.get(name, NOTHING), found.get(vs_roofed(name or ""), NOTHING)
                if name and "too few games" in (verdict(plain), verdict(roofed)):
                    lines.append(f"{start}{how + ':':<20}{said(plain, scale, unit)}")
                elif name:
                    lines.append(f"{start}{how + ':':<20}{plain.games} games; against roofed games {brief(roofed, scale, unit)}; "
                                 f"against open air without it {brief(plain, scale, unit)}")
        yardstick = found.get(YARDSTICK, NOTHING)
        return lines + [f"    the roof itself, roofed games against open-air games without weather: {brief(yardstick, scale, unit)}"]

    out = ["8. THE SHORT VERSION", "  within each team (section 5):"]
    for measure, label, scale, unit in sorted((one for one in MEASURES if one[0] in MAIN), key=lambda one: MAIN.index(one[0])):
        out += [f"  {label}"] + kinds(within[measure], scale, unit)
    out.append("  against the model (section 6):")
    for column, label, scale, unit, _ in MODEL_MISSES:
        part = against.get(column)
        out += [f"  {label} ({years(part['seasons'])})"] + pairs(part["found"], scale, unit) if part else [f"  {label}: not measured (no player files)"]
    if rain:
        out.append(f"  the card's rain flag, by the chance or by the amount (section 7, {years(rain['seasons'])}):")
        for column, label, scale, unit, _ in MODEL_MISSES:
            part = rain["misses"].get(column)
            if part:
                out.append(f"  {label}")
                for rule, _, name in RAIN_RULES:
                    plain, roofed = part["found"].get(name, NOTHING), part["found"].get(vs_roofed(name), NOTHING)
                    out.append(f"    {'by the ' + rule + ':':<20}" + (said(plain, scale, unit) if "too few games" in (verdict(plain), verdict(roofed)) else
                               f"{plain.games} games; against roofed games {brief(roofed, scale, unit)}; against open air without it "
                               f"{brief(plain, scale, unit)}"))
        out += rain_verdict(rain)
    return out + ["", "  How to read it. Every row is its own test, and with this many rows a few would come out FIRM by luck alone, so a",
                  "  FIRM beside rows that are not is weak evidence, and a kind of weather is only settled when the gamebook's row and the",
                  "  card's row agree. The gamebook's rows say what the weather did. The card's rows say what a flag on the board would",
                  "  have caught. Within teams, the yardstick is roofed games against open-air games with none of that weather: a shift",
                  "  no bigger than it is not evidence. Against the model, each kind of weather is set against roofed games and against",
                  "  open-air games without it. The second cannot be a roof's doing, and a shift that showed against roofed games alone",
                  "  would be the roof and not the weather, so a kind counts when it shows against both. The past weather here is what",
                  "  the source said within hours of kickoff; the board's forecast is pulled up to 60 hours ahead and will be less exact."]


def report(weather: pd.DataFrame, rows: pd.DataFrame, within: dict, against: dict, current: int, pulled: str, left_out: int = 0,
           missing: list[int] | None = None, checked: dict | None = None, seed: int = 7, resamples: int = RESAMPLES,
           rain: dict | None = None) -> list[str]:
    outside, seasons, flagged = weather[weather["open_air"]], sorted(int(season) for season in weather["season"].unique()), flag_seasons(weather)
    last = weather[weather["season"] == current]
    out = [f"WEATHER BACK-TEST | seasons {years(seasons)}" + (f" ({current} through week {int(last['week'].max())})" if len(last) else "")
           + f" | {len(weather)} games at a team's own stadium, playoffs included: {len(outside)} open air, {int(weather['roofed'].sum())} roofed",
           f"past weather: Open-Meteo's archive of its forecasts, last pulled {pulled}; the gamebook's line for "
           f"{int(outside['book_temp'].notna().sum())} of the {len(outside)} open-air games"]
    if missing:
        out.append(f"not on this machine: the play-by-play of {years(missing)}. Fetch it with: python src/backtest_weather.py --download")
    if left_out:
        out.append(f"left out: {left_out} open-air game{'' if left_out == 1 else 's'} the source has no weather for yet")
    out.append("")
    return (out + count_lines(weather, flagged) + source_lines(weather, flagged) + wind_lines(weather, current, seed, resamples)
            + average_lines(rows, flagged) + within_lines(within, flagged) + check_lines(checked) + model_lines(against)
            + rain_lines(rain, weather) + short_lines(within, against, rain))


class Gathered(NamedTuple):
    weather: pd.DataFrame  # one row per game
    rows: pd.DataFrame  # one row per team per game
    misses: pd.DataFrame  # the rows from week 5 on, with the model's misses for the team
    players: pd.DataFrame | None  # the model's misses for each player with a role, in the seasons that have the player files
    pulled: str  # when the newest of the past weather was pulled
    left_out: int  # open-air games the source has no weather for


def gather(current: int, refresh: bool = False) -> Gathered:
    """Everything the report is built from, for every season on this machine. fetch_weather.WeatherError when a
    season's past weather is not on disk and cannot be pulled."""
    schedule, players = nfl.load("schedules"), nfl.load("players", model.PLAYER_COLUMNS)
    weathers, rows, misses, players_, pulls, left_out = [], [], [], [], [], 0
    for season in seasons_here(current):
        games = played_at_home(schedule, season)
        outside = games[[fetch_weather.venue(row)[0] == fetch_weather.OUTDOORS for row in games.to_dict("records")]]
        hourly, pulled = history(season, outside, refresh)
        tables, plays, whole = season_tables(season, current, schedule, players)
        lines = plays[["game_id", "weather"]].drop_duplicates("game_id")
        weather = game_weather(games, hourly, dict(zip(lines["game_id"], lines["weather"])))
        left_out += int((~weather["measured"]).sum())
        weather = weather[weather["measured"]].reset_index(drop=True)
        season_rows = team_rows(tables, plays, weather)
        weathers.append(weather)
        rows.append(season_rows)
        misses.append(team_misses(tables, season_rows))
        if whole:
            players_.append(player_misses(tables, weather))
        pulls.append(pulled)
    return Gathered(pd.concat(weathers, ignore_index=True), pd.concat(rows, ignore_index=True), pd.concat(misses, ignore_index=True),
                    pd.concat(players_, ignore_index=True) if players_ else None, max(pulls), left_out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Did rain, snow or wind shift team run rate, pass attempts and receiving yards, "
                                                 "and did the model's projections for a player miss in that weather?")
    parser.add_argument("--refresh", action="store_true", help="pull the past weather again instead of reusing the copies on disk")
    parser.add_argument("--download", nargs="?", const="plays", choices=("plays", "players"),
                        help="fetch the earlier seasons' nflverse files first: their play-by-play (the default, about 85 MB), or "
                             "\"players\" for their snap counts and weekly player stats (about 4 MB)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    current = nfl.run_info()["current_season"]
    if args.download:
        print(f"nflverse files of the seasons before {current}, kept in {PAST_DIR.relative_to(nfl.DATA_DIR.parents[1])}:")
        if download(PLAYS if args.download == "plays" else PLAYER_FILES, current):
            return 1
    try:
        found = gather(current, args.refresh)
    except fetch_weather.WeatherError as error:
        print(f"The past weather could not be pulled from Open-Meteo: {error}")
        return 1
    flagged = flag_seasons(found.weather)
    within = shifts(found.rows, [measure for measure, *_ in MEASURES], TEAM_LEVELS, TEAM_NUMBERS, flagged)
    against = against_model(found.misses, found.players, flagged)
    missing = [season for season in PAST_SEASONS if season < current and season not in set(found.weather["season"])]
    for line in report(found.weather, found.rows, within, against, current, az(datetime.fromisoformat(found.pulled)), found.left_out, missing,
                       checks(found.rows), rain=rain_rules(found.players, flagged)):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
