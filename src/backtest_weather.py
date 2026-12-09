"""Back-test: did wind or rain shift a team's run rate, pass attempts and receiving yards this season?

    python src/backtest_weather.py            # the first run pulls the season's past weather, later runs reuse it
    python src/backtest_weather.py --refresh  # pull the past weather again

Nothing here changes pricing or any file the board reads. The weather is not used in pricing: this is the evidence
for deciding whether it should be.

The games. Every regular-season game played so far this season at a team's own stadium. Games at neutral sites are
left out. A game is "open air" when its stadium has no roof (fetch_weather.STADIUMS); every other game, under a fixed
roof or a retractable one whether it was open or shut, is "roofed" and counts as having no weather.

The weather, measured two ways so that one can check the other:

  the source    Open-Meteo's archive of its own forecasts, the same service and the same fields the board's game
                cards use, read with the same code (fetch_weather.at_kickoff): wind and temperature for the hour
                kickoff fell in, gusts and rain or snow for the four hours from it.
  the gamebook  what the home team wrote down for the official gamebook before kickoff, which nflverse carries in
                its play-by-play file as one line of text: a description, the temperature and the wind.

Which games count as what:

  windy          wind at kickoff above 15 mph: the game card's own rule (fetch_weather.WINDY_MPH)
  gusty          the source's strongest gust during the game was 30 mph or more
  wet            the source had at least 0.01 inches of rain or melted snow during the game; for the gamebook, its
                 description names rain, drizzle, showers, snow, sleet or flurries (a gamebook with no description
                 counts as not naming any)
  flag for rain  the source's chance of rain or snow reached 50% in one of the game's hours: the card's own rule

What is measured, for each team in each game (so every game gives two rows):

  run rate          rush attempts / (rush attempts + dropbacks), the model's own definition (model.build_tables)
  pass attempts     the official count: dropbacks that were not sacks
  receiving yards   the team's receiving yards, as the props are graded
  and, to help read those three: plays, and receiving yards per pass attempt

Two comparisons:

  1. Within each team. A straight-line fit with a term for every team's own level on offence, every opponent's own
     level on defence, the point spread (game script), the week of the season, whether the game was roofed, and the
     weather. Wind and rain go in together, so each is read with the other held fixed. A weather term is a team's
     games in that weather against its open-air games without it. This is the plain answer to "did the weather
     shift it".
  2. Against the model. What happened minus what the model projected from earlier games only, weeks 5 on, for the
     team (model.project_team) and for each receiver and tight end with a real role (model.backtest): the average
     miss in the weather minus the average miss in every game with no weather. This is the answer that matters for
     pricing: it is the miss a weather term would remove.

How firm, two ways that have to agree:

  the interval  the 2.5th to 97.5th percentile of the shift over 2,000 resamplings of whole games, the way the other
                back-tests do it (both teams in a game share its weather, so they are drawn together)
  by luck       the games swap their weather at random 2,000 times; this is how often a swap shows a shift at least
                as big as the real one

A shift is FIRM when the interval does not include zero and luck matches it less than 5% of the time, "leaning" when
only one of the two says so, and not firm otherwise. A group of fewer than 5 games is not measured at all.

The yardstick. Roofed games and calm open-air games both have no weather, so the shift between those two is not
weather. It is printed beside every measure: a weather shift no bigger than the yardstick is not evidence.

The past weather is pulled once per stadium for the whole season (20 calls) and kept in data/weather/, which is not
committed. It is Open-Meteo's data: Weather data by Open-Meteo.com, https://open-meteo.com/, licence CC BY 4.0.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta
from typing import NamedTuple

import numpy as np
import pandas as pd

import fetch_nflverse as nfl
import fetch_weather
import model
from common import az, utc_now

RESAMPLES = 2000
MIN_GAMES = 5  # a group with fewer games than this is counted and not measured
LUCK = 0.05  # a shift that random swaps match less often than this counts as beating luck
WET_INCHES = 0.01  # the source's rain and melted snow over the game from which a game counts as wet
GUSTY_MPH = 30
WET_WORDS = ("rain", "drizzle", "shower", "snow", "sleet", "flurr", "wintry")  # in the gamebook's description
FIRST_WEEK = 5  # the model's own back-test projects from week 5 on (model.backtest)
WEATHER_GROUPS = ("windy", "gusty", "wet", "flag_wet", "book_windy", "book_wet_game")
MEASURES = (("run_rate", "run rate", 100.0, "pts"), ("pass_att", "pass attempts", 1.0, ""), ("rec_yds", "receiving yards", 1.0, ""),
            ("plays", "plays", 1.0, ""), ("ypa", "rec yards per attempt", 1.0, ""))
MAIN = ("run_rate", "pass_att", "rec_yds")  # the three that were asked about; the other two help read them
SOURCE_WIND, BOOK_WIND = "wind above 15 mph (source)", "wind above 15 mph (gamebook)"
SOURCE_WET, BOOK_WET, FLAG_WET = "wet (source)", "rain named (gamebook)", "flagged for rain (source)"
GUSTS = f"gusts {GUSTY_MPH}+ mph (source)"
SOURCE_SLOPE, BOOK_SLOPE = "each 5 mph of wind (source)", "each 5 mph of wind (gamebook)"
YARDSTICK = "yardstick: roofed, no weather"
# the terms fitted together, and the names of the ones that are printed from that fit
FITS = ((("windy", "wet"), (SOURCE_WIND, SOURCE_WET)), (("book_windy", "book_wet_game"), (BOOK_WIND, BOOK_WET)),
        (("windy", "flag_wet"), (None, FLAG_WET)), (("gusty", "wet"), (GUSTS, None)))
SLOPES = ((SOURCE_SLOPE, "wind", "wet"), (BOOK_SLOPE, "book_wind_mph", "book_wet_game"))
MODEL_MISSES = (("miss_run_rate", "team run rate", 100.0, "pts", "teams"), ("miss_dropbacks", "team dropbacks", 1.0, "", "teams"),
                ("miss_rec_yds", "receiving yards, a player", 1.0, "", "players"), ("miss_rec", "receptions, a player", 1.0, "", "players"))
MODEL_GROUPS = ((SOURCE_WIND, "windy"), (BOOK_WIND, "book_windy"), (GUSTS, "gusty"), (SOURCE_WET, "wet"), (BOOK_WET, "book_wet_game"),
                (FLAG_WET, "flag_wet"))
ORDER = (SOURCE_WET, BOOK_WET, FLAG_WET, SOURCE_WIND, BOOK_WIND, GUSTS, YARDSTICK)  # the rows of a table, top to bottom


class Found(NamedTuple):
    shift: float
    low: float  # the 2.5th percentile of the shift over resampled games
    high: float  # the 97.5th
    luck: float | None  # how often random swaps showed a shift at least this big; None when none were run
    games: int  # the games the shift is measured on


# ------------------------------------------------------------- the past weather


def history_file(season: int):
    return fetch_weather.WEATHER_DIR / f"history_{season}.json"


def history(season: int, games: pd.DataFrame, refresh: bool = False) -> tuple[dict[str, dict[int, dict]], str]:
    """Each open-air stadium's hourly weather for the season so far, {stadium_id: {hour: {field: value}}}, and when
    it was pulled: from the copy in data/weather/ when it covers these games, from Open-Meteo otherwise."""
    first = games["kick"].min().strftime("%Y-%m-%d")
    last = (games["kick"].max() + timedelta(hours=fetch_weather.GAME_HOURS + 1)).strftime("%Y-%m-%d")
    stadiums = sorted(set(games["stadium_id"]))
    path = history_file(season)
    if not refresh and path.exists():
        kept = json.loads(path.read_text(encoding="utf-8"))
        if kept.get("first_day") == first and kept.get("last_day") == last and set(stadiums) <= set(kept.get("stadiums", {})):
            return {key: {int(hour): values for hour, values in hours.items()} for key, hours in kept["stadiums"].items()}, kept["pulled_utc"]
    pulled = {}
    for key in stadiums:
        pulled[key] = fetch_weather.ask(fetch_weather.HISTORY_URL, [fetch_weather.STADIUMS[key][1:]], first, last)[0]
        time.sleep(0.3)  # twenty calls, a few a second: far inside the service's limits
    when = utc_now().isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"pulled_utc": when, "source": fetch_weather.SOURCE, "first_day": first, "last_day": last,
                                "stadiums": pulled}), encoding="utf-8", newline="\n")
    return pulled, when


def read_gamebook(text) -> dict:
    """The gamebook's weather line, 'Rain Temp: 33° F, Humidity: 97%, Wind: NE 19 mph', as its description, its
    temperature, its wind in mph (0 for "calm") and whether the description names rain or snow. Whatever the line
    does not say is None; a line with no description names nothing, so it counts as not wet."""
    if not isinstance(text, str) or not text.strip():
        return {"book_said": None, "book_temp": None, "book_wind": None, "book_wet": None}
    said_ = re.split(r"\s*Temp:", text, maxsplit=1)[0].strip() if "Temp:" in text else text.strip()
    temp = re.search(r"Temp:\s*(-?\d+)", text)
    wind = re.search(r"Wind:\s*[A-Za-z]*\s*(\d+)", text)
    still = re.search(r"Wind:\s*calm", text, flags=re.IGNORECASE)
    return {"book_said": said_, "book_temp": float(temp.group(1)) if temp else None,
            "book_wind": float(wind.group(1)) if wind else 0.0 if still else None,
            "book_wet": any(word in said_.lower() for word in WET_WORDS)}


def game_weather(games: pd.DataFrame, hourly: dict[str, dict[int, dict]], gamebook: dict[str, str]) -> pd.DataFrame:
    """One row per game: where it was played (open air or roofed), the source's numbers and the gamebook's, and the
    groups it falls in. `games` are schedule rows with "kick"; a roofed game has no weather and is in no group. An
    open-air game the source has no numbers for has "measured" False and is in no group either: leave it out."""
    rows = []
    for game in games.to_dict("records"):
        roof = fetch_weather.venue(game)[0]
        row = {"game_id": game["game_id"], "week": game["week"], "open_air": roof == fetch_weather.OUTDOORS, "roof": roof}
        if row["open_air"]:
            source = fetch_weather.at_kickoff(hourly.get(game["stadium_id"], {}), game["kick"].to_pydatetime()) or {}
            row.update(source, **read_gamebook(gamebook.get(game["game_id"])))
        rows.append(row)
    table = pd.DataFrame(rows)
    for column in ("temp_f", "wind_mph", "gust_mph", "wind_avg_mph", "precip_chance", "precip_in", "snow_in", "book_temp", "book_wind"):
        table[column] = pd.to_numeric(table[column], errors="coerce") if column in table else np.nan
    for column in ("book_said", "book_wet"):
        if column not in table:
            table[column] = None
    outside = table["open_air"]
    table["measured"] = ~outside | table["wind_mph"].notna()
    table["windy"] = outside & (table["wind_mph"] > fetch_weather.WINDY_MPH)
    table["gusty"] = outside & (table["gust_mph"] >= GUSTY_MPH)
    table["wet"] = outside & (table["precip_in"] >= WET_INCHES)
    table["flag_wet"] = outside & (table["precip_chance"] >= fetch_weather.LIKELY_CHANCE)
    table["book_windy"] = outside & (table["book_wind"] > fetch_weather.WINDY_MPH)
    table["book_wet_game"] = outside & table["book_wet"].map(lambda named: isinstance(named, (bool, np.bool_)) and bool(named))
    table["roofed"] = ~outside
    table["wind"] = table["wind_mph"].where(outside, 0.0).fillna(0.0)  # mph at kickoff; a roofed game has none
    table["book_wind_mph"] = table["book_wind"].where(outside, 0.0).fillna(0.0)
    return table


def calm(table: pd.DataFrame) -> pd.Series:
    """The open-air games with no wind, gusts or rain by any measure."""
    return table["open_air"] & ~table[list(WEATHER_GROUPS)].any(axis=1)


def quiet(table: pd.DataFrame) -> pd.Series:
    """Every game with no weather: the roofed ones and the calm open-air ones."""
    return table["roofed"] | calm(table)


# ---------------------------------------------------------------- the measures


def team_rows(t: model.Tables, official: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """One row per team per game in `weather`: what the team did, the spread, and the game's weather. `official` is
    the player-week file's rows for the season, which hold the official pass attempts and receiving yards."""
    stats = official.groupby(["game_id", "team"], as_index=False).agg(pass_att=("attempts", "sum"), rec_yds=("receiving_yards", "sum"))
    rows = t.team_games.merge(stats, on=["game_id", "team"], how="left").merge(weather.drop(columns="week"), on="game_id")
    rows["run_rate"] = rows["rush_att"] / rows["plays"]
    rows["ypa"] = rows["rec_yds"] / rows["pass_att"]
    rows["fav"] = rows["fav"].fillna(0.0)
    return rows


def effect(rows: pd.DataFrame, measure: str, terms: list[str], seed: int = 7, resamples: int = RESAMPLES) -> dict[str, Found]:
    """How much `measure` moved with each of `terms` (and with "roofed", the yardstick): a straight-line fit with a
    column for every team, every opponent but one, the spread, the week, roofed and the terms. Each shift comes with
    its interval over resampled games; each of `terms` also with how often it is matched when the open-air games
    swap their weather at random."""
    rows = rows.dropna(subset=[measure]).reset_index(drop=True)
    fixed = np.column_stack([pd.get_dummies(rows["team"], dtype=float).to_numpy(),
                             pd.get_dummies(rows["opponent"], dtype=float).to_numpy()[:, 1:],
                             rows[["fav", "week", "roofed"]].to_numpy(dtype=float)])
    moving = rows[terms].to_numpy(dtype=float)
    x, y, count = np.column_stack([fixed, moving]), rows[measure].to_numpy(dtype=float), len(terms)
    fitted = np.linalg.lstsq(x, y, rcond=None)[0][-(count + 1):]  # roofed, then the terms
    codes, names = pd.factorize(rows["game_id"])
    size, rng = len(names), np.random.default_rng(seed)

    # resampling whole games: each game's share of X'X and X'y, added up for the games drawn
    squares, crosses, carries = np.zeros((size, x.shape[1], x.shape[1])), np.zeros((size, x.shape[1])), np.zeros((size, count))
    np.add.at(squares, codes, x[:, :, None] * x[:, None, :])
    np.add.at(crosses, codes, x * y[:, None])
    np.add.at(carries, codes, np.abs(moving))
    draws = []
    for _ in range(resamples):
        times = np.bincount(rng.integers(0, size, size=size), minlength=size).astype(float)
        if ((times[:, None] * carries).sum(axis=0) == 0).any():
            continue  # a draw with no game in one of the groups cannot measure it
        draws.append(np.linalg.lstsq(np.tensordot(times, squares, axes=1), times @ crosses, rcond=None)[0][-(count + 1):])
    low, high = np.percentile(np.array(draws), [2.5, 97.5], axis=0) if draws else np.full((2, count + 1), np.nan)

    # the swaps: the open-air games trade their weather among themselves and everything else stays as it was
    inverse = np.linalg.pinv(fixed)
    target, per_game = y - fixed @ (inverse @ y), np.zeros((size, count))  # what the fixed columns do not explain
    per_game[codes] = moving  # both teams in a game have the same weather
    open_air = np.flatnonzero(np.bincount(codes, weights=1.0 - rows["roofed"].to_numpy(dtype=float), minlength=size) > 0)
    matched = np.zeros(count)
    for _ in range(resamples):
        swapped = per_game.copy()
        swapped[open_air] = per_game[rng.permutation(open_air)]
        spread = swapped[codes]
        matched += np.abs(np.linalg.lstsq(spread - fixed @ (inverse @ spread), target, rcond=None)[0]) >= np.abs(fitted[1:]) - 1e-12
    luck = (matched + 1) / (resamples + 1)

    out = {"roofed": Found(float(fitted[0]), float(low[0]), float(high[0]), None, int(rows.loc[rows["roofed"] != 0, "game_id"].nunique()))}
    for index, term in enumerate(terms, start=1):
        out[term] = Found(float(fitted[index]), float(low[index]), float(high[index]), float(luck[index - 1]),
                          int(rows.loc[rows[term] != 0, "game_id"].nunique()))
    return out


def gap(values, games, group, rest, seed: int = 7, resamples: int = RESAMPLES) -> Found:
    """The average of `values` over the rows in `group` minus the average over the rows in `rest`, its interval over
    resampled games, and how often the gap is matched when the games of the two sets swap sets at random. Rows are
    drawn and swapped a whole game at a time; a game's rows are all in one set."""
    values, group, rest = np.asarray(values, dtype=float), np.asarray(group, dtype=bool), np.asarray(rest, dtype=bool)
    codes, names = pd.factorize(np.asarray(games))
    size, rng = len(names), np.random.default_rng(seed)
    sums = [np.bincount(codes, weights=values * mask, minlength=size) for mask in (group, rest)]
    counts = [np.bincount(codes, weights=mask.astype(float), minlength=size) for mask in (group, rest)]
    in_group = int((counts[0] > 0).sum())
    if not group.any() or not rest.any():
        return Found(float("nan"), float("nan"), float("nan"), None, in_group)
    shift = float(values[group].mean() - values[rest].mean())
    picks = rng.integers(0, size, size=(resamples, size))
    totals = [count[picks].sum(axis=1) for count in counts]
    fine = (totals[0] > 0) & (totals[1] > 0)
    draws = sums[0][picks].sum(axis=1)[fine] / totals[0][fine] - sums[1][picks].sum(axis=1)[fine] / totals[1][fine]
    pool = np.flatnonzero(counts[0] + counts[1] > 0)  # the games in either set
    total, number, marked = (sums[0] + sums[1])[pool], (counts[0] + counts[1])[pool], counts[0][pool] > 0
    matched = 0
    for _ in range(resamples):
        swapped = rng.permutation(marked)
        there = total[swapped].sum() / number[swapped].sum() - total[~swapped].sum() / number[~swapped].sum()
        matched += abs(there) >= abs(shift) - 1e-12
    return Found(shift, float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), (matched + 1) / (resamples + 1), in_group)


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


def within_team(rows: pd.DataFrame, open_air_games: int, seed: int = 7, resamples: int = RESAMPLES) -> dict[str, dict[str, Found]]:
    """For every measure: each kind of weather's shift within teams, the yardstick, and the shift for each 5 mph
    more wind at kickoff by the source and by the gamebook."""
    out = {}
    for measure, *_ in MEASURES:
        found = {}
        for number, (terms, names) in enumerate(FITS):
            fitted = effect(rows, measure, list(terms), seed, resamples)
            found.update({name: fitted[term] for term, name in zip(terms, names) if name})
            if number == 0:
                found[YARDSTICK] = fitted["roofed"]
        for name, term, other in SLOPES:
            slope = effect(rows, measure, [term, other], seed, resamples)[term]
            found[name] = Found(slope.shift * 5, slope.low * 5, slope.high * 5, slope.luck, open_air_games)
        out[measure] = found
    return out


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


def receiver_misses(t: model.Tables, weather: pd.DataFrame, first_week: int = FIRST_WEEK) -> pd.DataFrame:
    """Every receiver and tight end the model's back-test projects with a real role (3 or more targets a game), from
    `first_week` on: his receiving yards and receptions minus his projection, with his game's weather."""
    played = model.backtest(t, first_week)
    role = played["position"].isin(["WR", "TE"]) & (played["raw_targets"] >= model.MIN_ROLE["targets"])
    kept = played[role].merge(weather.drop(columns="week"), on="game_id")
    return kept.assign(miss_rec_yds=kept["a_rec_yds"] - kept["p_rec_yds"], miss_rec=kept["a_rec"] - kept["p_rec"])


def against_model(misses: pd.DataFrame, receivers: pd.DataFrame, seed: int = 7, resamples: int = RESAMPLES) -> dict[str, dict]:
    """For each of the model's misses: its average in the games with no weather, and each kind of weather's gap from
    that. The yardstick here is roofed games against calm open-air games."""
    out = {}
    for column, _, _, _, which in MODEL_MISSES:
        table = misses if which == "teams" else receivers
        base = quiet(table).to_numpy()
        found = {name: gap(table[column], table["game_id"], table[group].to_numpy(), base, seed, resamples) for name, group in MODEL_GROUPS}
        found[YARDSTICK] = gap(table[column], table["game_id"], table["roofed"].to_numpy(), calm(table).to_numpy(), seed,
                               resamples)._replace(luck=None)  # read from its interval alone, like the yardstick within teams
        out[column] = {"base": float(table.loc[base, column].mean()), "base_games": int(table.loc[base, "game_id"].nunique()),
                       "base_rows": int(base.sum()), "found": found}
    return out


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


def report(season: int, weather: pd.DataFrame, rows: pd.DataFrame, within: dict, against: dict, pulled: str, left_out: int = 0) -> list[str]:
    outside = weather[weather["open_air"]]
    out = [f"WEATHER BACK-TEST | season {season} | weeks {int(weather['week'].min())}-{int(weather['week'].max())} | "
           f"{len(weather)} games at a team's own stadium: {len(outside)} open air, {int(weather['roofed'].sum())} roofed",
           f"past weather: Open-Meteo's archive of its forecasts, pulled {pulled}; the gamebook's line for "
           f"{int(outside['book_wind'].notna().sum())} of the {len(outside)} open-air games"]
    if left_out:
        out.append(f"left out: {left_out} open-air game{'' if left_out == 1 else 's'} the source has no weather for yet")
    out.append("")

    both_wet = outside["wet"] & outside["book_wet_game"]
    out += ["1. HOW MANY GAMES HAD WEATHER (open-air games)",
            f"  {'':<46}{'by the source':>15}{'by the gamebook':>18}{'by both':>10}"]
    for name, mine, theirs in (("wind at kickoff above 15 mph", "windy", "book_windy"), ("rain or snow", "wet", "book_wet_game"),
                               ("the card would have been flagged for rain", "flag_wet", "book_wet_game")):
        out.append(f"  {name:<46}{int(outside[mine].sum()):>15}{int(outside[theirs].sum()):>18}{int((outside[mine] & outside[theirs]).sum()):>10}")
    out += [f"  {f'gusts of {GUSTY_MPH} mph or more during the game':<46}{int(outside['gusty'].sum()):>15}",
            f"  {'snow':<46}{int((outside['snow_in'] > 0).sum()):>15}{int(outside['book_said'].fillna('').str.contains('snow|flurr', case=False).sum()):>18}",
            f"  {'none of these by either measure (calm)':<46}{int(calm(outside).sum()):>15}",
            f"  {int((outside['book_said'].fillna('') == '').sum())} of the gamebooks give no description; they count as not naming rain", ""]

    both = outside.dropna(subset=["wind_mph", "book_wind"])
    out.append("2. THE SOURCE AGAINST THE GAMEBOOK (open-air games)")
    if len(both) > 2 and both["wind_mph"].nunique() > 1:
        slope, start = np.polyfit(both["wind_mph"], both["book_wind"], 1)
        out += [f"  temperature: correlation {outside['temp_f'].corr(outside['book_temp']):.2f}; the source averages {outside['temp_f'].mean():.0f}F "
                f"and the gamebook {outside['book_temp'].mean():.0f}F, so the hours are lined up right",
                f"  wind: correlation {both['wind_mph'].corr(both['book_wind']):.2f}; the source averages {both['wind_mph'].mean():.1f} mph and the "
                f"gamebook {both['book_wind'].mean():.1f}. On average the gamebook reads {start:.1f} + {slope:.2f} x the source"]
    blowy = outside[outside["book_windy"]]
    if len(blowy):
        each = "" if len(blowy) > 8 else (": the gamebook's " + ", ".join(f"{row.book_wind:.0f}" for row in blowy.itertuples())
                                          + " were the source's " + ", ".join(f"{row.wind_mph:.0f}" for row in blowy.itertuples()))
        out.append(f"  the {len(blowy)} games the gamebook had above 15 mph averaged {blowy['book_wind'].mean():.1f} mph there and "
                   f"{blowy['wind_mph'].mean():.1f} by the source, with gusts of {blowy['gust_mph'].mean():.1f}{each}")
    out += [f"  rain: of the {int(outside['wet'].sum())} games the source had as wet the gamebook named rain in {int(both_wet.sum())}; "
            f"of the {int(outside['book_wet_game'].sum())} the gamebook named, the source had {int(both_wet.sum())} as wet", ""]
    listed = outside[~calm(outside)]
    out += [f"  the {len(listed)} open-air games with wind, gusts or rain by either measure:",
            f"  {'game':<17}{'source: temp':>13}{'wind':>6}{'gusts':>7}{'chance':>8}{'inches':>8}   {'gamebook: temp':>14}{'wind':>6}  said"]
    for row in listed.sort_values(["week", "game_id"]).itertuples():
        out.append(f"  {row.game_id:<17}{row.temp_f:>12.0f}F{row.wind_mph:>6.0f}{row.gust_mph:>7.0f}{row.precip_chance:>7.0f}%{row.precip_in:>8.2f}   "
                   f"{row.book_temp:>13.0f}F{row.book_wind:>6.0f}  {row.book_said or '(nothing)'}")
    out.append("")

    groups = (("open air, calm", calm(rows)), ("roofed", rows["roofed"]), (SOURCE_WET, rows["wet"]), (BOOK_WET, rows["book_wet_game"]),
              (FLAG_WET, rows["flag_wet"]), (GUSTS, rows["gusty"]), (BOOK_WIND, rows["book_windy"]), (SOURCE_WIND, rows["windy"]))
    out += ["3. WHAT TEAMS DID, PLAIN AVERAGES (no adjustment: different teams play in different weather)",
            f"  {'group':<34}{'games':>6}{'run rate':>10}{'pass att':>10}{'rec yards':>11}{'plays':>8}{'yds/att':>9}"]
    for name, mask in groups:
        part = rows[mask]
        out.append(f"  {name:<34}{part['game_id'].nunique():>6}" + ("" if part.empty else
                   f"{part['run_rate'].mean():>10.1%}{part['pass_att'].mean():>10.1f}{part['rec_yds'].mean():>11.1f}{part['plays'].mean():>8.1f}"
                   f"{part['rec_yds'].sum() / part['pass_att'].sum():>9.2f}"))
    out.append("")

    out += ["4. WITHIN EACH TEAM: a team's games in the weather against its open-air games without it",
            "  (each team's own level, each opponent's own level, the spread and the week are taken out; wind and rain are fitted together)",
            TABLE_HEAD]
    for measure, label, scale, unit in MEASURES:
        out += [table_line(label, name, within[measure][name], scale, unit) for name in ORDER] + [""]
    out += ["  the wind as a number instead of a line at 15 mph (every open-air game counts, so this has more to go on):", TABLE_HEAD]
    for measure, label, scale, unit in MEASURES:
        out += [table_line(label, name, within[measure][name], scale, unit) for name in (SOURCE_SLOPE, BOOK_SLOPE)]
    out.append("")

    out += [f"5. AGAINST THE MODEL: what happened minus what the model projected from earlier games (weeks {FIRST_WEEK} on)",
            "  (each group's average miss minus the average miss in every game with no weather, roofed or calm open air;",
            "   the yardstick is the roofed games against the calm open-air ones)", TABLE_HEAD]
    for column, label, scale, unit, _ in MODEL_MISSES:
        part = against[column]
        out.append(f"  {label}: with no weather the model's average miss is {signed(part['base'], scale, unit)} "
                   f"({part['base_games']} games, {part['base_rows']} rows)")
        out += [table_line(label, name, part["found"][name], scale, unit) for name in ORDER] + [""]

    out += ["6. THE SHORT VERSION", "  within each team (section 4):"]
    for measure, label, scale, unit in MEASURES:
        if measure not in MAIN:
            continue
        found = within[measure]
        out += [f"  {label}",
                f"    rain             by the source: {said(found[SOURCE_WET], scale, unit)}",
                f"                     by the gamebook: {said(found[BOOK_WET], scale, unit)}",
                f"                     by the card's flag: {said(found[FLAG_WET], scale, unit)}",
                f"    wind above 15    by the source: {said(found[SOURCE_WIND], scale, unit)}",
                f"                     by the gamebook: {said(found[BOOK_WIND], scale, unit)}",
                f"    each 5 mph more  by the source: {said(found[SOURCE_SLOPE], scale, unit)}",
                f"    the yardstick    roofed games, where there is no weather: {signed(found[YARDSTICK].shift, scale, unit)} "
                f"({span(found[YARDSTICK], scale)})"]
    out.append("  against the model (section 5):")
    for column, label, scale, unit, _ in MODEL_MISSES:
        found = against[column]["found"]
        out += [f"  {label}",
                f"    rain             by the card's flag: {said(found[FLAG_WET], scale, unit)}",
                f"                     by the gamebook: {said(found[BOOK_WET], scale, unit)}",
                f"    the yardstick    {signed(found[YARDSTICK].shift, scale, unit)} ({span(found[YARDSTICK], scale)})"]
    out += ["", "  How to read it. One season is a small sample for weather. Every row is its own test, and with this many rows",
            "  one or two would come out FIRM by luck alone, so a FIRM beside rows that are not is weak evidence. The yardstick",
            "  compares two kinds of game that both have no weather: a weather shift no bigger than it is not evidence either.",
            "  The past weather here is what the source said within hours of kickoff. The board's forecast is pulled up to 60",
            "  hours ahead and will be less exact than that."]
    return out


def played_at_home(season: int) -> pd.DataFrame:
    """The season's regular-season games played so far at a team's own stadium, with their kickoffs."""
    games = nfl.load("schedules")
    games = games[(games["season"] == season) & games["home_score"].notna()]
    if "game_type" in games.columns:
        games = games[games["game_type"] == "REG"]
    games = games.assign(kick=nfl.kickoff_arizona(games).dt.tz_convert("UTC"))
    return games[[fetch_weather.venue(row)[0] != fetch_weather.NOT_KNOWN for row in games.to_dict("records")]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Did wind or rain shift team run rate, pass attempts and receiving yards this season?")
    parser.add_argument("--refresh", action="store_true", help="pull the season's past weather again instead of reusing the copy on disk")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    t = model.load_tables()
    games = played_at_home(t.season)
    outside = games[[fetch_weather.venue(row)[0] == fetch_weather.OUTDOORS for row in games.to_dict("records")]]
    try:
        hourly, pulled = history(t.season, outside, args.refresh)
    except fetch_weather.WeatherError as error:
        print(f"The past weather could not be pulled from Open-Meteo: {error}")
        return 1
    lines = pd.read_parquet(nfl.DATA_DIR / nfl.BY_KEY["pbp"].file_for(t.season), columns=["game_id", "weather"]).drop_duplicates("game_id")
    weather = game_weather(games, hourly, dict(zip(lines["game_id"], lines["weather"])))
    left_out = int((~weather["measured"]).sum())
    weather = weather[weather["measured"]].reset_index(drop=True)
    official = nfl.load("player_week", ["game_id", "team", "season", "attempts", "receiving_yards"])
    rows = team_rows(t, official[official["season"] == t.season], weather)
    within = within_team(rows, int(weather["open_air"].sum()))
    against = against_model(team_misses(t, rows), receiver_misses(t, weather))
    for line in report(t.season, weather, rows, within, against, az(datetime.fromisoformat(pulled)), left_out):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
