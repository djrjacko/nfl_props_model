"""Grade a list of your own picks against the box scores, beside the model's A tier.

    python src/grade_reads.py reads/week15.txt          # a file of picks, one a line
    Get-Clipboard | python src/grade_reads.py           # the list you just copied (PowerShell)
    python src/grade_reads.py                           # paste the list, press Enter, then Ctrl+Z and Enter
    python src/grade_reads.py reads/dec.txt --week 15   # the week for picks whose game names none

One pick a line, six parts in this order, with commas between them (tabs, semicolons or the bars of a table work
too):

    player, market, side, line, price, game
    Bijan Robinson, rush attempts, under, 18.5, -115, ATL@NO
    Puka Nacua, receiving yards, over, 84.5, -110, LA@SF week 14
    Amon-Ra St. Brown, anytime TD, yes, , +105, DET@CHI

    market  one of the board's five: rush attempts, rush yards, receptions, receiving yards, anytime TD
    side    over or under; yes for a touchdown
    line    the number. A touchdown has none: leave it empty, or leave the part out
    price   American odds: -115, +105, even
    game    the two teams, the away team first with an @, as the board writes it. The week ("week 14") or the date
            ("12/6") can follow. It is needed when the two teams meet twice and the @ does not settle which game

A line that says only "Week 15" sets the week for the picks under it. A heading line ("player, market, ...") is
skipped, and so is anything after a "# ". When two players in a game share a name, the team after the name says
which: "Josh Allen (BUF)".

The rules are grade.py's, called through its own functions, so a pick is graded exactly as a leg on the board is:
over wins above the line and under below it, and equal is a push; an anytime TD is any rushing, receiving or return
touchdown; a player with no stats and no snap on offense or special teams is a void; profit is at one unit a pick,
a win paying the price written with it. A void is left out of the record and a push counts as a pick that got its
stake back, the way the History tab counts.

Nothing is guessed. A line that cannot be read, a game that cannot be told from another, or a name that matches no
one in that game is listed with the reason and left out of the record, to be fixed and run again.

Beside the record it prints the model's A tier from logs/graded.csv (the legs on the last board before kickoff,
which is the official record), on the same games and on the same weeks, and it splits the picks by where that board
had them.

A list pasted in and a list in a file keep every character. A pipe in Windows PowerShell can send a ? in place of a
long dash, the real minus sign or a curly apostrophe: a name still matches without its apostrophe, and a price or a
game with a ? in it is listed as not read, never guessed.

Nothing is written and nothing is fetched: the list is read, graded and printed, so it stays where you keep it. The
Odds API is never called. Run fetch_nflverse.py first for fresh box scores, and pull the repository for the model's
latest graded games. A game whose stats are not in yet is listed as waiting.
"""
from __future__ import annotations

import argparse
import codecs
import difflib
import math
import re
import sys
from datetime import date
from pathlib import Path

import pandas as pd

import fetch_nflverse as nfl
import grade
from common import TEAM_ABBR, norm_name

PARTS = ("player", "market", "side", "line", "price", "game")
ORDER = ", ".join(PARTS)
TD = "player_anytime_td"
LABELS = {key: label for label, key in grade.MARKET_KEYS.items()}  # "player_rush_yds" -> "rush yards", the board's name
MARKET_WORDS = {
    "player_rush_attempts": ("rush attempts", "rushing attempts", "rush attempt", "rush att", "rush atts", "rushing att", "carries"),
    "player_rush_yds": ("rush yards", "rushing yards", "rush yds", "rushing yds", "rush yd"),
    "player_receptions": ("receptions", "reception", "catches", "recs", "rec"),
    "player_reception_yds": ("receiving yards", "receiving yds", "rec yards", "rec yds", "reception yards", "reception yds"),
    TD: ("anytime td", "anytime touchdown", "anytime td scorer", "anytime touchdown scorer", "anytime scorer", "anytime", "td", "touchdown",
         "td scorer", "touchdown scorer", "atd", "to score", "to score a td", "to score a touchdown"),
}
MARKET_OF = {word: key for key, words in MARKET_WORDS.items() for word in words}
SIDES = {"over": "over", "o": "over", "under": "under", "u": "under"}
TD_YES = {"", "yes", "y", "over", "o", "anytime", "td", "to score", "score", "scores"}
TD_NO = {"no", "n", "under", "u"}
NO_LINE = {"", "-", "none", "n/a", "na", "0.5", ".5"}
EVEN = {"even", "evens", "ev"}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
HEADING_WORDS = {"name": "player", "prop": "market", "stat": "market", "pick": "side", "bet": "side", "number": "line", "odds": "price",
                 "matchup": "game", "teams": "game"}
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
# What a list copied out of notes can carry that a keyboard does not type: curly quotes, the long dashes and the real
# minus sign, bullets, and spaces that are not the space bar's. Each becomes the plain character. The last is the
# Ctrl+Z that ends a pasted list, when it was pressed in the middle of a line.
PLAIN = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2212": "-", "\u2010": "-", "\u2011": "-",
                       "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2022": "-", "\u00b7": "-", "\u00a0": " ", "\u2009": " ",
                       "\u202f": " ", "\uff0c": ",", "\ufeff": "", "\u200b": "", "\x1a": ""})
BULLET = re.compile(r"^\s*(?:(?:[-*+>]|\d{1,3}[.)])\s+)*(?:\[[ xX]?\]\s*)?")
WEEK_HEADING = re.compile(r"^[\s#*_>-]*(?:week|wk)\s*\.?\s*#?\s*(\d{1,2})\b(?![/.]\d)(.*)$", re.IGNORECASE)
COMMENT = re.compile(r"(?:^|\s)#(?:\s.*)?$")
RULE = re.compile(r"^[\s|:+-]*$")  # an empty line, or the rule under a table's heading
WEEK_IN = re.compile(r"\b(?:week|wk|w)\s*\.?\s*#?\s*(\d{1,2})\b", re.IGNORECASE)
ISO_DATE = re.compile(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b")
US_DATE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}|\d{2}))?\b")
NAMED_DATE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(20\d{2}))?\b",
                        re.IGNORECASE)
PRICE = re.compile(r"([+-]?)(\d{3,6})(?:\.0+)?")
# "CIN?CLE", "?110": a pipe in Windows PowerShell sends a ? for a character it cannot pass on, such as a long dash or
# the real minus sign. A row that was not read and has one says so.
LOST = re.compile(r"\w\?\w|\?\d")
LOST_HINT = " (a ? stands for a character lost on the way in: type it again, or save the list to a file and grade that)"
NAME_AND_TEAM = re.compile(r"(.+?)\s*\(([^()]+)\)")  # "Josh Allen (BUF)": the team says which of two players by one name
SIDE_AND_LINE = re.compile(r"(over|under|o|u)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)  # "under 18.5" written as one part
# Between the two teams: an @ or "at" says the first is the away team; the others say only who plays whom.
BETWEEN = (("@", True), (" at ", True), (" vs. ", False), (" vs ", False), (" versus ", False), (" v ", False), ("-", False),
           ("/", False))
# Where the last board before kickoff had a pick, in the order the split prints them.
ON_BOARD = (("A", "an A tier leg"), ("B", "a B tier leg"), ("other", "the other side of a leg"), ("skip", "a skip"),
            ("", "not on that board"), ("none", "a game the model's record does not have"))
BOARD_MARK = {"A": "A", "B": "B", "other": "other side", "skip": "skip", "": "-", "none": "?"}
MARKS = {**grade.RESULT_MARK, "waiting": ".."}


class ReadError(ValueError):
    """Why one row of the list could not be read or matched. The message is printed under the row."""


def _team_words() -> dict[str, str]:
    """Every way a team is read: its abbreviation here and at other sites, its full name, its nickname, and its city
    when only one team has it. New York and Los Angeles have two teams each, so those need the nickname."""
    words: dict[str, str] = {}
    cities: dict[str, list[str]] = {}
    for full, abbr in TEAM_ABBR.items():
        *city, nickname = full.lower().split()
        words[full.lower()] = words[abbr.lower()] = words[nickname] = abbr
        cities.setdefault(" ".join(city), []).append(abbr)
    words.update({city: abbrs[0] for city, abbrs in cities.items() if len(abbrs) == 1})
    words.update({"lar": "LA", "la rams": "LA", "la chargers": "LAC", "ny giants": "NYG", "ny jets": "NYJ", "jac": "JAX", "wsh": "WAS",
                  "gnb": "GB", "kan": "KC", "nwe": "NE", "nor": "NO", "sfo": "SF", "tam": "TB", "lvr": "LV", "hst": "HOU", "blt": "BAL",
                  "clv": "CLE", "arz": "ARI", "niners": "SF", "bucs": "TB", "pats": "NE", "jags": "JAX"})
    return words


TEAM_WORDS = _team_words()


# ----------------------------------------------------------- reading the list


def decode(raw: bytes) -> str:
    """Pasted or saved text as it was typed: Notepad saves UTF-8 or, as "Unicode", UTF-16 with a mark at the front,
    and an older file is Windows-1252."""
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def split_parts(line: str) -> list[str]:
    """The parts of one line: split on tabs if it has any, else on the bars of a table, else semicolons, else commas."""
    if "\t" in line:
        parts = line.split("\t")
    elif "|" in line:
        parts = line.strip().strip("|").split("|")
    else:
        parts = line.split(";" if ";" in line else ",")
    parts = [part.strip() for part in parts]
    if len(parts) > 2 and parts[1].lower().rstrip(".") in SUFFIXES:  # "Marvin Harrison, Jr., receptions, ..."
        parts[:2] = [f"{parts[0]} {parts[1]}"]
    while len(parts) > len(PARTS) and not parts[-1]:  # a spreadsheet's empty cells after the last part
        parts.pop()
    return parts


def read_lines(text: str, week: int | None = None) -> list[dict]:
    """The list as its picks, in order: {"n": which row of the list, "text": the row, "parts": [...], "week": the week
    set above it}. A row that is neither a pick nor something to skip has "why" in place of the parts."""
    out = []
    for number, raw in enumerate(text.translate(PLAIN).splitlines(), start=1):
        heading = WEEK_HEADING.match(raw)
        if heading and not re.search(r"week|wk|,.*,", heading.group(2), re.IGNORECASE):  # one week, and not a pick
            week = int(heading.group(1))
            continue
        line = BULLET.sub("", COMMENT.sub("", raw), count=1).replace("*", "").replace("`", "").strip()
        if RULE.match(line) or raw.lstrip().startswith("#"):
            continue
        parts = split_parts(line)
        if parts[0].lower() in ("player", "name"):
            named = [HEADING_WORDS.get(part.lower(), part.lower()) for part in parts[:len(PARTS)]]
            if named != list(PARTS):
                out.append({"n": number, "text": line, "why": f"the heading names the parts in another order; they are read as {ORDER}"})
            continue
        out.append({"n": number, "text": line, "parts": parts, "week": week})
    return out


def market_of(text: str) -> str:
    """The market's key for the board's name, a book's name or the key itself: "Rushing Yds", "carries", "player_rush_yds"."""
    word = re.sub(r"\(?\balt(?:ernate)?(?: line)?\b\)?", " ", text.lower().replace("any time", "anytime"))
    word = " ".join(re.sub(r"[^a-z ]", " ", word).split())
    for lead in ("player ", "total "):
        word = word.removeprefix(lead)
    if word not in MARKET_OF:
        raise ReadError(f'the market "{text}" is not one of the board\'s five: {", ".join(LABELS.values())}')
    return MARKET_OF[word]


def side_of(text: str, key: str) -> str:
    word = text.strip().lower()
    if key == TD:
        if word in TD_YES:
            return "yes"
        raise ReadError("only a touchdown scored is graded: the board has no \"no\" side" if word in TD_NO
                        else f'the side "{text}" is not yes')
    if word not in SIDES:
        raise ReadError(f'the side "{text}" is not over or under')
    return SIDES[word]


def line_of(text: str, key: str) -> float | None:
    word = text.strip().lower()
    if key == TD:
        if word in NO_LINE:
            return None
        raise ReadError(f'an anytime TD has no line, and "{text}" was written as one (two or more touchdowns is another bet)')
    try:
        value = float(word)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ReadError(f'the line "{text}" is not a number')
    if value < 0:
        raise ReadError(f"the line {text} is below zero: the parts are read as {ORDER}")
    return value


def price_of(text: str) -> float:
    """American odds as a number: "-115" -> -115.0, "+105" and "105" -> 105.0, "even" -> 100.0."""
    word = text.strip().lower().replace(" ", "")
    if word in EVEN:
        return 100.0
    found = PRICE.fullmatch(word)
    if not found:
        lost = " (a ? stands for a character lost on the way in: type the minus sign, or save the list to a file)" if "?" in word else ""
        raise ReadError(f'the price "{text}" is not American odds like -115, +105 or even{lost}')
    return float(found.group(2)) * (-1 if found.group(1) == "-" else 1)


def team_of(text: str) -> str | None:
    words = re.sub(r"[^a-z0-9 ]", " ", text.lower()).split()
    return TEAM_WORDS.get(" ".join(words[1:] if words[:1] == ["the"] else words))


def day_of(year: str | None, month: int, day: int, season: int) -> str:
    """A written date as the schedule writes it. Without a year it is the season's: September to December in the
    season's own year, January and February in the next."""
    whole = int(year) + (2000 if len(year) == 2 else 0) if year else season + (1 if month < 6 else 0)
    try:
        return date(whole, month, day).isoformat()
    except ValueError:
        raise ReadError(f"there is no date {month}/{day}") from None


def game_of(text: str, season: int) -> dict:
    """The game part: {"teams": (first, second), "away_first": whether an @ or "at" said the first is the away team,
    "week", "day"}. The week and the date are None when it names none."""
    rest, week, day = text, None, None
    found = WEEK_IN.search(rest)
    if found:
        week, rest = int(found.group(1)), rest[:found.start()] + " " + rest[found.end():]
    for pattern, order in ((ISO_DATE, (1, 2, 3)), (NAMED_DATE, (3, 1, 2)), (US_DATE, (3, 1, 2))):
        found = pattern.search(rest)
        if found:
            year, month, number = (found.group(index) for index in order)
            month = MONTHS[month[:3].lower()] if pattern is NAMED_DATE else int(month)
            day, rest = day_of(year, month, int(number), season), rest[:found.start()] + " " + rest[found.end():]
            break
    rest = " " + " ".join(re.sub(r"[()\[\],:;.]", " ", rest).lower().split()) + " "
    sides, away_first = None, False
    for mark, ordered in BETWEEN:
        if mark in rest:
            sides, away_first = [part.strip() for part in rest.split(mark)], ordered
            break
    if sides is None:  # "MIN NE", "New England Minnesota": the one place the words split into two teams
        words = rest.split()
        splits = [(" ".join(words[:index]), " ".join(words[index:])) for index in range(1, len(words))]
        splits = [pair for pair in splits if team_of(pair[0]) and team_of(pair[1])]
        sides = list(splits[0]) if len(splits) == 1 else words
    if len(sides) != 2 or not all(sides):
        raise ReadError(f'the game "{text}" does not name two teams')
    teams = tuple(team_of(side) for side in sides)
    for side, team in zip(sides, teams):
        if team is None:
            raise ReadError(f'no team is read from "{side}" in the game "{text}"')
    if teams[0] == teams[1]:
        raise ReadError(f'the game "{text}" names {teams[0]} twice')
    return {"teams": teams, "away_first": away_first, "week": week, "day": day}


def read_pick(parts: list[str], season: int) -> dict:
    """One row's parts as a pick, or a ReadError saying which part was not read."""
    if len(parts) < 4:
        raise ReadError(f"{len(parts)} part{'s' if len(parts) != 1 else ''}, not the six a pick has ({ORDER})")
    key = market_of(parts[1])
    if key == TD and len(parts) == 4:  # player, anytime TD, price, game
        parts = [*parts[:2], "yes", "", *parts[2:]]
    elif key == TD and len(parts) == 5:  # player, anytime TD, yes, price, game
        parts = [*parts[:3], "", *parts[3:]]
    elif len(parts) == 5 and SIDE_AND_LINE.fullmatch(parts[2]):  # player, market, under 18.5, price, game
        parts = [*parts[:2], *SIDE_AND_LINE.fullmatch(parts[2]).groups(), *parts[3:]]
    if len(parts) < len(PARTS):
        raise ReadError(f"{len(parts)} parts, not the six a pick has ({ORDER})")
    if not norm_name(parts[0]):
        raise ReadError("no player is named")
    side = side_of(parts[2], key)
    return {"player": parts[0], "market_key": key, "market": LABELS[key], "side": side, "line": line_of(parts[3], key),
            "price": price_of(parts[4]), **game_of(" ".join(parts[5:]), season)}


# ------------------------------------------------- which game, which player


def find_game(games: pd.DataFrame, pick: dict, week: int | None) -> dict:
    """The schedule's row for the game a pick names. Its own week or date decides; without one the week set above it
    does; without that the two teams must meet once, or the @ must say which of their games it is."""
    first, second = pick["teams"]
    meet = games[((games["away_team"] == first) & (games["home_team"] == second))
                 | ((games["away_team"] == second) & (games["home_team"] == first))].sort_values("week")
    if meet.empty:
        raise ReadError(f"{first} and {second} do not play each other this season")
    when = " and ".join(f"week {row.week} ({row.away_team}@{row.home_team}, {row.gameday})" for row in meet.itertuples())
    chosen, said = meet, []
    if pick["week"] is not None or (pick["day"] is None and week is not None):
        number = pick["week"] if pick["week"] is not None else week
        chosen, said = chosen[chosen["week"] == number], [f"in week {number}"]
    if pick["day"] is not None:
        chosen, said = chosen[chosen["gameday"] == pick["day"]], [*said, f"on {pick['day']}"]
    if chosen.empty:
        raise ReadError(f"{first} and {second} do not meet {' '.join(said)}: they meet in {when}")
    if len(chosen) > 1 and pick["away_first"]:
        chosen = chosen[(chosen["away_team"] == first) & (chosen["home_team"] == second)]
    if len(chosen) != 1:
        raise ReadError(f"{first} and {second} meet in {when}: add the week or the date")
    return chosen.iloc[0].to_dict()


class People:
    """Who a written name can mean in a game: the players with a stat line or a snap in it, then the two teams'
    players this season, which is the only way to find one who did not play."""

    def __init__(self, stats: pd.DataFrame, snaps: pd.DataFrame, players: pd.DataFrame, season: int):
        self.stats, self.snaps = stats, snaps
        known = players.dropna(subset=["gsis_id"])
        self.by_pfr = known.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"].to_dict()
        self.by_name = {(norm_name(row.display_name), row.latest_team): row.gsis_id for row in known.itertuples()}
        self.shown = dict(zip(known["gsis_id"], known["display_name"]))
        # a retired player keeps his last team in the table, so only this season's players count as on a team now
        self.current = known[known["last_season"] >= season] if "last_season" in known.columns else known

    def in_game(self, game: dict) -> dict[str, dict[str, tuple[str, str]]]:
        """norm_name -> {player id: (the name as nflverse writes it, his team)}."""
        found: dict[str, dict[str, tuple[str, str]]] = {}

        def add(name, player_id, team) -> None:
            if isinstance(name, str) and isinstance(player_id, str):
                found.setdefault(norm_name(name), {}).setdefault(player_id, (self.shown.get(player_id, name), team))

        for row in self.stats[self.stats["game_id"] == game["game_id"]].itertuples():
            add(row.player_display_name, row.player_id, row.team)
        for row in self.snaps[self.snaps["game_id"] == game["game_id"]].itertuples():
            add(row.player, self.by_pfr.get(row.pfr_player_id) or self.by_name.get((norm_name(row.player), row.team)), row.team)
        for row in self.current[self.current["latest_team"].isin((game["away_team"], game["home_team"]))].itertuples():
            add(row.display_name, row.gsis_id, row.latest_team)
        return found

    def elsewhere(self, name: str) -> list[str]:
        """This season's players by that name on any team, as "Bijan Robinson (ATL)"."""
        rows = self.current[self.current["display_name"].map(norm_name) == norm_name(name)]
        return [f"{row.display_name} ({row.latest_team})" for row in rows.itertuples()]


def find_player(name: str, game: dict, here: dict[str, dict[str, tuple[str, str]]], people: People) -> tuple[str, str, str]:
    """(player id, name, team) for a written name in a game. The name has to match one player there, letter for
    letter once capitals, dots and Jr. are set aside; a near miss is offered and never taken. A team in brackets
    after the name ("Josh Allen (BUF)") picks between two players of one name."""
    label, noted, team = f"{game['away_team']}@{game['home_team']}", NAME_AND_TEAM.fullmatch(name.strip()), None
    if noted:
        name, team = noted.group(1), team_of(noted.group(2))
        if team is None:
            raise ReadError(f'"({noted.group(2)})" after the name is not a team')
    found = here.get(norm_name(name), {})
    if team is not None and found:
        his = {player_id: who for player_id, who in found.items() if who[1] == team}
        if not his:
            raise ReadError(f"{' and '.join(f'{shown} is with {with_team}' for shown, with_team in found.values())} in {label}, not {team}")
        found = his
    if len(found) == 1:
        (player_id, (shown, team)), = found.items()
        return player_id, shown, team
    if found:
        who = " and ".join(f"{shown} of {team}" for shown, team in found.values())
        raise ReadError(f'{len(found)} players in {label} are named "{name}" ({who}): write the team after the name, as in '
                        f'"{name} ({next(iter(found.values()))[1]})"')
    away = people.elsewhere(name)
    if away:
        raise ReadError(f"{' and '.join(away)} is not with either team in {label}: check the game")
    close = difflib.get_close_matches(norm_name(name), list(here), n=3, cutoff=0.75)
    hint = "; the closest there: " + ", ".join(next(iter(here[key].values()))[0] for key in close) if close else ""
    raise ReadError(f'no player in {label} is named "{name}"{hint}')


# ------------------------------------------------------------------ grading


def grade_reads(text: str, games: pd.DataFrame, stats: pd.DataFrame, snaps: pd.DataFrame, players: pd.DataFrame,
                week: int | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """Every pick that was read, graded where its game can be, and the rows that were not read.

    `games` is one season's schedule (grade.GAME_COLUMNS and "gameday"); `stats` is grade.STAT_COLUMNS with
    "player_display_name" and "team". The picks keep the order of the list. "status" is "graded" or "waiting" (with
    "why"); a graded pick has grade.py's "actual", "result", "margin_text" and "profit"."""
    season = int(games["season"].iloc[0]) if len(games) else 0
    people, read, problems = People(stats, snaps, players, season), [], []
    for entry in read_lines(text, week):
        try:
            if "why" in entry:
                raise ReadError(entry["why"])
            pick = read_pick(entry["parts"], season)
            read.append({"n": entry["n"], "text": entry["text"], **pick, "found": find_game(games, pick, entry["week"])})
        except ReadError as error:
            problems.append({"n": entry["n"], "text": entry["text"], "why": str(error)})
    wanted = {pick["found"]["game_id"] for pick in read}
    boxes = grade.box_scores(games[games["game_id"].isin(wanted)], stats, snaps, players)
    names: dict[str, dict] = {}
    rows = []
    for pick in read:
        game = pick.pop("found")
        box = boxes[game["game_id"]]
        here = names.setdefault(game["game_id"], people.in_game(game))
        try:
            player_id, shown, team = find_player(pick["player"], game, here, people)
        except ReadError as error:
            problems.append({"n": pick["n"], "text": pick["text"], "why": str(error)})
            continue
        row = {**{key: pick[key] for key in ("n", "text", "market", "market_key", "side", "line", "price")}, "player": shown,
               "player_id": player_id, "team": team, "game_id": game["game_id"], "game": f"{game['away_team']}@{game['home_team']}",
               "week": int(game["week"]), "status": "graded" if box["ready"] else "waiting", "why": box["why"], "actual": None,
               "result": None, "margin_text": None, "profit": None}
        if box["ready"]:
            actual = grade.actual_of(box, player_id, pick["market_key"])
            result = grade.result_of(pick["side"], pick["line"], actual)
            row.update(actual=actual, result=result, profit=grade.profit_of(result, pick["price"]),
                       margin_text=grade.margin_text(result, pick["market"], pick["side"], pick["line"], actual))
        rows.append(row)
    columns = ["n", "text", "player", "player_id", "team", "market", "market_key", "side", "line", "price", "game_id", "game", "week",
               "status", "why", "actual", "result", "margin_text", "profit"]
    for problem in problems:
        if LOST.search(problem["text"]) and "lost on the way in" not in problem["why"]:
            problem["why"] += LOST_HINT
    return pd.DataFrame(rows, columns=columns), sorted(problems, key=lambda problem: problem["n"])


def final_board(graded: pd.DataFrame) -> pd.DataFrame:
    """The model's official record out of logs/graded.csv: the rows on the last board before each game's kickoff."""
    if not len(graded):
        return graded
    return graded[graded["on_final_board"].map(lambda value: str(value).lower() == "true")]


def on_board(picks: pd.DataFrame, final: pd.DataFrame) -> list[str]:
    """Where the last board before kickoff had each pick: "A" or "B" for a leg on the same side (whatever its line and
    price were there), "other" for a leg on the other side, "skip" when the board listed that bet as one to skip, ""
    when it listed nothing for that player and market, and "none" when the model's record does not have the game."""
    listed: dict[tuple, list[dict]] = {}
    for row in final.to_dict("records") if len(final) else []:
        listed.setdefault((row["game_id"], row["player_id"], row["market_key"]), []).append(row)
    games, out = set(final["game_id"]) if len(final) else set(), []
    for pick in picks.to_dict("records"):
        rows = listed.get((pick["game_id"], pick["player_id"], pick["market_key"]), [])
        legs = [row for row in rows if row["kind"] == "leg"]
        same = sorted(str(row["tier"]) for row in legs if row["side"] == pick["side"])
        out.append("none" if pick["game_id"] not in games else same[0] if same else "other" if legs
                   else "skip" if any(row["kind"] == "skip" and row["side"] == pick["side"] for row in rows) else "")
    return out


def record_of(rows: pd.DataFrame) -> dict:
    """grade.tally's count with the two numbers the History tab sets beside it: the hit rate of the picks that won or
    lost, and the breakeven, which is the hit rate that pays for itself at those picks' average price."""
    count = grade.tally(rows)
    counted = rows[rows["result"] != "void"] if len(rows) else rows
    decided = count["w"] + count["l"]
    return {**count, "hit": count["w"] / decided if decided else None,
            "breakeven": 1.0 / counted["price"].map(grade.decimal_odds).mean() if len(counted) else None}


# ----------------------------------------------------------------- printing


def table(lines: list[list[str]], right: tuple[int, ...] = ()) -> list[str]:
    """Rows of text set in columns, the ones in `right` against their right edge."""
    widths = [max(len(line[index]) for line in lines) for index in range(len(lines[0]))]
    return ["  ".join(cell.rjust(width) if index in right else cell.ljust(width)
                      for index, (cell, width) in enumerate(zip(line, widths))).rstrip() for line in lines]


def price_text(price: float) -> str:
    return f"{price:+.0f}"


def pick_line(row: dict, board: str | None) -> list[str]:
    """One pick as a row of the table. `board` is what its last column says, or None when there is no such column."""
    bet = row["market"] if row["side"] == "yes" else f"{row['side']} {row['line']:g} {row['market']}"
    if row["status"] == "waiting":
        outcome, units = f"waiting: {row['why']}", ""
    else:
        ran = row["margin_text"] if row["side"] == "yes" or row["result"] == "void" else f"{row['actual']:g}: {row['margin_text']}"
        outcome, units = ran, f"{row['profit']:+.2f}"
    return [str(row["n"]), MARKS["waiting" if row["status"] == "waiting" else row["result"]], f"{row['player']} ({row['team']})", bet,
            price_text(row["price"]), f"{row['game']} wk {row['week']}", outcome, units, *([] if board is None else [board])]


def record_line(label: str, count: dict) -> list[str]:
    percent = lambda value: "-" if value is None else f"{100 * value:.1f}%"  # noqa: E731
    return [label, str(count["n"]), f"{count['w']}-{count['l']}" + (f"-{count['p']}" if count["p"] else ""), percent(count["hit"]),
            percent(count["breakeven"]), f"{count['profit']:+.2f}u", "-" if count["roi"] is None else f"{100 * count['roi']:+.1f}%"]


def weeks_text(weeks: list[int]) -> str:
    return f"week {weeks[0]}" if len(weeks) == 1 else "weeks " + ", ".join(str(week) for week in weeks)


def report(picks: pd.DataFrame, problems: list[dict], graded: pd.DataFrame | None, notes: list[str] | None = None) -> str:
    """Everything the script prints. `graded` is logs/graded.csv, or None when it is not there to set beside."""
    done = picks[picks["status"] == "graded"]
    counted = done[done["result"] != "void"]
    final = final_board(graded) if graded is not None else None
    board = dict(zip(done["n"], on_board(done, final))) if final is not None else {}
    count = {"graded": len(counted), "void": len(done) - len(counted), "waiting": len(picks) - len(done), "not read": len(problems)}
    out = ["YOUR READS | " + ", ".join(f"{number} {name}" for name, number in count.items() if number or name == "graded")]
    if len(picks):
        head = ["row", "", "player", "pick", "price", "game", "what happened", "units", *(["board"] if final is not None else [])]
        marks = {number: BOARD_MARK[where] for number, where in board.items()}  # a pick still waiting has no mark yet
        out += ["", *table([head] + [pick_line(row, None if final is None else marks.get(row["n"], ""))
                                     for row in picks.to_dict("records")], right=(0, 4, 7))]
    if len(counted):
        lines = [["RECORD", "picks", "W-L", "hit", "breakeven", "units", "ROI"], record_line("your reads", record_of(counted))]
        if final is not None:
            tier = final[(final["kind"] == "leg") & (final["tier"] == "A")]
            mine, weeks = set(done["game_id"]), sorted(set(done["week"]))
            had = mine & set(final["game_id"])
            short = "" if had == mine else f" (the record has {len(had)} of them)"
            lines.append([f"the model's A tier, the same {len(mine)} game{'s' if len(mine) != 1 else ''}{short}",
                          *record_line("", record_of(tier[tier["game_id"].isin(mine)]))[1:]])
            in_weeks = final[final["week"].isin(weeks)]
            lines.append([f"the model's A tier, {weeks_text(weeks)} ({in_weeks['game_id'].nunique()} games)",
                          *record_line("", record_of(tier[tier["week"].isin(weeks)]))[1:]])
        out += ["", *table(lines, right=(1, 2, 3, 4, 5, 6))]
        if final is not None:
            where = done.assign(board=[board[number] for number in done["n"]])
            where = where[where["result"] != "void"]
            lines = [["YOUR READS BY WHERE THE LAST BOARD BEFORE KICKOFF HAD THEM", "picks", "W-L", "hit", "breakeven", "units", "ROI"]]
            lines += [record_line(label, record_of(where[where["board"] == key])) for key, label in ON_BOARD if (where["board"] == key).any()]
            out += ["", *table(lines, right=(1, 2, 3, 4, 5, 6))]
    elif len(picks) or problems:
        out += ["", "No pick has a result that counts yet, so there is no record to show."]
    again = done[done.duplicated(["game_id", "player_id", "market_key", "side"], keep=False)]
    if len(again):
        out += ["", f"Listed more than once and counted each time: rows {', '.join(str(number) for number in again['n'])}."]
    if problems:
        out += ["", f"NOT READ: {len(problems)} row{'s' if len(problems) != 1 else ''} of the list, left out of everything above. Fix and run again."]
        for problem in problems:
            out += [f"  row {problem['n']}: {problem['text']}", f"      {problem['why']}"]
    return "\n".join(out + ["", *(notes or [])]).rstrip() + "\n"


# ------------------------------------------------------------------- the run


def read_input(path: str | None) -> str:
    if path in (None, "-"):
        if sys.stdin.isatty():
            print("Paste the picks, press Enter, then Ctrl+Z and Enter (Ctrl+D on a Mac or Linux).", file=sys.stderr)
        return decode(sys.stdin.buffer.read())
    return decode(Path(path).read_bytes())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grade a list of your own picks against the box scores, beside the model's A tier.",
                                     epilog=f"One pick a line: {ORDER}. See the top of this file or the README for the rest.")
    parser.add_argument("file", nargs="?", help="a text file of picks; leave it out, or give -, to paste or pipe the list in")
    parser.add_argument("--week", type=int, default=None, help="the week for picks whose game names none")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        text = read_input(args.file)
        run = nfl.run_info()
        games = nfl.load("schedules", grade.GAME_COLUMNS + ["gameday"])
        stats = nfl.load("player_week", grade.STAT_COLUMNS + ["player_display_name", "team"])
        snaps = nfl.load("snap_counts", grade.SNAP_COLUMNS)
        players = nfl.load("players", grade.PLAYER_COLUMNS + ["last_season"])
    except OSError as error:  # the list is not there, or fetch_nflverse.py has not been run on this PC
        print(f"Nothing graded: {error}")
        return 1
    picks, problems = grade_reads(text, games[games["season"] == run["current_season"]], stats, snaps, players, args.week)
    if not len(picks) and not problems:
        print(f"No picks in that. One a line: {ORDER}")
        return 1
    graded = grade.read_log(grade.GRADED_FILE, grade.PUBLIC_FIELDS) if grade.GRADED_FILE.exists() else None
    graded = graded if graded is not None and len(graded) else None  # a record with no game in it is no record
    notes = [f"Box scores: nflverse as fetched {run['fetched_utc'][:16].replace('T', ' ')} UTC, season {run['current_season']}, complete "
             f"through week {run['last_completed_week']}. For later games run: python src/fetch_nflverse.py"]
    if graded is not None:
        notes.append(f"The model's record: logs/graded.csv, {graded['game_id'].nunique()} games, the last one kicking off "
                     f"{str(graded['kickoff_utc'].max())[:10]} UTC.")
    else:
        notes.append("The model's record (logs/graded.csv) is not here, so nothing is set beside the reads.")
    print(report(picks, problems, graded, notes), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
