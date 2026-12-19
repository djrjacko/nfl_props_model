"""Build the board the website shows.

    python src/board.py              # games kicking off in the next 36 hours
    python src/board.py --hours 60   # what the automatic runs use
    python src/board.py --literal    # price with the rules exactly as written

It prices the cached odds (fetch_odds.py --pull) with the cached player status (fetch_status.py) and the
nflverse data on disk, then writes:

    docs/picks.json     everything the Board tab shows
    docs/board.txt      the same board as plain text, for pasting into Notepad
    docs/changes.json   what changed since the previous run, in plain words
    logs/picks_log.csv  one row per recommended leg per run, so results can be graded later
    logs/shadow_log.csv one row per run for each receiving yards leg the shadow run would list (model.shadow_legs():
                        the same slate priced with the passing fix on). They are logged so they can be graded
                        against the board's own, and are never shown: not in picks.json, board.txt or any ticket
    logs/tickets_log.csv  one row per leg of every ticket the run suggests (the two-leg and three-leg lists and each
                        boost's pick), so the grader can settle each ticket as one bet
    logs/weather_log.csv  one row per game per run: its roof and, for an open-air game, the forecast for its kickoff
                        that fetch_weather.py pulled (temperature, wind, rain or snow) and why its card is flagged.
                        The weather is shown and logged only: no price, probability or tier here reads it
    private_logs/volume_log.csv and private_logs/td_log.csv  the attempts and receptions lines and the anytime TD
                        prices this run saw, a row when one is new or has moved, for the back-tests. They are book
                        prices, so they go to the private repository (src/private_logs.py), not to this one
    private_logs/closing_log.csv  where every leg the board has ever listed for these games stands at this run: the
                        book that first listed it, and that book's line and price for the same side now. The row from
                        the last run before kickoff is the leg's closing price. Book prices again, so private again

Same-game tickets. Legs are grouped by game script (see model.py): everything in a group is helped by the
same team being ahead. A ticket takes one leg per player from one group, all priced at the same book. The
price shown is the legs multiplied together; a book prices a same-game parlay shorter than that when the
legs move together, so check the real price before using a boost on it.

Two rules decide which legs a ticket may use:

  - A leg the calibrated model and the rules as written disagree on (model.FLIP_FLAG) is never used. Nor is one
    whose volume the book disagrees with (model.VOLUME_FLAG), nor an anytime TD for a player with under 8% of his
    team's touches and targets. Nor is a leg on hold (model.HELD; today receptions on both sides and the overs of
    the other three markets, so every over). And a ticket holding an anytime TD priced outside the open price
    ranges (model.TD_OPEN; today everything from +200 up is closed) is listed as a parlay but never offered for
    a boost.
  - The anchor rule (config.json "require_anchor", on by default): every ticket starts from an anchor leg,
    which is a running back's rush attempts or rush yards over, an anytime TD, or a team moneyline, and
    the other legs come from the same game script. So no ticket is made of unders alone. The model has no
    view on who wins a game, so a moneyline is carried at the book's own probability with the vig removed
    and adds no edge of its own. With the rule off, moneylines are not used and any same-script legs can
    be combined, as before. A leg on hold reaches no ticket, so while the rush overs are held (since
    2026-12-18) a ticket starts from an anytime TD or a moneyline; anchor_rule() gives the rule in words as it
    stands.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import re
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta

import pandas as pd

import fetch_nflverse as nfl
import fetch_odds
import fetch_status
import fetch_weather
import model
import pregame
from common import PRIVATE_LOGS, ROOT, az, daily_board_runs, load_config, outside_schedule, utc_now

DOCS = ROOT / "docs"
PICKS_FILE, TEXT_FILE, CHANGES_FILE = DOCS / "picks.json", DOCS / "board.txt", DOCS / "changes.json"
PICKS_LOG = ROOT / "logs" / "picks_log.csv"
DEFAULT_HOURS = 36.0
UNDER_WARNING_SHARE = 0.75  # warn when more than this share of the legs are unders
SUGGESTED_PER_SIZE = 4  # same-game tickets listed for each size
PRICE_MOVE = 15  # cents of American odds before a price change is worth mentioning
STALE_HOURS = 3.0  # odds or status older than this get a note on the board
LOG_FIELDS = ["run_utc", "run_arizona", "game_id", "game", "kickoff_utc", "player", "player_id", "team", "opponent",
              "position", "market", "side", "line", "book", "price", "model_prob", "literal_prob", "implied_prob", "edge",
              "tier", "flags", "tags", "status", "correlation_group", "projection"]
# The grader (grade.py) also needs each run's skips, and which games each run covered: the last run before a
# kickoff is the official record for that game, even when it lists no leg for it.
SKIPS_LOG = ROOT / "logs" / "skips_log.csv"
SLATE_LOG = ROOT / "logs" / "slate_log.csv"
SKIP_LOG_FIELDS = ["run_utc", "run_arizona", "game_id", "game", "kickoff_utc", "player", "player_id", "team", "position", "market",
                   "market_key", "side", "line", "book", "price", "model_prob", "implied_prob", "edge", "kind", "reason", "projection"]
# "shadow" is the switch the run's shadow pricing had on ("passing_fix"), or empty when the run priced no shadow.
# The grader compares the board with the shadow only on games whose last run before kickoff priced both.
SLATE_LOG_FIELDS = ["run_utc", "run_arizona", "game_id", "game", "away", "home", "kickoff_utc", "home_spread", "total", "favorite",
                    "recalibration", "shadow"]
# The legs the shadow run would have listed (model.shadow_legs()), in the picks log's columns plus the switch it
# priced with. They are the model's own picks, like the picks log, so they sit beside it; nothing reads them but
# the grader.
SHADOW_LOG = ROOT / "logs" / "shadow_log.csv"
SHADOW_LOG_FIELDS = LOG_FIELDS + ["switch"]
# The tickets a run suggests, one row per ticket leg: the Tickets tab's two-leg and three-leg lists and the pick for
# each boost. "list" and "place" name a ticket within its run. The grader settles the ones on the last board before
# each game's kickoff as whole tickets.
TICKETS_LOG = ROOT / "logs" / "tickets_log.csv"
TICKETS_LOG_FIELDS = ["run_utc", "run_arizona", "game_id", "game", "kickoff_utc", "list", "place", "name", "boost", "book", "price",
                      "boosted_price", "model_prob", "value", "group", "leg", "leg_id", "player", "team", "bet", "side", "line",
                      "leg_price"]
TICKET_BET = re.compile(r"^(over|under) (\d+(?:\.\d+)?) ")  # bet_text(): "under 12.5 rush attempts"
# What each run knew of each game's weather (fetch_weather.for_game()): the roof, the forecast for kickoff and the
# reason its card was flagged. It is Open-Meteo's forecast, not a book's price, so it sits here with the public logs.
# Nothing reads it yet: it is the record a later study of the forecasts, or of weather in pricing, would start from.
WEATHER_LOG = ROOT / "logs" / "weather_log.csv"
WEATHER_FIELDS = ["roof", "pulled_utc", "temp_f", "wind_mph", "gust_mph", "wind_avg_mph", "precip_chance", "precip_in", "snow_in",
                  "precip", "flag", "note"]
WEATHER_LOG_FIELDS = ["run_utc", "run_arizona", "game_id", "game", "kickoff_utc", "stadium"] + WEATHER_FIELDS
# Where every leg the board has ever listed stands at each run, at the book that first listed it. It follows a leg
# after it has left the board, so it holds book prices the board never showed: it is written to the private
# repository's folder with the other price logs, never to logs/. Nothing reads it but the grader.
CLOSING_LOG = PRIVATE_LOGS / "closing_log.csv"
CLOSING_LOG_FIELDS = ["run_utc", "run_arizona", "game_id", "game", "kickoff_utc", "player", "player_id", "market", "side",
                      "book", "line", "price", "implied_prob"]
ALT_MARK = " (alt line)"
# Every priced player's rush attempts and receptions lines, for back-testing model.VOLUME_ANCHOR. A row is written
# when a line is new or has moved, so the line in force at any run is the latest row for it at or before that run.
# This log and the next hold book prices too, so they are written to the private repository's folder, never to logs/.
VOLUME_LOG = PRIVATE_LOGS / "volume_log.csv"
VOLUME_LOG_FIELDS = ["run_utc", "run_arizona", "game_id", "game", "kickoff_utc", "player", "player_id", "team", "position",
                     "market_key", "book", "line", "over", "under"]
# Every anytime TD price for a back, receiver or tight end the model can project, with the book's chance once the vig
# is off and the model's own, for back-testing the touchdown formula against the books (src/backtest_td.py). A row
# is written when a price is new or has moved, or the model's chance has moved a point.
TD_LOG = PRIVATE_LOGS / "td_log.csv"
TD_LOG_FIELDS = ["run_utc", "run_arizona", "game_id", "game", "kickoff_utc", "player", "player_id", "team", "position",
                 "book", "price", "fair_prob", "own_prob", "model_prob", "snap_share"]
LEG_FIELDS = ["id", "game", "game_id", "kickoff_utc", "player", "player_id", "position", "team", "opponent", "market",
              "market_key", "side", "line", "book", "price", "books", "projection", "model_prob", "implied_prob", "edge",
              "literal_prob", "literal_agrees", "tier", "flags", "tags", "rooting_conflict", "status", "correlation_group",
              "correlation_role", "reasoning"]
MONEYLINE = "moneyline"
SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
LISTED = ("out", "doubtful", "inactive", "questionable")  # who a game card's injury strip names, in this order
GAME_TICKETS = 2  # same-game tickets kept per size for each game's own Parlays section on the site
ANCHOR_RUSH_MARKETS = ("player_rush_attempts", "player_rush_yds")  # only running backs are priced in these


# ---------------------------------------------------------------- small pieces


def american_to_decimal(price: float) -> float:
    return 1.0 + (price / 100.0 if price > 0 else 100.0 / -price)


def decimal_to_american(decimal: float) -> int:
    return round((decimal - 1.0) * 100.0) if decimal >= 2.0 else round(-100.0 / (decimal - 1.0))


def bet_text(leg: dict) -> str:
    """'under 12.5 rush attempts', 'anytime TD' or 'moneyline'."""
    if leg["line"] is None:
        return leg["market"]
    return f"{leg['side']} {leg['line']:g} {leg['market']}"


def leg_text(leg: dict) -> str:
    return f"{leg['player']} {bet_text(leg)} ({leg['book']} {leg['price']:+d})"


def plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def repo_name() -> str | None:
    """'owner/name' from GitHub Actions or the git remote, so nothing about the account is written in code."""
    if os.environ.get("GITHUB_REPOSITORY"):
        return os.environ["GITHUB_REPOSITORY"]
    try:
        url = subprocess.run(["git", "-C", str(ROOT), "config", "--get", "remote.origin.url"], capture_output=True,
                             text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if "github.com" not in url:
        return None
    tail = url.split("github.com")[-1].lstrip(":/")
    return tail[:-4] if tail.endswith(".git") else tail or None


def next_runs(now: datetime, count: int = 5) -> list[dict]:
    """The next runs to expect: the outside scheduler's daily runs (config.json describes them), and the run
    the pregame check starts once inactives are due for each kickoff time in the odds cache."""
    runs: dict[datetime, list[str]] = {moment: ["daily run"] for moment in daily_board_runs(now, now + timedelta(days=3))}
    if fetch_odds.EVENTS_FILE.exists():
        events = json.loads(fetch_odds.EVENTS_FILE.read_text(encoding="utf-8"))["data"]
        waiting: dict[datetime, list[str]] = {}
        for entry in pregame.plan(now, events):
            if entry["state"] == "waiting" and entry["at"]:
                waiting.setdefault(entry["at"], []).append(entry["game"])
        for moment, games in waiting.items():
            runs.setdefault(moment, []).append(f"after inactives for {', '.join(games)}")
    return [{"utc": moment.isoformat(timespec="minutes"), "arizona": az(moment), "why": ", ".join(runs[moment])}
            for moment in sorted(runs)[:count]]


def official_inactives(status: dict | None, slate: list[dict]) -> list[dict]:
    """Skill-position players on the official inactives for the games on this board, each with the status he had
    in this run before the list marked him out. The next board compares with this list to say what changed."""
    if not status:
        return []
    game_of = {team: game["game"] for game in slate for team in (game["away"], game["home"])}
    found = [{"game": game_of[p["team"]], "team": p["team"], "player": p["name"], "player_id": p.get("gsis_id"),
              "position": p.get("position"), "was": p.get("was") or "active"}
             for p in status.get("players", [])
             if p.get("official_inactive") and p.get("team") in game_of and p.get("position") in SKILL_POSITIONS]
    return sorted(found, key=lambda item: (item["game"], item["team"], item["player"]))


def inactives_notes(status: dict | None, slate: list[dict]) -> list[str]:
    """Notes on the inactives lists that were due for this board's games and not used, so the board does not look
    more certain than it is. Until a source of the official list is trusted (fetch_status.TRUSTED_LISTS) that is
    every list, and one note says so; a trusted list that could not be read or failed the checks gets its own."""
    if not status:
        return []
    on_board = {game["game"] for game in slate}
    untrusted, notes = [], []
    for game in status.get("games", []):
        label = f"{game['away']}@{game['home']}"
        for team, seen in sorted((game.get("inactives") or {}).items()):
            if label not in on_board or seen.get("stage") != "due" or seen.get("used"):
                continue
            if not seen.get("trusted"):
                untrusted += [] if label in untrusted else [label]
            elif seen.get("list") != "game day":
                notes.append(f"{label}: {team}'s official inactives were due but could not be read ({seen.get('list')}), "
                             "so nobody on them is marked out on this board.")
            else:
                notes.append(f"{label}: {team}'s inactives list was not used because it failed the checks "
                             f"({'; '.join(seen.get('checks') or [])}), so nobody on it is marked out on this board.")
    if untrusted:
        notes.insert(0, f"Inactives for {', '.join(untrusted)} are not used: no source of the official list is trusted yet "
                        "(ESPN's game-day roster named players who then played), so nobody is marked out from a list and "
                        "questionable players keep their flag.")
    return notes


def missed_run_notes(now: datetime) -> list[str]:
    """Notes about runs after inactives that were given up on, from the notice file the pregame check writes.

    Only games that have already kicked off are repeated here, as a record on the next boards. Before kickoff
    the site shows the notice itself, and a board built then is the very rebuild the notice says was missing.
    """
    out = []
    for notice in pregame.load_notices():
        try:
            kick = datetime.fromisoformat(notice["kickoff_utc"])
        except (TypeError, ValueError):
            continue
        if kick < now <= kick + pregame.NOTICE_LIFE:
            out.append(str(notice["text"]))
    return out


def team_records(games: pd.DataFrame) -> dict[str, str]:
    """Each team's record so far, like '8-3' or '8-3-1', from the finished regular-season games in the schedule."""
    done = games[games["home_score"].notna() & games["away_score"].notna()]
    if "game_type" in done.columns:
        done = done[done["game_type"] == "REG"]
    tally: dict[str, list[int]] = {}
    for row in done.itertuples():
        home, away = tally.setdefault(row.home_team, [0, 0, 0]), tally.setdefault(row.away_team, [0, 0, 0])
        if row.home_score > row.away_score:
            home[0] += 1
            away[1] += 1
        elif row.home_score < row.away_score:
            away[0] += 1
            home[1] += 1
        else:
            home[2] += 1
            away[2] += 1
    return {team: f"{won}-{lost}" + (f"-{tied}" if tied else "") for team, (won, lost, tied) in tally.items()}


def game_injuries(game: dict, status: dict | None) -> list[dict]:
    """Skill-position players on either team who are out, doubtful, inactive or questionable, for the card's
    injury strip: the worst news first, the away team before the home team. Questionable players the official
    inactives cleared come last, with the status "active"."""
    if not status:
        return []
    order = {state: place for place, state in enumerate(LISTED + ("active",))}
    found = [{"player": person["name"], "team": person["team"], "position": person["position"], "status": person["status"],
              "designation": person.get("designation"), "injury": person.get("injury")}
             for person in status.get("players", [])
             if person.get("team") in (game["away"], game["home"]) and person.get("position") in SKILL_POSITIONS
             and (person.get("status") in LISTED or (person.get("status") == "active" and person.get("cleared_by_inactives")))]
    return sorted(found, key=lambda entry: (order[entry["status"]], entry["team"] != game["away"], entry["player"]))


def add_card_details(slate: list[dict], status: dict | None, season: int, forecast: dict | None = None,
                     now: datetime | None = None) -> None:
    """Add to each game what its card on the site shows beside the lines: both teams' records, the stadium, the
    roof, the weather and the injury strip. "weather" is the forecast for kickoff out of `forecast`, the file
    fetch_weather.py wrote for this run (fetch_weather.for_game() says what it holds); "temp" and "wind" are the
    schedule's own, which it rarely has before a game.

    These are decoration. A missing column, game or forecast leaves the value empty; it never stops a board.
    """
    try:
        games = nfl.load("schedules")
        games = games[games["season"] == season]
        records = team_records(games)
        rows = {row["game_id"]: row for row in games.to_dict("records")}
    except (FileNotFoundError, KeyError):
        records, rows = {}, {}

    def text(value) -> str | None:
        return None if value is None or pd.isna(value) or not str(value).strip() else str(value).strip()

    def number(value) -> int | None:
        return None if value is None or pd.isna(value) else int(value)

    for game in slate:
        row = rows.get(game.get("game_id"), {})
        game.update(away_record=records.get(game["away"]), home_record=records.get(game["home"]),
                    stadium=text(row.get("stadium")), roof=text(row.get("roof")), temp=number(row.get("temp")),
                    wind=number(row.get("wind")), injuries=game_injuries(game, status),
                    weather=fetch_weather.for_game(forecast, row, str(game.get("kickoff_utc")), now or utc_now()))


def weather_notes(slate: list[dict]) -> list[str]:
    """A note for the board when open-air games on it have no forecast, with the first one's reason."""
    bare = [game["weather"] for game in slate
            if (game.get("weather") or {}).get("roof") == fetch_weather.OUTDOORS and game["weather"].get("temp_f") is None]
    return [f"No weather forecast for {plural(len(bare), 'open-air game')} on this board: {bare[0].get('note') or 'none was pulled'}."] if bare else []


def game_tickets(tickets: dict[int, list[dict]], slate: list[dict]) -> dict[str, dict]:
    """The best few same-game tickets for each game, for that game's Parlays section on the site. The board's
    own list ("sgps", which board.txt prints) is unchanged: the best few across the whole slate."""
    return {game["game"]: {"two_leg": suggest([t for t in tickets[2] if t["game"] == game["game"]], GAME_TICKETS),
                           "three_leg": suggest([t for t in tickets[3] if t["game"] == game["game"]], GAME_TICKETS)}
            for game in slate}


def schedule_summary() -> dict:
    """The outside scheduler's jobs in a form the site can show: clock times in Arizona time, the look-ahead
    its runs ask for, and the minutes of the hour at which it starts the pregame check."""
    jobs = outside_schedule()
    return {"board_runs": [datetime(2000, 1, 1, hour, minute).strftime("%I:%M %p").lstrip("0") for hour, minute in jobs["board_runs"]],
            "board_hours": jobs["board_hours"], "check_minutes": jobs["check_minutes"]}


# ------------------------------------------------------------- the under lean


def summarise(legs: list[dict]) -> dict:
    """The one-line count at the top of every board, and a warning when unders dominate."""
    overs = sum(1 for leg in legs if leg["side"] == "over")
    unders = sum(1 for leg in legs if leg["side"] == "under")
    tds = sum(1 for leg in legs if leg["side"] == "yes")
    share = unders / len(legs) if legs else 0.0
    return {
        "legs": len(legs), "overs": overs, "unders": unders, "tds": tds, "under_share": round(share, 3),
        "line": f"{plural(len(legs), 'leg')}: {plural(overs, 'over')}, {plural(unders, 'under')}, {plural(tds, 'TD')}",
        "warning": (f"{share:.0%} of this board is unders. The calibration may be shrinking too hard for this slate."
                    if share > UNDER_WARNING_SHARE else None),
    }


# --------------------------------------------------------- same-game tickets


def anchor_rule() -> str:
    """What a ticket may start from, in words. A leg on hold reaches no ticket (ticket_worthy), so a rush over
    that model.HELD holds is named as held, not as an anchor."""
    label = lambda market: model.MARKETS[market]["label"]  # noqa: E731
    free = [label(market) for market in ANCHOR_RUSH_MARKETS if not model.hold_flag(market, "over")]
    held = [label(market) for market in ANCHOR_RUSH_MARKETS if model.hold_flag(market, "over")]
    return ((f"an RB {' or '.join(free)} over, " if free else "") + "an anytime TD or a team moneyline"
            + (f" (RB {' and '.join(held)} overs are on hold)" if held else ""))


def is_anchor(leg: dict, price: int | None = None) -> bool:
    """A leg a ticket may be built on: a running back's rush attempts or rush yards over, an anytime TD priced
    +500 or shorter at the ticket's book (`price`; the leg's own best price when not given), or a team moneyline.
    An under is never an anchor. A rush over on hold is still an anchor by this test, but ticket_worthy() keeps
    it out of every ticket before the anchors are looked for."""
    if leg.get("market_key") == MONEYLINE:
        return True
    if leg["side"] == "yes":
        return (leg["price"] if price is None else price) <= model.LONGSHOT_PRICE
    return leg["side"] == "over" and leg.get("market_key") in ANCHOR_RUSH_MARKETS


def ticket_worthy(leg: dict) -> bool:
    """Can this leg go into a same-game ticket (and so a boost) at all? Not when the calibrated and as-written
    numbers disagree, not when the book disagrees with the model about the player's volume, not when its market and
    side are on hold (model.HELD), and an anytime TD only when the player has model.TICKET_SHARE of his team's
    touches or targets."""
    flags = leg.get("flags", [])
    if not leg.get("literal_agrees", True) or model.VOLUME_FLAG in flags or any(flag.startswith(model.HOLD_FLAG) for flag in flags):
        return False
    if leg.get("market_key") == "player_anytime_td" and "touch_share" in leg:
        return max(leg["touch_share"], leg.get("target_share") or 0.0) >= model.TICKET_SHARE
    return True


def boost_worthy(leg: dict, price: int) -> bool:
    """Can a ticket holding this leg at this price take a boost? An anytime TD only when it is priced in an open
    range (model.TD_OPEN, closed until the model beats the book there); every other leg can."""
    return leg.get("market_key") != "player_anytime_td" or model.td_range_open(price)


def moneyline_legs(slate: list[dict], rooting: set[str] | frozenset[str] = frozenset()) -> list[dict]:
    """One leg-shaped entry for each team with a posted moneyline, for anchoring tickets only.

    They are never picks. The model has no view on who wins, so each one carries the book's own probability
    with the vig removed and an edge of zero. A moneyline sits on the script "that team ahead". It is a
    rooting conflict when the other team is one the owner roots for.
    """
    out = []
    for game in slate:
        for team, books in (game.get("moneylines") or {}).items():
            opponent = game["home"] if team == game["away"] else game["away"]
            conflict = opponent in rooting
            out.append({
                "id": f"{game['game']}|{MONEYLINE}|{team}", "game": game["game"], "player": team, "player_id": f"team:{team}",
                "team": team, "opponent": opponent, "market": "moneyline", "market_key": MONEYLINE, "side": "win",
                "line": None, "tier": None, "flags": [], "tags": ["rooting conflict"] if conflict else [],
                "rooting_conflict": conflict, "literal_agrees": True, "correlation_group": f"{game['game']}: {team} ahead",
                "offers": [{"book": book, "line": None, "price": offer["price"], "model_prob": offer["fair"],
                            "implied_prob": offer["fair"], "edge": 0.0} for book, offer in sorted(books.items())],
            })
    return out


def ticket_candidates(legs: list[dict], size: int, moneylines: list[dict] | tuple = (),
                      require_anchor: bool = True) -> list[dict]:
    """Every ticket of `size` legs that shares a game script, uses one leg per player and sits at one book.

    Only legs that pass ticket_worthy() are used, so the others never reach a boost either. With `require_anchor`, a
    ticket must hold an anchor leg (see is_anchor, judged at the ticket's book), so none is made of unders alone, and
    `moneylines` are offered as anchors; the anchor recorded is the likeliest of the ticket's anchor legs. Without it
    the moneylines are ignored, any same-script legs can be combined and the anchor is simply the likeliest leg.
    "value" is the expected profit per unit staked: the chance all legs hit (taken as independent) times the decimal
    price, less the stake. "boostable" is False for a ticket holding an anytime TD at a price where the model has not
    beaten the book (boost_worthy()): it is still a parlay, but allocate_boosts() passes over it.
    """
    groups: dict[str, list[dict]] = {}
    for leg in list(legs) + (list(moneylines) if require_anchor else []):
        if leg.get("correlation_group") and ticket_worthy(leg):
            groups.setdefault(leg["correlation_group"], []).append(leg)
    tickets = []
    for group, members in groups.items():
        for book in ("DK", "FD"):
            # a moneyline has no model edge to clear; every other leg needs the minimum edge at this book
            priced = [(leg, offer) for leg in members for offer in leg["offers"]
                      if offer["book"] == book and (offer["edge"] >= model.MIN_EDGE or leg.get("market_key") == MONEYLINE)]
            for combo in itertools.combinations(priced, size):
                if len({leg["player_id"] for leg, _ in combo}) < size:
                    continue
                anchors = [pair for pair in combo if is_anchor(pair[0], pair[1]["price"])] if require_anchor else list(combo)
                if not anchors:
                    continue  # the anchor rule: nothing to build on, for example a ticket of unders alone
                decimal = model_prob = implied = 1.0
                for _, offer in combo:
                    decimal *= american_to_decimal(offer["price"])
                    model_prob *= offer["model_prob"]
                    implied *= offer["implied_prob"]
                anchor = max(anchors, key=lambda pair: pair[1]["model_prob"])[0]
                tickets.append({
                    "size": size, "group": group, "game": combo[0][0]["game"], "book": book,
                    "legs": [{"id": leg["id"], "player": leg["player"], "team": leg["team"], "bet": bet_text({**leg, "line": offer["line"]}),
                              "price": offer["price"], "model_prob": offer["model_prob"], "edge": offer["edge"],
                              "tier": leg["tier"], "flagged": bool(leg["flags"]), "anchor": leg["id"] == anchor["id"],
                              "moneyline": leg.get("market_key") == MONEYLINE} for leg, offer in combo],
                    "leg_ids": sorted(leg["id"] for leg, _ in combo), "anchor": anchor["id"], "anchor_player": anchor["player"],
                    "decimal": round(decimal, 3), "price": decimal_to_american(decimal),
                    # the legs are treated as independent here; legs that share a script hit together more often
                    # than that, so this understates the chance and the book's parlay price will be shorter too
                    "model_prob": round(model_prob, 4), "implied_prob": round(implied, 4),
                    "value": round(model_prob * decimal - 1.0, 4),
                    "rooting_conflict": any(leg["rooting_conflict"] for leg, _ in combo),
                    "flagged_legs": sum(1 for leg, _ in combo if leg["flags"]),
                    "boostable": all(boost_worthy(leg, offer["price"]) for leg, offer in combo),
                })
    return tickets


def suggest(tickets: list[dict], limit: int = SUGGESTED_PER_SIZE) -> list[dict]:
    """The best few tickets by value, at most two per game script and without leaning on one leg more than twice."""
    chosen, uses, per_group = [], {}, {}
    for ticket in sorted(tickets, key=lambda t: -t["value"]):
        if per_group.get(ticket["group"], 0) >= 2 or any(uses.get(leg_id, 0) >= 2 for leg_id in ticket["leg_ids"]):
            continue
        chosen.append(ticket)
        per_group[ticket["group"]] = per_group.get(ticket["group"], 0) + 1
        for leg_id in ticket["leg_ids"]:
            uses[leg_id] = uses.get(leg_id, 0) + 1
        if len(chosen) == limit:
            break
    return chosen


def allocate_boosts(tickets_by_size: dict[int, list[dict]], rules: list[dict], require_anchor: bool = False) -> list[dict]:
    """One ticket per boost: in its price range, the one with the most expected profit per unit staked at the
    boosted price. The bigger boost chooses first, and no ticket's anchor leg appears on another. A ticket holding
    an anytime TD priced where the model has not beaten the book is never offered ("boostable"). `require_anchor`
    only changes the wording when nothing can be offered."""
    kind = "anchored same-script" if require_anchor else "same-script"
    taken_anchors: set[str] = set()
    taken_legs: set[str] = set()
    out = []
    unproven = (f" Tickets holding an anytime TD priced {model.td_closed_text()} are not offered for a boost: the model has "
                "not beaten the book at those prices.")
    for rule in sorted(rules, key=lambda r: -r["boost"]):
        everything = tickets_by_size.get(rule["legs"], [])
        pool = [t for t in everything if t.get("boostable", True)]
        left_out = unproven if len(pool) < len(everything) else ""
        in_range = [t for t in pool if rule["min_price"] <= t["price"] <= rule["max_price"]]
        free = [t for t in in_range if t["anchor"] not in taken_legs and not (set(t["leg_ids"]) & taken_anchors)]

        def boosted_value(ticket: dict) -> float:
            return ticket["model_prob"] * (1.0 + (1.0 + rule["boost"]) * (ticket["decimal"] - 1.0)) - 1.0

        key = boosted_value
        entry = {"name": rule["name"], "boost": rule["boost"], "max_stake": rule["max_stake"], "legs": rule["legs"],
                 "range": f"{rule['min_price']:+d} to {rule['max_price']:+d}", "pick": "best expected value", "ticket": None,
                 "alternative": None, "note": None}

        def with_boost(ticket: dict) -> dict:
            boosted_decimal = 1.0 + (1.0 + rule["boost"]) * (ticket["decimal"] - 1.0)
            return {**ticket, "boosted_price": decimal_to_american(boosted_decimal), "boosted_value": round(boosted_value(ticket), 4)}

        if free:
            best = max(free, key=key)
            entry["ticket"] = with_boost(best)
            # the pick stays even if it goes against a team the owner roots for; the next-best clean ticket is
            # listed beside it so there is something to use if he skips it
            clean = [t for t in free if not t["rooting_conflict"]]
            if best["rooting_conflict"] and clean:
                entry["alternative"] = with_boost(max(clean, key=key))
            taken_anchors.add(best["anchor"])
            taken_legs.update(best["leg_ids"])
        elif in_range:
            entry["note"] = (f"Every {rule['legs']}-leg ticket in the {entry['range']} range shares its anchor leg with the "
                             "other boost's ticket, so none is offered.")
        elif pool:
            nearest = min(pool, key=lambda t: min(abs(t["price"] - rule["min_price"]), abs(t["price"] - rule["max_price"])))
            entry["note"] = (f"No {rule['legs']}-leg {kind} ticket is priced {entry['range']} on this slate. "
                             f"The nearest is {nearest['price']:+d} at {nearest['book']}: "
                             + " + ".join(f"{leg['player']} {leg['bet']}" for leg in nearest["legs"]) + "." + left_out)
        elif everything:
            entry["note"] = f"No {rule['legs']}-leg {kind} ticket on this slate can take a boost." + left_out
        else:
            entry["note"] = (f"No {rule['legs']}-leg {kind} ticket can be built from this board's legs."
                             + (f" A ticket has to start from {anchor_rule()}." if require_anchor else ""))
        out.append(entry)
    return sorted(out, key=lambda e: e["boost"])


# -------------------------------------------------------------- what changed


def change(leg_id: str | None, text: str, leg: dict | None = None, old: str | None = None, new: str | None = None,
           why: str | None = None, game: str | None = None, player: str | None = None) -> dict:
    """One line of the change log. `text` is the sentence, which is all board.txt prints. The other keys are the
    same change in pieces, so the site can put it under its game and draw old -> new."""
    return {"id": leg_id, "text": text, "game": leg["game"] if leg else game, "player": leg["player"] if leg else player,
            "bet": bet_text(leg) if leg else None, "old": old, "new": new, "why": why}


def diff(previous: dict | None, board: dict, priced: list[dict], now: datetime) -> dict:
    """Compare this board with the previous one and say what happened in plain words."""
    changes = {"generated_utc": board["generated_utc"], "generated_arizona": board["generated_arizona"],
               "previous_utc": None, "previous_arizona": None, "headline": "", "added": [], "removed": [],
               "line_moved": [], "price_moved": [], "status_changed": [], "tier_changed": [], "kicked_off": 0}
    if not previous or "legs" not in previous:
        changes["headline"] = "First run: there is no earlier board to compare with."
        return changes
    changes["previous_utc"] = previous.get("generated_utc")
    changes["previous_arizona"] = previous.get("generated_arizona")
    old = {leg["id"]: leg for leg in previous["legs"]}
    new = {leg["id"]: leg for leg in board["legs"]}
    old_games = {game["game"] for game in previous.get("slate", [])}
    new_games = {game["game"] for game in board["slate"]}
    gated = {g["id"]: g["reason"] for g in board["gated"]}
    gated_players = {g["player"]: g["reason"] for g in board["gated"]}
    skipped = {s["id"]: s for s in board["skips"]}
    now_priced = {(p["player_id"], p["market_key"]): p for p in priced}

    gated_before = {g["player"] for g in previous.get("gated", [])}
    for leg_id, leg in new.items():
        if leg_id in old:
            continue
        if model.CLEARED_NOTE in leg.get("tags", []) and leg["player"] in gated_before:
            why = "he is not on the official inactives list, so he is active"
        else:
            why = ("its game is now inside the window" if leg["game"] not in old_games
                   else f"the edge is now {leg['edge']:.1%}")
        changes["added"].append(change(leg_id, f"Added: {leg_text(leg)}, {leg['tier']} tier, because {why}.", leg,
                                       new=f"{leg['book']} {leg['price']:+d}", why=why))

    for leg_id, leg in old.items():
        if leg_id in new:
            continue
        if datetime.fromisoformat(leg["kickoff_utc"]) <= now:
            changes["kicked_off"] += 1
            continue
        current = now_priced.get((leg["player_id"], leg["market_key"]))
        if leg_id in gated or leg["player"] in gated_players:
            why = f"ruled out: {gated.get(leg_id) or gated_players[leg['player']]}"
        elif leg_id in skipped and skipped[leg_id]["kind"] == "not trusted":
            why = f"the model's edge grew to {skipped[leg_id]['edge']:.0%}, which is too large to trust"
        elif leg_id in skipped and skipped[leg_id]["kind"] == "blowout":
            why = "the blowout rule now applies to this game"
        elif leg["game"] not in new_games:
            why = "its game is outside this run's window"
        elif leg.get("position") == "QB" and leg.get("market_key") == "player_anytime_td":
            why = "quarterback anytime TDs are no longer priced"
        elif current is None:
            why = "the books no longer offer it"
        elif leg["line"] is not None and current["line"] is not None and current["line"] != leg["line"]:
            why = f"line moved {leg['line']:g} to {current['line']:g} and the edge is now {current['edge']:.1%}"
        else:
            why = f"the edge fell from {leg['edge']:.1%} to {current['edge']:.1%}"
        changes["removed"].append(change(leg_id, f"Removed: {leg_text(leg)}, {why}.", leg,
                                         old=f"{leg['book']} {leg['price']:+d}", why=why))

    for leg_id in old.keys() & new.keys():
        before, after = old[leg_id], new[leg_id]
        name = f"{after['player']} {after['market']}"
        if before["line"] != after["line"] and before["line"] is not None and after["line"] is not None:
            changes["line_moved"].append(change(leg_id, (
                f"Line moved: {name} {before['line']:g} to {after['line']:g} ({after['book']}); "
                f"still {after['side']}, edge {after['edge']:.1%}."), after, old=f"{before['line']:g}", new=f"{after['line']:g}"))
        elif before["book"] != after["book"] or abs(before["price"] - after["price"]) >= PRICE_MOVE:
            changes["price_moved"].append(change(leg_id, (
                f"Price moved: {after['player']} {bet_text(after)} was {before['book']} {before['price']:+d}, "
                f"now {after['book']} {after['price']:+d}; edge {after['edge']:.1%}."), after,
                old=f"{before['book']} {before['price']:+d}", new=f"{after['book']} {after['price']:+d}"))
        cleared = model.CLEARED_NOTE in after.get("tags", []) and before.get("status") == "questionable"
        if before.get("status") != after.get("status") and not cleared:  # a cleared player gets his own line below
            text = f"Status changed: {after['player']} was {before.get('status')}, now {after.get('status')}."
            if text not in {item["text"] for item in changes["status_changed"]}:  # once per player, not once per leg
                changes["status_changed"].append(change(leg_id, text, after, old=before.get("status"), new=after.get("status")))
        if before["tier"] != after["tier"]:
            fresh = [flag for flag in after["flags"] if flag not in before["flags"]]
            gone = [flag for flag in before["flags"] if flag not in after["flags"]]
            why = (f"new flag: {'; '.join(fresh)}" if fresh else f"flag cleared: {'; '.join(gone)}" if gone
                   else f"edge {before['edge']:.1%} to {after['edge']:.1%}")
            changes["tier_changed"].append(change(leg_id, (
                f"Tier changed: {after['player']} {bet_text(after)} went from {before['tier']} to {after['tier']} ({why})."),
                after, old=before["tier"], new=after["tier"], why=why))

    # The official inactives: one line for each player the list newly marks out. "Newly" is judged against the
    # previous board (its own inactives, then the statuses its cards showed), not against this run, because ESPN's
    # notes can already call a player inactive by the time the list is read.
    listed_before = {(item["team"], item["player"]) for item in previous.get("inactives", [])}
    shown_before = {(p["team"], p["player"]): p["status"] for game in previous.get("slate", []) for p in (game.get("injuries") or [])}
    had_statuses = any("injuries" in game for game in previous.get("slate", []))
    announced = set()
    for item in board.get("inactives", []):
        key = (item["team"], item["player"])
        was = shown_before.get(key, "active") if had_statuses else item.get("was") or "active"
        if key in listed_before or was in ("out", "inactive"):
            continue  # already out on the previous board: the list changes nothing
        dropped = [leg for leg in old.values() if (leg["team"], leg["player"]) == key and leg["id"] not in new]
        legs = f" and his {plural(len(dropped), 'leg')} {'is' if len(dropped) == 1 else 'are'} off the board" if dropped else ""
        changes["status_changed"].append(change(
            None, f"Inactive: {item['player']} ({item['team']} {item['position']}) is on the official inactives list for "
                  f"{item['game']}, so he is marked out{legs}.",
            game=item["game"], player=item["player"], old=was, new="out", why="on the official inactives list"))
        announced.add(item["player"])

    # And the other side of the list: a questionable player who is not on it plays. One line per player whose legs
    # now carry "active, was questionable" and who was questionable on the previous board.
    cleared_now: dict[tuple, list[dict]] = {}
    for leg in board["legs"]:
        if model.CLEARED_NOTE in leg.get("tags", []):
            cleared_now.setdefault((leg["team"], leg["player"]), []).append(leg)
    for key, legs in cleared_now.items():
        was_q = (shown_before.get(key) == "questionable" if had_statuses else False) or any(
            (leg["team"], leg["player"]) == key and leg.get("status") == "questionable" for leg in old.values())
        if not was_q:
            continue
        back = [leg for leg in legs if leg["id"] not in old]
        returning = f", and {plural(len(back), 'leg')} {'is' if len(back) == 1 else 'are'} back on the board" if back else ""
        first_leg = legs[0]
        changes["status_changed"].append(change(
            None, f"Active: {first_leg['player']} ({first_leg['team']} {first_leg['position']}) is not on the official inactives list "
                  f"for {first_leg['game']}, so he plays: the questionable flag is replaced by the note \"{model.CLEARED_NOTE}\"{returning}.",
            game=first_leg["game"], player=first_leg["player"], old="questionable", new="active",
            why="not on the official inactives list"))

    was_gated = {g["reason"] for g in previous.get("gated", [])}
    game_of = {team: game["game"] for game in board["slate"] for team in (game.get("away"), game.get("home"))}
    first = {}
    for entry in board["gated"]:
        first.setdefault(entry["reason"], entry)  # the first leg each reason took off the board says whose game it is
    for reason in sorted({g["reason"] for g in board["gated"]} - was_gated):
        if first[reason].get("player") in announced and reason.startswith(first[reason]["player"]):
            continue  # his own "Inactive:" line already says it
        changes["status_changed"].append(change(None, f"Ruled out: {reason}. Legs that depend on it are off the board.",
                                                game=game_of.get(first[reason].get("team")), player=first[reason].get("player"),
                                                why=reason))

    counts = [(len(changes["added"]), "added"), (len(changes["removed"]), "removed"),
              (len(changes["line_moved"]), "line moved"), (len(changes["price_moved"]), "price moved"),
              (len(changes["status_changed"]), "status changed"), (len(changes["tier_changed"]), "tier changed")]
    said = ", ".join(f"{count} {label}" for count, label in counts if count)
    changes["headline"] = (said or "Nothing changed") + f" since {changes['previous_arizona'] or 'the previous run'}."
    if changes["kicked_off"]:
        changes["headline"] += f" {plural(changes['kicked_off'], 'earlier leg')} dropped off because the game kicked off."
    return changes


# --------------------------------------------------------------- the outputs


def build(hours: float) -> tuple[dict, dict]:
    """Returns (board for picks.json, model result). Reads caches only."""
    now = utc_now()
    config = load_config()
    result = model.run()
    until = now + timedelta(hours=hours)
    slate = [g for g in result["games"] if now < datetime.fromisoformat(g["kickoff_utc"]) <= until]
    games = {g["game"] for g in slate}
    teams = {team for g in slate for team in (g["away"], g["home"])}
    legs = [leg for leg in result["legs"] if leg["game"] in games]
    skips = [skip for skip in result["skips"] if skip["game"] in games]
    gated = [g for g in result["gated"] if g["team"] in teams]
    for game in slate:
        game["kickoff_arizona"] = az(datetime.fromisoformat(game["kickoff_utc"]))

    require_anchor = bool(config.get("require_anchor", True))
    anchors = moneyline_legs(slate, set(config["rooting_teams"])) if require_anchor else []
    tickets = {size: ticket_candidates(legs, size, anchors, require_anchor) for size in (2, 3)}
    notes = missed_run_notes(now) + list(result["notes"])
    flipped = sum(1 for leg in legs if leg.get("literal_agrees") is False)
    if flipped:
        notes.append(f"{plural(flipped, 'leg')} on this board carry the flag \"{model.FLIP_FLAG}\": the calibrated model and "
                     "the rules as written point opposite ways, so they sit in B tier and are left out of every ticket.")
    sources = {"odds_pulled_utc": None, "status_generated_utc": None, "status_source": None,
               "nflverse_fetched_utc": nfl.run_info()["fetched_utc"], "last_completed_week": nfl.run_info()["last_completed_week"]}
    credits = {"this_run": None, "used": None, "remaining": None}
    if fetch_odds.LAST_PULL_FILE.exists():
        pull = json.loads(fetch_odds.LAST_PULL_FILE.read_text(encoding="utf-8"))
        sources["odds_pulled_utc"] = pull["pulled_utc"]
        credits = {"this_run": pull.get("cost"), "used": pull.get("used"), "remaining": pull.get("remaining")}
        age = (now - datetime.fromisoformat(pull["pulled_utc"])).total_seconds() / 3600
        if age > STALE_HOURS:
            notes.append(f"The odds on this board were pulled {age:.0f} hours ago.")
    status = None
    try:
        status = fetch_status.load()
        sources.update(status_generated_utc=status["generated_utc"], status_source=status["source"])
        age = (now - datetime.fromisoformat(status["generated_utc"])).total_seconds() / 3600
        if age > STALE_HOURS:
            notes.append(f"Player status was last checked {age:.0f} hours ago.")
        if status["source"] != "espn":
            notes.append("ESPN could not be reached for every team, so some statuses come from nflverse and may be incomplete.")
    except FileNotFoundError:
        notes.append("No player status file was found, so nobody could be checked against the injury gate.")
    if not slate:
        notes.append(f"No games with posted odds kick off in the next {hours:g} hours.")
    add_card_details(slate, status, result["season"], fetch_weather.load(), now)
    inactives = official_inactives(status, slate)
    notes += inactives_notes(status, slate) + weather_notes(slate)

    board = {
        "generated_utc": now.isoformat(timespec="seconds"), "generated_arizona": az(now), "repo": repo_name(),
        "window_hours": hours, "season": result["season"], "slate": slate, "summary": summarise(legs),
        "legs": [{k: leg.get(k) for k in LEG_FIELDS} for leg in legs], "skips": skips, "gated": gated,
        "sgps": {"two_leg": suggest(tickets[2]), "three_leg": suggest(tickets[3])},
        "game_sgps": game_tickets(tickets, slate),
        "inactives": inactives,
        "boosts": allocate_boosts(tickets, config["boosts"], require_anchor),
        "anchor_rule": require_anchor,
        "credits": credits, "sources": sources, "notes": notes, "next_runs": next_runs(now),
        "schedule": schedule_summary(),
        "calibration": "off (rules as written)" if model.CALIBRATION["rush_att"] == (0.0, 1.0) else "on" + (
            ", team volume fix on" if model.VOLUME_FIX else ", passing fix on" if model.PASSING_FIX else "") + (
            f" (refit on graded results for {', '.join(model.MARKETS[m]['label'] for m in sorted(model.RECALIBRATION))})" if model.RECALIBRATION else ""),
        "recalibration": model.recalibration_text(),  # the refits in force for this run, kept in the slate log for the next refit
        "rooting_teams": config["rooting_teams"],
    }
    return board, result


def ticket_lines(ticket: dict, indent: str = "    ") -> list[str]:
    head = (f"{ticket['book']} about {ticket['price']:+d}: model {ticket['model_prob']:.0%} against {ticket['implied_prob']:.0%} "
            f"implied, expected {ticket['value']:+.0%} a unit staked [{ticket['group']}]"
            + ("  [rooting conflict]" if ticket["rooting_conflict"] else ""))
    def mark(leg: dict) -> str:
        if leg.get("moneyline"):
            return "  [anchor: the book's own odds, no model edge]" if leg.get("anchor") else "  [the book's own odds, no model edge]"
        return ("  [anchor]" if leg.get("anchor") else "") + ("  (flagged)" if leg["flagged"] else "")

    return [indent + head] + [f"{indent}  - {leg['player']} {leg['bet']} ({leg['price']:+d}){mark(leg)}" for leg in ticket["legs"]]


def render_text(board: dict, changes: dict) -> str:
    """The board as plain ASCII text."""
    out: list[str] = []
    wrap = lambda text, indent: textwrap.wrap(text, width=96, initial_indent=indent, subsequent_indent=indent)  # noqa: E731
    credits = board["credits"]
    spent = (f"Odds API credits: {credits['this_run']} this run, {credits['used']:,} used, {credits['remaining']:,} left"
             if credits["remaining"] is not None else "Odds API credits: not recorded")
    out += ["NFL PROP BOARD", f"Updated {board['generated_arizona']} | {spent}",
            f"Window: games kicking off in the next {board['window_hours']:g} hours | calibration {board['calibration']}", ""]
    for game in board["slate"]:
        out.append(f"  {game['game']:<9}{game['kickoff_arizona']:<25}{game['home']} {game['home_spread']:+g}, total {game['total']:g}"
                   + ("  BLOWOUT RULE ON" if game["blowout"] else ""))
        weather = game.get("weather") or {}
        if weather.get("line"):  # the forecast for an open-air game, or the words "retractable roof"
            said = fetch_weather.describe(weather, ", ", "F") if weather.get("temp_f") is not None else weather["line"]
            out.append(f"{'':<11}weather: {said}" + (f"  WEATHER FLAG: {weather['flag']}" if weather.get("flag") else ""))
    if any((game.get("weather") or {}).get("temp_f") is not None for game in board["slate"]):
        out.append(f"  Forecast for each kickoff; it is shown here and prices nothing. {fetch_weather.CREDIT} ({fetch_weather.CREDIT_LINK})")
    out += ["", board["summary"]["line"]]
    if board["summary"]["warning"]:
        out.append(f"WARNING: {board['summary']['warning']}")

    anchored = board.get("anchor_rule", False)
    out += ["", "BOOSTS"]
    out += wrap(f"Anchor rule on: every ticket starts from {anchor_rule()}, then adds legs on the same game script."
                if anchored else "Anchor rule off: a ticket can be any legs that share a game script.", "  ")
    for boost in board["boosts"]:
        out.append(f"  {boost['name']} (${boost['max_stake']} max, {boost['legs']} legs, {boost['range']}, {boost['pick']})")
        if boost["ticket"]:
            out += ticket_lines(boost["ticket"])
            out.append(f"      with the boost about {boost['ticket']['boosted_price']:+d}")
            if boost["alternative"]:
                out.append("    if you skip that one for the rooting conflict:")
                out += ticket_lines(boost["alternative"])
                out.append(f"      with the boost about {boost['alternative']['boosted_price']:+d}")
        else:
            out += wrap(boost["note"], "    ")
    out += ["  Ticket prices are the legs multiplied together. A book prices a same-game parlay shorter than",
            "  that when the legs move together, so check the real price is still in range before boosting."]
    if model.td_closed_text():
        out += wrap(f"No boost uses an anytime TD priced {model.td_closed_text()}: the model has not beaten the book at those "
                    "prices, so those legs are B tier at most and stay out of boosts.", "  ")

    for label, key in (("SAME GAME PARLAYS, 2 LEGS", "two_leg"), ("SAME GAME PARLAYS, 3 LEGS", "three_leg")):
        out += ["", label]
        if not board["sgps"][key]:
            out.append("  none: no anchor leg shares a game script with enough other legs at the same book" if anchored
                       else "  none: no legs share a game script at the same book")
        for ticket in board["sgps"][key]:
            out += ticket_lines(ticket, "  ")

    for tier, title in (("A", "A TIER (edge 8% or more, no flags)"), ("B", "B TIER (edge 5% to 8%, or any flag)")):
        rows = [leg for leg in board["legs"] if leg["tier"] == tier]
        out += ["", f"{title}: {len(rows)}"]
        for number, leg in enumerate(rows, 1):
            tags = "".join(f"  [{tag}]" for tag in leg["tags"])
            out.append(f"  {number}. {leg['player']} ({leg['team']} {leg['position']}, {leg['game']}) {bet_text(leg)}  "
                       f"{leg['book']} {leg['price']:+d}{tags}")
            out.append(f"     model {leg['model_prob']:.1%} | book {leg['implied_prob']:.1%} | edge {leg['edge']:+.1%} | "
                       f"rules as written {leg['literal_prob']:.1%}" + (f" | {leg['status'].upper()}" if leg["status"] != "active" else ""))
            out += wrap(leg["reasoning"], "     ")
            for flag in leg["flags"]:
                out += wrap(f"flag: {flag}", "     ")

    out += ["", f"SKIPS: {len(board['skips'])}"]
    for skip in board["skips"]:
        out += wrap(f"[{skip['kind']}] {leg_text(skip)}: {skip['reason']}", "  ")
    out += ["", "WHAT CHANGED", f"  {changes['headline']}"]
    for key in ("status_changed", "removed", "added", "line_moved", "price_moved", "tier_changed"):
        for item in changes[key]:
            out += wrap(item["text"], "  ")
    if board["notes"]:
        out += ["", "NOTES"]
        for note in board["notes"]:
            out += wrap(f"- {note}", "  ")
    return "\n".join(out) + "\n"


def append_log(board: dict) -> int:
    """One row per recommended leg per run."""
    PICKS_LOG.parent.mkdir(parents=True, exist_ok=True)
    is_new = not PICKS_LOG.exists()
    with open(PICKS_LOG, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LOG_FIELDS, lineterminator="\n")
        if is_new:
            writer.writeheader()
        for leg in board["legs"]:
            row = {field: leg.get(field) for field in LOG_FIELDS}
            row.update(run_utc=board["generated_utc"], run_arizona=board["generated_arizona"],
                       flags="; ".join(leg["flags"]), tags="; ".join(leg["tags"]))
            writer.writerow(row)
    return len(board["legs"])


def skip_rows(board: dict) -> list[dict]:
    """One skips-log row per skip. A skip's id is the leg id (player|market|side); its side is the bet that was
    skipped, which for a popular skip is the over or the TD, not the side in the id."""
    slate = {game["game"]: game for game in board["slate"]}
    rows = []
    for skip in board["skips"]:
        game = slate.get(skip["game"], {})
        player_id, market_key = (str(skip["id"]).split("|") + [None, None])[:2]
        row = {field: skip.get(field) for field in SKIP_LOG_FIELDS}
        row.update(run_utc=board["generated_utc"], run_arizona=board["generated_arizona"], game_id=game.get("game_id"),
                   kickoff_utc=game.get("kickoff_utc"), player_id=player_id, market_key=market_key)
        rows.append(row)
    return rows


def slate_rows(board: dict, shadow: dict | None = None) -> list[dict]:
    """One slate-log row per game the run covered, with the lines it saw and the refits (recalibrate.py) it priced
    with, so a later refit can start from the model's own probabilities. `shadow` is model.run()'s "shadow": when
    that pricing worked, each row carries its switch, which tells the grader this run priced both versions."""
    priced = shadow["switch"] if shadow and shadow.get("legs") is not None else ""
    return [{"run_utc": board["generated_utc"], "run_arizona": board["generated_arizona"], "game_id": game.get("game_id"),
             "game": game["game"], "away": game["away"], "home": game["home"], "kickoff_utc": game["kickoff_utc"],
             "home_spread": game.get("home_spread"), "total": game.get("total"), "favorite": game.get("favorite") or "",
             "recalibration": board.get("recalibration", ""), "shadow": priced}
            for game in board["slate"]]


def shadow_rows(board: dict, shadow: dict | None) -> list[dict]:
    """The shadow run's legs for the games on this board, as shadow-log rows: the picks log's columns, stamped with
    the board's own run so the grader can line the two up, plus the switch the shadow priced with."""
    if not shadow or shadow.get("legs") is None:
        return []
    games = {game["game"] for game in board["slate"]}
    rows = []
    for leg in shadow["legs"]:
        if leg["game"] in games:
            row = {field: leg.get(field) for field in LOG_FIELDS}
            row.update(run_utc=board["generated_utc"], run_arizona=board["generated_arizona"],
                       flags="; ".join(leg["flags"]), tags="; ".join(leg["tags"]), switch=shadow["switch"])
            rows.append(row)
    return rows


def ticket_terms(leg: dict) -> tuple[str, float | None]:
    """A ticket leg's side and line, read back from what ticket_candidates() wrote. The side is the third part of
    its id (player|market|side; a moneyline's id ends in the team, and its side is "win"). The line is the number in
    its bet text, which is the line at the ticket's own book; a touchdown and a moneyline have none."""
    parts = str(leg["id"]).split("|")
    side = "win" if parts[1] == MONEYLINE else parts[2]
    said = TICKET_BET.match(str(leg["bet"]))
    if said and said.group(1) != side:
        raise ValueError(f"ticket leg {leg['id']} says '{leg['bet']}'")
    return side, float(said.group(2)) if said else None


def ticket_rows(board: dict) -> list[dict]:
    """The tickets this board suggests, as tickets-log rows, one per ticket leg: the two-leg and three-leg lists and
    the pick for each boost (not the stand-in listed beside a pick with a rooting conflict). Each row carries its
    ticket's book, its price with the legs multiplied together and, for a boost, the boost and the boosted price."""
    slate = {game["game"]: game for game in board["slate"]}
    listed = [(name, place, ticket, None) for name in ("two_leg", "three_leg") for place, ticket in enumerate(board["sgps"][name], 1)]
    listed += [("boost", place, boost["ticket"], boost) for place, boost in enumerate(board["boosts"], 1) if boost.get("ticket")]
    rows = []
    for name, place, ticket, boost in listed:
        game = slate.get(ticket["game"], {})
        head = {"run_utc": board["generated_utc"], "run_arizona": board["generated_arizona"], "game_id": game.get("game_id"),
                "game": ticket["game"], "kickoff_utc": game.get("kickoff_utc"), "list": name, "place": place,
                "name": boost["name"] if boost else "", "boost": boost["boost"] if boost else None, "book": ticket["book"],
                "price": ticket["price"], "boosted_price": ticket.get("boosted_price") if boost else None,
                "model_prob": ticket.get("model_prob"), "value": ticket.get("value"), "group": ticket.get("group")}
        for number, leg in enumerate(ticket["legs"], 1):
            side, line = ticket_terms(leg)
            rows.append({**head, "leg": number, "leg_id": leg["id"], "player": leg["player"], "team": leg.get("team"),
                         "bet": leg["bet"], "side": side, "line": line, "leg_price": leg["price"]})
    return rows


def closing_rows(board: dict, quotes: dict, log: pd.DataFrame, unread=()) -> list[dict]:
    """Where every leg the board has ever listed for this slate's games stands at this run, as closing-log rows: one
    per leg (game, player, market and side) with the book that first listed it and that book's line and price for
    the same side now. `log` is the picks log with this run's rows already in it and `quotes` is model.price_slate()'s
    "quotes". An alt-line leg is followed at its own alt line. A leg whose book posts no price for it now still gets
    a row, with the line and price empty. The row from the last run before kickoff is a leg's closing price
    (grade.py), and an empty one says the book had taken it down. A leg in a player market the model could not read
    the prices of at this run (`unread`, price_slate()'s "quotes_unread") gets no row: nothing is known, which is not
    the same as the book having no price."""
    games = {game["game_id"]: game for game in board["slate"] if game.get("game_id")}
    if not games or not len(log):
        return []
    labels = {spec["label"]: key for key, spec in model.MARKETS.items()}
    listed = log[log["game_id"].isin(set(games))]
    listed = listed.assign(_run=pd.to_datetime(listed["run_utc"], utc=True)).sort_values("_run", kind="stable")
    rows = []
    for leg in listed.drop_duplicates(["game_id", "player_id", "market", "side"], keep="first").to_dict("records"):
        game, alt = games[leg["game_id"]], str(leg["market"]).endswith(ALT_MARK)
        market = (leg["game_id"], leg["player_id"], labels.get(str(leg["market"]).replace(ALT_MARK, "")))
        if market in unread:
            continue
        quote = quotes.get(market, {}).get(leg["book"])
        line = price = implied = None
        if quote and alt:
            rung = quote["alts"].get(float(leg["line"]))
            if rung:
                line, price, implied = float(leg["line"]), rung["price"], rung["implied"]
        elif quote and leg["side"] in quote["prices"]:
            line, price, implied = quote["line"], quote["prices"][leg["side"]], quote["implied"].get(leg["side"])
        rows.append({"run_utc": board["generated_utc"], "run_arizona": board["generated_arizona"], "game_id": leg["game_id"],
                     "game": game["game"], "kickoff_utc": game["kickoff_utc"], "player": leg["player"], "player_id": leg["player_id"],
                     "market": leg["market"], "side": leg["side"], "book": leg["book"], "line": line, "price": price,
                     "implied_prob": None if implied is None else round(implied, 4)})
    return rows


def weather_rows(board: dict) -> list[dict]:
    """One weather-log row per game the run covered: what its card says about the roof and the forecast."""
    return [{"run_utc": board["generated_utc"], "run_arizona": board["generated_arizona"], "game_id": game.get("game_id"),
             "game": game["game"], "kickoff_utc": game["kickoff_utc"], "stadium": game.get("stadium"),
             **{field: game["weather"].get(field) for field in WEATHER_FIELDS}}
            for game in board["slate"] if game.get("weather")]


def log_weather(board: dict) -> str:
    """Add this run's rows to the weather log and say what was written. The board is already on disk when this
    runs and nothing reads the log yet, so a problem with it is a warning and never stops the run."""
    try:
        return f"{plural(append_rows(WEATHER_LOG, WEATHER_LOG_FIELDS, weather_rows(board)), 'row')} added to {WEATHER_LOG.relative_to(ROOT)}"
    except Exception as error:  # noqa: BLE001 - whatever went wrong, the board itself stands
        return f"::warning::The weather log could not be written for this run: {type(error).__name__}: {error}"


def track(board: dict, result: dict) -> list[str]:
    """Write this run's rows to the tickets log (public, beside the picks log) and the closing log (private, with the
    other price logs), and say what was written. The board is already on disk when this runs, and these two logs only
    feed the History tab's records, so a problem with either is reported as a warning and never stops the run."""
    said, unread = [], result.get("quotes_unread") or {}
    for name, path, fields, rows in (
            ("tickets", TICKETS_LOG, TICKETS_LOG_FIELDS, lambda: ticket_rows(board)),
            ("closing price", CLOSING_LOG, CLOSING_LOG_FIELDS, lambda: closing_rows(
                board, result.get("quotes", {}), pd.read_csv(PICKS_LOG, dtype={"player_id": str, "game_id": str}), unread))):
        try:
            said.append(f"{plural(append_rows(path, fields, rows()), 'row')} added to {path.relative_to(ROOT)}")
        except Exception as error:  # noqa: BLE001 - whatever went wrong, the board itself stands
            said.append(f"::warning::The {name} log could not be written for this run: {type(error).__name__}: {error}")
    if unread:
        said.append(f"::warning::The prices of {plural(len(unread), 'player market')} could not be read for the closing log this run. "
                    f"The first: {next(iter(unread.values()))}")
    return said


def volume_rows(board: dict, lines: list[dict]) -> list[dict]:
    """This run's attempts and receptions lines (model.price_slate's "volume_lines"), stamped with the run."""
    def price(value):
        return None if value is None or pd.isna(value) else int(value)
    return [{"run_utc": board["generated_utc"], "run_arizona": board["generated_arizona"], **line,
             "over": price(line["over"]), "under": price(line["under"])} for line in lines]


def append_volume_log(path, rows: list[dict]) -> int:
    """Add the lines that are new or have moved since the last row for the same game, player, market and book.
    Returns the rows written."""
    return append_changed(path, VOLUME_LOG_FIELDS, rows, ("game_id", "player_id", "market_key", "book"),
                          lambda row: (row["line"], row["over"], row["under"]))


def td_rows(board: dict, lines: list[dict]) -> list[dict]:
    """This run's anytime TD prices (model.price_slate's "td_lines"), stamped with the run."""
    return [{"run_utc": board["generated_utc"], "run_arizona": board["generated_arizona"], **line} for line in lines]


def append_td_log(path, rows: list[dict]) -> int:
    """Add the prices that are new or have moved since the last row for the same game, player and book, and the
    ones whose model chance has moved a whole point. Returns the rows written."""
    return append_changed(path, TD_LOG_FIELDS, rows, ("game_id", "player_id", "book"),
                          lambda row: (row["price"], f"{float(row['model_prob']):.2f}"))


def append_changed(path, fields: list[str], rows: list[dict], key_fields: tuple[str, ...], signature) -> int:
    """Add the rows whose signature differs from the last row in the log with the same key. `signature` is given a
    row with every value spelled the way the CSV writer spells it, so a row read back compares equal."""
    def text(value) -> str:
        return "" if value is None else str(value)
    last: dict[tuple, tuple] = {}
    if path.exists():
        for row in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
            last[tuple(row[k] for k in key_fields)] = signature(row)
    fresh = []
    for row in rows:
        spelled = {k: text(v) for k, v in row.items()}
        key, value = tuple(spelled[k] for k in key_fields), signature(spelled)
        if last.get(key) != value:
            fresh.append(row)
            last[key] = value
    return append_rows(path, fields, fresh)


def widen_log(path, fields: list[str]) -> bool:
    """Bring a log written with fewer columns up to `fields`: when its header is the start of `fields`, the header
    is rewritten and every row already there gets the new columns, empty. True when the file was rewritten. A header
    that is anything else is left alone."""
    if not path.exists():
        return False
    with open(path, newline="", encoding="utf-8") as fh:
        header = next(csv.reader(fh), None)
        if not header or header == fields or header != fields[:len(header)]:
            return False
        rows = list(csv.reader(fh))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(row + [""] * (len(fields) - len(row)) for row in rows)
    return True


def append_rows(path, fields: list[str], rows: list[dict]) -> int:
    """Add rows to a CSV log, writing the header when the file is new and widening an older file first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    widen_log(path, fields)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        if is_new:
            writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def write_json(path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Price the cached odds and write the board files.")
    parser.add_argument("--hours", type=float, default=DEFAULT_HOURS, help="only games kicking off within this many hours (default 36)")
    parser.add_argument("--literal", action="store_true", help="use the rules exactly as written, with no calibration")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.literal:
        model.use_literal_rules()
    board, result = build(args.hours)
    previous = json.loads(PICKS_FILE.read_text(encoding="utf-8")) if PICKS_FILE.exists() else None
    changes = diff(previous, board, result["priced"], datetime.fromisoformat(board["generated_utc"]))
    text = render_text(board, changes)

    DOCS.mkdir(parents=True, exist_ok=True)
    write_json(PICKS_FILE, board)
    write_json(CHANGES_FILE, changes)
    TEXT_FILE.write_text(text, encoding="utf-8", newline="\n")
    logged = append_log(board)
    append_rows(SKIPS_LOG, SKIP_LOG_FIELDS, skip_rows(board))
    shadow = result.get("shadow")
    append_rows(SLATE_LOG, SLATE_LOG_FIELDS, slate_rows(board, shadow))
    shadowed = append_rows(SHADOW_LOG, SHADOW_LOG_FIELDS, shadow_rows(board, shadow))
    lines = volume_rows(board, result.get("volume_lines", []))
    moved = append_volume_log(VOLUME_LOG, lines)
    td_prices = td_rows(board, result.get("td_lines", []))
    td_moved = append_td_log(TD_LOG, td_prices)
    tracked = track(board, result) + [log_weather(board)]
    print(text)
    print(f"wrote {PICKS_FILE.relative_to(ROOT)}, {TEXT_FILE.relative_to(ROOT)}, {CHANGES_FILE.relative_to(ROOT)}; "
          f"{plural(logged, 'row')} added to {PICKS_LOG.relative_to(ROOT)}; {len(lines)} attempts and receptions lines seen, "
          f"{moved} new or moved, added to {VOLUME_LOG.relative_to(ROOT)}; {len(td_prices)} anytime TD prices seen, "
          f"{td_moved} new or moved, added to {TD_LOG.relative_to(ROOT)}")
    if shadow and shadow.get("legs") is None:
        print(f"::warning::The shadow run ({shadow['switch']} on) could not be priced, so this run is not part of the "
              f"comparison: {shadow.get('error')}")
    elif shadow:
        print(f"shadow run ({shadow['switch']} on, not shown on the board): {plural(shadowed, 'receiving yards leg')} "
              f"added to {SHADOW_LOG.relative_to(ROOT)}")
    for line in tracked:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
