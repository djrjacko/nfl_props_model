"""Grade the board's legs and skips once their games are final.

    python src/grade.py           # grade what can be graded; writes logs/graded.csv, logs/shadow_graded.csv
                                  # and docs/record.json
    python src/grade.py --quiet   # the same, printing one summary line (what the nightly board run does)

Inputs, all on disk (run fetch_nflverse.py first for fresh stats; nothing here touches the network):
    logs/picks_log.csv   one row per leg per board run
    logs/skips_log.csv   one row per skip per board run
    logs/slate_log.csv   the games each run covered, with the spread and total it saw, and whether it priced the shadow
    logs/shadow_log.csv  one row per run for each receiving yards leg the shadow run would have listed (board.py)
    private_logs/td_log.csv   every anytime TD price each run saw (the private repository, see private_logs.py);
                         only the "TD favourites" line reads it, and without it that line keeps its last numbers
    nflverse             schedule (final scores), player stats, snap counts, the player id table

The rules:
  * The official record for a game is the last board run before its kickoff: the legs on that board, at that
    run's line, price and book. The first run that listed a leg gives its first line and price, so the record
    shows which way the line moved. Legs listed earlier but off the board by the last run are graded too, in
    logs/graded.csv with on_final_board = False, but they are not part of the record.
  * Over wins above the line and under below it; equal is a push. Anytime TD wins with any rushing, receiving
    or return (special teams) touchdown. Passing and fumble-recovery touchdowns do not count.
  * A player who did not play (no stats and no offensive or special-teams snap) is a void, as at the books. A
    player who played and recorded nothing has 0 of everything.
  * A game is graded once nflverse has its final score, its player stats and its snap counts. Until then it is
    skipped quietly and graded on a later run.
  * Skips are graded on the bet that was skipped: for a popular skip, the over or the touchdown the model
    faded. Skipping saved a unit when that bet lost and cost what it would have paid when it won.
  * Profit is at flat 1-unit stakes: a win pays the price, a loss costs 1, a push or a void is 0.

Live against shadow. Since 2026-12-08 every board run also prices the slate with the passing fix on (model.py:
receiving yards on the league's team pass volume) and logs the receiving yards legs that version would list. Those
legs are graded here by the same rules, against the same official run for each game, into logs/shadow_graded.csv.
shadow_record() then sets the two side by side for the History tab: the board's receiving yards legs and the
shadow's, on the games whose last run before kickoff priced both. Games from before the shadow began, and any game
whose last run could not price it, are left out of both sides, so the two are always counted on the same games.

The "TD favourites" line is not about the board's picks. It watches a pattern the touchdown back-test turned up on
2026-11-30: players priced under +200 to score had scored more often than the book's price says once the vig is
taken off (48% against 42% on 370). td_favourites() counts every such player the board would price (35% of snaps,
his longest price before kickoff under +200) in the games it was noticed on and, separately, in the games since,
so it can be seen holding up or fading.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import pandas as pd

import fetch_nflverse as nfl
from common import PRIVATE_LOGS, ROOT, az, norm_name, utc_now

PICKS_LOG = ROOT / "logs" / "picks_log.csv"
SKIPS_LOG = ROOT / "logs" / "skips_log.csv"
SLATE_LOG = ROOT / "logs" / "slate_log.csv"
GRADED_FILE = ROOT / "logs" / "graded.csv"
RECORD_FILE = ROOT / "docs" / "record.json"
TD_LOG = PRIVATE_LOGS / "td_log.csv"
# The "TD favourites" line: a favourite's longest anytime TD price before kickoff is shorter than this, and he is a
# player the board prices a touchdown for (the model's PART_TIME_SNAPS).
TD_FAVOURITE_UNDER = 200
TD_SNAP_GATE = 0.35
# The pattern was noticed on the games that kicked off before this moment: weeks 5 to 11 and the four games of
# Thanksgiving week whose prices were on hand that night. Everything from Friday 2026-11-27 on came after.
TD_NOTICED_UTC = "2026-11-27T12:00:00+00:00"
TD_PERIODS = (("since", "Since it was noticed"), ("before", "When it was noticed"))
TD_NOTE = "It was noticed on weeks 5 to 12, through Thanksgiving. The first line counts every game from Friday Nov 27 on."

# The shadow run (model.shadow_legs(), board.py's shadow log): the switch it prices with, the one market that switch
# changes, and the rows of the History tab's comparison.
SHADOW_LOG = ROOT / "logs" / "shadow_log.csv"
SHADOW_GRADED_FILE = ROOT / "logs" / "shadow_graded.csv"
SHADOW_SWITCH = "passing_fix"
SHADOW_MARKET = "player_reception_yds"
SHADOW_ROWS = (("live", "Live"), ("shadow", "Shadow"), ("live_only", "Only live lists"), ("shadow_only", "Only shadow lists"))
SHADOW_NOTE = ("The shadow prices receiving yards on the league's average team pass volume instead of each team's own last "
               "five games. Every board run prices both; the shadow's legs are logged and graded but never shown on the board.")

MARKET_KEYS = {"rush attempts": "player_rush_attempts", "rush yards": "player_rush_yds", "receptions": "player_receptions",
               "receiving yards": "player_reception_yds", "anytime TD": "player_anytime_td"}
STAT_OF = {"player_rush_attempts": "carries", "player_rush_yds": "rushing_yards", "player_receptions": "receptions",
           "player_reception_yds": "receiving_yards", "player_anytime_td": "tds"}
UNIT = {"player_rush_attempts": ("carry", "carries"), "player_rush_yds": ("yard", "yards"), "player_receptions": ("catch", "catches"),
        "player_reception_yds": ("yard", "yards"), "player_anytime_td": ("touchdown", "touchdowns")}
FLIP_FLAG = "calibration flips the literal lean"
STAT_COLUMNS = ["game_id", "player_id", "carries", "rushing_yards", "rushing_tds", "receptions", "receiving_yards",
                "receiving_tds", "special_teams_tds"]
SNAP_COLUMNS = ["game_id", "player", "pfr_player_id", "team", "offense_snaps", "st_snaps"]
GAME_COLUMNS = ["game_id", "season", "week", "away_team", "home_team", "away_score", "home_score", "spread_line", "total_line"]
PLAYER_COLUMNS = ["gsis_id", "display_name", "latest_team", "pfr_id"]
GRADED_FIELDS = ["game_id", "game", "week", "kickoff_utc", "kind", "skip_kind", "on_final_board", "run_utc", "first_run_utc",
                 "runs", "player", "player_id", "team", "position", "market", "market_key", "side", "line", "book", "price",
                 "first_line", "first_book", "first_price", "model_prob", "literal_prob", "implied_prob", "edge", "literal_agrees",
                 "tier", "flags", "tags", "status", "rooting_conflict", "home_spread", "total", "fav", "total_bucket", "actual",
                 "result", "margin", "margin_text", "profit", "breakeven", "reason"]


# --------------------------------------------------------------- one bet


def market_key(label: str) -> str:
    """'rush yards (alt line)' and 'rush yards' are both the rush yards market."""
    return MARKET_KEYS[str(label).replace(" (alt line)", "")]


def decimal_odds(price: float) -> float:
    return 1.0 + (price / 100.0 if price > 0 else 100.0 / -price)


def result_of(side: str, line: float | None, actual: float | None) -> str:
    """'win', 'loss' or 'push' for a bet that had action; 'void' when the player did not play (actual None)."""
    if actual is None:
        return "void"
    if side == "yes":
        return "win" if actual >= 1 else "loss"
    if actual == line:
        return "push"
    return "win" if (actual > line) == (side == "over") else "loss"


def margin_of(side: str, line: float | None, actual: float | None) -> float | None:
    """How far the stat finished from the line, signed so that positive is in the bet's favour."""
    if actual is None or side == "yes" or line is None:
        return None
    return round((actual - line) if side == "over" else (line - actual), 2)


def margin_text(result: str, market: str, side: str, line: float | None, actual: float | None) -> str:
    """'missed by 2' for an over 8.5 that got 7: how many more (or fewer) would have flipped the result."""
    if result == "void":
        return "did not play"
    if side == "yes":
        return f"scored {actual:g}" if actual else "no touchdown"
    if result == "push":
        return "push"
    units = math.ceil(abs(actual - line) - 1e-9)
    one, many = UNIT[market_key(market)]
    return f"{'won' if result == 'win' else 'missed'} by {units} {one if units == 1 else many}"


def profit_of(result: str, price: float) -> float:
    if result == "win":
        return round(decimal_odds(price) - 1.0, 4)
    return -1.0 if result == "loss" else 0.0


def split_flags(text) -> list[str]:
    """A log's flags or tags cell back into its flags. They are joined with "; ", and a flag can hold one of its own
    inside brackets ("questionable (Illness; practice: limited Thu)"), so only a "; " outside brackets separates."""
    if not isinstance(text, str) or not text:
        return []
    out, depth, start = [], 0, 0
    for index, char in enumerate(text):
        depth += (char == "(") - (char == ")")
        if depth <= 0 and text.startswith("; ", index):
            out.append(text[start:index])
            start = index + 2
    return [flag for flag in out + [text[start:]] if flag]


def total_bucket(total: float | None) -> str | None:
    if total is None or pd.isna(total):
        return None
    return "under 42" if total < 42 else ("42 to 48" if total <= 48 else "over 48")


def fav_of(team: str, favorite: str | None) -> str:
    if not favorite or (isinstance(favorite, float) and pd.isna(favorite)):
        return "pick'em"
    return "favorite" if team == favorite else "underdog"


def literal_agrees(side: str, model_prob: float, literal_prob: float | None, implied_prob: float) -> bool | None:
    """The same test the model applies: one side of 50% for an over or under, both above the book for a TD."""
    if literal_prob is None or pd.isna(literal_prob):
        return None
    if side == "yes":
        return bool(model_prob > implied_prob and literal_prob > implied_prob)
    return bool((model_prob > 0.5) == (literal_prob > 0.5))


# ----------------------------------------------------------- the box scores


def box_scores(games: pd.DataFrame, stats: pd.DataFrame, snaps: pd.DataFrame, players: pd.DataFrame) -> dict[str, dict]:
    """For every game: whether it can be graded, and each player's stats or the fact that he played.

    {game_id: {"ready": bool, "why": str, "away_score", "home_score", "stats": {player_id: {...}}, "played": set}}
    """
    by_pfr = players.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"].to_dict()
    by_name = {(norm_name(row.display_name), row.latest_team): row.gsis_id for row in players.itertuples()}
    stats = stats.copy()
    stats["tds"] = stats["rushing_tds"].fillna(0) + stats["receiving_tds"].fillna(0) + stats["special_teams_tds"].fillna(0)
    out = {}
    for game in games.itertuples():
        mine, snapped = stats[stats["game_id"] == game.game_id], snaps[snaps["game_id"] == game.game_id]
        final = not pd.isna(game.home_score) and not pd.isna(game.away_score)
        why = ("not final" if not final else "no player stats yet" if mine.empty else "no snap counts yet" if snapped.empty else "")
        played = set()
        for row in snapped.itertuples():
            if (row.offense_snaps or 0) > 0 or (row.st_snaps or 0) > 0:
                gsis = by_pfr.get(row.pfr_player_id) or by_name.get((norm_name(row.player), row.team))
                if gsis:
                    played.add(gsis)
        out[game.game_id] = {
            "ready": not why, "why": why, "away_score": None if pd.isna(game.away_score) else int(game.away_score),
            "home_score": None if pd.isna(game.home_score) else int(game.home_score), "season": int(game.season), "week": int(game.week),
            "away": game.away_team, "home": game.home_team, "spread_line": game.spread_line, "total_line": game.total_line,
            "stats": {row["player_id"]: row for row in mine.to_dict("records")}, "played": played,
        }
    return out


def actual_stat(box: dict, player_id: str, market: str) -> float | None:
    """The player's number for this market, 0 if he played without recording it, None if he did not play."""
    row = box["stats"].get(player_id)
    if row is not None:
        value = row.get(STAT_OF[market_key(market)])
        return float(0 if value is None or pd.isna(value) else value)
    return 0.0 if player_id in box["played"] else None


# ------------------------------------------------------ legs across runs


def final_runs(slate_log: pd.DataFrame, *logs: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """The last board run before each game's kickoff. The slate log knows every run that covered a game, even one
    that listed no leg for it; for runs from before that log existed, the legs and skips logs stand in."""
    frames = [frame[["game_id", "run", "kick"]] for frame in (slate_log, *logs) if len(frame)]
    if not frames:
        return {}
    every = pd.concat(frames, ignore_index=True)
    before = every[every["run"] < every["kick"]]
    return before.groupby("game_id")["run"].max().to_dict()


def collapse(log: pd.DataFrame, last: dict[str, pd.Timestamp]) -> pd.DataFrame:
    """One row per leg (game, player, market, side) with its values at the last run before kickoff and its line and
    price at the first run that listed it."""
    rows = log[log["run"] < log["kick"]].sort_values("run", kind="stable")
    if rows.empty:
        return rows.assign(first_run=pd.Series(dtype=object))
    keys = ["game_id", "player_id", "market", "side"]
    # head(1) and tail(1) are the first and last rows themselves. first() and last() would skip a blank cell and
    # reach into another run for it: until 2026-12-07 a leg whose flag had cleared by the last run was graded with
    # the flag of an earlier one (16 of the 75 A tier legs showed a flag they did not have at kickoff).
    first = rows.groupby(keys, sort=False).head(1).set_index(keys)[["run", "line", "book", "price"]].rename(
        columns={"run": "first_run", "line": "first_line", "book": "first_book", "price": "first_price"})
    counts = rows.groupby(keys, sort=False)["run"].nunique().rename("runs")
    latest = rows.groupby(keys, sort=False).tail(1).set_index(keys)
    merged = latest.join(first).join(counts).reset_index()
    merged["on_final_board"] = [run == last.get(game) for run, game in zip(merged["run"], merged["game_id"])]
    return merged


def prepare(log: pd.DataFrame) -> pd.DataFrame:
    log = log.copy()
    log["run"] = pd.to_datetime(log["run_utc"], utc=True)
    log["kick"] = pd.to_datetime(log["kickoff_utc"], utc=True)
    return log


# --------------------------------------------------------------- grading


def grade(legs_log: pd.DataFrame, skips_log: pd.DataFrame, slate_log: pd.DataFrame, boxes: dict[str, dict]) -> tuple[pd.DataFrame, list[dict]]:
    """Every leg and skip whose game can be graded, and the final games still waiting for their stats."""
    legs_log, skips_log, slate_log = prepare(legs_log), prepare(skips_log), prepare(slate_log)
    last = final_runs(slate_log, legs_log, skips_log)
    slate_at = {(row.game_id, row.run): row for row in slate_log.itertuples()} if len(slate_log) else {}
    games_seen = set(legs_log["game_id"]) | set(skips_log["game_id"])
    waiting = [{"game_id": game, "why": boxes[game]["why"]} for game in sorted(games_seen)
               if game in boxes and not boxes[game]["ready"] and boxes[game]["why"] != "not final"]
    return in_order(graded_rows("leg", legs_log, last, slate_at, boxes) + graded_rows("skip", skips_log, last, slate_at, boxes)), waiting


def in_order(rows: list[dict]) -> pd.DataFrame:
    graded = pd.DataFrame(rows, columns=GRADED_FIELDS)
    if len(graded):
        graded = graded.sort_values(["kickoff_utc", "game", "kind", "player", "market", "side"]).reset_index(drop=True)
    return graded


def graded_rows(kind: str, log: pd.DataFrame, last: dict[str, pd.Timestamp], slate_at: dict, boxes: dict[str, dict]) -> list[dict]:
    """One prepared log (legs or skips) as graded rows, one per leg, for the games that can be graded. `last` is the
    official run for each game and `slate_at` the slate log's rows by (game, run)."""
    out = []
    for row in collapse(log, last).to_dict("records"):
        box = boxes.get(row["game_id"])
        if not box or not box["ready"]:
            continue
        line = None if pd.isna(row["line"]) else float(row["line"])
        actual = actual_stat(box, row["player_id"], row["market"])
        result = result_of(row["side"], line, actual)
        seen = slate_at.get((row["game_id"], last.get(row["game_id"])))
        spread = seen.home_spread if seen is not None else -box["spread_line"]
        total = seen.total if seen is not None else box["total_line"]
        favorite = (seen.favorite if seen is not None and isinstance(seen.favorite, str) and seen.favorite
                    else (box["home"] if spread < 0 else box["away"] if spread > 0 else None))
        literal = row.get("literal_prob")
        flags = row.get("flags") if isinstance(row.get("flags"), str) else ""
        tags = row.get("tags") if isinstance(row.get("tags"), str) else ""
        out.append({
            "game_id": row["game_id"], "game": row["game"], "week": box["week"], "kickoff_utc": row["kickoff_utc"],
            "kind": kind, "skip_kind": row.get("kind") if kind == "skip" else None, "on_final_board": bool(row["on_final_board"]),
            "run_utc": row["run_utc"], "first_run_utc": row["first_run"].isoformat(), "runs": int(row["runs"]),
            "player": row["player"], "player_id": row["player_id"], "team": row["team"], "position": row["position"],
            "market": str(row["market"]).replace(" (alt line)", ""), "market_key": market_key(row["market"]), "side": row["side"],
            "line": line, "book": row["book"], "price": int(row["price"]),
            "first_line": None if pd.isna(row["first_line"]) else float(row["first_line"]),
            "first_book": row["first_book"], "first_price": int(row["first_price"]),
            "model_prob": float(row["model_prob"]), "literal_prob": None if literal is None or pd.isna(literal) else float(literal),
            "implied_prob": float(row["implied_prob"]), "edge": float(row["edge"]),
            "literal_agrees": literal_agrees(row["side"], float(row["model_prob"]), literal, float(row["implied_prob"])) if kind == "leg" else None,
            "tier": row.get("tier") if kind == "leg" else None, "flags": flags, "tags": tags,
            "status": row.get("status") if kind == "leg" else None, "rooting_conflict": "rooting conflict" in tags,
            "home_spread": None if pd.isna(spread) else float(spread), "total": None if pd.isna(total) else float(total),
            "fav": fav_of(row["team"], favorite), "total_bucket": total_bucket(total),
            "actual": actual, "result": result, "margin": margin_of(row["side"], line, actual),
            "margin_text": margin_text(result, row["market"], row["side"], line, actual),
            "profit": profit_of(result, float(row["price"])), "breakeven": round(1.0 / decimal_odds(float(row["price"])), 4),
            "reason": row.get("reason") if kind == "skip" else None,
        })
    return out


# ------------------------------------------------------- live against shadow


def grade_shadow(shadow_log: pd.DataFrame, legs_log: pd.DataFrame, skips_log: pd.DataFrame, slate_log: pd.DataFrame,
                 boxes: dict[str, dict]) -> tuple[pd.DataFrame, dict]:
    """The shadow log's legs graded by the board's own rules, against the same official run for each game (the last
    board run before kickoff, which the shadow log has no say in). Also what the comparison covers: {"games": the
    games whose official run priced the shadow too, "since_utc": the first run that priced it, None before one has}."""
    shadow_log, legs_log, skips_log, slate_log = prepare(shadow_log), prepare(legs_log), prepare(skips_log), prepare(slate_log)
    last = final_runs(slate_log, legs_log, skips_log)
    slate_at = {(row.game_id, row.run): row for row in slate_log.itertuples()} if len(slate_log) else {}
    graded = in_order(graded_rows("leg", shadow_log, last, slate_at, boxes))
    priced = slate_log[slate_log["shadow"] == SHADOW_SWITCH] if "shadow" in slate_log else slate_log.iloc[0:0]
    covered = {row.game_id for row in priced.itertuples() if last.get(row.game_id) == row.run}
    since = priced.sort_values("run", kind="stable")["run_utc"].iloc[0] if len(priced) else None
    return graded, {"games": covered, "since_utc": since}


def tally(rows: pd.DataFrame) -> dict:
    """Legs, record and return of graded rows, counted the way the History tab counts: a void is left out, and a push
    returns the stake and counts in the return."""
    counted = rows[rows["result"] != "void"] if len(rows) else rows
    wins, losses = int((counted["result"] == "win").sum()), int((counted["result"] == "loss").sum())
    profit = float(counted["profit"].sum()) if len(counted) else 0.0
    return {"n": len(counted), "w": wins, "l": losses, "p": len(counted) - wins - losses, "voids": len(rows) - len(counted),
            "profit": round(profit, 4), "roi": round(profit / len(counted), 4) if len(counted) else None}


def shadow_record(graded: pd.DataFrame, shadow_graded: pd.DataFrame, coverage: dict, boxes: dict[str, dict]) -> dict:
    """The History tab's "live against shadow" block: the board's receiving yards legs and the shadow's, each at the
    last run before kickoff, on the graded games that run priced both ways. The two "only" rows are the legs one
    version lists for a player and side and the other does not, which is where the two differ; a leg both list is
    in both of the first two rows, at each version's own line and price."""
    games = {game for game in coverage["games"] if (boxes.get(game) or {}).get("ready")}

    def final(frame: pd.DataFrame) -> pd.DataFrame:
        if not len(frame):
            return frame
        return frame[(frame["kind"] == "leg") & frame["on_final_board"].astype(bool) & (frame["market_key"] == SHADOW_MARKET)
                     & frame["game_id"].isin(games)]

    def names(frame: pd.DataFrame) -> list[tuple]:
        return list(zip(frame["game_id"], frame["player_id"], frame["side"]))

    def only(frame: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
        listed = set(names(other))
        return frame[pd.Series([name not in listed for name in names(frame)], index=frame.index, dtype=bool)]

    live, shadow = final(graded), final(shadow_graded)
    parts = {"live": live, "shadow": shadow, "live_only": only(live, shadow), "shadow_only": only(shadow, live)}
    return {"switch": SHADOW_SWITCH, "market": "receiving yards", "note": SHADOW_NOTE, "since_utc": coverage["since_utc"],
            "games": len(games), "rows": [{"key": key, "label": label, **tally(parts[key])} for key, label in SHADOW_ROWS]}


def shadow_text(block: dict) -> str:
    if not block["since_utc"]:
        return " | shadow: no run has priced it yet"
    rows = {row["key"]: row for row in block["rows"]}
    said = lambda row: f"{row['w']}-{row['l']}" + (f"-{row['p']}" if row["p"] else "") + f" ({row['profit']:+.2f}u)"  # noqa: E731
    return (f" | receiving yards on the {block['games']} graded games priced both ways: live {said(rows['live'])}, "
            f"shadow {said(rows['shadow'])}")


def record_json(graded: pd.DataFrame, boxes: dict[str, dict], waiting: list[dict], season: int) -> dict:
    """docs/record.json for the History tab: the graded games, newest first, and their legs and skips on the final
    board. The page works out the record, splits and calibration from these rows."""
    final = graded[graded["on_final_board"]] if len(graded) else graded
    games = []
    for game_id, rows in final.groupby("game_id", sort=False) if len(final) else []:
        box = boxes[game_id]
        games.append({"game_id": game_id, "game": rows["game"].iloc[0], "away": box["away"], "home": box["home"],
                      "season": box["season"], "week": box["week"],
                      "kickoff_utc": rows["kickoff_utc"].iloc[0], "away_score": box["away_score"], "home_score": box["home_score"],
                      "home_spread": rows["home_spread"].iloc[0], "total": rows["total"].iloc[0]})
    games.sort(key=lambda game: game["kickoff_utc"], reverse=True)

    def rows_of(kind: str) -> list[dict]:
        part = final[final["kind"] == kind] if len(final) else final
        keep = [field for field in GRADED_FIELDS if field not in ("kind", "on_final_board", "run_utc", "first_run_utc", "week")]
        records = []
        for row in part[keep].to_dict("records"):
            row = {key: (None if isinstance(value, float) and math.isnan(value) else value) for key, value in row.items()}
            row["flags"], row["tags"] = split_flags(row["flags"]), split_flags(row["tags"])
            row["id"] = f"{row['player_id']}|{row['market_key']}|{row['side']}"
            records.append(row)
        return records

    labels = {item["game_id"]: item for item in waiting}
    # the History tab's "Season" is the newest season with a graded game, so the off-season still shows the last one
    return {"season": max((game["season"] for game in games), default=season), "games": games, "legs": rows_of("leg"), "skips": rows_of("skip"),
            "waiting": [{"game_id": game_id, "game": f"{boxes[game_id]['away']}@{boxes[game_id]['home']}", "why": item["why"]}
                        for game_id, item in labels.items()]}


# ------------------------------------------------------ the TD favourites


def closing_td_prices(log: pd.DataFrame) -> pd.DataFrame:
    """One row per player and game from the TD log: his last price before kickoff at each book, then his longest
    price ("price"), the books' chances with the vig removed averaged ("book"), the chance the model priced him at
    averaged ("model"), and his snap share going in ("snap")."""
    columns = ["game_id", "player_id", "kick", "price", "book", "model", "snap"]
    if not len(log):
        return pd.DataFrame(columns=columns)
    log = log.copy()
    log["run"] = pd.to_datetime(log["run_utc"], utc=True)
    log["kick"] = pd.to_datetime(log["kickoff_utc"], utc=True)
    before = log[log["run"] < log["kick"]].sort_values("run", kind="stable")
    last = before.groupby(["game_id", "player_id", "book"], sort=False).last().reset_index()
    for column in ("price", "fair_prob", "model_prob", "snap_share"):
        last[column] = pd.to_numeric(last[column], errors="coerce")
    return last.groupby(["game_id", "player_id"], sort=False).agg(
        kick=("kick", "first"), price=("price", "max"), book=("fair_prob", "mean"), model=("model_prob", "mean"),
        snap=("snap_share", "max")).reset_index()[columns]


def td_favourites(log: pd.DataFrame, boxes: dict[str, dict]) -> dict:
    """How often touchdown favourites scored against what the book's price said, in the games the pattern was
    noticed on and in the games since. A player counts when the board would price him (TD_SNAP_GATE of snaps), his
    longest price before kickoff was under +200, his game can be graded and he played."""
    noticed = pd.Timestamp(TD_NOTICED_UTC)
    found: dict[str, list[tuple[float, float, float | None]]] = {key: [] for key, _ in TD_PERIODS}
    for row in closing_td_prices(log).itertuples():
        box = boxes.get(row.game_id)
        if pd.isna(row.price) or row.price >= TD_FAVOURITE_UNDER or pd.isna(row.snap) or row.snap < TD_SNAP_GATE or pd.isna(row.book):
            continue
        if not box or not box["ready"]:
            continue
        actual = actual_stat(box, row.player_id, "anytime TD")
        if actual is None:
            continue  # he did not play: a void at the books
        found["before" if row.kick < noticed else "since"].append(
            (float(actual >= 1), float(row.book), None if pd.isna(row.model) else float(row.model)))
    periods = []
    for key, label in TD_PERIODS:
        rows = found[key]
        scored, book = [r[0] for r in rows], [r[1] for r in rows]
        model = [r[2] for r in rows if r[2] is not None]
        gaps = [s - b for s, b in zip(scored, book)]
        mean_gap = sum(gaps) / len(gaps) if gaps else None
        # how far the gap could be off by luck alone: 1.96 standard errors of the average of (scored - book said)
        margin = (1.96 * math.sqrt(sum((g - mean_gap) ** 2 for g in gaps) / (len(gaps) - 1) / len(gaps)) if len(gaps) > 1 else None)
        periods.append({"key": key, "label": label, "n": len(rows), "scored": int(sum(scored)),
                        "book": round(sum(book) / len(book), 4) if book else None,
                        "model": round(sum(model) / len(model), 4) if model else None,
                        "margin": None if margin is None else round(margin, 4)})
    return {"under": TD_FAVOURITE_UNDER, "noticed_utc": TD_NOTICED_UTC, "note": TD_NOTE, "periods": periods}


def kept_favourites() -> dict | None:
    """The line as the last record has it, for a run that cannot see the TD log."""
    if not RECORD_FILE.exists():
        return None
    try:
        return json.loads(RECORD_FILE.read_text(encoding="utf-8")).get("td_favourites")
    except ValueError:
        return None


def favourites_text(block: dict | None) -> str:
    since = next((period for period in (block or {}).get("periods", []) if period["key"] == "since"), None)
    if not since:
        return ""
    if not since["n"]:
        return " | TD favourites since noticed: none graded yet"
    return (f" | TD favourites since noticed: {since['scored']} of {since['n']} scored ({since['scored'] / since['n']:.1%}) "
            f"against the book's {since['book']:.1%}")


# ------------------------------------------------------------- the files


def read_log(path, columns: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"player_id": str, "game_id": str}) if path.exists() else pd.DataFrame(columns=columns)


def save(graded: pd.DataFrame, record: dict) -> bool:
    """Write logs/graded.csv and docs/record.json. record.json only changes when what it records changes, so a run
    that grades nothing new commits nothing."""
    GRADED_FILE.parent.mkdir(parents=True, exist_ok=True)
    graded.to_csv(GRADED_FILE, index=False, lineterminator="\n")
    old = json.loads(RECORD_FILE.read_text(encoding="utf-8")) if RECORD_FILE.exists() else {}
    if {k: v for k, v in old.items() if not k.startswith("generated")} == json.loads(json.dumps(record)):
        return False
    now = utc_now()
    data = {"generated_utc": now.isoformat(timespec="seconds"), "generated_arizona": az(now), **record}
    RECORD_FILE.write_text(compact_json(data), encoding="utf-8", newline="\n")
    return True


def compact_json(data: dict) -> str:
    """JSON with one graded row per line: about half the size of indented JSON over a season, and a night's new rows
    show up as new lines in the history."""
    rows = {key: data[key] for key in ("legs", "skips")}
    head = json.dumps({key: value for key, value in data.items() if key not in rows}, separators=(",", ":"))[:-1]
    parts = [head] + [f',"{key}":[\n' + ",\n".join(json.dumps(row, separators=(",", ":")) for row in value) + "\n]"
                      for key, value in rows.items()]
    return "".join(parts) + "}\n"


def summary(graded: pd.DataFrame, waiting: list[dict]) -> str:
    final = graded[graded["on_final_board"] & (graded["kind"] == "leg")] if len(graded) else graded
    counts = final["result"].value_counts().to_dict() if len(final) else {}
    units = final["profit"].sum() if len(final) else 0.0
    text = (f"graded {graded['game_id'].nunique() if len(graded) else 0} games: record {counts.get('win', 0)}-{counts.get('loss', 0)}"
            f"-{counts.get('push', 0)} ({counts.get('void', 0)} void), {units:+.2f} units")
    if waiting:
        text += " | waiting for stats: " + ", ".join(f"{item['game_id']} ({item['why']})" for item in waiting)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade the board's legs and skips once their games are final.")
    parser.add_argument("--quiet", action="store_true", help="print one summary line")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    legs, skips = read_log(PICKS_LOG, []), read_log(SKIPS_LOG, [])
    slates = read_log(SLATE_LOG, ["run_utc", "game_id", "kickoff_utc", "home_spread", "total", "favorite"])
    td_log = read_log(TD_LOG, [])
    shadow_log = read_log(SHADOW_LOG, ["run_utc", "kickoff_utc", "game_id"])
    season = nfl.run_info()["current_season"]
    games = nfl.load("schedules", GAME_COLUMNS)
    games = games[games["game_id"].isin(set(legs.get("game_id", [])) | set(skips.get("game_id", [])) | set(td_log.get("game_id", []))
                                        | set(slates.get("game_id", [])))]
    boxes = box_scores(games, nfl.load("player_week", STAT_COLUMNS), nfl.load("snap_counts", SNAP_COLUMNS),
                       nfl.load("players", PLAYER_COLUMNS))
    graded, waiting = grade(legs, skips, slates, boxes)
    shadow_graded, coverage = grade_shadow(shadow_log, legs, skips, slates, boxes)
    record = record_json(graded, boxes, waiting, season)
    # without the private TD log (its checkout failed, or this is a PC that has not cloned it) the line keeps its last numbers
    record["td_favourites"] = td_favourites(td_log, boxes) if len(td_log) else kept_favourites()
    record["shadow"] = shadow_record(graded, shadow_graded, coverage, boxes)
    changed = save(graded, record)
    shadow_graded.to_csv(SHADOW_GRADED_FILE, index=False, lineterminator="\n")
    print(summary(graded, waiting) + favourites_text(record["td_favourites"]) + shadow_text(record["shadow"])
          + ("" if changed else " | record unchanged"))
    if not args.quiet and len(graded):
        final = graded[graded["on_final_board"] & (graded["kind"] == "leg")]
        for game, rows in final.groupby("game", sort=False):
            counts = rows["result"].value_counts().to_dict()
            print(f"  {game:<9} {counts.get('win', 0)}-{counts.get('loss', 0)}-{counts.get('push', 0)}  {rows['profit'].sum():+.2f}u")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
