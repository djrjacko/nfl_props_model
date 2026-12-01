"""Back-test model.VOLUME_ANCHOR on every game whose rush attempts or receptions lines are kept.

    python src/backtest_volume.py

Each player with an attempts or receptions line is projected from his games before kickoff, with the volume moved
0, 25, 50, 75 and 100% of the way from the model's own toward what the line stands for (market_volume()), and the
projections are scored against what happened:

    carries, catches              mean absolute error of the volume (the attempts and receptions markets keep the
                                  model's own numbers on the board; these say whose volume was closer)
    rush yards, receiving yards   mean absolute error of the projected average
    touchdowns                    log loss of the chance of an anytime TD
    props (where kept)            log loss of the over (or yes) against the book's own yards and TD lines

The same gates as the board apply (an RB with 6 carries a game for rushing, 3 targets for catches, receiving yards
for WR and TE, 35% of snaps for a TD). Outcomes come from nflverse's player stats, with 0 for a player who played
without a stat line; a player who did not play is left out.

The decision rule, set before any of these numbers were seen: another weight replaces the current one only if it
beats it on both carries and catches, at least one of them with a 95% interval clear of zero, and is not worse on
any measure with a 95% interval clear of zero; when several do, the nearest to the current weight (the smallest
change that is clearly better). The intervals come from resampling whole games 2,000 times.

    python src/backtest_volume.py --against 0.5         # compare with another weight than the current one
    python src/backtest_volume.py --include-unsnapped   # also games whose snap counts are not out yet (see below)

A game is scored once nflverse has its stats and snap counts; the snap counts are what tell a player who played and
caught nothing from one who did not play. --include-unsnapped also scores games that have stats but no snap counts
yet, counting only players with a stat line, so it leaves out anyone who played without recording one. It is a
check, not the result.

The lines: data/odds/history/ (closing snapshots bought with backfill_volume.py), the live pull still in
data/odds/props/, and each finished game's last lines before kickoff in private_logs/volume_log.csv (the private
repository's copy, brought up to date first: see private_logs.py).
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import pandas as pd

import backfill_volume
import board
import fetch_nflverse as nfl
import grade
import model
import private_logs
from common import norm_name

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
MEASURES = {"carries": "Carries, mean error", "catches": "Catches, mean error", "rush_yds": "Rush yards, mean error",
            "rec_yds": "Receiving yards, mean error", "td": "TD log loss", "props": "Props log loss (book lines)"}
RESAMPLES = 2000


def logged_lines(games: pd.DataFrame) -> pd.DataFrame:
    """The private volume log as fetch_odds' props table: for each finished game, every line in force at its kickoff."""
    if not board.VOLUME_LOG.exists():
        return pd.DataFrame()
    log = pd.read_csv(board.VOLUME_LOG, dtype={"game_id": str, "player_id": str})
    kicks = dict(zip(games["game_id"], games["kick"]))
    rows = []
    for (game_id, _, market, book), part in log.groupby(["game_id", "player_id", "market_key", "book"]):
        kick = kicks.get(game_id)
        before = part[pd.to_datetime(part["run_utc"], utc=True) < kick] if kick is not None else part.iloc[0:0]
        if before.empty:
            continue
        last = before.iloc[-1]
        for side, price in (("Over", last["over"]), ("Under", last["under"])):
            if pd.notna(price):
                rows.append({"game_id": game_id, "book": {"DK": "draftkings", "FD": "fanduel"}.get(book, book), "market": market,
                             "player": last["player"], "side": side, "line": last["line"], "price": price,
                             "snapshot_utc": last["run_utc"]})
    return pd.DataFrame(rows)


def outcomes(games: pd.DataFrame) -> dict[str, dict]:
    """The grader's box scores for these games: final score, every player's stat line, and who played."""
    return grade.box_scores(games, nfl.load("player_week", grade.STAT_COLUMNS), nfl.load("snap_counts", grade.SNAP_COLUMNS),
                            nfl.load("players", grade.PLAYER_COLUMNS))


def score(t: model.Tables, include_unsnapped: bool = False) -> tuple[pd.DataFrame, dict]:
    """One row per player, game, measure and weight, with the error or loss."""
    games = t.games[t.games["kick"] < pd.Timestamp.now(tz="UTC") - backfill_volume.OVER_AFTER]
    kept = backfill_volume.history_props()
    by_teams = {(g.away_team, g.home_team, g.kick.strftime("%Y-%m-%d")): g for g in games.itertuples()}
    kept["game_id"] = [getattr(by_teams.get((r.away, r.home, str(r.commence_time)[:10])), "game_id", None) for r in kept.itertuples()]
    kept = kept.dropna(subset=["game_id"])
    logged = logged_lines(games)
    if len(logged):  # a game bought or pulled already keeps those lines; the log adds the rest
        logged = logged[~logged["game_id"].isin(set(kept["game_id"]))]
    lines = pd.concat([kept, logged], ignore_index=True) if len(logged) else kept
    boxes = outcomes(games[games["game_id"].isin(set(lines["game_id"]))])
    names = nfl.load("players", ["gsis_id", "display_name", "latest_team"])
    week_stats = nfl.load("player_week", ["game_id", "player_id", "player_display_name", "team"])
    rows, info, original = [], {"games": 0, "waiting": []}, model.VOLUME_ANCHOR
    for game_id, part in lines.groupby("game_id"):
        box = boxes.get(game_id)
        if box and not box["ready"] and include_unsnapped and box["why"] == "no snap counts yet":
            box = {**box, "played": set(box["stats"])}  # only players with a stat line count as having played
            info.setdefault("unsnapped", []).append(game_id)
        elif not box or not box["ready"]:
            info["waiting"].append(game_id)
            continue
        info["games"] += 1
        game = games[games["game_id"] == game_id].iloc[0]
        teams = (game["away_team"], game["home_team"])
        fav = {game["home_team"]: float(game["spread_line"]), game["away_team"]: -float(game["spread_line"])}
        # a book name -> (gsis id, team): his stat line in this game first, else the player table
        mine = week_stats[week_stats["game_id"] == game_id]
        who = {norm_name(r.player_display_name): (r.player_id, r.team) for r in mine.itertuples() if isinstance(r.player_display_name, str)}
        for r in names[names["latest_team"].isin(teams)].itertuples():
            if isinstance(r.display_name, str):
                who.setdefault(norm_name(r.display_name), (r.gsis_id, r.latest_team))
        td_rows = part[(part["market"] == "player_anytime_td") & (part["side"] == "Yes")]
        td_scale = {book: max(1.0, grp["price"].map(model.american_to_prob).sum() / model.expected_scorers(float(game["total_line"])))
                    for book, grp in td_rows.groupby("book")}
        for name, player_rows in part.groupby("player"):
            found = who.get(norm_name(name))
            if not found or found[1] not in teams:
                continue
            gsis, team = found
            volume = model.market_volume(player_rows)
            if not volume:
                continue
            opponent = teams[0] if team == teams[1] else teams[1]
            projected = {}
            for w in WEIGHTS:
                model.VOLUME_ANCHOR = w
                projected[w] = model.project_player(t, gsis, team, opponent, game["kick"], fav[team], float(game["total_line"]), market=volume)
            model.VOLUME_ANCHOR = original
            own = projected[0.0]
            if own is None:
                continue
            got = {key: grade.actual_stat(box, gsis, label) for label, key in grade.MARKET_KEYS.items()}  # it takes the board's labels
            if got["player_anytime_td"] is None:
                continue  # he did not play
            base = {"game_id": game_id, "player": name}
            rb, catcher = own["position"] == "RB", own["position"] in ("RB", "WR", "TE")
            if "rush_att" in volume and rb and own["raw"]["rush_att"] >= model.MIN_ROLE["carries"]:
                for w, p in projected.items():
                    rows.append({**base, "measure": "carries", "w": w, "value": abs(p["volume"]["rush_att"]["used"] - got["player_rush_attempts"])})
                    rows.append({**base, "measure": "rush_yds", "w": w, "value": abs(p["rush_yds"] - got["player_rush_yds"])})
            if "rec" in volume and catcher and own["raw"]["targets"] >= model.MIN_ROLE["targets"]:
                for w, p in projected.items():
                    rows.append({**base, "measure": "catches", "w": w, "value": abs(p["volume"]["rec"]["used"] - got["player_receptions"])})
                    if own["position"] in ("WR", "TE"):
                        rows.append({**base, "measure": "rec_yds", "w": w, "value": abs(p["rec_yds"] - got["player_reception_yds"])})
            if catcher and (own["snap_share"] or 0) >= model.PART_TIME_SNAPS:
                scored = float(got["player_anytime_td"] >= 1)
                for w, p in projected.items():
                    chance = min(max(1 - math.exp(-p["td"]), 1e-6), 1 - 1e-6)
                    rows.append({**base, "measure": "td", "w": w, "value": -(scored * math.log(chance) + (1 - scored) * math.log(1 - chance))})
            # the book's own yards and TD lines, where the cache kept them (the live pull of 2026-11-25)
            for market, stat in (("player_rush_yds", "rush_yds"), ("player_reception_yds", "rec_yds"), ("player_anytime_td", "td")):
                if market == "player_rush_yds" and not (rb and "rush_att" in volume and own["raw"]["rush_att"] >= model.MIN_ROLE["carries"]):
                    continue
                if market == "player_reception_yds" and not (own["position"] in ("WR", "TE") and "rec" in volume and own["raw"]["targets"] >= model.MIN_ROLE["targets"]):
                    continue
                if market == "player_anytime_td" and not (catcher and (own["snap_share"] or 0) >= model.PART_TIME_SNAPS):
                    continue
                for book, offer in model._offers(player_rows[player_rows["market"] == market]).items():
                    if stat == "td":
                        if "yes" not in offer:
                            continue
                        hit = float(got[market] >= 1)
                        chances = {w: 1 - math.exp(-p["td"]) for w, p in projected.items()}
                    else:
                        if offer["line"] is None or "over" not in offer or "under" not in offer or got[market] == offer["line"]:
                            continue
                        hit = float(got[market] > offer["line"])
                        chances = {w: model.model_probability(stat, offer["line"], p[stat], p["cv2"][stat])[0] for w, p in projected.items()}
                    for w, chance in chances.items():
                        chance = min(max(chance, 1e-6), 1 - 1e-6)
                        rows.append({**base, "measure": "props", "w": w, "value": -(hit * math.log(chance) + (1 - hit) * math.log(1 - chance))})
    return pd.DataFrame(rows), info


def intervals(rows: pd.DataFrame, against: float, rng: np.random.Generator) -> dict[tuple[str, float], tuple[float, float, float]]:
    """(measure, weight) -> (mean difference from `against`, 2.5th and 97.5th percentiles), resampling whole games."""
    out = {}
    for measure, part in rows.groupby("measure"):
        wide = part.pivot_table(index=["game_id", "player"], columns="w", values="value", aggfunc="mean").reset_index()
        games = wide["game_id"].unique()
        by_game = {g: wide[wide["game_id"] == g] for g in games}
        for w in WEIGHTS:
            if w == against:
                continue
            diff = {g: (frame[w] - frame[against]).to_numpy() for g, frame in by_game.items()}
            draws = []
            for _ in range(RESAMPLES):
                picked = np.concatenate([diff[g] for g in rng.choice(games, size=len(games), replace=True)])
                draws.append(picked.mean())
            whole = np.concatenate(list(diff.values()))
            out[(measure, w)] = (float(whole.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))
    return out


def decide(found: dict, current: float) -> tuple[float, str]:
    """The decision rule in the docstring."""
    for w in sorted({w for _, w in found}, key=lambda w: abs(w - current)):
        volume = [found.get((m, w)) for m in ("carries", "catches")]
        if None in volume or any(mean >= 0 for mean, _, _ in volume) or not any(high < 0 for _, _, high in volume):
            continue
        if any(low > 0 for (m, ww), (_, low, _) in found.items() if ww == w):
            continue
        return w, f"{w:g} beats {current:g} on carries and catches, clearly on at least one, and is clearly worse on nothing"
    return current, f"no weight is clearly better than {current:g}, so it stays"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Back-test the volume anchor's weight.")
    parser.add_argument("--against", type=float, default=None, help="compare with this weight (default: the current one)")
    parser.add_argument("--include-unsnapped", action="store_true", help="also score games whose snap counts are not out yet")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    current = model.VOLUME_ANCHOR if args.against is None else args.against
    print(private_logs.sync())
    rows, info = score(model.load_tables(), args.include_unsnapped)
    if rows.empty:
        print("No finished game with attempts or receptions lines and published stats yet.")
        return 0
    print(f"games scored: {info['games']}" + (f", {len(info['unsnapped'])} of them from stat lines only (no snap counts yet)"
                                              if info.get("unsnapped") else "")
          + (f"; waiting for stats: {', '.join(info['waiting'])}" if info["waiting"] else ""))
    counts = rows[rows["w"] == current].groupby("measure").size()
    means = rows.groupby(["measure", "w"])["value"].mean().unstack()
    found = intervals(rows, current, np.random.default_rng(7))
    shown = [m for m in MEASURES if m in means.index]
    print("\n| Weight | " + " | ".join(f"{MEASURES[m]} (n={counts[m]})" for m in shown) + " |")
    print("|---" * (len(shown) + 1) + "|")
    for w in WEIGHTS:
        label = {0.0: "0 (model only)", 1.0: "1 (book only)"}.get(w, f"{w:g}") + (
            (" (now)" if args.against is None else " (compared with)") if w == current else "")
        print(f"| {label} | " + " | ".join(f"{means.loc[m, w]:.4f}" if m in ("td", "props") else f"{means.loc[m, w]:.3f}" for m in shown) + " |")
    print(f"\nagainst the current weight {current:g} (mean difference, 95% interval from resampling games; below 0 is better):")
    for m in shown:
        print(f"  {MEASURES[m]:<32}" + "  ".join(f"{w:g}: {found[(m, w)][0]:+.4f} ({found[(m, w)][1]:+.4f} to {found[(m, w)][2]:+.4f})"
                                                for w in WEIGHTS if w != current))
    weight, why = decide({k: v for k, v in found.items() if k[0] != "props"}, current)
    print(f"\ndecision: {why}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
