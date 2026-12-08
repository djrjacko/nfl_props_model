"""Back-test of the team volume fix (model.VOLUME_FIX, off until the owner turns it on) on the graded record.

    python src/backtest_team_volume.py

The fix: a team's plays and run rate come from the league's average plus the spread instead of the team's last five
games, and the receptions market is anchored on the book's line the way yards and touchdowns are (see model.py).
This prints, in order:

  1. The straight lines that centre the projections with the fix on (model.CALIBRATION_FIX), fitted the way
     CALIBRATION was: weeks 5 to 11, players with a real role. It says whether model.py holds them.
  2. The projections out of sample, weeks 12 on: the average miss per player-game with the fix off and on.
  3. Every graded leg in the four volume markets (the official record), three ways: as it was graded; re-priced by
     today's code with the switch off (the control: what earlier changes alone would do); and re-priced with the
     switch on. How many are still legs, and the record by market, side and tier. A leg is re-priced at its own
     line, book price and spread, with the attempts and receptions lines the books had at that run, and is "still a
     leg" when its edge is 5% up to 20%. Tiers are the rules' (8% and no flag) with the holds left aside, so a
     held market shows the tier it would have. The flag "calibration flips the literal lean" is worked out again;
     the other flags are the ones the leg had.
  4. The bets benched as too large to trust that the fix would bring back as legs, with their record.
  5. Every rush attempts and receptions line the books posted, leg or not, for the games whose lines are kept (the
     private volume log and the closing lines bought with backfill_volume.py): the legs each version would have
     listed, and whose chances were closer to what happened.
  6. The touchdown legs, as a check that the fix does not disturb them.
  7. The passing fix alone (model.PASSING_FIX, the narrow switch built on 2026-12-07: receiving yards on the league's
     team pass volume and every other market as it is): a check that the other three markets' legs are priced
     exactly as with the switches off, and the receiving yards legs it keeps against the ones it drops.

"How firm" is a 95% interval from resampling whole games 2,000 times: legs in one game win and lose together.
Nothing here changes pricing or any file. It needs the private volume log and the bought lines, so it is run by
hand on the machine that holds them.
"""
from __future__ import annotations

import sys
from contextlib import contextmanager

import numpy as np
import pandas as pd

import backfill_volume
import board
import fetch_nflverse as nfl
import grade
import model
import private_logs
from common import norm_name

MARKET_KEYS = ("player_rush_attempts", "player_rush_yds", "player_receptions", "player_reception_yds")
NAMES = {"player_rush_attempts": "Rush attempts", "player_rush_yds": "Rush yards", "player_receptions": "Receptions",
         "player_reception_yds": "Receiving yards", "player_anytime_td": "Anytime TD"}
FIT_THROUGH = 11  # the weeks CALIBRATION itself was fitted on
RESAMPLES = 2000
BOOKS = {"DK": "draftkings", "FD": "fanduel"}


STATES = (("off", False, False), ("on", True, False))  # column name, the team volume fix, the passing fix
NARROW = (("narrow", False, True),)  # the passing fix alone


@contextmanager
def fix(on: bool, passing: bool = False):
    """Price with the team volume fix on or off (and, for part 7, the passing fix), and put both switches back."""
    before = model.VOLUME_FIX, model.PASSING_FIX
    model.VOLUME_FIX, model.PASSING_FIX = on, passing
    try:
        yield
    finally:
        model.VOLUME_FIX, model.PASSING_FIX = before


# ------------------------------------------------------------- the calibration


def role_masks(bt: pd.DataFrame) -> dict[str, pd.Series]:
    """The players each straight line is fitted on, as in model.print_backtest(): backs with 6 raw carries, anyone
    with 3 raw targets (receivers and tight ends only for receiving yards)."""
    backs = (bt["position"] == "RB") & (bt["raw_rush_att"] >= model.MIN_ROLE["carries"])
    catchers = bt["raw_targets"] >= model.MIN_ROLE["targets"]
    return {"rush_att": backs, "rush_yds": backs, "rec": bt["position"].isin(["RB", "WR", "TE"]) & catchers,
            "rec_yds": bt["position"].isin(["WR", "TE"]) & catchers}


def fit_calibration(bt: pd.DataFrame, through: int = FIT_THROUGH) -> dict[str, tuple[float, float]]:
    """(intercept, slope) of actual against the raw projection for each stat, on the weeks up to `through`."""
    early = bt[bt["week"] <= through]
    out = {}
    for stat, mask in role_masks(early).items():
        slope, intercept = np.polyfit(early.loc[mask, f"raw_{stat}"], early.loc[mask, f"a_{stat}"], 1)
        out[stat] = (round(float(intercept), 2 if stat.endswith("yds") else 3), round(float(slope), 3))
    return out


# ------------------------------------------------------------------- scoring


def interval(difference, games, seed: int = 7) -> tuple[float, float, float]:
    """(mean, 2.5th and 97.5th percentiles) of a per-row difference, resampling whole games."""
    difference = np.asarray(difference, dtype=float)
    if not len(difference):
        return float("nan"), float("nan"), float("nan")
    codes, names = pd.factorize(np.asarray(games))
    sums, counts = np.bincount(codes, weights=difference), np.bincount(codes)
    picks = np.random.default_rng(seed).integers(0, len(names), size=(RESAMPLES, len(names)))
    totals = counts[picks].sum(axis=1)
    draws = sums[picks].sum(axis=1)[totals > 0] / totals[totals > 0]
    return float(difference.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def losses(said, hit) -> np.ndarray:
    said, hit = np.clip(np.asarray(said, dtype=float), 1e-6, 1 - 1e-6), np.asarray(hit, dtype=float)
    return -(hit * np.log(said) + (1 - hit) * np.log(1 - said))


def record(rows: pd.DataFrame) -> str:
    """'10-2' for the rows that won or lost, '-' for none."""
    wins, lost = int((rows["result"] == "win").sum()), int((rows["result"] == "loss").sum())
    return f"{wins}-{lost}" if wins + lost else "-"


def status_of(edge: float) -> str:
    if pd.isna(edge):
        return "not priced"
    return "benched" if edge >= model.BIG_EDGE else "leg" if edge >= model.MIN_EDGE else "no edge"


# --------------------------------------------------- the books' volume lines


class Lines:
    """The books' rush attempts and receptions lines that are kept: the private volume log (every run since
    2026-11-30) and the closing lines that were bought or are still in the live cache."""

    def __init__(self, t: model.Tables):
        self.log = pd.read_csv(board.VOLUME_LOG, dtype={"game_id": str, "player_id": str}) if board.VOLUME_LOG.exists() else pd.DataFrame(
            columns=board.VOLUME_LOG_FIELDS)
        self.log["run"] = pd.to_datetime(self.log["run_utc"], utc=True)
        self.by_player = {key: part.sort_values("run", kind="stable") for key, part in self.log.groupby(["game_id", "player_id"])}
        bought = backfill_volume.history_props()
        bought = bought[bought["market"].isin(model.VOLUME_MARKETS.values())]
        games = {(g.away_team, g.home_team, g.kick.strftime("%Y-%m-%d")): g.game_id for g in t.games.itertuples() if not pd.isna(g.kick)}
        bought = bought.assign(game_id=[games.get((r.away, r.home, str(r.commence_time)[:10])) for r in bought.itertuples()],
                               key=bought["player"].map(lambda name: norm_name(name) if isinstance(name, str) else ""))
        self.bought = {game_id: part for game_id, part in bought.dropna(subset=["game_id"]).groupby("game_id")}
        self.kicks = dict(zip(t.games["game_id"], t.games["kick"]))

    @staticmethod
    def _rows(latest: pd.DataFrame) -> pd.DataFrame:
        """Log rows (one per market and book) as the props table model.market_volume() reads."""
        out = []
        for row in latest.itertuples():
            for side, price in (("Over", row.over), ("Under", row.under)):
                if pd.notna(price):
                    out.append({"book": BOOKS.get(row.book, row.book), "market": row.market_key, "side": side, "line": row.line, "price": float(price)})
        return pd.DataFrame(out, columns=["book", "market", "side", "line", "price"])

    def at(self, game_id: str, player_id: str, name: str, run) -> pd.DataFrame:
        """One player's attempts and receptions lines as a run at `run` saw them: the log's latest rows at or before
        it, else the closing lines kept for the game. Empty when the books' lines for him are not kept."""
        mine = self.by_player.get((game_id, player_id))
        if mine is not None:
            seen = mine[mine["run"] <= run]
            if len(seen):
                return self._rows(seen.groupby(["market_key", "book"], sort=False).tail(1))
        kept = self.bought.get(game_id)
        if kept is None:
            return pd.DataFrame(columns=["book", "market", "side", "line", "price"])
        return kept[kept["key"] == norm_name(name)][["book", "market", "side", "line", "price"]]

    def closing(self, game_id: str) -> dict[str, pd.DataFrame]:
        """Every player's lines for a game at the close, keyed by nflverse id where the log has it and by reduced
        name otherwise: the bought closing lines first, else the log's last rows before kickoff."""
        kept = self.bought.get(game_id)
        if kept is not None:
            return {key: part[["book", "market", "side", "line", "price"]] for key, part in kept.groupby("key") if key}
        out, kick = {}, self.kicks.get(game_id)
        for (game, player_id), rows in self.by_player.items():
            if game == game_id and kick is not None:
                seen = rows[rows["run"] < kick]
                if len(seen):
                    out[player_id] = self._rows(seen.groupby(["market_key", "book"], sort=False).tail(1))
        return out

    def games(self) -> list[str]:
        return sorted(set(self.bought) | {game for game, _ in self.by_player})


# ----------------------------------------------------- the graded legs, re-priced


def official(kind: str = "leg") -> pd.DataFrame:
    """The official record's legs (or skips) that won or lost, every market."""
    graded = pd.read_csv(grade.GRADED_FILE, dtype={"player_id": str, "game_id": str})
    rows = graded[(graded["kind"] == kind) & (graded["on_final_board"].astype(str) == "True") & graded["result"].isin(["win", "loss"])]
    return rows.assign(run=pd.to_datetime(rows["run_utc"], utc=True)).reset_index(drop=True)


def reprice(t: model.Tables, row, lines: Lines) -> dict:
    """One graded leg or skip priced by the model as it is now (model.VOLUME_FIX decides which team volume): the
    chance of its own side at its own line, the edge against the book's price it had, and what the board would do."""
    game = t.games[t.games["game_id"] == row.game_id].iloc[0]
    home = row.team == game["home_team"]
    fav = -float(row.home_spread) if home else float(row.home_spread)  # the spread that run saw
    volume = model.market_volume(lines.at(row.game_id, row.player_id, row.player, row.run))
    proj = model.project_player(t, row.player_id, row.team, game["away_team"] if home else game["home_team"], game["kick"], fav,
                                float(row.total), market=volume)
    stat = model.MARKETS[row.market_key]["stat"]
    if proj is None:
        return {"prob": np.nan, "edge": np.nan, "status": "not priced"}
    if stat == "td":
        own = model.model_probability(stat, None, proj[stat])[0]
        prob = model.td_blend(own, float(row.implied_prob))  # the leg's own book stands in for the books' average
    else:
        too_small = (proj["raw"]["rush_att"] < model.MIN_ROLE["carries"] if stat in ("rush_att", "rush_yds")
                     else model.role_targets(stat, proj) < model.MIN_ROLE["targets"])
        if too_small:
            return {"prob": np.nan, "edge": np.nan, "status": "not priced"}
        over, under = model.model_probability(stat, float(row.line), proj[stat], proj["cv2"].get(stat))
        prob = under if row.side == "under" else over
    edge = float(prob - row.implied_prob)
    return {"prob": float(prob), "edge": edge, "status": status_of(edge)}


def tier_of(row, prob: float, edge: float) -> str:
    """The tier the rules give a re-priced leg, holds aside: A at 8% with no flag. The flag for the calibrated and
    as-written numbers disagreeing is worked out again from the new chance; the leg's other flags are kept."""
    stat = model.MARKETS[row.market_key]["stat"]
    kept = [flag for flag in grade.split_flags(row.flags) if flag != model.FLIP_FLAG and not flag.startswith(model.HOLD_FLAG)]
    agrees = pd.isna(row.literal_prob) or model.literal_agrees(stat, prob, float(row.literal_prob), float(row.implied_prob))
    return "A" if edge >= model.A_TIER_EDGE and not kept and agrees else "B"


def repriced(t: model.Tables, rows: pd.DataFrame, lines: Lines, states: tuple = STATES) -> pd.DataFrame:
    """`rows` with, for each of `states` (the switch off and on unless told otherwise): prob_*, edge_*, status_* and
    tier_* (the tier only where it is a leg)."""
    out = rows.copy()
    for name, on, passing in states:
        with fix(on, passing):
            priced = [reprice(t, row, lines) for row in rows.itertuples()]
        out[f"prob_{name}"], out[f"edge_{name}"] = [p["prob"] for p in priced], [p["edge"] for p in priced]
        out[f"status_{name}"] = [p["status"] for p in priced]
        out[f"tier_{name}"] = [tier_of(row, p["prob"], p["edge"]) if p["status"] == "leg" else None for row, p in zip(rows.itertuples(), priced)]
    return out


def survival_table(legs: pd.DataFrame) -> list[str]:
    """Part 3: by market and side, the graded record by tier, then the legs that are still legs with the switch off
    and on by the tier they would have, and the ones that are not."""
    def cells(part: pd.DataFrame, name: str) -> str:
        still = part[part[f"status_{name}"] == "leg"]
        gone = part[part[f"status_{name}"] != "leg"]
        return (f"{len(still)} | {record(still[still[f'tier_{name}'] == 'A'])} | {record(still[still[f'tier_{name}'] == 'B'])} | "
                f"{record(gone)}")

    lines = ["| Market and side | Graded legs | A tier | B tier | Switch off: still legs | A tier | B tier | Not legs | Switch on: still legs | A tier | B tier | Not legs |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in MARKET_KEYS:
        for side in ("over", "under"):
            part = legs[(legs["market_key"] == key) & (legs["side"] == side)]
            if len(part):
                lines.append(f"| {NAMES[key]} {side}s | {len(part)} | {record(part[part['tier'] == 'A'])} | {record(part[part['tier'] == 'B'])} | "
                             f"{cells(part, 'off')} | {cells(part, 'on')} |")
    every = legs[legs["market_key"].isin(MARKET_KEYS)]
    lines.append(f"| All four markets | {len(every)} | {record(every[every['tier'] == 'A'])} | {record(every[every['tier'] == 'B'])} | "
                 f"{cells(every, 'off')} | {cells(every, 'on')} |")
    return lines


def kept_against_dropped(legs: pd.DataFrame, name: str = "on") -> dict | None:
    """The legs the fix keeps against the ones it drops (`name` picks the version: "on", or "narrow" for the passing
    fix alone): counts, records, and the difference in hit rate and in return a leg with 95% intervals from
    resampling games. None when one of the two groups is empty."""
    kept = (legs[f"status_{name}"] == "leg").to_numpy()
    if not kept.any() or kept.all():
        return None
    won, profit = (legs["result"] == "win").astype(float).to_numpy(), legs["profit"].astype(float).to_numpy()
    codes, names = pd.factorize(legs["game_id"].to_numpy())
    picks = np.random.default_rng(7).integers(0, len(names), size=(RESAMPLES, len(names)))

    def drawn(values: np.ndarray) -> np.ndarray:
        return np.bincount(codes, weights=values, minlength=len(names))[picks].sum(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        kept_n, dropped_n = drawn(kept.astype(float)), drawn((~kept).astype(float))
        hit = drawn(won * kept) / kept_n - drawn(won * ~kept) / dropped_n
        back = drawn(profit * kept) / kept_n - drawn(profit * ~kept) / dropped_n
        kept_back = drawn(profit * kept) / kept_n
    hit, back, kept_back = hit[np.isfinite(hit)], back[np.isfinite(back)], kept_back[np.isfinite(kept_back)]
    return {"kept": int(kept.sum()), "kept_record": record(legs[kept]), "dropped": int((~kept).sum()), "dropped_record": record(legs[~kept]),
            "hit": (float(won[kept].mean() - won[~kept].mean()), float(np.percentile(hit, 2.5)), float(np.percentile(hit, 97.5))),
            "back": (float(profit[kept].mean() - profit[~kept].mean()), float(np.percentile(back, 2.5)), float(np.percentile(back, 97.5))),
            "kept_back": (float(profit[kept].mean()), float(np.percentile(kept_back, 2.5)), float(np.percentile(kept_back, 97.5)))}


def firmness(legs: pd.DataFrame) -> list[str]:
    """How firm part 3 is: for each market, the legs the fix keeps against the ones it drops, and for all of them
    whose chances were closer."""
    out = ["| Market | Kept | Record | Dropped | Record | Hit rate, kept minus dropped (95% interval) | Return a leg, kept (95% interval) |", "|---|---|---|---|---|---|---|"]
    for label, part in [(NAMES[key], legs[legs["market_key"] == key]) for key in MARKET_KEYS] + [("All four markets", legs)]:
        found = kept_against_dropped(part)
        if found:
            out.append(f"| {label} | {found['kept']} | {found['kept_record']} | {found['dropped']} | {found['dropped_record']} | "
                       f"{found['hit'][0]:+.0%} ({found['hit'][1]:+.0%} to {found['hit'][2]:+.0%}) | "
                       f"{found['kept_back'][0]:+.0%} ({found['kept_back'][1]:+.0%} to {found['kept_back'][2]:+.0%}) |")
    both = legs[legs["prob_off"].notna() & legs["prob_on"].notna()]
    if len(both):
        hit = (both["result"] == "win").astype(float)
        mean, low, high = interval(losses(both["prob_on"], hit) - losses(both["prob_off"], hit), both["game_id"])
        out.append(f"  whose chance was closer on the {len(both)} legs priced both ways (log loss, on minus off; below 0 is better): {mean:+.4f} (95% interval "
                   f"{low:+.4f} to {high:+.4f}). These legs were picked by the switch-off model, which tilts this toward the fix; part 5 has no such tilt.")
    return out


def passing_alone(legs: pd.DataFrame) -> list[str]:
    """Part 7: `legs` are the graded volume legs re-priced with the switches off, the full fix on and the passing
    fix alone (prob_, edge_ and status_ for "off", "on" and "narrow"). Says whether the three markets the passing fix
    leaves alone are priced as with the switches off, whether its receiving yards are the full fix's, and how the
    receiving yards legs it keeps did against the ones it drops."""
    yards = legs["market_key"] == "player_reception_yds"
    rest, mine = legs[~yards], legs[yards]
    same = lambda part, other: bool(((part["status_narrow"] == part[f"status_{other}"])  # noqa: E731
                                     & ((part["prob_narrow"] - part[f"prob_{other}"]).abs().fillna(0.0) < 1e-9)).all())
    out = [f"  rush attempts, rush yards and receptions: {len(rest)} legs, every one priced exactly as with the switches off: {same(rest, 'off')}",
           f"  receiving yards: {len(mine)} legs, every one priced exactly as the full fix prices it: {same(mine, 'on')}"]
    found = kept_against_dropped(mine, "narrow")
    if found:
        out.append(f"  receiving yards with the passing fix: still legs {found['kept']} ({found['kept_record']}), not legs any more {found['dropped']} "
                   f"({found['dropped_record']}); hit rate, kept minus dropped {found['hit'][0]:+.0%} (95% interval {found['hit'][1]:+.0%} to "
                   f"{found['hit'][2]:+.0%}); return a leg, kept {found['kept_back'][0]:+.0%} ({found['kept_back'][1]:+.0%} to {found['kept_back'][2]:+.0%})")
    else:
        out.append(f"  receiving yards with the passing fix: {int((mine['status_narrow'] == 'leg').sum())} of {len(mine)} are still legs ({record(mine)})")
    return out


# --------------------------------------- every posted attempts and receptions line


def every_line(t: model.Tables, lines: Lines, weeks: tuple[int, ...]) -> pd.DataFrame:
    """One row per player, volume market and switch setting for the games of `weeks` whose lines are kept: the bet
    the board's rule would choose (the better edge of over and under across the books), what it paid and whether
    it won, plus the model's chance of the over at the first book's line for scoring the two versions."""
    games = t.games[t.games["week"].isin(weeks) & t.games["game_id"].isin(lines.games())]
    boxes = grade.box_scores(games, nfl.load("player_week", grade.STAT_COLUMNS), nfl.load("snap_counts", grade.SNAP_COLUMNS),
                             nfl.load("players", grade.PLAYER_COLUMNS))
    names = nfl.load("players", ["gsis_id", "display_name", "latest_team"])
    stats = nfl.load("player_week", ["game_id", "player_id", "player_display_name", "team"])
    rows = []
    for game in games.itertuples():
        box = boxes.get(game.game_id)
        if not box or not box["ready"] or pd.isna(game.spread_line) or pd.isna(game.total_line):
            continue
        teams = (game.away_team, game.home_team)
        who = {norm_name(r.player_display_name): (r.player_id, r.team) for r in stats[stats["game_id"] == game.game_id].itertuples()
               if isinstance(r.player_display_name, str)}
        for r in names[names["latest_team"].isin(teams)].itertuples():
            if isinstance(r.display_name, str):
                who.setdefault(norm_name(r.display_name), (r.gsis_id, r.latest_team))
        by_id = {gsis: team for gsis, team in who.values()}
        for key, mine in lines.closing(game.game_id).items():
            gsis, team = (key, by_id.get(key)) if key in by_id else who.get(key, (None, None))
            if gsis is None or team not in teams or mine.empty:
                continue
            fav = float(game.spread_line) * (1 if team == game.home_team else -1)
            volume = model.market_volume(mine)
            for name, on in (("off", False), ("on", True)):
                with fix(on):
                    proj = model.project_player(t, gsis, team, teams[0] if team == teams[1] else teams[1], game.kick, fav, float(game.total_line), market=volume)
                if proj is None:
                    continue
                for stat, market in model.VOLUME_MARKETS.items():
                    spec = model.MARKETS[market]
                    small = proj["raw"]["rush_att"] < model.MIN_ROLE["carries"] if stat == "rush_att" else proj["raw"]["targets"] < model.MIN_ROLE["targets"]
                    actual = grade.actual_stat(box, gsis, spec["label"])
                    if proj["position"] not in spec["positions"] or small or actual is None:
                        continue
                    options = []
                    for book, offer in model._offers(mine[mine["market"] == market]).items():
                        if offer["line"] is None or "over" not in offer or "under" not in offer or actual == offer["line"]:
                            continue
                        fair_over, fair_under = model.devig_two_way(offer["over"], offer["under"])
                        p_over, p_under = model.model_probability(stat, offer["line"], proj[stat])
                        options.append(("over", offer["line"], offer["over"], p_over, fair_over))
                        options.append(("under", offer["line"], offer["under"], p_under, fair_under))
                    if not options:
                        continue
                    side, line, price, prob, fair = max(options, key=lambda o: (o[3] - o[4], o[2]))
                    won = (actual > line) == (side == "over")
                    first = options[0]  # the over at the first book: one chance per prop for scoring both versions alike
                    rows.append({"game_id": game.game_id, "week": int(game.week), "player_id": gsis, "market_key": market, "switch": name,
                                 "side": side, "line": line, "price": price, "prob": prob, "edge": prob - fair, "status": status_of(prob - fair),
                                 "result": "win" if won else "loss", "profit": grade.profit_of("win" if won else "loss", price),
                                 "p_over": first[3], "over_hit": float(actual > first[1])})
    return pd.DataFrame(rows)


def listed_table(props: pd.DataFrame) -> list[str]:
    """Part 5's table: for each volume market and side, the legs each version would have listed, by size of edge."""
    lines = ["| Market and side | Switch off: legs | 5 to 8% | 8% or more | Return a leg | Benched | Switch on: legs | 5 to 8% | 8% or more | Return a leg | Benched |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    def cells(part: pd.DataFrame) -> str:
        legs = part[part["status"] == "leg"]
        small, large = legs[legs["edge"] < model.A_TIER_EDGE], legs[legs["edge"] >= model.A_TIER_EDGE]
        back = f"{legs['profit'].mean():+.0%}" if len(legs) else "-"
        return f"{len(legs)} | {record(small)} | {record(large)} | {back} | {int((part['status'] == 'benched').sum())}"

    for market in model.VOLUME_MARKETS.values():
        for side in ("over", "under"):
            part = props[(props["market_key"] == market) & (props["side"] == side)]
            if len(part):
                lines.append(f"| {NAMES[market]} {side}s | {cells(part[part['switch'] == 'off'])} | {cells(part[part['switch'] == 'on'])} |")
    return lines


def closer(props: pd.DataFrame) -> list[str]:
    """Whose chance of the over was closer on every posted line: log loss with the switch on minus off."""
    out = []
    wide = props.pivot_table(index=["game_id", "player_id", "market_key"], columns="switch", values=["p_over", "over_hit"], aggfunc="first").dropna()
    for market in model.VOLUME_MARKETS.values():
        part = wide[wide.index.get_level_values("market_key") == market]
        if len(part):
            hit = part[("over_hit", "off")]
            mean, low, high = interval(losses(part[("p_over", "on")], hit) - losses(part[("p_over", "off")], hit), part.index.get_level_values("game_id"))
            out.append(f"  {NAMES[market]:<14} {len(part):>4} lines: off {losses(part[('p_over', 'off')], hit).mean():.4f}, on {losses(part[('p_over', 'on')], hit).mean():.4f}, "
                       f"on minus off {mean:+.4f} (95% interval {low:+.4f} to {high:+.4f})")
    return out


# --------------------------------------------------------------------- report


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    print(private_logs.sync())
    t = model.load_tables()
    print(f"\nTEAM VOLUME FIX BACK-TEST | season {t.season} | the switch in model.py is {'ON' if model.VOLUME_FIX else 'off'} (config.json decides it for the board)")

    with fix(True):
        bt_on = model.backtest(t)
    with fix(False):
        bt_off = model.backtest(t)
    fitted = fit_calibration(bt_on)
    print(f"\n1. the straight lines that centre the projections with the fix on (weeks 5-{FIT_THROUGH}, players with a real role)")
    for stat, (intercept, slope) in fitted.items():
        held = model.CALIBRATION_FIX[stat]
        same = abs(held[0] - intercept) < 0.006 * max(1.0, abs(intercept)) and abs(held[1] - slope) < 0.0006
        print(f"  {stat:<9} {intercept:>6} + {slope:.3f} x raw   (without the fix: {model.CALIBRATION[stat][0]} + {model.CALIBRATION[stat][1]} x raw)   "
              f"model.py has {held}: {'the same' if same else 'CHANGE IT'}")

    print(f"\n2. the projections out of sample, weeks {FIT_THROUGH + 1} on: average miss per player-game with a real role (lower is better)")
    key = ["game_id", "gsis_id"]
    late_off, late_on = bt_off[bt_off["week"] > FIT_THROUGH].set_index(key), bt_on[bt_on["week"] > FIT_THROUGH].set_index(key)
    print(f"  {'':<16}{'player-games':>13}{'switch off':>12}{'switch on':>11}{'on minus off (95% interval)':>36}")
    labels = {"rush_att": "carries", "rush_yds": "rush yards", "rec": "catches", "rec_yds": "receiving yards"}
    for stat in labels:
        both = sorted(set(late_off.index[role_masks(late_off)[stat]]) & set(late_on.index[role_masks(late_on)[stat]]))
        off, on = late_off.loc[both], late_on.loc[both]
        miss_off, miss_on = (off[f"p_{stat}"] - off[f"a_{stat}"]).abs(), (on[f"p_{stat}"] - on[f"a_{stat}"]).abs()
        mean, low, high = interval((miss_on - miss_off).to_numpy(), [game for game, _ in both])
        print(f"  {labels[stat]:<16}{len(both):>13}{miss_off.mean():>12.3f}{miss_on.mean():>11.3f}{f'{mean:+.3f} ({low:+.3f} to {high:+.3f})':>36}")

    lines = Lines(t)
    legs = repriced(t, official("leg"), lines)
    volume_legs = legs[legs["market_key"].isin(MARKET_KEYS)]
    unlined = sum(lines.at(row.game_id, row.player_id, row.player, row.run).empty for row in volume_legs.itertuples())
    print(f"\n3. the {len(volume_legs)} graded legs in the four volume markets ({volume_legs['game_id'].nunique()} games), as graded and re-priced today"
          + (f" ({unlined} of them without a kept attempts or receptions line for the player, so priced on the model's own volume)" if unlined else ""))
    print("\n".join(survival_table(legs)))
    for name in ("off", "on"):
        counts = volume_legs[f"status_{name}"].value_counts().to_dict()
        print(f"  switch {name}: " + ", ".join(f"{count} {label}" for label, count in sorted(counts.items())))
    print("how firm: with the switch on, the legs that are still legs against the ones that are not")
    print("\n".join(firmness(volume_legs)))
    watched = volume_legs[(volume_legs["market_key"] == "player_rush_attempts") & (volume_legs["side"] == "under") & (volume_legs["tier"] == "A")]
    still = watched[watched["status_on"] == "leg"]
    print(f"the A tier rush attempts unders ({record(watched)} as graded): with the switch on {len(still)} of {len(watched)} are still legs ({record(still)}), "
          f"{int((still['tier_on'] == 'A').sum())} of them A tier ({record(still[still['tier_on'] == 'A'])}); "
          f"not legs any more: {record(watched[watched['status_on'] != 'leg'])}")

    skips = official("skip")
    benched = skips[(skips["skip_kind"] == "not trusted") & skips["market_key"].isin(MARKET_KEYS)]
    if len(benched):
        back = repriced(t, benched, lines)
        print(f"\n4. the {len(back)} graded bets that were benched as too large to trust")
        for name in ("off", "on"):
            returned = back[back[f"status_{name}"] == "leg"]
            by_market = ", ".join(f"{NAMES[key].lower()} {record(part)}" for key, part in returned.groupby("market_key"))
            print(f"  switch {name}: {len(returned)} would be legs ({record(returned)}{', ' + format(returned['profit'].sum(), '+.2f') + ' units' if len(returned) else ''})"
                  + (f": {by_market}" if len(returned) else "") + f"; still benched {int((back[f'status_{name}'] == 'benched').sum())}")

    graded_weeks = tuple(sorted(int(week) for week in volume_legs["week"].unique()))
    earlier = tuple(week for week in sorted({int(w) for w in t.games.loc[t.games["game_id"].isin(lines.games()), "week"]}) if week < min(graded_weeks))
    for label, weeks in ((f"weeks {graded_weeks[0]}-{graded_weeks[-1]}, the graded weeks", graded_weeks),
                         (f"weeks {earlier[0]}-{earlier[-1]}, before the record began (their lines were bought)" if earlier else "", earlier)):
        if not weeks:
            continue
        props = every_line(t, lines, weeks)
        if props.empty:
            continue
        print(f"\n5. every rush attempts and receptions line the books posted, {label}: {props[props['switch'] == 'off'].shape[0]} lines in "
              f"{props['game_id'].nunique()} games")
        print("\n".join(listed_table(props)))
        print("whose chance of the over was closer (log loss, lower is better):")
        print("\n".join(closer(props)))

    td = legs[legs["market_key"] == "player_anytime_td"]
    if len(td):
        print(f"\n6. the {len(td)} graded touchdown legs ({record(td)}): still legs with the switch off {int((td['status_off'] == 'leg').sum())} "
              f"({record(td[td['status_off'] == 'leg'])}), with it on {int((td['status_on'] == 'leg').sum())} ({record(td[td['status_on'] == 'leg'])})")

    print(f"\n7. the passing fix alone (the narrow switch; model.PASSING_FIX is {'ON' if model.PASSING_FIX else 'off'}) on the same {len(volume_legs)} graded legs")
    print("\n".join(passing_alone(repriced(t, volume_legs, lines, NARROW))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
