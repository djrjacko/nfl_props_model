"""Walk-forward back-test of the anytime TD formula, against the books' own prices.

    python src/backtest_td.py

What it does, in the order it prints:

  1. The refit, walk-forward by week. Every RB, WR and TE player-game from week 2 on is projected from the games
     before it, the way the board would have (model.project_player(), on the model's own volume). The outcome is the
     bet's: any rushing, receiving or return touchdown. The formula is
         share of his team's touchdowns = floor + a x red-zone share + b x share of carries and targets
     For each week from 5 on, the three numbers are fitted on earlier weeks only (least log loss, none below zero),
     on the player-games that pass the board's own gate for pricing a touchdown (35% of snaps), and then used on
     that week. Nothing is fitted on the games being scored. The refit replaces the formula in force
     (model.TD_SHARE) only if it is clearly better out of sample. The formula in force was fitted on weeks 5 to 11
     themselves (2026-11-24), so its own numbers on those weeks flatter it a little.
  2. The book. Every anytime TD price kept for a finished game: the closing snapshots bought with backfill_td.py,
     the live pull still in data/odds/props/, and the last prices before kickoff in private_logs/td_log.csv (the
     private repository's copy, brought up to date first: see private_logs.py). A player-game
     counts once, in the price bucket of his longest price, and "the book" is his price with the vig removed
     (model.td_devig()), averaged over the books that posted him. Three ways of removing the vig are compared first,
     because a badly de-vigged price makes the book look worse than it is.
  3. The blend. The formula's chance is moved 0, 25, 50, 75 and 100% of the way to the book's (model.TD_ANCHOR), and
     the weight is chosen by the volume anchor's rule (backtest_volume.py): another weight replaces the current one
     only if its log loss is lower with a 95% interval clear of zero, and when several are, the nearest. A table
     then sets every weight beside the one in force and, when the rule picks another, beside the pick: a weight
     further toward the book that clearly beats the pick would mean the formula adds little to the book's price.
  4. Calibration by the book's price, before and after: under +200, +200 to +500, over +500.
  5. The model as priced against the book in each bucket. A closed bucket (its TD legs cannot be A tier or go in a
     boost) opens when the model clearly beats the book there, however the vig is removed; an open one closes when
     the book clearly beats the model. "Clearly" is a 95% interval clear of zero on at least MIN_BUCKET player-games.
  6. The legs. The touchdowns the board's own rule would have made legs of (5% up to 20% over the book's price),
     before and now: how often the model said they would score, how often they did, and the return at flat stakes
     at the closing price.

All the intervals come from resampling whole games 2,000 times. It ends with what model.py should hold (TD_SHARE,
TD_ANCHOR, TD_DEVIG, TD_OPEN) and whether it already does. It changes nothing by itself, and it needs the bought
prices in data/odds/history/td/, which are not committed, so it is run by hand on the machine that holds them.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import backfill_td
import backfill_volume
import board
import fetch_nflverse as nfl
import fetch_odds as odds
import model
import private_logs
from common import norm_name

FIRST_SCORED_WEEK = 5
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)  # 1.0 is the book itself
DEVIG_METHODS = ("proportional", "power", "odds")
RESAMPLES = 2000
MIN_BUCKET = 100
POSITIONS = model.MARKETS["player_anytime_td"]["positions"]


# ------------------------------------------------------------ the season table


def waiting_for_snaps(t: model.Tables) -> list[str]:
    """Games that have stats but no snap counts yet. Snap counts are what tell a player who played and did nothing
    from one who did not play, so such a game is neither fitted on nor scored until they are out."""
    snapped = set(t.player_games.loc[t.player_games["offense_pct"].notna(), "game_id"])
    return sorted(set(t.player_games["game_id"]) - snapped)


def season_table(t: model.Tables) -> pd.DataFrame:
    """Every RB, WR and TE player-game from week 2 on, projected from earlier games only, with the outcome of an
    anytime TD bet on him. A game still waiting for its snap counts is left out."""
    stats = nfl.load("player_week", ["game_id", "player_id", "rushing_tds", "receiving_tds", "special_teams_tds"])
    scored = stats[stats[["rushing_tds", "receiving_tds", "special_teams_tds"]].fillna(0).sum(axis=1) >= 1]
    scorers = set(zip(scored["game_id"], scored["player_id"]))
    waiting = set(waiting_for_snaps(t))
    rows = []
    for game in t.team_games[(t.team_games["week"] >= 2) & ~t.team_games["game_id"].isin(waiting)].itertuples():
        played = t.player_games[(t.player_games["game_id"] == game.game_id) & (t.player_games["team"] == game.team)]
        for actual in played[played["position"].isin(POSITIONS)].itertuples():
            proj = model.project_player(t, actual.gsis_id, game.team, game.opponent, game.kick, game.fav, game.total_line)
            if proj is None:
                continue  # no game with this team before this one
            rows.append({"game_id": game.game_id, "week": int(game.week), "team": game.team, "gsis_id": actual.gsis_id,
                         "name": actual.name, "position": actual.position, "role": proj["role"],
                         "snap_share": proj["snap_share"] or 0.0, "games_missed": proj["games_missed"],
                         "rz_share": proj["rz_share"], "touch_share": proj["touch_share"], "team_tds": proj["team_tds"],
                         "scored": float((game.game_id, actual.gsis_id) in scorers)})
    return pd.DataFrame(rows)


def chance(frame: pd.DataFrame, share: tuple[float, float, float]) -> np.ndarray:
    """The formula's chance of an anytime TD for every row, with these three numbers."""
    floor, on_red_zone, on_touches = share
    expected = (floor + on_red_zone * frame["rz_share"].to_numpy() + on_touches * frame["touch_share"].to_numpy()) * frame["team_tds"].to_numpy()
    return 1.0 - np.exp(-expected)


def fit_share(frame: pd.DataFrame, start: tuple[float, float, float] = (0.015, 0.20, 0.60)) -> tuple[float, float, float]:
    """The floor and the two weights with the least log loss on these player-games, none below zero. The loss is
    convex in the three numbers, so a Newton step on the ones that are free to move finds its lowest point."""
    x = np.column_stack([np.ones(len(frame)), frame["rz_share"], frame["touch_share"]]) * frame["team_tds"].to_numpy()[:, None]
    hit = frame["scored"].to_numpy() >= 1

    def total_loss(theta: np.ndarray) -> float:
        expected = np.maximum(x @ theta, 1e-9)
        return float(np.where(hit, -np.log(-np.expm1(-expected)), expected).sum())

    theta = np.maximum(np.array(start, dtype=float), 1e-4)
    for _ in range(200):
        expected = np.maximum(x @ theta, 1e-9)
        miss = np.exp(-expected)
        slope = x.T @ np.where(hit, -miss / (1.0 - miss), 1.0)
        curve = x.T @ (x * np.where(hit, miss / (1.0 - miss) ** 2, 0.0)[:, None]) + 1e-9 * np.eye(3)
        free = (theta > 0) | (slope < 0)  # a number sitting at zero stays there unless the loss falls by raising it
        if not free.any():
            break
        step = np.zeros(3)
        step[free] = -np.linalg.solve(curve[np.ix_(free, free)], slope[free])
        before, size, moved = total_loss(theta), 1.0, None
        while size > 1e-10:
            trial = np.maximum(theta + size * step, 0.0)
            if total_loss(trial) < before - 1e-12:
                moved = trial
                break
            size /= 2
        if moved is None:
            break
        done = float(np.abs(moved - theta).max()) < 1e-10
        theta = moved
        if done:
            break
    return float(theta[0]), float(theta[1]), float(theta[2])


def gated(frame: pd.DataFrame) -> pd.Series:
    """The player-games the board would price a touchdown for: 35% of snaps going in."""
    return frame["snap_share"] >= model.PART_TIME_SNAPS


def walk_forward(season: pd.DataFrame, first_scored: int = FIRST_SCORED_WEEK) -> tuple[pd.DataFrame, dict[int, dict]]:
    """Adds "p_formula" (the formula in force, model.TD_SHARE) and "p_refit" (each week priced with the numbers
    fitted on the weeks before it; empty before `first_scored`). Returns the table and {week: {"share", "n"}}, with
    one more entry for the week after the last, fitted on everything so far: the numbers a refit would use next."""
    season = season.copy()
    season["p_formula"] = chance(season, model.TD_SHARE)
    season["p_refit"] = np.nan
    fits = {}
    last = int(season["week"].max())
    for week in range(first_scored, last + 2):
        earlier = season[season["week"] < week]
        train = earlier[gated(earlier)]
        if len(train) < 50 or train["scored"].sum() < 10:
            continue
        fits[week] = {"share": fit_share(train), "n": len(train)}
        now = season["week"] == week
        season.loc[now, "p_refit"] = chance(season[now], fits[week]["share"])
    return season, fits


# ------------------------------------------------------------ the books' prices


def closing_prices(t: model.Tables, season: pd.DataFrame) -> pd.DataFrame:
    """One row per player, game and book: his last anytime TD price before kickoff and the book's own chance with the
    vig removed each way ("fair_proportional", "fair_power", "fair_odds"). A logged price only has the chance the
    board worked out at the time, which fills all three."""
    games = t.games[t.games["kick"] < pd.Timestamp.now(tz="UTC") - backfill_volume.OVER_AFTER]
    by_teams = {(g.away_team, g.home_team, g.kick.strftime("%Y-%m-%d")): g for g in games.itertuples()}
    names = {game_id: part.assign(key=part["name"].map(lambda n: norm_name(n) if isinstance(n, str) else None))
             .dropna(subset=["key"]).drop_duplicates("key", keep=False).set_index("key")["gsis_id"].to_dict()
             for game_id, part in season.groupby("game_id")}
    rows, seen = [], set()
    for source, table in (("closing", backfill_td.history_props()), ("live pull", backfill_volume.history_props((odds.PROPS_DIR,)))):
        table = table[(table["market"] == "player_anytime_td") & (table["side"] == "Yes")]
        for (event_id, away, home, commence), part in table.groupby(["event_id", "away", "home", "commence_time"]):
            game = by_teams.get((away, home, str(commence)[:10]))
            if game is None or game.game_id in seen:
                continue
            seen.add(game.game_id)
            for book, listed in part.groupby("book"):
                implied = listed["price"].map(model.american_to_prob).to_numpy()
                fair = {method: model.td_devig(implied, float(game.total_line), method) for method in DEVIG_METHODS}
                for row, chance_ in zip(listed.itertuples(), implied):
                    gsis = names.get(game.game_id, {}).get(norm_name(row.player)) if isinstance(row.player, str) else None
                    if gsis:
                        rows.append({"game_id": game.game_id, "gsis_id": gsis, "book": book, "price": float(row.price), "source": source,
                                     **{f"fair_{method}": float(fair[method](chance_)) for method in DEVIG_METHODS}})
    if board.TD_LOG.exists():
        log = pd.read_csv(board.TD_LOG, dtype={"game_id": str, "player_id": str})
        kicks = dict(zip(games["game_id"], games["kick"]))
        for (game_id, gsis, book), part in log.groupby(["game_id", "player_id", "book"]):
            kick = kicks.get(game_id)
            if kick is None or game_id in seen:
                continue
            before = part[pd.to_datetime(part["run_utc"], utc=True) < kick]
            if len(before):
                last = before.iloc[-1]
                rows.append({"game_id": game_id, "gsis_id": gsis, "book": book, "price": float(last["price"]), "source": "logged",
                             **{f"fair_{method}": float(last["fair_prob"]) for method in DEVIG_METHODS}})
    return pd.DataFrame(rows, columns=["game_id", "gsis_id", "book", "price", "source"] + [f"fair_{m}" for m in DEVIG_METHODS])


def priced_table(season: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """The season's player-games that had a price: once each, at his longest price, with the books' chance averaged
    over the books that posted him ("fair_..."), and the lowest of them, the one behind his longest price
    ("best_...", which is what an edge at that price is measured against)."""
    per = prices.groupby(["game_id", "gsis_id"]).agg(
        price=("price", "max"), books=("book", "nunique"), source=("source", "first"),
        **{f"fair_{m}": (f"fair_{m}", "mean") for m in DEVIG_METHODS}, **{f"best_{m}": (f"fair_{m}", "min") for m in DEVIG_METHODS}).reset_index()
    out = season.merge(per, on=["game_id", "gsis_id"], how="inner")
    out["bucket"] = out["price"].map(model.td_bucket)
    return out


# ------------------------------------------------------------------- scoring


def loss(said, scored) -> np.ndarray:
    said = np.clip(np.asarray(said, dtype=float), 1e-6, 1 - 1e-6)
    scored = np.asarray(scored, dtype=float)
    return -(scored * np.log(said) + (1 - scored) * np.log(1 - said))


def interval(difference, games, rng: np.random.Generator) -> tuple[float, float, float]:
    """(mean, 2.5th and 97.5th percentiles) of a per-row difference, resampling whole games."""
    difference = np.asarray(difference, dtype=float)
    codes, names = pd.factorize(np.asarray(games))
    sums, counts = np.bincount(codes, weights=difference), np.bincount(codes)
    picks = rng.integers(0, len(names), size=(RESAMPLES, len(names)))
    draws = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return float(difference.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def blended(own, market, weight: float) -> np.ndarray:
    return np.asarray(own, dtype=float) + weight * (np.asarray(market, dtype=float) - np.asarray(own, dtype=float))


def weight_intervals(frame: pd.DataFrame, own: str, current: float, rng: np.random.Generator) -> dict[float, tuple[float, float, float]]:
    """For every other blend weight: its log loss minus the current weight's, with the 95% interval."""
    base = loss(blended(frame[own], frame["book"], current), frame["scored"])
    return {w: interval(loss(blended(frame[own], frame["book"], w), frame["scored"]) - base, frame["game_id"], rng)
            for w in WEIGHTS if w != current}


def decide_weight(found: dict[float, tuple[float, float, float]], current: float) -> tuple[float, str]:
    """The volume anchor's rule: the nearest weight that is clearly better than the current one, else the current one."""
    for w in sorted(found, key=lambda w: (abs(w - current), found[w][0])):
        if found[w][2] < 0:
            return w, f"{w:g} is clearly better than {current:g}, and the nearest weight that is"
    return current, f"no weight is clearly better than {current:g}, so it stays"


def weight_rows(frame: pd.DataFrame, own: str, current: float, pick: float, found: dict[float, tuple[float, float, float]],
                rng: np.random.Generator) -> list[dict]:
    """Every blend weight, in order: its log loss, its log loss minus the current weight's (`found`, from
    weight_intervals()) and, when the rule's pick is another weight, minus the pick's. None against itself."""
    beside = weight_intervals(frame, own, pick, rng) if pick != current else {}
    return [{"weight": w, "loss": float(loss(blended(frame[own], frame["book"], w), frame["scored"]).mean()),
             "current": found.get(w), "pick": beside.get(w)} for w in WEIGHTS]


def beats(rows: list[dict], against: str) -> list[float]:
    """The weights whose log loss is clearly lower than the weight they are set beside ("current" or "pick")."""
    return [row["weight"] for row in rows if row[against] is not None and row[against][2] < 0]


def weight_table(rows: list[dict], current: float, pick: float) -> list[str]:
    """weight_rows() as the lines main() prints."""
    said = lambda found: "-" if found is None else f"{found[0]:+.4f} ({found[1]:+.4f} to {found[2]:+.4f})"  # noqa: E731
    name = lambda w: "the book alone" if w == 1 else ("the formula alone" if w == 0 else f"{w:.0%} of the way to the book")  # noqa: E731
    both = pick != current
    out = ["| Blend | Log loss | " + f"Minus the {current:.0%} in force (95% interval) |" + (f" Minus {pick:.0%}, the rule's pick (95% interval) |" if both else ""),
           "|---|---|---|" + ("---|" if both else "")]
    for row in rows:
        mark = " (in force)" if row["weight"] == current else (" (the rule's pick)" if row["weight"] == pick else "")
        out.append(f"| {name(row['weight'])}{mark} | {row['loss']:.4f} | {said(row['current'])} |" + (f" {said(row['pick'])} |" if both else ""))
    ahead = beats(rows, "pick" if both else "current")
    out.append(f"  clearly better than {pick:.0%}: " + (", ".join(name(w) for w in ahead) if ahead else "no weight")
               + (" (further toward the book: the formula adds little to the book's price)" if any(w > pick for w in ahead) else ""))
    return out


def bucket_verdict(is_open: bool, n: int, found: dict[str, tuple[float, float, float]], in_force: str) -> tuple[bool, str]:
    """Should a price bucket be open? `found` is the model's log loss minus the book's with its interval, for each way
    of removing the vig. A closed bucket opens only when the model clearly beats the book however the vig is removed;
    an open one closes when the book clearly beats the model with the vig removed the way the board removes it."""
    mean, low, high = found[in_force]
    enough = n >= MIN_BUCKET
    if not is_open:
        if enough and all(upper < 0 for _, _, upper in found.values()):
            return True, "OPEN IT: the model clearly beat the book"
        return False, "stays closed: " + ("too few player-games to say" if not enough else
                                          "the model is ahead, inside the noise" if mean < 0 else
                                          "the book is ahead" + ("" if low > 0 else ", inside the noise"))
    if enough and low > 0:
        return False, "CLOSE IT: the book clearly beat the model"
    return True, "stays open: " + ("the model is ahead" + ("" if high < 0 else ", inside the noise") if mean < 0
                                   else "the book is ahead, inside the noise")


def legs(frame: pd.DataFrame, said, best: str) -> pd.DataFrame:
    """The player-games the board's rule would make a leg of: the chance `said` is 5% up to 20% above the book's at
    his longest price. Adds "said" and "profit" (a flat unit at that price)."""
    edge = np.asarray(said, dtype=float) - frame[best].to_numpy()
    out = frame[(edge >= model.MIN_EDGE) & (edge < model.BIG_EDGE)].copy()
    out["said"] = np.asarray(said, dtype=float)[(edge >= model.MIN_EDGE) & (edge < model.BIG_EDGE)]
    decimal = out["price"].map(lambda price: 1.0 + (price / 100.0 if price > 0 else 100.0 / -price))
    out["profit"] = out["scored"] * (decimal - 1.0) - (1.0 - out["scored"])
    return out


# --------------------------------------------------------------------- report


def bucket_cells(frame: pd.DataFrame, said) -> str:
    said = pd.Series(np.asarray(said, dtype=float), index=frame.index)
    cells = [f"{loss(said, frame['scored']).mean():.4f}"]
    for bucket in model.TD_BUCKETS:
        part = frame[frame["bucket"] == bucket]
        cells.append(f"{loss(said[part.index], part['scored']).mean():.4f}" if len(part) else "-")
    return " | ".join(cells)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    rng = np.random.default_rng(7)
    print(private_logs.sync())
    t = model.load_tables()
    season, fits = walk_forward(season_table(t))
    last_week = int(season["week"].max())
    board_games = season[gated(season)]
    print(f"\nTOUCHDOWN BACK-TEST | season {t.season} | weeks 2-{last_week}: {len(season):,} RB, WR and TE player-games, "
          f"{len(board_games):,} of them with 35% of snaps (the ones the board prices a TD for), {board_games['scored'].mean():.1%} of those scored")
    if waiting_for_snaps(t):
        print(f"waiting for nflverse's snap counts, so left out for now: {', '.join(waiting_for_snaps(t))}")

    print("\n1. the refit, walk-forward: each week priced with numbers fitted on earlier weeks only")
    print("| Week priced | Fitted on | Player-games | Floor | x red-zone share | x touch share |")
    print("|---|---|---|---|---|---|")
    for week, fit in fits.items():
        label = f"{week}" if week <= last_week else "next"
        print(f"| {label} | weeks 2-{week - 1} | {fit['n']:,} | {fit['share'][0]:.4f} | {fit['share'][1]:.3f} | {fit['share'][2]:.3f} |")
    print(f"| in force | | | {model.TD_SHARE[0]:.4f} | {model.TD_SHARE[1]:.3f} | {model.TD_SHARE[2]:.3f} |")
    scored_weeks = board_games[board_games["p_refit"].notna()]
    refit_gain = interval(loss(scored_weeks["p_refit"], scored_weeks["scored"]) - loss(scored_weeks["p_formula"], scored_weeks["scored"]),
                          scored_weeks["game_id"], rng)
    print(f"\nevery player-game the board would price, weeks {int(scored_weeks['week'].min())}-{last_week}, with or without a kept price "
          f"({len(scored_weeks):,} in {scored_weeks['game_id'].nunique()} games):")
    print(f"  log loss: formula in force {loss(scored_weeks['p_formula'], scored_weeks['scored']).mean():.4f}, refit "
          f"{loss(scored_weeks['p_refit'], scored_weeks['scored']).mean():.4f}; refit minus in force {refit_gain[0]:+.4f} "
          f"(95% {refit_gain[1]:+.4f} to {refit_gain[2]:+.4f}; below 0 is better)")
    refit_wins = refit_gain[2] < 0
    print("  " + ("the refit is clearly better: model.TD_SHARE should take the \"next\" row" if refit_wins
                  else "the refit is not clearly better than the formula in force, so the formula stays"))

    prices = closing_prices(t, season)
    if prices.empty:
        print("\nNo anytime TD prices are kept for a finished game, so the book cannot be compared yet.")
        return 0
    everyone = priced_table(season, prices)
    everyone = everyone[everyone["p_refit"].notna()]
    priced = everyone[gated(everyone)].reset_index(drop=True)
    sources = ", ".join(f"{count} {name}" for name, count in priced.groupby("source")["game_id"].nunique().items())
    print(f"\n2. the book: {len(priced):,} priced player-games the board would price, in {priced['game_id'].nunique()} games "
          f"(games by source: {sources}); weeks {int(priced['week'].min())}-{int(priced['week'].max())}")
    print("\nremoving the vig from a Yes-only list, three ways (what the book's price said against what happened):")
    print("| Method | Log loss | " + " | ".join(f"{b}: said / scored" for b in model.TD_BUCKETS) + " |")
    print("|---|---|---|---|---|")
    full = priced[priced["source"] != "logged"]
    for method in DEVIG_METHODS:
        cells = []
        for bucket in model.TD_BUCKETS:
            part = full[full["bucket"] == bucket]
            cells.append(f"{part[f'fair_{method}'].mean():.1%} / {part['scored'].mean():.1%} (n={len(part)})" if len(part) else "-")
        mark = " (in use)" if method == model.TD_DEVIG else ""
        print(f"| {method}{mark} | {loss(full[f'fair_{method}'], full['scored']).mean():.4f} | " + " | ".join(cells) + " |")
    current = loss(full[f"fair_{model.TD_DEVIG}"], full["scored"])
    better = []
    for method in DEVIG_METHODS:
        if method == model.TD_DEVIG:
            continue
        mean, low, high = interval(loss(full[f"fair_{method}"], full["scored"]) - current, full["game_id"], rng)
        print(f"  {method} minus {model.TD_DEVIG}: {mean:+.4f} (95% {low:+.4f} to {high:+.4f})")
        if high < 0:
            better.append((mean, method))
    devig = min(better)[1] if better else model.TD_DEVIG
    print("  " + (f"{devig} is clearly better than {model.TD_DEVIG}" if better else f"no method is clearly better than {model.TD_DEVIG}, so it stays"))
    priced["book"], priced["best"] = priced[f"fair_{model.TD_DEVIG}"], priced[f"best_{model.TD_DEVIG}"]

    print(f"\n3. log loss by the book's price (weeks {int(priced['week'].min())}-{int(priced['week'].max())}; lower is better)")
    counts = " | ".join(f"{b} (n={int((priced['bucket'] == b).sum())})" for b in model.TD_BUCKETS)
    print(f"| | All (n={len(priced)}) | {counts} |")
    print("|---|---|---|---|---|")
    for weight in WEIGHTS[:-1]:
        label = "Formula in force, no blend" if weight == 0 else f"Formula in force, {weight:.0%} of the way to the book"
        print(f"| {label}{' (priced this way now)' if weight == model.TD_ANCHOR else ''} | {bucket_cells(priced, blended(priced['p_formula'], priced['book'], weight))} |")
    print(f"| Walk-forward refit, no blend | {bucket_cells(priced, priced['p_refit'])} |")
    print(f"| Walk-forward refit, {model.TD_ANCHOR:.0%} of the way to the book | {bucket_cells(priced, blended(priced['p_refit'], priced['book'], model.TD_ANCHOR))} |")
    print(f"| The book alone | {bucket_cells(priced, priced['book'])} |")
    found = weight_intervals(priced, "p_formula", model.TD_ANCHOR, rng)
    anchor, why = decide_weight(found, model.TD_ANCHOR)
    print(f"\nthe blend, against the weight in force ({model.TD_ANCHOR:g}); log loss difference with its 95% interval, below 0 is better:")
    print("  formula in force:    " + "   ".join(f"{w:g}: {m:+.4f} ({lo:+.4f} to {hi:+.4f})" for w, (m, lo, hi) in found.items()))
    check = weight_intervals(priced, "p_refit", model.TD_ANCHOR, rng)
    print("  walk-forward refit:  " + "   ".join(f"{w:g}: {m:+.4f} ({lo:+.4f} to {hi:+.4f})" for w, (m, lo, hi) in check.items()))
    print(f"  decision: {why}.")
    # its own draws, so every line above and below prints what it did before this table was added
    print("\nthe blend, weight by weight (the formula in force; log loss difference with its 95% interval, below 0 is better):")
    print("\n".join(weight_table(weight_rows(priced, "p_formula", model.TD_ANCHOR, anchor, found, np.random.default_rng(8)), model.TD_ANCHOR, anchor)))

    priced["p_before"], priced["p_now"] = priced["p_formula"], blended(priced["p_formula"], priced["book"], model.TD_ANCHOR)
    print(f"\n4. calibration by the book's price, before (the formula, no blend) and now ({model.TD_ANCHOR:.0%} of the way to the book)")
    print("| Price | n | Book said | Before | Walk-forward refit alone | Now | Scored |")
    print("|---|---|---|---|---|---|---|")
    for bucket, part in [(b, priced[priced["bucket"] == b]) for b in model.TD_BUCKETS] + [("All", priced)]:
        if len(part):
            print(f"| {bucket} | {len(part)} | {part['book'].mean():.1%} | {part['p_before'].mean():.1%} | {part['p_refit'].mean():.1%} | "
                  f"{part['p_now'].mean():.1%} | {part['scored'].mean():.1%} |")
    bench = everyone[~gated(everyone)]
    print("  for the record, priced players under 35% of snaps, whom the board never prices: " + "; ".join(
        f"{bucket}: n={len(part)}, book {part[f'fair_{model.TD_DEVIG}'].mean():.1%}, formula {part['p_formula'].mean():.1%}, scored {part['scored'].mean():.1%}"
        for bucket, part in ((b, bench[bench["bucket"] == b]) for b in model.TD_BUCKETS) if len(part)))

    print("\n5. the model as priced now against the book, by price bucket (log loss; model minus book, below 0 is better)")
    print("| Price | n | Model as priced | Book | Model minus book (95% interval) | With the vig removed the other ways | In model.py | Verdict |")
    print("|---|---|---|---|---|---|---|---|")
    open_after = set()
    for bucket in model.TD_BUCKETS:
        part = priced[priced["bucket"] == bucket]
        if part.empty:
            if bucket in model.TD_OPEN:
                open_after.add(bucket)
            continue
        by_method = {}
        for method in DEVIG_METHODS:  # the same formula blended toward, and scored against, the book de-vigged this way
            now = blended(part["p_formula"], part[f"fair_{method}"], model.TD_ANCHOR)
            by_method[method] = interval(loss(now, part["scored"]) - loss(part[f"fair_{method}"], part["scored"]), part["game_id"], rng)
        is_open, verdict = bucket_verdict(bucket in model.TD_OPEN, len(part), by_method, model.TD_DEVIG)
        if is_open:
            open_after.add(bucket)
        mean, low, high = by_method[model.TD_DEVIG]
        others = ", ".join(f"{m} {by_method[m][0]:+.4f}" for m in DEVIG_METHODS if m != model.TD_DEVIG)
        print(f"| {bucket} | {len(part)} | {loss(part['p_now'], part['scored']).mean():.4f} | {loss(part['book'], part['scored']).mean():.4f} | "
              f"{mean:+.4f} ({low:+.4f} to {high:+.4f}) | {others} | {'open' if bucket in model.TD_OPEN else 'closed'} | {verdict} |")
    mean, low, high = interval(loss(priced["p_now"], priced["scored"]) - loss(priced["book"], priced["scored"]), priced["game_id"], rng)
    print(f"| All | {len(priced)} | {loss(priced['p_now'], priced['scored']).mean():.4f} | {loss(priced['book'], priced['scored']).mean():.4f} | "
          f"{mean:+.4f} ({low:+.4f} to {high:+.4f}) | | | |")

    print("\n6. the touchdowns the board's rule would have made legs of (5% up to 20% over the book at his longest price), flat 1 unit each")
    print("| Price | Before: legs | model said | book said | scored | return | Now: legs | model said | book said | scored | return |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    before, now = legs(priced, priced["p_before"], "best"), legs(priced, priced["p_now"], "best")
    for bucket in model.TD_BUCKETS + ("All",):
        cells = []
        for table in (before, now):
            part = table if bucket == "All" else table[table["bucket"] == bucket]
            cells.append(f"{len(part)} | {part['said'].mean():.0%} | {part['best'].mean():.0%} | {part['scored'].mean():.0%} | {part['profit'].mean():+.0%}"
                         if len(part) else "0 | - | - | - | -")
        print(f"| {bucket} | " + " | ".join(cells) + " |")
    if len(now):
        mean, low, high = interval(now["profit"], now["game_id"], rng)
        print(f"  the return on the legs as priced now, all buckets: {mean:+.0%} (95% {low:+.0%} to {high:+.0%}) on {len(now)} legs")

    def state(same: bool) -> str:
        return "the same" if same else "CHANGE IT"

    print("\nwhat model.py should hold after this run:")
    share = fits[last_week + 1]["share"] if refit_wins and last_week + 1 in fits else model.TD_SHARE
    print(f"  TD_SHARE   ({share[0]:.3f}, {share[1]:.2f}, {share[2]:.2f})   model.py has {model.TD_SHARE}: "
          + state(all(abs(a - b) < 0.006 for a, b in zip(share, model.TD_SHARE))))
    print(f"  TD_ANCHOR  {anchor:g}   model.py has {model.TD_ANCHOR:g}: {state(abs(anchor - model.TD_ANCHOR) < 1e-9)}")
    print(f"  TD_DEVIG   {devig}   model.py has {model.TD_DEVIG}: {state(devig == model.TD_DEVIG)}")
    print(f"  TD_OPEN    {sorted(open_after) or 'no bucket'}   model.py has {sorted(model.TD_OPEN) or 'no bucket'}: {state(open_after == set(model.TD_OPEN))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
