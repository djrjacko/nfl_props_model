"""Monthly recalibration: refit the model's probabilities on graded results, market by market. Never automatic.

    python src/recalibrate.py           # print what a refit would change; changes nothing
    python src/recalibrate.py --apply   # after reading that: write the refits marked "would apply" to config.json
    python src/recalibrate.py --markets receptions "receiving yards"   # only these markets, for the look and for --apply

The refit. For each market, two numbers map the model's P(over) (P(yes) for anytime TD) to how often the over
really hit:

    new P = 1 / (1 + exp(-(a + b * logit(P))))

a = 0 and b = 1 change nothing. b below 1 pulls every leg toward 50% (the model is too sure of itself); a below 0
moves every leg toward the under. The curve is fitted on the official record (each game's last board before
kickoff, from logs/graded.csv), on legs that won or lost: a push or a void says nothing about the side. A market
needs at least 100 of those; one with fewer keeps the model as it is.

Each fit is also checked out of sample: the legs are cut into five blocks by kickoff, each block is predicted by a
fit made without it, and a refit is marked "would apply" only if that beats what is priced now (lower log loss)
and b is above 0 (at or below 0 the model's order itself is wrong, which needs a look rather than a refit). The
report gives the gain with a 95% interval from resampling whole games, and says when it is inside the noise.

A refit is fitted on legs, which all had an edge of 5% up to 20%. It also reprices the bets that are benched today
as too large to trust (20% or more), and a strong pull toward 50% brings some of those back as legs. The report
counts them and gives their record, because the fit never saw them.

--apply writes config.json's "recalibration", one line per market. The next board run prices with it (model.py,
recalibrated()), the board's footer names the refitted markets, and every run records the refits it priced with in
logs/slate_log.csv. The next refit undoes those first, so it always starts from the model's own probabilities
instead of refitting a refit. Commit and push config.json for the GitHub runs to use it; to undo a refit, delete its
line from config.json.

The rules as written (literal_prob) are never refitted: they stay the unchanged comparison.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

import model
from common import CONFIG_FILE, ROOT, az, utc_now

GRADED_FILE = ROOT / "logs" / "graded.csv"
SLATE_LOG = ROOT / "logs" / "slate_log.csv"
MIN_LEGS = 100
FOLDS = 5
RESAMPLES = 2000
RIDGE = 1.0  # a pull toward a = 0, b = 1 worth about one leg, so a lopsided sample cannot run away with the fit
SHOW = {"player_anytime_td": (0.15, 0.20, 0.25, 0.30, 0.35, 0.40)}
SHOW_OTHERS = (0.30, 0.40, 0.50, 0.60, 0.70)


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def parse_fits(text) -> dict[str, tuple[float, float]]:
    """The refits a run priced with, as the slate log records them (model.recalibration_text)."""
    fits = {}
    for part in ("" if text is None or pd.isna(text) else str(text)).split(";"):
        if "=" in part:
            market, numbers = part.strip().split("=", 1)
            a, b = numbers.split("/")
            fits[market] = (float(a), float(b))
    return fits


def legs_to_fit(graded: pd.DataFrame, slates: pd.DataFrame) -> pd.DataFrame:
    """The official legs that won or lost, oldest kickoff first, with p_model (the model's own P(over or yes),
    any refit the run priced with undone) and over_hit (1 if the over or the touchdown happened)."""
    final = graded["on_final_board"].astype(str) == "True"
    legs = graded[final & (graded["kind"] == "leg") & graded["result"].isin(["win", "loss"])].copy()
    if legs.empty:
        return legs.assign(p_model=pd.Series(dtype=float), over_hit=pd.Series(dtype=float))
    under = (legs["side"] == "under").to_numpy()
    side_p = legs["model_prob"].astype(float).to_numpy()
    priced = np.where(under, 1.0 - side_p, side_p)  # P(over or yes) as the board priced it
    legs["over_hit"] = np.where(under, legs["result"] == "loss", legs["result"] == "win").astype(float)
    used = {}
    if "recalibration" in slates:
        used = {run: parse_fits(text) for run, text in slates.drop_duplicates("run_utc").set_index("run_utc")["recalibration"].items()}
    own = []
    for p, run, market in zip(priced, legs["run_utc"], legs["market_key"]):
        fit = used.get(run, {}).get(market)
        own.append(float(p) if fit is None else float(sigmoid((logit(p) - fit[0]) / fit[1])))
    legs["p_model"] = own
    return legs.sort_values("kickoff_utc", kind="stable").reset_index(drop=True)


def fit(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """a and b of P(over) = sigmoid(a + b * x), by Newton's method on the log likelihood."""
    a, b = 0.0, 1.0
    for _ in range(100):
        p = sigmoid(a + b * x)
        w = p * (1.0 - p)
        grad = np.array([np.sum(y - p) - RIDGE * a, np.sum((y - p) * x) - RIDGE * (b - 1.0)])
        hess = np.array([[np.sum(w) + RIDGE, np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x) + RIDGE]])
        step = np.linalg.solve(hess, grad)
        a, b = a + step[0], b + step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(a), float(b)


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def out_of_sample(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each leg's P(over) from a fit made without its block of kickoffs (the legs come oldest first)."""
    p = np.empty(len(x))
    for block in np.array_split(np.arange(len(x)), FOLDS):
        rest = np.setdiff1d(np.arange(len(x)), block)
        a, b = fit(x[rest], y[rest])
        p[block] = sigmoid(a + b * x[block])
    return p


def losses(p, y) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def interval(difference: np.ndarray, games, seed: int = 7) -> tuple[float, float, float]:
    """(mean, 2.5th and 97.5th percentiles) of a per-leg difference, resampling whole games: legs from one game win
    and lose together, so they are not separate pieces of evidence."""
    codes, names = pd.factorize(np.asarray(games))
    sums, counts = np.bincount(codes, weights=difference), np.bincount(codes)
    picks = np.random.default_rng(seed).integers(0, len(names), size=(RESAMPLES, len(names)))
    draws = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return float(np.mean(difference)), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def record_of(rows: pd.DataFrame) -> str:
    wins, losses_ = int((rows["result"] == "win").sum()), int((rows["result"] == "loss").sum())
    return f"{wins}-{losses_}, {rows['profit'].astype(float).sum():+.2f}u"


def benched(graded: pd.DataFrame) -> pd.DataFrame:
    """The official record's bets that were benched as too large to trust and then won or lost, with p_over: the
    chance of the over (or the touchdown) they were priced at."""
    if graded.empty or "skip_kind" not in graded:
        return pd.DataFrame(columns=["market_key", "side", "implied_prob", "result", "profit", "p_over"])
    final = graded["on_final_board"].astype(str) == "True"
    rows = graded[final & (graded["kind"] == "skip") & (graded["skip_kind"] == "not trusted") & graded["result"].isin(["win", "loss"])].copy()
    side_p = rows["model_prob"].astype(float)
    rows["p_over"] = np.where(rows["side"] == "under", 1.0 - side_p, side_p)
    return rows


def which_markets(asked: list[str] | None) -> list[str] | None:
    """Market keys for the names given on the command line: a key ("player_receptions") or the board's label
    ("receptions", "receiving yards"), in any case. None means every market."""
    if not asked:
        return None
    by_name = {**{key.lower(): key for key in model.MARKETS}, **{spec["label"].lower(): key for key, spec in model.MARKETS.items()}}
    unknown = [name for name in asked if name.lower() not in by_name]
    if unknown:
        raise SystemExit(f"unknown market: {', '.join(unknown)}. Use one of: {', '.join(spec['label'] for spec in model.MARKETS.values())}")
    return [by_name[name.lower()] for name in asked]


def propose(legs: pd.DataFrame, in_force: dict[str, tuple[float, float]], only: list[str] | None = None,
            skipped: pd.DataFrame | None = None) -> list[dict]:
    """One proposal per market (or per market in `only`): enough legs or not, the fit, how well it predicts, and
    what it would change. `skipped` is benched(): the bets too large to trust, to count the ones a fit brings back."""
    out = []
    for market, spec in model.MARKETS.items():
        if only is not None and market not in only:
            continue
        mine = legs[legs["market_key"] == market]
        item = {"market": market, "label": spec["label"], "n": len(mine), "in_force": in_force.get(market), "apply": False}
        out.append(item)
        if len(mine) < MIN_LEGS:
            continue
        x, y = logit(mine["p_model"]), mine["over_hit"].to_numpy()
        a, b = fit(x, y)
        now = mine["p_model"].to_numpy() if item["in_force"] is None else sigmoid(item["in_force"][0] + item["in_force"][1] * x)
        new = sigmoid(a + b * x)
        side_new = np.where(mine["side"] == "under", 1.0 - new, new)
        keeps = (side_new - mine["implied_prob"].astype(float).to_numpy()) >= model.MIN_EDGE
        held_out = out_of_sample(x, y)
        games = mine["game_id"] if "game_id" in mine else np.arange(len(mine))
        item.update(a=a, b=b, through=str(mine["kickoff_utc"].max())[:10], loss_model=log_loss(mine["p_model"], y),
                    loss_now=log_loss(now, y), loss_fit=log_loss(new, y), loss_held_out=log_loss(held_out, y),
                    gain=interval(losses(held_out, y) - losses(now, y), games),
                    kept=record_of(mine[keeps]), n_kept=int(keeps.sum()), dropped=record_of(mine[~keeps]), n_dropped=int((~keeps).sum()))
        # the bets benched today as too large to trust: the fit never saw them, and a strong pull toward 50% makes legs of some
        back = skipped[skipped["market_key"] == market] if skipped is not None and len(skipped) else None
        if back is not None and len(back):
            over = sigmoid(a + b * logit(back["p_over"]))
            edge = np.where(back["side"] == "under", 1.0 - over, over) - back["implied_prob"].astype(float).to_numpy()
            returns = (edge >= model.MIN_EDGE) & (edge < model.BIG_EDGE)
            item.update(n_benched=len(back), n_back=int(returns.sum()), back=record_of(back[returns]))
        # b at or below 0 says a higher model probability hits less often: the model's order is wrong, which a
        # refit would only paper over
        item["backwards"] = b <= 0
        item["apply"] = item["loss_held_out"] < item["loss_now"] and not item["backwards"]
    return out


def report(proposals: list[dict]) -> str:
    lines = [f"Refit on graded results: the official record, legs that won or lost, at least {MIN_LEGS} per market.", ""]
    for item in proposals:
        now = "" if item["in_force"] is None else f" A refit is in force now: a = {item['in_force'][0]:.3f}, b = {item['in_force'][1]:.3f}."
        if "a" not in item:
            lines.append(f"{item['label']}: {item['n']} graded legs, needs {MIN_LEGS - item['n']} more.{now or ' Priced as it is.'}")
            continue
        side = "P(yes)" if item["market"] == "player_anytime_td" else "P(over)"
        moves = " | ".join(f"{p:.0%} -> {float(sigmoid(item['a'] + item['b'] * logit(p))):.0%}" for p in SHOW.get(item["market"], SHOW_OTHERS))
        lines += [f"{item['label']}: {item['n']} graded legs through {item['through']}.{now}",
                  f"  fit: a = {item['a']:.3f}, b = {item['b']:.3f}",
                  f"  {side}: {moves}",
                  f"  log loss (lower is better): model {item['loss_model']:.4f}"
                  + ("" if item["in_force"] is None else f", priced now {item['loss_now']:.4f}")
                  + f", refit {item['loss_fit']:.4f} on these legs, {item['loss_held_out']:.4f} out of sample",
                  f"  out of sample against what is priced now: {item['gain'][0]:+.4f} (95% interval {item['gain'][1]:+.4f} to "
                  f"{item['gain'][2]:+.4f}; below 0 is better)" + ("" if item["gain"][2] < 0 or item["gain"][1] > 0 else ", inside the noise"),
                  f"  on these legs: {item['n_kept']} keep a {model.MIN_EDGE:.0%} edge ({item['kept']}), "
                  f"{item['n_dropped']} would not have been listed ({item['dropped']})"]
        if item.get("n_benched"):
            lines.append(f"  of the {item['n_benched']} bets benched as too large to trust, {item['n_back']} would come back as legs"
                         + (f" ({item['back']}); the fit never saw them" if item["n_back"] else ""))
        lines += ["  -> would apply: it predicts better out of sample than what is priced now"
                  + ("" if item["gain"][2] < 0 else ", though by less than the noise") if item["apply"]
                  else "  -> would not apply: b is at or below 0, so the model's order is backwards here; that needs a look at the model, not a refit"
                  if item["backwards"] else "  -> would not apply: it does not predict better out of sample than what is priced now"]
    return "\n".join(lines)


def config_text(config: dict) -> str:
    """config.json in its own layout: one line per boost, per schedule setting and per refit."""
    def one(value) -> str:
        return json.dumps(value, separators=(", ", ": "))
    parts = []
    for key, value in config.items():
        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            parts.append(f'  "{key}": [\n' + ",\n".join(f"    {one(item)}" for item in value) + "\n  ]")
        elif isinstance(value, dict) and value:
            parts.append(f'  "{key}": {{\n' + ",\n".join(f'    "{k}": {one(v)}' for k, v in value.items()) + "\n  }")
        else:
            parts.append(f'  "{key}": {one(value)}')
    return "{\n" + ",\n".join(parts) + "\n}\n"


def apply(proposals: list[dict]) -> list[str]:
    """Write the refits marked "would apply" into config.json; return the markets written."""
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    fits = dict(config.get("recalibration", {}))
    written = []
    for item in proposals:
        if item["apply"]:
            fits[item["market"]] = {"a": round(item["a"], 4), "b": round(item["b"], 4), "legs": item["n"],
                                    "through": item["through"], "approved": az(utc_now())}
            written.append(item["label"])
    if written:
        config["recalibration"] = fits
        CONFIG_FILE.write_text(config_text(config), encoding="utf-8", newline="\n")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Propose (or with --apply, write) a refit of the model on graded results.")
    parser.add_argument("--apply", action="store_true", help='write the refits marked "would apply" to config.json')
    parser.add_argument("--markets", nargs="+", metavar="MARKET", help='only these markets, by label or key, e.g. receptions "receiving yards"')
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if not GRADED_FILE.exists():
        print("No graded legs yet: logs/graded.csv is written by the nightly board run (src/grade.py).")
        return 0
    graded = pd.read_csv(GRADED_FILE, dtype={"player_id": str, "game_id": str})
    slates = pd.read_csv(SLATE_LOG, dtype={"game_id": str, "recalibration": str}) if SLATE_LOG.exists() else pd.DataFrame()
    config = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    in_force = {market: (float(f["a"]), float(f["b"])) for market, f in config.get("recalibration", {}).items()}
    proposals = propose(legs_to_fit(graded, slates), in_force, which_markets(args.markets), benched(graded))
    print(report(proposals))
    print()
    if not args.apply:
        print("Nothing was changed. To write the refits marked \"would apply\" into config.json: python src/recalibrate.py --apply")
        return 0
    written = apply(proposals)
    print(f"Wrote the refit for {', '.join(written)} into config.json. Commit and push config.json for the board runs to use it."
          if written else "Nothing to apply: no market has a refit that would apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
