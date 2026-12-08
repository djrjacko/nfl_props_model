"""Take a set of graded legs apart: why did they win or lose? It reads the record and changes nothing.

    python src/autopsy.py                                         # the legs on hold: A tier receptions unders
    python src/autopsy.py --market receptions                     # every receptions leg, both sides and tiers
    python src/autopsy.py --market "receiving yards" --side over --tier B
    python src/autopsy.py --list                                  # also print every leg

The legs are the official record's (logs/graded.csv: each game's last board before kickoff), with the model's number
from logs/picks_log.csv. For the ones asked for it prints:

  1. the record split by flag; by how far the model's number was on the bet's side of the line; for attempts and
     receptions, by how far it was from what the book's line stood for (model.market_mean()); by game script, which
     is the share of his team's plays run while behind; by result and spread; and by position, price, edge and game
  2. where the miss came from: the volume the model projected against what happened, for the player (targets or
     carries), for his team, and his share of it
  3. the book against the model on the same legs: whose number was closer to what happened
  4. the model's team volume, on every team-game from week 5 on, each projected from earlier games only: how well
     the projected plays, run rate and targets track what the team then did, against simply using the league's
     average so far (plus the model's own 0.3 points of run rate per point of spread)

A leg's flags are the ones it had at the last run before kickoff. Wins and losses leave pushes and voids out.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import fetch_nflverse as nfl
import grade
import model
from common import ROOT

PICKS_LOG = ROOT / "logs" / "picks_log.csv"
# the volume each market rests on: (the player's, in nflverse's stats; the team's, in the model's team-games; the model's raw projection)
VOLUME = {"player_receptions": ("targets", "targets", "targets"), "player_reception_yds": ("targets", "targets", "targets"),
          "player_rush_attempts": ("carries", "rush_att", "rush_att"), "player_rush_yds": ("carries", "rush_att", "rush_att")}
TRAILING_MOST, AHEAD_MOST = 0.5, 0.2
SCRIPTS = ("trailing most of the game", "in between", "ahead or level nearly throughout")
TOWARD = ("on the wrong side of the line", "0 to 0.5 on its side", "0.5 to 1 on its side", "1 or more on its side", "0 to 10% on its side",
          "10 to 20% on its side", "20% or more on its side")
PAST_BOOK = ("within 0.3 of the book", "0.3 to 0.6 past the book", "0.6 to 0.9 past the book", "0.9 or more past the book")
EDGES = ("5 to 8%", "8 to 12%", "12 to 16%", "16 to 20%")


def official_legs(market: str | None = None, side: str | None = None, tier: str | None = None) -> pd.DataFrame:
    """The official record's decided legs, with "projection": the model's number at that last run."""
    graded = pd.read_csv(grade.GRADED_FILE, dtype={"player_id": str, "game_id": str})
    legs = graded[(graded["kind"] == "leg") & (graded["on_final_board"].astype(str) == "True") & graded["result"].isin(["win", "loss"])]
    for column, wanted in (("market_key", market), ("side", side), ("tier", tier)):
        if wanted:
            legs = legs[legs[column] == wanted]
    picks = pd.read_csv(PICKS_LOG, dtype={"player_id": str, "game_id": str})[["run_utc", "game_id", "player_id", "market", "side", "projection"]]
    picks["market"] = picks["market"].str.replace(" (alt line)", "", regex=False)
    legs = legs.merge(picks.drop_duplicates(["run_utc", "game_id", "player_id", "market", "side"]), on=["run_utc", "game_id", "player_id", "market", "side"], how="left")
    return legs.reset_index(drop=True)


def flag_key(flags) -> str:
    """A leg's flags reduced to their kinds, so "books differ: DK 2.5, FD 3.5" and "books differ: DK 4.5, FD 5.5" fall together."""
    if not grade.split_flags(flags):
        return "no flag"
    kinds = set()
    for flag in grade.split_flags(flags):
        head = flag.split(":")[0].split("(")[0].strip()
        kinds.add("QB questionable" if head.startswith("QB ") and "questionable" in flag else "snap share moved" if head.startswith("snap share moved")
                  else "missed games" if head.startswith("did not play") else "thin history" if head.startswith("only ") else head)
    return "; ".join(sorted(kinds))


def toward(side: str, line: float, number: float) -> float:
    """How far the model's number was on the bet's side of the line: positive when an under's number is below it."""
    return (line - number) if side == "under" else (number - line)


def toward_bucket(market: str, value: float, line: float) -> str:
    """The bucket for toward(): in catches or carries for the count markets, in tenths of the line for yards."""
    if pd.isna(value):
        return "not known"
    if value < 0:
        return TOWARD[0]
    if market in model.VOLUME_MARKETS.values():
        return TOWARD[1] if value < 0.5 else TOWARD[2] if value < 1 else TOWARD[3]
    share = value / line if line else 0.0
    return TOWARD[4] if share < 0.1 else TOWARD[5] if share < 0.2 else TOWARD[6]


def book_bucket(gap: float) -> str:
    """The bucket for how far the model's catches or carries were from what the book's line stood for, toward the bet."""
    if pd.isna(gap):
        return "not known"
    return PAST_BOOK[0] if gap < 0.3 else PAST_BOOK[1] if gap < 0.6 else PAST_BOOK[2] if gap < 0.9 else PAST_BOOK[3]


def script_of(trailing: float) -> str:
    if pd.isna(trailing):
        return "not known"
    return SCRIPTS[0] if trailing > TRAILING_MOST else SCRIPTS[2] if trailing < AHEAD_MOST else SCRIPTS[1]


def enrich(t: model.Tables, legs: pd.DataFrame, plays: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Each leg with what the model projected (recomputed from the games before kickoff), what the book's line stood
    for, what happened, and the game script. `plays` is nflverse's play-by-play and `stats` its player stats."""
    games, team_games = t.games.set_index("game_id"), t.team_games.set_index(["game_id", "team"])
    stats = stats.set_index(["game_id", "player_id"])
    rows = []
    for leg in legs.itertuples():
        game = games.loc[leg.game_id]
        home = leg.team == game["home_team"]
        fav = float(game["spread_line"]) * (1 if home else -1)
        proj = model.project_player(t, leg.player_id, leg.team, game["away_team"] if home else game["home_team"], game["kick"], fav, float(game["total_line"]))
        mine, raw = VOLUME.get(leg.market_key, (None, None, None))[0], VOLUME.get(leg.market_key, (None, None, None))[2]
        team_col = VOLUME.get(leg.market_key, (None, None, None))[1]
        offense = plays[(plays["game_id"] == leg.game_id) & (plays["posteam"] == leg.team)]
        stat = stats.loc[(leg.game_id, leg.player_id)] if (leg.game_id, leg.player_id) in stats.index else None
        actual_team = team_games.loc[(leg.game_id, leg.team)] if (leg.game_id, leg.team) in team_games.index else None
        team_proj = None if proj is None or team_col is None else proj["team_proj"]["runs" if team_col == "rush_att" else "targets"]
        stat_key = model.MARKETS[leg.market_key]["stat"]
        book = (model.market_mean(stat_key, leg.line, (1 - leg.implied_prob) if leg.side == "under" else leg.implied_prob)
                if leg.market_key in model.VOLUME_MARKETS.values() else np.nan)
        rows.append({
            "toward": toward(leg.side, leg.line, leg.projection) if leg.line is not None and not pd.isna(leg.line) else np.nan,
            "book_number": book, "past_book": toward(leg.side, book, leg.projection) if not pd.isna(book) else np.nan,
            "favoured_by": fav, "team_margin": float((game["home_score"] - game["away_score"]) * (1 if home else -1)),
            "trailing": float((offense["score_differential"] < 0).mean()) if len(offense) else np.nan,
            "volume_proj": None if proj is None or raw is None else proj["raw"][raw],
            "volume_actual": None if stat is None or mine is None else float(stat[mine]),
            "team_proj": team_proj, "team_actual": None if actual_team is None or team_col is None else float(actual_team[team_col]),
            "share_proj": None if proj is None or team_col is None else proj["carry_share" if team_col == "rush_att" else "target_share"]})
    out = pd.concat([legs.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    out["won"] = (out["result"] == "win").astype(float)
    out["share_actual"] = out["volume_actual"] / out["team_actual"]
    return out


def split(legs: pd.DataFrame, labels, order: tuple[str, ...] = ()) -> list[dict]:
    """The record for each label: legs, wins, losses, what the model said, how often they hit, units."""
    out = []
    for label, part in legs.groupby(pd.Series(list(labels), index=legs.index), sort=True):
        out.append({"label": str(label), "n": len(part), "wins": int(part["won"].sum()), "losses": int(len(part) - part["won"].sum()),
                    "said": float(part["model_prob"].mean()), "hit": float(part["won"].mean()), "units": float(part["profit"].sum()),
                    "number": float(part["projection"].mean()), "line": float(part["line"].mean()), "actual": float(part["actual"].mean())})
    place = {label: index for index, label in enumerate(order)}
    return sorted(out, key=lambda row: (place.get(row["label"], len(place)), row["label"]))


def team_volume(t: model.Tables, first_week: int = 5) -> pd.DataFrame:
    """Every team-game from `first_week` on: the plays, run rate, runs and targets the model projected from the
    team's own earlier games (p_), what the team did (a_), the league's averages over the games before it (l_), and
    the league's with the spread applied, which is what the team volume fix would use (s_)."""
    team_games = t.team_games.sort_values("kick", kind="stable")
    rows = []
    for game in team_games[team_games["week"] >= first_week].itertuples():
        proj = model.project_team(t, game.team, game.kick, game.fav)
        before = team_games[team_games["kick"] < game.kick]
        if proj is None or pd.isna(game.fav) or before.empty:
            continue
        league = proj.get("league") or {}
        rows.append({"game_id": game.game_id, "team": game.team, "fav": float(np.clip(game.fav, -model.SCRIPT_CAP, model.SCRIPT_CAP)),
                     "p_plays": proj["plays"], "p_rate": proj["run_rate"], "p_runs": proj["runs"], "p_targets": proj["targets"],
                     "a_plays": float(game.plays), "a_rate": float(game.rush_att / game.plays), "a_runs": float(game.rush_att), "a_targets": float(game.targets),
                     "l_plays": float(before["plays"].mean()), "l_rate": float(before["rush_att"].sum() / before["plays"].sum()),
                     "l_runs": float(before["rush_att"].mean()), "l_targets": float(before["targets"].mean()),
                     "s_plays": league.get("plays", np.nan), "s_rate": league.get("run_rate", np.nan), "s_runs": league.get("runs", np.nan),
                     "s_targets": league.get("targets", np.nan)})
    return pd.DataFrame(rows)


def volume_report(teams: pd.DataFrame) -> list[str]:
    """The lines of part 4: how the model's team volume tracks what happened, against the league's average so far."""
    lines = [f"every team-game from week 5 ({len(teams)}), each projected from earlier games only:",
             f"  {'':<10}{'tracks what happened':>22}{'model, mean error':>20}{'league so far':>16}{'league + spread':>18}"]
    for label, name in (("plays", "plays"), ("run rate", "rate"), ("runs", "runs"), ("targets", "targets")):
        error = lambda guess: float((guess - teams[f"a_{name}"]).abs().mean())  # noqa: E731
        digits = 4 if name == "rate" else 2
        lines.append(f"  {label:<10}{teams[f'p_{name}'].corr(teams[f'a_{name}']):>+22.2f}{error(teams[f'p_{name}']):>20.{digits}f}"
                     f"{error(teams[f'l_{name}']):>16.{digits}f}{error(teams[f's_{name}']):>18.{digits}f}")
    lines.append("  (tracks what happened: correlation between the projection and the result; 1 is perfect, 0 is none.")
    lines.append("   league + spread is what the team volume fix would use: the league's average with the run rate moved for the spread)")
    fifths = pd.qcut(teams["p_targets"] - teams["l_targets"], 5, duplicates="drop")
    lines.append("  by how far the model's team targets were from the league's average:")
    for _, part in teams.groupby(fifths, observed=True):
        lines.append(f"    model {(part['p_targets'] - part['l_targets']).mean():+5.1f} targets from the league: projected {part['p_targets'].mean():.1f}, "
                     f"happened {part['a_targets'].mean():.1f} ({len(part)} team-games)")
    return lines


def print_split(title: str, rows: list[dict]) -> None:
    print(f"\n{title}")
    print(f"  {'':<36}{'legs':>5}{'W-L':>8}{'model said':>12}{'hit':>6}{'units':>9}{'model':>8}{'line':>7}{'actual':>8}")
    for row in rows:
        print(f"  {row['label'][:35]:<36}{row['n']:>5}{str(row['wins']) + '-' + str(row['losses']):>8}{row['said']:>12.0%}{row['hit']:>6.0%}"
              f"{row['units']:>+9.2f}{row['number']:>8.2f}{row['line']:>7.2f}{row['actual']:>8.2f}")


def main(argv: list[str] | None = None) -> int:
    labels = {spec["label"]: key for key, spec in model.MARKETS.items()}
    parser = argparse.ArgumentParser(description="Take a set of graded legs apart. Reads the record; changes nothing.")
    parser.add_argument("--market", default="receptions", choices=sorted(labels), help="the board's name for the market (default: receptions)")
    parser.add_argument("--side", choices=("over", "under", "yes"), help="default: under for receptions, every side otherwise")
    parser.add_argument("--tier", choices=("A", "B"), help="default: A for receptions unders, both otherwise")
    parser.add_argument("--list", action="store_true", help="also print every leg")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    given = argv if argv is not None else sys.argv[1:]
    if not any(flag in given for flag in ("--market", "--side", "--tier")):
        args.side, args.tier = "under", "A"  # with nothing asked for: the legs on hold
    market = labels[args.market]
    legs = official_legs(market, args.side, args.tier)
    what = f"{'A tier ' if args.tier == 'A' else 'B tier ' if args.tier == 'B' else ''}{args.market}{' ' + args.side + 's' if args.side in ('over', 'under') else ''}"
    if legs.empty:
        print(f"No graded legs: {what}.")
        return 0
    t = model.load_tables()
    plays = nfl.load("pbp", ["game_id", "season", "posteam", "score_differential", "rush_attempt", "pass_attempt", "two_point_attempt"])
    plays = plays[(plays["season"] == t.season) & plays["posteam"].notna() & ((plays["rush_attempt"] == 1) | (plays["pass_attempt"] == 1)) & (plays["two_point_attempt"] == 0)]
    stats = nfl.load("player_week", ["game_id", "player_id", "season", "targets", "carries"])
    legs = enrich(t, legs, plays, stats[stats["season"] == t.season].drop(columns="season"))
    wins = int(legs["won"].sum())
    print(f"\nAUTOPSY | {what} | {len(legs)} official legs in {legs['game_id'].nunique()} games: {wins}-{len(legs) - wins}, {legs['profit'].sum():+.2f} units | "
          f"the model said {legs['model_prob'].mean():.0%}, the book {legs['implied_prob'].mean():.0%}, {legs['won'].mean():.0%} hit")
    if args.list:
        shown = legs.sort_values(["kickoff_utc", "game", "player"])
        print(f"\n  {'game':<9}{'player':<22}{'bet':<12}{'price':>6}{'model':>7}{'book':>7}{'actual':>7}  {'result':<5}{'behind':>7}  flags")
        for leg in shown.itertuples():
            print(f"  {leg.game:<9}{leg.player[:21]:<22}{leg.side + ' ' + format(leg.line, 'g') if not pd.isna(leg.line) else leg.side:<12}{int(leg.price):>+6d}{leg.projection:>7.2f}"
                  f"{leg.book_number:>7.2f}{leg.actual:>7.0f}  {leg.result:<5}{leg.trailing:>7.0%}  {leg.flags if isinstance(leg.flags, str) else ''}")

    print("\n1. the record, split")
    print_split("by flag at the last run before kickoff", split(legs, legs["flags"].map(flag_key)))
    print_split("by how far the model's number was on the bet's side of the line",
                split(legs, [toward_bucket(market, value, line) for value, line in zip(legs["toward"], legs["line"])], TOWARD))
    if market in model.VOLUME_MARKETS.values():
        print_split("by how far the model's number was past what the book's line stood for", split(legs, legs["past_book"].map(book_bucket), PAST_BOOK))
    print_split("by game script: the share of his team's plays run while behind", split(legs, legs["trailing"].map(script_of), SCRIPTS))
    print_split("by result", split(legs, np.where(legs["team_margin"] < 0, "his team lost", np.where(legs["team_margin"] > 0, "his team won", "a tie"))))
    print_split("by the spread before the game", split(legs, np.where(legs["favoured_by"] > 0, "favourite", np.where(legs["favoured_by"] < 0, "underdog", "pick'em"))))
    print_split("by position", split(legs, legs["position"]))
    print_split("by price", split(legs, np.where(legs["price"] > 0, "plus money", "minus money")))
    print_split("by edge", split(legs, pd.cut(legs["edge"], [0, 0.08, 0.12, 0.16, 1], labels=list(EDGES)).astype(str), EDGES))
    print_split("by game", split(legs, legs["game"] + " (week " + legs["week"].astype(str) + ")"))

    if market in VOLUME:
        unit = VOLUME[market][0]
        print(f"\n2. where the miss came from ({unit}, averages over these legs)")
        script_rows = [("all of them", legs)] + [(name, legs[legs["trailing"].map(script_of) == name]) for name in SCRIPTS]
        print(f"  {'':<34}{'legs':>5}{'his ' + unit + ': model':>22}{'happened':>10}{'team: model':>13}{'happened':>10}{'share: model':>14}{'happened':>10}")
        for name, part in script_rows:
            if len(part):
                print(f"  {name:<34}{len(part):>5}{part['volume_proj'].mean():>22.1f}{part['volume_actual'].mean():>10.1f}{part['team_proj'].mean():>13.1f}"
                      f"{part['team_actual'].mean():>10.1f}{part['share_proj'].mean():>14.1%}{part['share_actual'].mean():>10.1%}")
    if market in model.VOLUME_MARKETS.values():
        model_error, book_error = (legs["projection"] - legs["actual"]).abs(), (legs["book_number"] - legs["actual"]).abs()
        print(f"\n3. the book against the model on these legs: average miss {model_error.mean():.2f} for the model, {book_error.mean():.2f} for what the "
              f"book's line stood for; the book was closer on {int((book_error < model_error).sum())} of {len(legs)}")
    print("\n4. the model's team volume, " + "\n".join(volume_report(team_volume(t))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
