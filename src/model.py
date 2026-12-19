"""Projections, probabilities and edges for the prop board.

    python src/model.py              # price the cached odds for the games in the window
    python src/model.py --backtest   # how the projections did on past weeks of this season
    python src/model.py --literal    # price with the rules exactly as written, no calibration

How a projection is built (the rules come from the owner's betting audit):

  team volume    plays and run rate over the team's last 5 games, recency weighted, with the run rate
                 moved 0.3 points per point of spread relative to the spreads those 5 games were played at
  player volume  team volume x the player's carry share or target share over his last 3 games played
                 (weights 50/30/20), with snap share used as a sanity check
  yards          volume x efficiency, where efficiency is 60% the player's own and 40% what the
                 opponent has allowed to his position
  anytime TD     the player's share of his team's scoring chances x the touchdowns the spread and
                 total imply for his team. Running backs, receivers and tight ends only: a quarterback's
                 anytime TD is not priced, because a share of touches does not describe how he scores

  probability    Poisson family for attempts, receptions and touchdowns; for yards a right-skewed
                 gamma curve (rushing) or a normal curve (receiving), see point 3 below
  edge           model probability minus the book's probability with the vig removed

The calibration layer. Back-testing those rules on 2026 weeks 5-11 (every player-game projected
from earlier games only) showed three things, and each has a measured correction:

  1. Raw projections ran high for players with a role (carries +5%, receptions +13%), because a hot
     three-game share falls back. Each raw projection is therefore pulled toward the middle:
     calibrated = a + b x raw, with b between 0.82 and 0.86. For targets the three-game share turned
     out to add nothing to the season share, so target share is 30% last-3 and 70% season; carry
     share stays on the last 3 games, where it is the best single predictor.
  2. Results are wider than a pure Poisson. Carries were 2.5 times as variable, so a pure Poisson
     said 85% for things that happened 71% of the time. Counts use a negative binomial, which is a
     Poisson with the variance widened by a measured factor (1.0 gives back the pure Poisson).
  3. Yardage is lopsided: big games pull the average up, and only 42% of results beat the average.
     Two curves handle that, and YARDS_CURVE says which one each stat uses:
       rushing yards    a gamma curve whose average is the calibrated projection. Its spread is the
                        league-wide spread moved toward the player's own game log, which counts as
                        his games against 12 games of the league figure (a game log alone
                        understates how far a projection can miss).
       receiving yards  a normal curve centred on the typical game, about 0.86 x the average, with
                        the league-wide spread.
     Both were tried for both stats on 2026-11-25. The gamma was the closer one for rushing yards.
     For receiving yards it made unders more likely for small roles than the results support, so
     receiving yards stayed on the normal. --backtest prints the two side by side.

  Touchdowns: a pure red-zone share said 62% for players who scored 52% of the time, and 6% for
  players who scored 13%. The share used is 0.015 + 0.20 x red-zone share + 0.60 x overall share of
  the team's carries and targets, which was accurate in every bucket. Since 2026-11-30 the red-zone
  share is pulled toward what the player's role (RB1, RB2, WR1 to WR3, TE1, TE2) usually gets, by
  empirical Bayes (role_priors(), shrink_share()), so a few looks cannot make a backup a big
  red-zone option. On the season it changed calibration by less than the noise; see the README.
  An anytime TD longer than +500 is never A tier (LONGSHOT_FLAG).

  Touchdowns against the books (2026-12-01, src/backtest_td.py, 1,465 priced player-games in weeks 5-12
  with closing prices). The formula and the books' prices with the vig removed are about equally
  accurate, and a mix of the two beats either, so the chance a TD is priced at is the formula's own
  moved TD_ANCHOR of the way toward the books' price: 0.25 from that day, and 0.5 from the boards of
  2026-12-19, when 1,850 priced player-games (weeks 5-14) had 0.5 clearly ahead of 0.25 and nothing
  clearly ahead of 0.5 (the owner's rule on 2026-12-18). A walk-forward refit of the floor and the
  two weights was not better than the numbers above, so they stayed. Until the model beats the book
  in a price range, an anytime TD priced there carries TD_RANGE_FLAG: never A tier, never in a boost.
  TD_OPEN names the ranges that are open: under +200 only, the owner's call on 2026-11-30. The legs
  the board's rule would have picked show why: under +200 they scored as often as the model said (51%
  against 51%); from +200 to +500 they scored 22% against 30%, and over +500 5% against 16%.

  Volume (2026-11-29). Yards and touchdowns are priced on carries and catches moved VOLUME_ANCHOR
  (0.5) of the way from the model's own toward what the books' rush attempts and receptions lines
  stand for (market_volume()); the attempts and receptions markets keep the model's own numbers.
  src/backtest_volume.py chose the weight on 32 games' closing lines (2026-11-30): 0.5 beat 0.25
  clearly on carries and rush yards and was worse on nothing beyond noise. And when a player's
  attempts or receptions leg is benched as too large to trust, his yards legs on that side (and his
  TD, when an over was benched) carry VOLUME_FLAG: not A tier, not in a ticket (doubt_volume()).

Every leg is also priced by the rules exactly as written (its "literal" probability). When the two
disagree about the side, the leg is flagged "calibration flips the literal lean": for an over or an
under that means the two probabilities fall on opposite sides of 50%, and for a touchdown that the
as-written probability is not above the book's. A flagged leg cannot be A tier and board.py keeps it
out of every same-game ticket and boost.

Legs on hold (2026-12-07). A market and side named in HELD is losing for a reason that is not fixed yet. Its legs
stay on the board as B tier and are still graded, but they carry HOLD_FLAG: never A tier, and board.py keeps them
out of every same-game ticket and boost. Receptions are held on both sides: through week 13 the A tier unders went
5-14 and the overs 14-23. The model prices receptions on its own team pass volume, which has had almost no bearing
on what teams then did (src/autopsy.py prints the evidence), and where it disagreed most with the book's line the
book was right.

Every over is on hold (2026-12-18, the owner's call). Rush attempts, rush yards and receiving yards overs joined
receptions overs: in the two-season back-test on closing lines (src/backtest_history.py: 2025 weeks 5 to 18 and
2026 weeks 5 to 12) the model's overs lost in every market, and lost more than every over bet blind. Each one's
flag carries its record there. The lower alt over the blowout rule lists is an over too, so it is held with them.
An anytime TD is not an over and is untouched, and so is every under but receptions. Nothing is priced
differently: the same legs are listed at the same numbers, a tier lower and out of the tickets.

The team volume fix (built 2026-12-07, OFF until the owner turns it on with "volume_fix": true in config.json).
With VOLUME_FIX on, two things change, and nothing else:
  - a team's plays and run rate come from the league's average over every game before kickoff, with the run rate
    moved SCRIPT_SLOPE a point of spread (league_volume()), instead of from the team's own last five games. Targets
    per dropback are the league's as well. A player's share of his team's carries and targets is still his own.
    The straight lines that centre the projections are the ones fitted with that team volume (CALIBRATION_FIX).
  - the receptions market is priced on catches moved VOLUME_ANCHOR of the way to the book's line, the way yards and
    touchdowns already are. Rush attempts stay on the model's own carries.
The rules as written never use it: the literal projection keeps the team's own last five games.
src/backtest_team_volume.py back-tests it on every graded leg.

The passing fix (built 2026-12-07, OFF until the owner turns it on with "passing_fix": true in config.json) is the
narrow version of that: receiving yards alone are priced on the league's team pass volume (passing_fix()). Rush
attempts, rush yards, receptions and touchdowns are priced exactly as they are with it off. Receiving yards was the
one market where, in the back-test of the full fix, the legs it kept beat the legs it dropped (45-36 against 6-13).

The shadow run (every board run from 2026-12-08). While the passing fix is off, run() prices the slate a second time
with it on and hands back the receiving yards legs that version would list (shadow_legs()). board.py logs them to
logs/shadow_log.csv and never shows them; grade.py grades them beside the board's own legs and the History tab sets
the two side by side.

Nothing a projection uses comes from later games (2026-12-08). A player's yards a carry, yards a target and catch
rate are pulled toward his position's league average, and that average is taken over the games before the one being
priced (Tables.league_before()), like everything else in project_player(). For a game still to be played that is
every game on file, so the board's numbers are what they were. Until that day a back-test priced an old game with
averages that included the games after it; adding one game could move one old leg in three hundred.

--literal switches the calibration off. --backtest prints the evidence again from current data. The
fit and the check use the same weeks, with a split-sample check done by hand on 2026-11-24.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

import fetch_nflverse as nfl
import fetch_odds
import fetch_status
from common import az, load_config, norm_name, utc_now

# ----------------------------------------------------------------- constants

TEAM_WEIGHTS = (5, 4, 3, 2, 1)  # team's last 5 games, most recent first
PLAYER_WEIGHTS = (0.5, 0.3, 0.2)  # player's last 3 games played, most recent first
# How much of a share comes from those last 3 games; the rest is his season with the team. Carry share
# is all last-3 (the best single predictor of next-game carry share). Target share is not: over weeks
# 5-11 the last-3 share missed by 0.082 a game, the season share by 0.077, and a fit of both put its
# weight on the season share (0.84 against 0.06), which held up on weeks 9-11 when fitted on weeks 5-8.
SHARE_RECENT = {"carry": 1.0, "target": 0.3}
RED_ZONE_WEIGHTS = (5, 4, 3, 2, 1)  # red-zone samples are small, so five games

SCRIPT_SLOPE = 0.003  # run-rate change per point of spread (measured within-team: 0.0031)
SCRIPT_CAP = 14.0  # spreads beyond two touchdowns do not move the mix any further
RUN_RATE_LIMITS = (0.25, 0.65)

EFFICIENCY_OWN, EFFICIENCY_OPPONENT = 0.6, 0.4
PRIOR_CARRIES = 30  # a player's own efficiency is pulled toward his position's average
PRIOR_TARGETS = 25  # by this many league-average carries or targets
MIN_OPPONENT_CARRIES, MIN_OPPONENT_TARGETS = 40, 30  # below this, use the league average instead

# offensive touchdowns a team is priced for, from its market-implied points (326 team-games)
TD_INTERCEPT, TD_SLOPE, TD_FLOOR = -1.50, 0.176, 0.6
# how often a red-zone chance scores, by distance from the goal line: (carry, target)
RED_ZONE_VALUE = {5: (0.41, 0.52), 10: (0.12, 0.29), 20: (0.03, 0.16)}
# different players who score a touchdown in a game, from the game total (163 games)
SCORERS_INTERCEPT, SCORERS_SLOPE = -0.85, 0.114

# ---- the calibration layer (see the module docstring); use_literal_rules() neutralises all of it
CALIBRATION = {"rush_att": (1.71, 0.822), "rush_yds": (5.49, 0.860), "rec": (0.314, 0.829), "rec_yds": (3.42, 0.860)}
DISPERSION = {"rush_att": 2.5, "rec": 1.3}  # variance / mean; 1.0 is a pure Poisson
SIGMA = {"rush_yds": (22.0, 0.19), "rec_yds": (14.5, 0.41)}  # league-wide spread of yards = base + slope x average
# The curve each kind of yards uses: "gamma" or "normal".
#   gamma   leans right, and its average is the calibrated projection. Its spread starts from SIGMA and is moved
#           toward the player's own game log, which counts as his games against YARDS_PRIOR_GAMES games of the
#           league spread. A log alone understates how far a projection can miss (variance / mean^2 of 0.27 in
#           the logs against 0.48 in the back-test for rushing), so the league spread keeps most of the weight.
#   normal  centred on the typical game (YARDS_CENTRE x the average), with the league spread.
# Back-tested 2026-11-25. The gamma is the closer one for rushing. For receivers projected under 40 yards it
# overstates unders (71.2% said, 67.8% happened at a line 25% above the projection; the normal said 66.9%), so
# receiving yards use the normal.
YARDS_CURVE = {"rush_yds": "gamma", "rec_yds": "normal"}
YARDS_PRIOR_GAMES = 12
CV2_LIMITS = (0.08, 2.5)
YARDS_CENTRE = {"rush_yds": 0.88, "rec_yds": 0.86}  # normal curve only: the typical game as a fraction of the average
TD_SHARE = (0.015, 0.20, 0.60)  # floor + x red-zone share + x overall carry-and-target share
# Red-zone share is pulled toward what a player's role usually gets (role_priors()): RB1, RB2, WR1 to WR3, TE1, TE2.
ROLE_DEPTH = {"RB": 2, "WR": 3, "TE": 2}  # deeper players take their position's last role
RED_ZONE_PRIOR = True
KAPPA_LIMITS = (5.0, 200.0)  # the prior's strength, in team red-zone plays
FLIP_FLAG = "calibration flips the literal lean"  # the calibrated model and the rules as written disagree on the side
# The refit on graded results, by market: P(over), or P(yes) for anytime TD, becomes
# 1 / (1 + exp(-(a + b * logit(P)))). src/recalibrate.py proposes it and writes it to config.json only when told to;
# run() reads it from there. A market without one is priced as it is. The rules as written never use it, so the
# literal probability stays the unchanged comparison.
RECALIBRATION: dict[str, tuple[float, float]] = {}
LITERAL_RULES = False
# Volume. Yards and touchdowns are priced on carries and catches moved VOLUME_ANCHOR of the way from the model's own
# projection toward what the books' rush attempts and receptions lines say (0 = the model's own, 1 = the market's);
# the attempts and receptions markets themselves stay on the model's own numbers. See market_volume() and the
# README's "Volume" section for the back-test behind the weight.
VOLUME_ANCHOR = 0.5
VOLUME_MARKETS = {"rush_att": "player_rush_attempts", "rec": "player_receptions"}
YARDS_MARKETS = ("player_rush_yds", "player_reception_yds")
# A yards or touchdown leg whose player's attempts or receptions leg was benched as too large to trust
VOLUME_FLAG = "book disagrees on his volume"
# Longshot touchdowns: an anytime TD priced longer than this cannot be A tier (it carries LONGSHOT_FLAG), and
# board.py never builds a ticket on one at that price. Across all 408 priced player-games over +500 in weeks 5-12 the
# formula was right on average (9.9% said, 9.6% scored), but the 41 it would have made legs of, the ones it put 5%
# or more above the book, scored twice (5%) against the 16% it gave them: when the two disagree about a longshot, the
# book has been right. (The first count, 4.9% of 41 on 2026-11-30, mixed in players under 35% of snaps, whom the
# board never prices and the formula does overstate: 7.5% said, 4.0% scored on 865.)
LONGSHOT_PRICE = 500
LONGSHOT_FLAG = "longshot TD: longer than +500"
# A TD leg goes into a same-game ticket or boost only if the player has this share of his team's touches or targets
TICKET_SHARE = 0.08
# Touchdowns against the books. The chance a TD is priced at is the formula's own moved TD_ANCHOR of the way toward
# the books' price with the vig removed (0 = the formula's own, 1 = the book's), like VOLUME_ANCHOR for volume.
# src/backtest_td.py chose it by the same rule on 1,465 priced player-games (2026-12-01): 0.25 was clearly better
# than no blend (log loss 0.4997 against 0.5026), and 0.5 was better again but not clearly.
# 0.5 since 2026-12-18 (the boards from 2026-12-19 on). On 1,850 priced player-games, weeks 5 to 14, 0.5 was clearly
# better than 0.25 (log loss 0.5024 against 0.5045: -0.0021, 95% -0.0037 to -0.0004) and nothing was clearly better
# than 0.5: 0.75 by -0.0007 (-0.0024 to +0.0009), the book alone by -0.0001 (-0.0034 to +0.0033). The owner's rule
# that day: move to 0.5 unless 0.75 or the book alone is clearly better than it, which would mean the formula adds
# little to the book's price. It is not clearly so, but the book alone scored the same as the half-and-half mix, so
# those games do not show the formula adding anything either.
TD_ANCHOR = 0.5
# How the vig comes off a book's Yes-only touchdown list, see td_devig(): "proportional", "power" or "odds".
TD_DEVIG = "proportional"
# The three price ranges the touchdown back-test (src/backtest_td.py) reports, see td_bucket().
TD_BUCKETS = ("under +200", "+200 to +500", "over +500")
# The price ranges that are open. Anywhere else an anytime TD carries TD_RANGE_FLAG: it cannot be A tier and board.py
# keeps it out of every boost, until the model beats the book there out of sample. Set by the owner on 2026-11-30:
# everything from +200 up is closed. On log loss no range is settled either way yet (src/backtest_td.py prints where
# each stands and says when one should open or close); the legs the board would have picked are what separate them.
TD_OPEN: frozenset[str] = frozenset({"under +200"})
TD_RANGE_FLAG = "unproven TD price range"
# Legs on hold: (market, side) -> why. A held leg is still listed and graded, as B tier at most, and never goes into a
# same-game ticket or a boost. Take the line out to lift the hold.
#   receptions unders, held by the owner on 2026-12-07: A tier 5-14 through week 13 (all receptions unders 45-50).
#   The bigger the model's edge, the worse they did, and the refit on graded results found the same thing (a slope
#   below zero). See src/autopsy.py and the README's "Receptions on hold".
#   receptions overs, held by the owner on 2026-12-07 "until this is settled": 14-23 through week 13, for the same
#   reason (teams the model had throwing 34.0 times threw 26.1).
#   rush attempts, rush yards and receiving yards overs, held by the owner on 2026-12-18 ("put every over on hold
#   the way receptions overs already are"). The record in each flag is the market's overs in the two-season
#   back-test on closing lines (src/backtest_history.py, run 2026-12-18: 2025 weeks 5 to 18, 2026 weeks 5 to 12 for
#   rush attempts and weeks 5 to 9 for the two yards markets), every leg and then the A tier alone. An anytime TD is
#   not an over and is not held.
HELD = {("player_receptions", "under"): "receptions unders went 5-14 in A tier through week 13",
        ("player_receptions", "over"): "receptions overs went 14-23 through week 13",
        ("player_rush_attempts", "over"): "rush attempts overs went 37-64 in the two-season back-test (8-22 in A tier)",
        ("player_rush_yds", "over"): "rush yards overs went 55-65 in the two-season back-test (7-14 in A tier)",
        ("player_reception_yds", "over"): "receiving yards overs went 138-181 in the two-season back-test (30-33 in A tier)"}
HOLD_FLAG = "on hold"
# The team volume fix, see the module docstring. Off unless config.json says "volume_fix": true (load_settings()).
VOLUME_FIX = False
# The straight lines that centre the projections when the fix is on: fitted the way CALIBRATION was (weeks 5-11,
# players with a real role), on raw projections built with the league's team volume. src/backtest_team_volume.py
# prints the fit and says when these should change.
CALIBRATION_FIX = {"rush_att": (1.062, 0.874), "rush_yds": (-2.72, 1.001), "rec": (0.123, 0.901), "rec_yds": (1.54, 0.918)}
# The passing fix, see the module docstring: receiving yards alone on the league's team pass volume, every other
# market as it is. Off unless config.json says "passing_fix": true (load_settings()). The full fix above already
# prices receiving yards this way, so with both on this one changes nothing.
PASSING_FIX = False
# The shadow run prices with this switch on while the board has it off. Only legs in the markets it changes can
# differ from the board's own, so only those are handed back and logged (shadow_legs()).
SHADOW_SWITCH = "passing_fix"
SHADOW_MARKETS = ("player_reception_yds",)

MIN_EDGE = 0.05
A_TIER_EDGE = 0.08
BIG_EDGE = 0.20  # an edge this large means the model is missing something, so it is not offered as a leg
# raw volume a player needs before a leg is offered; the back-test only covers players above these
MIN_ROLE = {"carries": 6.0, "targets": 3.0}
SKIP_EDGE = -0.03  # a popular prop this far against the model is listed as a skip
BLOWOUT_SPREAD = 10.0
STARTER_SNAP_SHARE = 0.50
LINE_GAP = {"yards": 2.0, "count": 0.5}  # flag when the books differ by MORE than this
ROLE_SHARE = {"carry": 0.15, "target": 0.12}  # a teammate this involved changes roles when he sits or returns
SNAP_JUMP = 0.20
PART_TIME_SNAPS = 0.35
ALT_PRICE_FLOOR = -300  # do not suggest an alt line juiced past this
DEFAULT_HOLD = 0.07  # assumed margin on a one-sided alt line when the main line cannot supply one
NOT_ON_TEAM = {"CUT", "RET", "RLS", "TRC", "TRD", "TRT"}  # nflverse roster codes for players who are gone

SKILL = ("QB", "RB", "WR", "TE")
MARKETS = {
    "player_rush_attempts": {"stat": "rush_att", "kind": "count", "positions": ("RB",), "label": "rush attempts"},
    "player_rush_yds": {"stat": "rush_yds", "kind": "yards", "positions": ("RB",), "label": "rush yards"},
    "player_receptions": {"stat": "rec", "kind": "count", "positions": ("RB", "WR", "TE"), "label": "receptions"},
    "player_reception_yds": {"stat": "rec_yds", "kind": "yards", "positions": ("WR", "TE"), "label": "receiving yards"},
    # Quarterbacks are left out: the touch-share method does not describe how a quarterback scores.
    "player_anytime_td": {"stat": "td", "kind": "td", "positions": ("RB", "WR", "TE"), "label": "anytime TD"},
}
ALT_OF = {"player_rush_yds": "player_rush_yds_alternate", "player_reception_yds": "player_reception_yds_alternate"}
BOOK_NAME = {"draftkings": "DK", "fanduel": "FD"}


def use_literal_rules() -> None:
    """Switch the calibration layer off: last-3 shares only, no pull toward the middle, pure Poisson, normal
    centred on the average, pure red-zone share."""
    for stat in CALIBRATION:
        CALIBRATION[stat] = (0.0, 1.0)
    for stat in DISPERSION:
        DISPERSION[stat] = 1.0
    for kind in SHARE_RECENT:
        SHARE_RECENT[kind] = 1.0
    for stat in YARDS_CENTRE:
        YARDS_CENTRE[stat] = 1.0
    for stat in YARDS_CURVE:
        YARDS_CURVE[stat] = "normal"
    globals()["TD_SHARE"] = (0.0, 1.0, 0.0)
    globals()["VOLUME_ANCHOR"] = 0.0
    globals()["TD_ANCHOR"] = 0.0
    globals()["VOLUME_FIX"] = False
    globals()["PASSING_FIX"] = False
    globals()["RED_ZONE_PRIOR"] = False
    RECALIBRATION.clear()
    globals()["LITERAL_RULES"] = True


def load_settings(config: dict) -> None:
    """Take the model's switches from config.json. "volume_fix": true turns the team volume fix on and
    "passing_fix": true the passing fix; anything else, and the rules as written, leave them off."""
    globals()["VOLUME_FIX"] = config.get("volume_fix") is True and not LITERAL_RULES
    globals()["PASSING_FIX"] = config.get("passing_fix") is True and not LITERAL_RULES


def load_recalibration(config: dict) -> None:
    """Take the approved refits from config.json's "recalibration" (none under the rules as written). An entry for
    a market the model does not price, or without a usable a and b, is ignored rather than stopping the board."""
    RECALIBRATION.clear()
    if LITERAL_RULES:
        return
    for market, fit in (config.get("recalibration") or {}).items():
        try:
            a, b = float(fit["a"]), float(fit["b"])
        except (KeyError, TypeError, ValueError):
            continue
        if market in MARKETS and math.isfinite(a) and math.isfinite(b) and b > 0:
            RECALIBRATION[market] = (a, b)


def recalibration_text() -> str:
    """The refits in force, as the slate log records them for each run: "market=a/b; ...", or "" for none."""
    return "; ".join(f"{market}={a:.6g}/{b:.6g}" for market, (a, b) in sorted(RECALIBRATION.items()))


def recalibrated(market: str, p_over: float, p_under: float) -> tuple[float, float]:
    """(P(over or yes), P(under or no)) after the market's refit, if it has one. On a whole-number line the chance
    of a push keeps its size and the refit moves the rest between the two sides."""
    fit = RECALIBRATION.get(market)
    decided = p_over + p_under
    if not fit or decided <= 0:
        return p_over, p_under
    share = min(max(p_over / decided, 1e-9), 1.0 - 1e-9)
    new = 1.0 / (1.0 + math.exp(-(fit[0] + fit[1] * math.log(share / (1.0 - share)))))
    return decided * new, decided * (1.0 - new)


# ---------------------------------------------------------------------- math


def american_to_prob(price: float) -> float:
    return 100.0 / (price + 100.0) if price > 0 else -price / (100.0 - price)


def devig_two_way(over_price: float, under_price: float) -> tuple[float, float]:
    """Remove the vig from an over/under pair by scaling both sides to sum to 1."""
    over, under = american_to_prob(over_price), american_to_prob(under_price)
    return over / (over + under), under / (over + under)


def count_cdf(k: int, mean: float, dispersion: float = 1.0) -> float:
    """P(X <= k) for a count with this mean. dispersion 1 is a Poisson; above 1 a negative binomial with
    variance = dispersion x mean."""
    if k < 0:
        return 0.0
    if dispersion <= 1.0001:
        term = total = math.exp(-mean)
        for i in range(1, k + 1):
            term *= mean / i
            total += term
        return min(1.0, total)
    size, step = mean / (dispersion - 1.0), 1.0 - 1.0 / dispersion
    term = total = dispersion ** (-size)
    for i in range(k):
        term *= (i + size) / (i + 1) * step
        total += term
    return min(1.0, total)


def count_over_under(line: float, mean: float, dispersion: float = 1.0) -> tuple[float, float]:
    """P(over), P(under). On a whole-number line the push is taken out and the rest rescaled."""
    under = count_cdf(math.ceil(line) - 1, mean, dispersion)
    over = 1.0 - count_cdf(math.floor(line), mean, dispersion)
    return over / (over + under), under / (over + under)


def normal_over_under(line: float, centre: float, sigma: float) -> tuple[float, float]:
    under = 0.5 * (1.0 + math.erf((line - centre) / (sigma * math.sqrt(2.0))))
    return 1.0 - under, under


def gamma_cdf(x: float, shape: float, scale: float) -> float:
    """P(X <= x) for a gamma curve: the regularised lower incomplete gamma function, by series below
    shape + 1 and by continued fraction above it."""
    if x <= 0:
        return 0.0
    z = x / scale
    log_front = -z + shape * math.log(z) - math.lgamma(shape)
    if z < shape + 1.0:
        term = total = 1.0 / shape
        n = shape
        for _ in range(500):
            n += 1.0
            term *= z / n
            total += term
            if abs(term) < abs(total) * 1e-12:
                break
        return min(1.0, total * math.exp(log_front))
    tiny = 1e-300
    b = z + 1.0 - shape
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - shape)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return max(0.0, 1.0 - math.exp(log_front) * h)


def gamma_over_under(line: float, mean: float, cv2: float) -> tuple[float, float]:
    """P(over), P(under) for yards with this average and this spread (cv2 = variance / mean squared)."""
    shape = 1.0 / cv2
    under = gamma_cdf(line, shape, mean / shape)
    return 1.0 - under, under


def gamma_median(mean: float, cv2: float) -> float:
    """The game a player is as likely to beat as to miss. It sits below the average because the curve leans right."""
    shape = 1.0 / cv2
    low, high = 0.0, mean
    for _ in range(60):
        middle = (low + high) / 2.0
        if gamma_cdf(middle, shape, mean / shape) < 0.5:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def league_cv2(stat: str, mean: float) -> float:
    """The league-wide spread of yards around a projection, as variance / mean squared."""
    base, slope = SIGMA[stat]
    mean = max(mean, 1.0)
    return ((base + slope * mean) / mean) ** 2


def yards_cv2(stat: str, mean: float, game_log) -> float:
    """Spread for one player: the league spread moved toward the spread in his own game log."""
    cv2 = league_cv2(stat, mean)
    log = np.asarray(game_log, dtype=float)
    if len(log) >= 3 and log.mean() >= 5.0:
        own = float(log.var(ddof=1) / log.mean() ** 2)
        cv2 = (len(log) * own + YARDS_PRIOR_GAMES * cv2) / (len(log) + YARDS_PRIOR_GAMES)
    return float(min(max(cv2, CV2_LIMITS[0]), CV2_LIMITS[1]))


def normal_yards_over_under(stat: str, line: float, mean: float) -> tuple[float, float]:
    """The yards curve used before the gamma: a normal centred on the typical game, with the league spread."""
    base, slope = SIGMA[stat]
    return normal_over_under(line, YARDS_CENTRE[stat] * mean, base + slope * max(mean, 0.0))


def typical_yards(stat: str, mean: float, cv2: float | None = None) -> float:
    """The median of whichever yards curve is in use."""
    if YARDS_CURVE[stat] == "gamma":
        return gamma_median(max(mean, 1e-6), cv2 if cv2 is not None else league_cv2(stat, mean))
    return YARDS_CENTRE[stat] * mean


def model_probability(stat: str, line: float | None, mean: float, cv2: float | None = None) -> tuple[float, float]:
    """(P(over or yes), P(under or no)) for a calibrated projection of `mean`. `cv2` is the yards spread
    fitted for the player; without it the league spread is used."""
    if stat == "td":
        yes = 1.0 - math.exp(-mean)
        return yes, 1.0 - yes
    if stat in DISPERSION:
        return count_over_under(line, max(mean, 1e-6), DISPERSION[stat])
    if YARDS_CURVE[stat] == "gamma":
        return gamma_over_under(line, max(mean, 1e-6), cv2 if cv2 is not None else league_cv2(stat, mean))
    return normal_yards_over_under(stat, line, mean)


def literal_probability(stat: str, line: float | None, mean: float) -> tuple[float, float]:
    """The same question answered by the rules exactly as written: a pure Poisson for counts and a normal
    centred on the average for yards. `mean` is the uncalibrated projection."""
    if stat == "td":
        yes = 1.0 - math.exp(-mean)
        return yes, 1.0 - yes
    if stat in DISPERSION:
        return count_over_under(line, max(mean, 1e-6), 1.0)
    base, slope = SIGMA[stat]
    return normal_over_under(line, mean, base + slope * max(mean, 0.0))


def market_mean(stat: str, line: float, fair_over: float) -> float:
    """The average carries or catches ("rush_att" or "rec") the book's line stands for: the line is where the
    de-vigged market is split (its median), and this is the average of the model's own count curve that gives the
    book's de-vigged chance of the over there (a push on a whole-number line left out), so it can be blended with
    the model's average."""
    def over_share(mean: float) -> float:
        over, under = count_over_under(line, mean, DISPERSION[stat])
        return over / max(over + under, 1e-12)

    low, high = 0.01, 80.0
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if over_share(middle) < fair_over else (low, middle)
    return (low + high) / 2


def market_volume(rows: pd.DataFrame) -> dict[str, float]:
    """What the books' rush attempts and receptions lines say about one player: {"rush_att": .., "rec": ..}, each
    the market_mean() of every book that posts both sides, averaged over the books. A stat with no such line is
    left out."""
    out = {}
    for stat, market in VOLUME_MARKETS.items():
        means = [market_mean(stat, offer["line"], devig_two_way(offer["over"], offer["under"])[0])
                 for offer in _offers(rows[rows["market"] == market]).values()
                 if offer["line"] is not None and "over" in offer and "under" in offer]
        if means:
            out[stat] = sum(means) / len(means)
    return out


def literal_agrees(stat: str, model_p: float, literal_p: float, fair_p: float) -> bool:
    """Do the calibrated model and the rules as written point the same way on this bet?

    For an over or an under: both probabilities on the same side of 50%. For a touchdown, which has no other
    side to take: both above the book's probability with the vig removed.
    """
    if stat == "td":
        return bool(model_p > fair_p and literal_p > fair_p)
    return bool((model_p > 0.5) == (literal_p > 0.5))  # bool(): a numpy true/false cannot be written to JSON


def expected_scorers(total: float) -> float:
    return max(2.0, SCORERS_INTERCEPT + SCORERS_SLOPE * total)


def implied_team_tds(implied_points: float) -> float:
    return max(TD_FLOOR, TD_INTERCEPT + TD_SLOPE * implied_points)


def td_devig(implied, total: float, method: str | None = None):
    """The vig on one book's Yes-only touchdown list for a game. `implied` is every price on that list as a
    probability; the list is brought down to the number of different scorers a game with this total usually has
    (expected_scorers()). Returns the function that turns one price's implied probability into the book's own chance.

      proportional  every price is divided by the same number
      power         every probability is raised to the same power, which takes more off a longshot
      odds          every price's odds are divided by the same number, which also takes more off a longshot

    A list that already adds up to no more than the target is left as it is."""
    listed = np.asarray(list(implied), dtype=float)
    target = expected_scorers(total)
    method = TD_DEVIG if method is None else method
    if not len(listed) or listed.sum() <= target:
        return lambda chance: chance
    if method == "proportional":
        scale = float(listed.sum() / target)
        return lambda chance: chance / scale

    def solve(total_at, low: float, high: float) -> float:  # total_at() falls as its argument grows
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if total_at(middle) > target else (low, middle)
        return (low + high) / 2

    if method == "power":
        power = solve(lambda k: float((listed ** k).sum()), 1.0, 30.0)
        return lambda chance: chance ** power
    if method == "odds":
        ratio = solve(lambda c: float((listed / (listed + c * (1.0 - listed))).sum()), 1.0, 500.0)
        return lambda chance: chance / (chance + ratio * (1.0 - chance))
    raise ValueError(f"unknown way to remove the vig from a touchdown list: {method!r}")


def td_bucket(price: float) -> str:
    """The price range an anytime TD price falls in: "under +200", "+200 to +500" or "over +500"."""
    return TD_BUCKETS[0] if price < 200 else (TD_BUCKETS[1] if price <= LONGSHOT_PRICE else TD_BUCKETS[2])


def td_range_open(price: float) -> bool:
    """Is an anytime TD at this price in an open range (TD_OPEN): one whose legs may be A tier and go in a boost?"""
    return td_bucket(price) in TD_OPEN


def td_range_flag(price: float) -> str:
    return f"{TD_RANGE_FLAG} ({td_bucket(price)}): the model has not beaten the book there"


def td_closed_text() -> str:
    """The price ranges that are not open, in words: "+200 to +500 or over +500". Empty when every range is open."""
    return " or ".join(name for name in TD_BUCKETS if name not in TD_OPEN)


def hold_flag(market: str, side: str) -> str | None:
    """The flag for a leg whose market and side are on hold (HELD), or None."""
    why = HELD.get((market, side))
    return f"{HOLD_FLAG}: {why}" if why else None


def td_blend(own: float, market: float | None) -> float:
    """The chance of a touchdown as priced: the formula's own, moved TD_ANCHOR of the way toward the books' price
    with the vig removed (the average over the books that post him)."""
    return own if market is None else own + TD_ANCHOR * (market - own)


# -------------------------------------------------------------------- tables


@dataclass
class Tables:
    """nflverse data reshaped for projecting: one row per team-game and per player-game."""

    games: pd.DataFrame
    team_games: pd.DataFrame
    player_games: pd.DataFrame
    players: pd.DataFrame
    league: dict
    season: int
    rz_plays: pd.DataFrame | None = None  # every red-zone carry and target: its game's kickoff ("kick") and its value ("rz_x")
    _team: dict = field(default_factory=dict)
    _player: dict = field(default_factory=dict)
    _defense: dict = field(default_factory=dict)
    _team_cache: dict = field(default_factory=dict)
    _roles: dict = field(default_factory=dict)  # (team, kick) -> {player: role}, see team_roles()
    _role_rows: pd.DataFrame | None = None  # every player-game with the role he had going into it
    _priors: dict = field(default_factory=dict)  # kick -> {role: (typical red-zone share, strength)}, see role_priors()
    _league: dict = field(default_factory=dict)  # kick -> the league's team volume before it, see league_volume()
    _averages: dict = field(default_factory=dict)  # kick -> the league averages before it, see league_before()
    _latest: object = None  # the last kickoff on file

    def __post_init__(self) -> None:
        self._team = {k: v.sort_values("kick") for k, v in self.team_games.groupby("team")}
        self._player = {k: v.sort_values("kick") for k, v in self.player_games.groupby("gsis_id")}
        self._defense = {k: v for k, v in self.player_games.groupby("opponent")}
        self._latest = self.team_games["kick"].max() if len(self.team_games) else None

    def league_before(self, kick) -> dict:
        """The league averages a player's own rates are pulled toward (league_averages()), from the games before
        `kick` only. For a game still to be played every game on file is before it, and the answer is `league`
        itself, so the board is priced on the numbers it always was. For a game already played, which is what a
        back-test prices, the games from its own kickoff on are left out: nothing it could not have known then."""
        if self._latest is None or kick > self._latest:
            return self.league
        if kick not in self._averages:
            plays = self.rz_plays
            self._averages[kick] = league_averages(
                self.player_games[self.player_games["kick"] < kick],
                None if plays is None else plays.loc[plays["kick"] < kick, "rz_x"], self.league.get("rz_effective", 1.0))
        return self._averages[kick]

    def team_before(self, team: str, kick) -> pd.DataFrame:
        rows = self._team.get(team)
        return rows[rows["kick"] < kick] if rows is not None else self.team_games.iloc[0:0]

    def player_before(self, gsis_id: str, kick) -> pd.DataFrame:
        rows = self._player.get(gsis_id)
        return rows[rows["kick"] < kick] if rows is not None else self.player_games.iloc[0:0]

    def defense_before(self, team: str, kick) -> pd.DataFrame:
        rows = self._defense.get(team)
        return rows[rows["kick"] < kick] if rows is not None else self.player_games.iloc[0:0]


def league_averages(player_games: pd.DataFrame, rz_values: pd.Series | None, rz_effective: float = 1.0) -> dict:
    """What the league does over `player_games`: yards a carry for backs, and the catch rate and yards a target of
    backs, receivers and tight ends. A player's own rates are pulled toward these. "rz_effective" is how much one
    red-zone play is worth as evidence next to a plain one, from the values of the red-zone plays in the same games
    (`rz_values`): a goal-line look counts far more than one from the 20, so a share of red-zone value is noisier
    than a share of plays by (mean value)^2 / mean(value^2). Without the plays it is the number passed in."""
    def rate(frame: pd.DataFrame, top: str, bottom: str) -> float:
        return float(frame[top].sum() / frame[bottom].sum()) if frame[bottom].sum() else 0.0

    if rz_values is not None:
        rz_effective = float(rz_values.mean() ** 2 / (rz_values ** 2).mean()) if len(rz_values) else 1.0
    league = {"ypc": {"RB": rate(player_games[player_games["position"] == "RB"], "rushing_yards", "carries")}, "catch": {}, "ypt": {},
              "rz_effective": rz_effective}
    for pos in ("RB", "WR", "TE"):
        league["catch"][pos] = rate(player_games[player_games["position"] == pos], "receptions", "targets")
        league["ypt"][pos] = rate(player_games[player_games["position"] == pos], "receiving_yards", "targets")
    return league


def build_tables(pbp: pd.DataFrame, player_week: pd.DataFrame, snaps: pd.DataFrame, games: pd.DataFrame,
                 players: pd.DataFrame, season: int) -> Tables:
    games = games[games["season"] == season].copy()
    games["kick"] = nfl.kickoff_arizona(games).dt.tz_convert("UTC")

    # ---- plays -> team-game totals and each player's red-zone chances
    p = pbp[(pbp["season"] == season) & (pbp["two_point_attempt"] == 0) & pbp["posteam"].notna()].copy()
    p["carry"] = ((p["rush_attempt"] == 1) & p["rusher_player_id"].notna()).astype(float)
    p["target"] = ((p["pass_attempt"] == 1) & (p["sack"] == 0) & p["receiver_player_id"].notna()).astype(float)
    carry_value, target_value = pd.Series(0.0, index=p.index), pd.Series(0.0, index=p.index)
    for limit in sorted(RED_ZONE_VALUE, reverse=True):  # 20 first, then the closer zones overwrite it
        inside = p["yardline_100"] <= limit
        carry_value[inside], target_value[inside] = RED_ZONE_VALUE[limit]
    p["rz_n"] = (p["carry"] + p["target"]) * (p["yardline_100"] <= 20)
    p["rz_x"] = p["carry"] * carry_value + p["target"] * target_value
    # the red-zone plays themselves, with their kickoffs: league_averages() weighs a red-zone play from them, and
    # Tables.league_before() does the same from the ones before a given game
    values = p.loc[p["rz_n"] > 0, "rz_x"]
    rz_plays = p.loc[p["rz_n"] > 0, ["game_id", "rz_x"]].merge(games[["game_id", "kick"]], on="game_id")[["kick", "rz_x"]]
    p["off_td"] = ((p["rush_touchdown"] == 1) | (p["pass_touchdown"] == 1)).astype(float)
    team_games = p.groupby(["game_id", "posteam"], as_index=False).agg(
        rush_att=("rush_attempt", "sum"), dropbacks=("pass_attempt", "sum"), targets=("target", "sum"),
        rz_n=("rz_n", "sum"), rz_x=("rz_x", "sum"), off_tds=("off_td", "sum")).rename(columns={"posteam": "team"})
    team_games["plays"] = team_games["rush_att"] + team_games["dropbacks"]
    team_games = team_games.merge(games[["game_id", "week", "kick", "home_team", "away_team", "spread_line", "total_line"]],
                                  on="game_id")
    at_home = team_games["team"] == team_games["home_team"]
    team_games["opponent"] = np.where(at_home, team_games["away_team"], team_games["home_team"])
    team_games["fav"] = np.where(at_home, team_games["spread_line"], -team_games["spread_line"])  # points favoured by
    team_games["implied"] = team_games["total_line"] / 2 + team_games["fav"] / 2

    chances = pd.concat([
        p[p["carry"] == 1].groupby(["game_id", "rusher_player_id"])[["rz_n", "rz_x"]].sum().rename_axis(["game_id", "gsis_id"]),
        p[p["target"] == 1].groupby(["game_id", "receiver_player_id"])[["rz_n", "rz_x"]].sum().rename_axis(["game_id", "gsis_id"]),
    ]).groupby(level=[0, 1]).sum().reset_index()

    # ---- player-games: everyone who took an offensive snap, with his stat line (zeros if he had none)
    current = players[players["gsis_id"].notna()]
    by_pfr = current.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")["gsis_id"]
    names = current[current["last_season"] == season].assign(key=lambda d: d["display_name"].map(norm_name))
    by_name = names.drop_duplicates("key", keep=False).set_index("key")["gsis_id"]
    snaps = snaps[(snaps["season"] == season) & (snaps["offense_snaps"] > 0)].copy()
    snaps["gsis_id"] = snaps["pfr_player_id"].map(by_pfr)
    missing = snaps["gsis_id"].isna()
    snaps.loc[missing, "gsis_id"] = snaps.loc[missing, "player"].map(norm_name).map(by_name)
    snaps = snaps.dropna(subset=["gsis_id"]).drop_duplicates(["game_id", "gsis_id"])
    snaps = snaps[["game_id", "team", "gsis_id", "position", "offense_pct"]].rename(columns={"position": "snap_position"})

    stats = player_week[(player_week["season"] == season) & player_week["player_id"].notna()].rename(
        columns={"player_id": "gsis_id", "player_display_name": "name"})
    stats = stats[["game_id", "team", "gsis_id", "name", "position", "carries", "rushing_yards", "rushing_tds", "targets",
                   "receptions", "receiving_yards", "receiving_tds"]]
    pg = stats.merge(snaps, on=["game_id", "team", "gsis_id"], how="outer")
    pg["position"] = pg["position"].fillna(pg["snap_position"])
    pg["name"] = pg["name"].fillna(pg["gsis_id"].map(current.drop_duplicates("gsis_id").set_index("gsis_id")["display_name"]))
    pg = pg[pg["position"].isin(SKILL)].drop(columns="snap_position")
    stat_cols = ["carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds"]
    pg[stat_cols] = pg[stat_cols].fillna(0).astype(float)
    pg = pg.merge(chances, on=["game_id", "gsis_id"], how="left").fillna({"rz_n": 0.0, "rz_x": 0.0})
    pg = pg.merge(team_games[["game_id", "team", "opponent", "week", "kick", "rush_att", "targets", "rz_n", "rz_x"]].rename(
        columns={"rush_att": "team_rush_att", "targets": "team_targets", "rz_n": "team_rz_n", "rz_x": "team_rz_x"}),
        on=["game_id", "team"])

    # over every game on file: what a game still to be played is priced on (Tables.league_before() for the rest)
    league = league_averages(pg, values)
    return Tables(games=games, team_games=team_games, player_games=pg, players=current, league=league, season=season,
                  rz_plays=rz_plays)


PBP_COLUMNS = ["game_id", "season", "posteam", "rush_attempt", "pass_attempt", "sack", "two_point_attempt",
               "rusher_player_id", "receiver_player_id", "rush_touchdown", "pass_touchdown", "yardline_100"]
PLAYER_WEEK_COLUMNS = ["player_id", "player_display_name", "position", "season", "game_id", "team", "carries",
                       "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds"]
SNAP_COLUMNS = ["game_id", "season", "player", "pfr_player_id", "position", "team", "offense_snaps", "offense_pct"]
GAME_COLUMNS = ["game_id", "season", "week", "gameday", "gametime", "away_team", "home_team", "away_score", "home_score",
                "spread_line", "total_line"]
PLAYER_COLUMNS = ["gsis_id", "display_name", "position", "latest_team", "status", "last_season", "pfr_id"]


def load_tables() -> Tables:
    return build_tables(pbp=nfl.load("pbp", PBP_COLUMNS), player_week=nfl.load("player_week", PLAYER_WEEK_COLUMNS),
                        snaps=nfl.load("snap_counts", SNAP_COLUMNS), games=nfl.load("schedules", GAME_COLUMNS),
                        players=nfl.load("players", PLAYER_COLUMNS), season=nfl.run_info()["current_season"])


# --------------------------------------------------------------- projections


def _weights(count: int, scheme: tuple) -> np.ndarray:
    """Weights for `count` games in oldest-to-newest order (the newest game gets scheme[0])."""
    return np.array(scheme[:count][::-1], dtype=float)


def project_team(t: Tables, team: str, kick, fav: float) -> dict | None:
    """Team plays, runs and targets for a game at `kick`, when the team is favoured by `fav` points."""
    key = (team, kick, round(float(fav), 2))
    if key not in t._team_cache:
        t._team_cache[key] = _project_team(t, team, kick, fav)
    return t._team_cache[key]


def _project_team(t: Tables, team: str, kick, fav: float) -> dict | None:
    recent = t.team_before(team, kick).tail(len(TEAM_WEIGHTS))
    if recent.empty:
        return None
    w = _weights(len(recent), TEAM_WEIGHTS)
    plays = float((w * recent["plays"]).sum() / w.sum())
    base_rate = float((w * recent["rush_att"]).sum() / (w * recent["plays"]).sum())
    usual_fav = float((w * recent["fav"].fillna(0.0)).sum() / w.sum())
    shift = SCRIPT_SLOPE * (float(np.clip(fav, -SCRIPT_CAP, SCRIPT_CAP)) - float(np.clip(usual_fav, -SCRIPT_CAP, SCRIPT_CAP)))
    run_rate = float(np.clip(base_rate + shift, *RUN_RATE_LIMITS))
    runs = plays * run_rate
    targets = (plays - runs) * float((w * recent["targets"]).sum() / (w * recent["dropbacks"]).sum())
    out = {"games": len(recent), "plays": plays, "base_run_rate": base_rate, "run_rate": run_rate, "script_shift": shift,
           "usual_fav": usual_fav, "runs": runs, "targets": targets, "last_kick": recent["kick"].iloc[-1]}
    league = league_volume(t, kick)
    if league:  # the same game on the league's team volume, for the team volume fix (priced_team())
        league_rate = float(np.clip(league["run_rate"] + SCRIPT_SLOPE * float(np.clip(fav, -SCRIPT_CAP, SCRIPT_CAP)), *RUN_RATE_LIMITS))
        league_runs = league["plays"] * league_rate
        out["league"] = {"games": league["games"], "plays": league["plays"], "base_run_rate": league["run_rate"], "run_rate": league_rate,
                         "runs": league_runs, "targets": (league["plays"] - league_runs) * league["targets_per_dropback"]}
    return out


def league_volume(t: Tables, kick) -> dict | None:
    """The league's team volume over every team-game before `kick`: the plays a team runs, its run rate, and its
    targets per dropback. None before the season's first game."""
    if kick not in t._league:
        before = t.team_games[t.team_games["kick"] < kick]
        t._league[kick] = None if before.empty or not before["plays"].sum() or not before["dropbacks"].sum() else {
            "games": len(before), "plays": float(before["plays"].mean()), "run_rate": float(before["rush_att"].sum() / before["plays"].sum()),
            "targets_per_dropback": float(before["targets"].sum() / before["dropbacks"].sum())}
    return t._league[kick]


def priced_team(team_proj: dict) -> dict:
    """The team volume a player's projection is built on: the league's when the team volume fix is on, else the
    team's own last five games."""
    return team_proj["league"] if VOLUME_FIX and "league" in team_proj else team_proj


def team_roles(t: Tables, team: str, kick) -> dict[str, str]:
    """Each player's role on `team` going into a game at `kick`: RB1, RB2, WR1, WR2, WR3, TE1 or TE2. Players are
    ranked by carries (backs) or targets (receivers and tight ends) a game over the team's last five games, or over
    his season with the team when he played fewer than two of those; deeper players take their position's last role."""
    key = (team, kick)
    if key not in t._roles:
        before = t.player_games[(t.player_games["team"] == team) & (t.player_games["kick"] < kick)]
        recent_games = set(t.team_before(team, kick).tail(len(TEAM_WEIGHTS))["game_id"])
        roles = {}
        for position, depth in ROLE_DEPTH.items():
            mine = before[before["position"] == position]
            if mine.empty:
                continue
            column = "carries" if position == "RB" else "targets"
            recent = mine[mine["game_id"].isin(recent_games)].groupby("gsis_id")[column].agg(["mean", "size"])
            season = mine.groupby("gsis_id")[column].mean()
            usage = {gsis: float(recent.at[gsis, "mean"]) if gsis in recent.index and recent.at[gsis, "size"] >= 2 else float(season[gsis])
                     for gsis in season.index}
            for rank, gsis in enumerate(sorted(usage, key=lambda g: -usage[g]), start=1):
                roles[gsis] = f"{position}{min(rank, depth)}"
        t._roles[key] = roles
    return t._roles[key]


def role_of(t: Tables, gsis_id: str, team: str, position: str, kick) -> str | None:
    """His role going into the game; a player with no games for the team yet takes his position's last role."""
    if position not in ROLE_DEPTH:
        return None
    return team_roles(t, team, kick).get(gsis_id) or f"{position}{ROLE_DEPTH[position]}"


def _role_rows(t: Tables) -> pd.DataFrame:
    """Every RB, WR and TE player-game with the role he had going into it and his red-zone numbers in it."""
    if t._role_rows is None:
        rows = []
        players = t.player_games[t.player_games["position"].isin(ROLE_DEPTH)]
        for (game_id, team), played in players.groupby(["game_id", "team"]):
            kick = played["kick"].iloc[0]
            for r in played.itertuples():
                rows.append((r.gsis_id, kick, role_of(t, r.gsis_id, team, r.position, kick), r.rz_x, r.team_rz_x, r.team_rz_n))
        t._role_rows = pd.DataFrame(rows, columns=["gsis_id", "kick", "role", "rz_x", "team_rz_x", "team_rz_n"])
    return t._role_rows


def role_priors(t: Tables, kick) -> dict[str, tuple[float, float]]:
    """For each role, (the share of his team's red-zone value a player in it typically gets, how many effective team
    red-zone plays that prior is worth), from every player-game before `kick`, by empirical Bayes. The typical share
    is the role's pooled share. The strength comes from how much players in the role really differ: the spread of
    their shares beyond what their numbers of red-zone plays alone would give (a beta-binomial fitted by moments,
    with each play counted as the league's "rz_effective" of a plain one, also from the games before `kick`), kept
    inside KAPPA_LIMITS. A role with fewer than five players to learn from gets no prior."""
    if kick not in t._priors:
        rows = _role_rows(t)
        rows = rows[rows["kick"] < kick]
        priors = {}
        for role, part in rows.groupby("role"):
            per = part.groupby("gsis_id")[["rz_x", "team_rz_x", "team_rz_n"]].sum()
            per = per[(per["team_rz_x"] > 0) & (per["team_rz_n"] > 0)]
            if len(per) < 5:
                continue
            typical = float(per["rz_x"].sum() / per["team_rz_x"].sum())
            plays, share = per["team_rz_n"] * t.league_before(kick).get("rz_effective", 1.0), per["rz_x"] / per["team_rz_x"]
            spread = float((plays * (share - typical) ** 2).sum() / plays.sum()) - len(per) * typical * (1 - typical) / float(plays.sum())
            strength = KAPPA_LIMITS[1] if spread <= 0 else typical * (1 - typical) / spread - 1
            priors[role] = (typical, float(min(max(strength, KAPPA_LIMITS[0]), KAPPA_LIMITS[1])))
        t._priors[kick] = priors
    return t._priors[kick]


def shrink_share(raw: float, plays: float, prior: tuple[float, float] | None) -> float:
    """A red-zone share measured over `plays` of the team's red-zone plays, pulled toward the role's prior
    (typical share, strength in plays): his own share counts as much as those plays, the prior as its strength."""
    if prior is None:
        return raw
    typical, strength = prior
    return (plays * raw + strength * typical) / (plays + strength)


def _calibrate(stat: str, raw: float) -> float:
    base, slope = (CALIBRATION_FIX if VOLUME_FIX else CALIBRATION)[stat]
    return base + slope * raw


def _uncalibrate(stat: str, mean: float) -> float:
    """The raw projection that _calibrate() turns into `mean`."""
    base, slope = (CALIBRATION_FIX if VOLUME_FIX else CALIBRATION)[stat]
    return max(0.0, (mean - base) / slope)


def passing_fix(league: dict, target_share: float, catch_rate: float, ypt: float, book: float | None, game_log) -> dict:
    """One player's receiving yards on the league's team pass volume, worked out the way the team volume fix does:
    his share of the league's team targets (`league` is project_team()'s "league"), catches centred by
    CALIBRATION_FIX and moved VOLUME_ANCHOR of the way to the book's receptions line (`book`, None when no book
    posts one), back to targets, then yards at his own efficiency, centred by CALIBRATION_FIX."""
    targets = league["targets"] * target_share
    base, slope = CALIBRATION_FIX["rec"]
    own = base + slope * (targets * catch_rate)
    used = own if book is None else own + VOLUME_ANCHOR * (book - own)
    targets_used = targets if book is None or catch_rate <= 0 else max(0.0, (used - base) / slope) / catch_rate
    mean = CALIBRATION_FIX["rec_yds"][0] + CALIBRATION_FIX["rec_yds"][1] * (targets_used * ypt)
    cv2 = yards_cv2("rec_yds", mean, game_log)
    return {"team": league, "targets": targets, "catches": {"model": own, "market": book, "used": used},
            "rec_yds": mean, "cv2": cv2, "typical": typical_yards("rec_yds", mean, cv2)}


def role_targets(stat: str, proj: dict) -> float:
    """The raw targets a receiving market's role gate (MIN_ROLE) goes by: his share of his own team's, or, for
    receiving yards while the passing fix is on, the targets they are priced on, his share of the league's."""
    return proj["passing"]["targets"] if stat == "rec_yds" and proj["passing_on"] else proj["raw"]["targets"]


def project_player(t: Tables, gsis_id: str, team: str, opponent: str, kick, fav: float, total: float,
                   market: dict | None = None) -> dict | None:
    """Everything the board needs for one player in one game, using only games before `kick`. `market` is what
    the books' attempts and receptions lines say (market_volume()); the yards and touchdown numbers are built on
    carries and catches moved VOLUME_ANCHOR of the way toward it."""
    team_proj = project_team(t, team, kick, fav)
    history = t.player_before(gsis_id, kick)
    history = history[history["team"] == team]
    if team_proj is None or history.empty:
        return None
    recent = history.tail(len(PLAYER_WEIGHTS))
    w = _weights(len(recent), PLAYER_WEIGHTS)
    position = recent["position"].iloc[-1]
    recent_carry = float((w * recent["carries"]).sum() / max((w * recent["team_rush_att"]).sum(), 1e-9))
    recent_target = float((w * recent["targets"]).sum() / max((w * recent["team_targets"]).sum(), 1e-9))
    season_carry = float(history["carries"].sum() / max(history["team_rush_att"].sum(), 1e-9))
    season_target = float(history["targets"].sum() / max(history["team_targets"].sum(), 1e-9))
    carry_share = SHARE_RECENT["carry"] * recent_carry + (1 - SHARE_RECENT["carry"]) * season_carry
    target_share = SHARE_RECENT["target"] * recent_target + (1 - SHARE_RECENT["target"]) * season_target
    snap = recent["offense_pct"].astype(float)
    seen = snap.notna().to_numpy()
    snap_share = float((w[seen] * snap.to_numpy()[seen]).sum() / w[seen].sum()) if seen.any() else None

    # efficiency: his season so far, pulled toward the position average, then blended with the opponent. The
    # averages are the league's before this game (the same numbers as t.league for a game still to be played).
    lg = t.league_before(kick)
    carries, rush_yards = history["carries"].sum(), history["rushing_yards"].sum()
    tgts, recs, rec_yards = history["targets"].sum(), history["receptions"].sum(), history["receiving_yards"].sum()
    pos_key = position if position in lg["catch"] else "WR"
    own_ypc = (rush_yards + PRIOR_CARRIES * lg["ypc"]["RB"]) / (carries + PRIOR_CARRIES)
    own_ypt = (rec_yards + PRIOR_TARGETS * lg["ypt"][pos_key]) / (tgts + PRIOR_TARGETS)
    catch_rate = (recs + PRIOR_TARGETS * lg["catch"][pos_key]) / (tgts + PRIOR_TARGETS)
    allowed = t.defense_before(opponent, kick)
    to_backs, to_position = allowed[allowed["position"] == "RB"], allowed[allowed["position"] == pos_key]
    opp_ypc = (to_backs["rushing_yards"].sum() / to_backs["carries"].sum()
               if to_backs["carries"].sum() >= MIN_OPPONENT_CARRIES else lg["ypc"]["RB"])
    opp_ypt = (to_position["receiving_yards"].sum() / to_position["targets"].sum()
               if to_position["targets"].sum() >= MIN_OPPONENT_TARGETS else lg["ypt"][pos_key])
    ypc = EFFICIENCY_OWN * own_ypc + EFFICIENCY_OPPONENT * opp_ypc
    ypt = EFFICIENCY_OWN * own_ypt + EFFICIENCY_OPPONENT * opp_ypt

    team_used = priced_team(team_proj)  # the team's own last five games, or the league's with the team volume fix
    raw_att = team_used["runs"] * carry_share
    raw_targets = team_used["targets"] * target_share
    # The volume yards and touchdowns are priced on: the model's calibrated carries and catches moved VOLUME_ANCHOR
    # of the way toward the books' lines, then taken back through the calibration to raw carries and targets.
    market = market or {}
    volume = {}
    for stat, own in (("rush_att", _calibrate("rush_att", raw_att)), ("rec", _calibrate("rec", raw_targets * catch_rate))):
        book = market.get(stat)
        volume[stat] = {"model": own, "market": book, "used": own if book is None else own + VOLUME_ANCHOR * (book - own)}
    att_used = raw_att if market.get("rush_att") is None else _uncalibrate("rush_att", volume["rush_att"]["used"])
    targets_used = raw_targets if market.get("rec") is None or catch_rate <= 0 else _uncalibrate("rec", volume["rec"]["used"]) / catch_rate
    raw = {"rush_att": raw_att, "rush_yds": att_used * ypc, "targets": raw_targets, "rec": raw_targets * catch_rate,
           "rec_yds": targets_used * ypt}

    # scoring chances: red-zone share over his last five games, blended with his overall share of touches
    zone = history.tail(len(RED_ZONE_WEIGHTS))
    wz = _weights(len(zone), RED_ZONE_WEIGHTS)
    rz_raw = float((wz * zone["rz_x"]).sum() / max((wz * zone["team_rz_x"]).sum(), 1e-9))
    rz_share_plain = float((wz * zone["rz_n"]).sum() / max((wz * zone["team_rz_n"]).sum(), 1e-9))
    # A few looks over a few games say little, so his own share is pulled toward what his role usually gets,
    # counting as much as the team's red-zone plays in those games, as effective plays (role_priors(), shrink_share()).
    rz_plays = float(zone["team_rz_n"].sum()) * lg.get("rz_effective", 1.0)
    role = role_of(t, gsis_id, team, position, kick)
    rz_prior = role_priors(t, kick).get(role) if RED_ZONE_PRIOR and role else None
    rz_share = shrink_share(rz_raw, rz_plays, rz_prior)
    touch_share = float((att_used + targets_used) / max(team_used["runs"] + team_used["targets"], 1e-9))
    floor, on_red_zone, on_touches = TD_SHARE
    td_share = floor + on_red_zone * rz_share + on_touches * touch_share
    team_tds = implied_team_tds(total / 2 + fav / 2)

    # The same player under the rules exactly as written, kept beside the calibrated numbers so the two can be
    # compared over a season: last-3 shares only, no pull toward the middle, red-zone share alone for touchdowns.
    lit_att, lit_targets = team_proj["runs"] * recent_carry, team_proj["targets"] * recent_target
    literal = {"rush_att": lit_att, "rush_yds": lit_att * ypc, "rec": lit_targets * catch_rate,
               "rec_yds": lit_targets * ypt, "td": rz_raw * team_tds}

    means = {stat: _calibrate(stat, raw[stat]) for stat in ("rush_att", "rush_yds", "rec", "rec_yds")}
    if VOLUME_FIX and market.get("rec") is not None:
        means["rec"] = volume["rec"]["used"]  # with the fix the receptions market is anchored on the book's line too
    # the yards curve for this player: its spread comes partly from his own game log with this team
    cv2 = {"rush_yds": yards_cv2("rush_yds", means["rush_yds"], history["rushing_yards"]),
           "rec_yds": yards_cv2("rec_yds", means["rec_yds"], history["receiving_yards"])}
    typical = {stat: typical_yards(stat, means[stat], cv2[stat]) for stat in cv2}
    # The passing fix: receiving yards alone on the league's team pass volume. It is worked out for every player,
    # and takes the place of the numbers above only while the switch is on (the full fix has priced them that way
    # already). Nothing else in this projection reads it, so every other market stays as it is.
    passing = None if LITERAL_RULES or "league" not in team_proj else passing_fix(
        team_proj["league"], target_share, catch_rate, ypt, market.get("rec"), history["receiving_yards"])
    passing_on = bool(PASSING_FIX and not VOLUME_FIX and passing)
    if passing_on:
        means["rec_yds"], cv2["rec_yds"], typical["rec_yds"] = passing["rec_yds"], passing["cv2"], passing["typical"]

    missed = int((t.team_before(team, kick)["kick"] > recent["kick"].iloc[-1]).sum())  # team games since he last played
    return {
        "gsis_id": gsis_id, "name": recent["name"].iloc[-1], "team": team, "opponent": opponent, "position": position,
        "games_used": len(recent), "games_missed": missed, "team_proj": team_proj, "team_used": team_used, "season_games": len(history),
        "carry_share": carry_share, "target_share": target_share, "snap_share": snap_share,
        "recent_target_share": recent_target, "season_target_share": season_target,
        "snap_last": float(snap.iloc[-1]) if pd.notna(snap.iloc[-1]) else None,
        "snap_before": float(snap.iloc[:-1].mean()) if len(snap) > 1 and snap.iloc[:-1].notna().any() else None,
        "own_ypc": float(own_ypc), "opp_ypc": float(opp_ypc), "ypc": float(ypc),
        "own_ypt": float(own_ypt), "opp_ypt": float(opp_ypt), "ypt": float(ypt), "catch_rate": float(catch_rate),
        "rz_share": rz_share, "rz_raw": rz_raw, "rz_plays": rz_plays, "role": role, "rz_prior": rz_prior,
        "rz_effective": lg.get("rz_effective", 1.0),
        "rz_share_plain": rz_share_plain, "touch_share": touch_share, "td_share": td_share,
        "team_tds": team_tds, "raw": raw, "literal": literal, "cv2": cv2, "typical": typical, "volume": volume,
        "passing": passing, "passing_on": passing_on,
        "rush_att": means["rush_att"], "rush_yds": means["rush_yds"], "rec": means["rec"], "rec_yds": means["rec_yds"],
        "td": td_share * team_tds,
    }


# ------------------------------------------------------------ pricing a slate


def _offers(rows: pd.DataFrame) -> dict[str, dict]:
    """{book: {"line", "over", "under", "yes"}} for one player in one market."""
    out: dict[str, dict] = {}
    for row in rows.itertuples():
        offer = out.setdefault(row.book, {"line": None})
        if pd.notna(row.line):
            offer["line"] = float(row.line)
        offer[str(row.side).lower()] = float(row.price)
    return out


def alt_fair(price: float, main: dict) -> float:
    """The chance a one-sided alt price stands for, with the main market's margin at the same book taken off it
    (`main` is that book's main-line offer; DEFAULT_HOLD when it has no two-sided price)."""
    hold = (american_to_prob(main["over"]) + american_to_prob(main["under"]) - 1.0) if "over" in main and "under" in main else DEFAULT_HOLD
    return american_to_prob(price) / (1.0 + hold)


def _quotes(offers: dict[str, dict], td_fairs: dict[str, float], alts: pd.DataFrame) -> dict[str, dict]:
    """What each book is offering one player in one market at this run, in a leg's own terms:
    {book: {"line", "prices": {side: American price}, "implied": {side: the chance with the vig removed, worked out as
    a leg's "implied_prob" is}, "alts": {alt line: {"price", "implied"}} for the alt overs}}. Nothing is priced from
    it: board.py reads it to log where every leg it has ever listed stands now (the closing log), including the ones
    that are no longer legs."""
    out: dict[str, dict] = {}
    for book, offer in offers.items():
        implied = {}
        if "over" in offer and "under" in offer:
            implied["over"], implied["under"] = devig_two_way(offer["over"], offer["under"])
        if "yes" in offer:
            implied["yes"] = td_fairs.get(book, american_to_prob(offer["yes"]))
        out[BOOK_NAME.get(book, book)] = {"line": offer["line"], "implied": implied, "alts": {},
                                          "prices": {side: int(offer[side]) for side in ("over", "under", "yes") if side in offer}}
    for row in alts[alts["side"] == "Over"].itertuples():
        entry = out.setdefault(BOOK_NAME.get(row.book, row.book), {"line": None, "implied": {}, "alts": {}, "prices": {}})
        entry["alts"][float(row.line)] = {"price": int(row.price), "implied": alt_fair(row.price, offers.get(row.book, {}))}
    return out


def _slate_games(t: Tables, lines: pd.DataFrame) -> list[dict]:
    games = []
    for event_id, rows in lines.groupby("event_id", sort=False):
        first = rows.iloc[0]
        spread, total = rows["home_spread"].mean(), rows["total"].mean()
        if pd.isna(spread) or pd.isna(total):
            continue
        kick = pd.Timestamp(first["commence_time"])
        known = t.games[(t.games["home_team"] == first["home"]) & (t.games["away_team"] == first["away"])
                        & ((t.games["kick"] - kick).abs() < pd.Timedelta(days=3))]
        # Moneylines are not picks. They are carried so a same-game ticket can be anchored on one, priced at
        # the book's own probability with the vig removed (no edge is claimed).
        money: dict[str, dict] = {}
        if "home_ml" in rows.columns:
            for row in rows.itertuples():
                if pd.notna(row.home_ml) and pd.notna(row.away_ml):
                    fair_home, fair_away = devig_two_way(row.home_ml, row.away_ml)
                    book = BOOK_NAME.get(row.book, row.book)
                    money.setdefault(first["home"], {})[book] = {"price": int(row.home_ml), "fair": round(fair_home, 4)}
                    money.setdefault(first["away"], {})[book] = {"price": int(row.away_ml), "fair": round(fair_away, 4)}
        games.append({
            "moneylines": money,
            "event_id": event_id, "game_id": known["game_id"].iloc[0] if len(known) else None,
            "week": int(known["week"].iloc[0]) if len(known) else None, "game": f"{first['away']}@{first['home']}",
            "away": first["away"], "home": first["home"], "kick": kick, "kickoff_utc": kick.isoformat(timespec="minutes"),
            "home_spread": float(spread), "total": float(total),
            "fav": {first["home"]: -float(spread), first["away"]: float(spread)},  # points each team is favoured by
            "implied_points": {first["home"]: float(total) / 2 - float(spread) / 2, first["away"]: float(total) / 2 + float(spread) / 2},
            "blowout": abs(float(spread)) >= BLOWOUT_SPREAD,
            "favorite": first["home"] if spread < 0 else (first["away"] if spread > 0 else None),
        })
    return games


def _status_lookup(status: dict | None) -> tuple[dict, dict, dict]:
    """(by nflverse id, by (name, team), teams) from the status file."""
    if not status:
        return {}, {}, {}
    by_id = {p["gsis_id"]: p for p in status["players"] if p.get("gsis_id")}
    by_name = {(norm_name(p["name"]), p["team"]): p for p in status["players"]}
    return by_id, by_name, status.get("teams", {})


CLEARED_NOTE = "active, was questionable"


def _status_note(entry: dict | None) -> str | None:
    """The note a player's legs keep once the official inactives have cleared him: questionable during the week,
    not on the list, so he plays. It is a tag, not a flag, so it does not mark the leg down; it stays because a
    player coming off an injury can still be on a snap count."""
    if entry and entry.get("status") == "active" and entry.get("cleared_by_inactives"):
        return CLEARED_NOTE
    return None


def _availability(entry: dict | None) -> tuple[str | None, str | None]:
    """(reason to drop, flag to show) for one player's status entry, following the injury gate."""
    if not entry:
        return None, None
    state, practice = entry["status"], entry.get("practice") or {}
    if entry.get("official_inactive"):
        return "is on the official inactives list", None
    if state in ("out", "doubtful", "inactive"):
        return f"is {state}", None
    if state == "questionable":
        if practice.get("none_this_week") is True:
            return "is questionable and has not practised this week", None
        seen = ", ".join(f"{d['level']} {datetime.strptime(d['date'], '%Y-%m-%d').strftime('%a')}" for d in practice.get("seen", []))
        return None, f"questionable ({entry.get('injury') or 'injury not given'}; practice: {seen or 'nothing seen'})"
    return None, None


def price_slate(t: Tables, props: pd.DataFrame, lines: pd.DataFrame, status: dict | None,
                rooting: frozenset[str] | set[str] = frozenset()) -> dict:
    """Turn cached odds into legs, skips and gated players. Nothing here touches the network.

    `rooting` is the set of teams the owner roots for: a leg that wins when one of them does badly is tagged
    "rooting conflict" and otherwise treated like any other leg.
    """
    by_id, by_status_name, status_teams = _status_lookup(status)
    games = _slate_games(t, lines)
    pool = t.players[(t.players["last_season"] == t.season) & ~t.players["status"].isin(NOT_ON_TEAM)]
    legs, skips, gated, notes, projections, priced = [], [], [], [], [], []
    volume_lines: list[dict] = []  # every priced player's attempts and receptions lines, for the private volume log
    td_lines: list[dict] = []  # every anytime TD price for a player the model can project, for the private TD log
    quotes: dict[tuple, dict] = {}  # (game id, player id, market) -> what each book offers him now, see _quotes()
    quotes_unread: dict[tuple, str] = {}  # the same key -> why his prices could not be set down as quotes
    benched: dict[tuple[str, str], set[str]] = {}  # (game, player id) -> sides of his attempts or receptions legs benched as too large
    too_small = quarterback_tds = 0

    for game in games:
        rows = props[props["event_id"] == game["event_id"]]
        teams = (game["away"], game["home"])
        roster = pool[pool["latest_team"].isin(teams)].assign(key=lambda d: d["display_name"].map(norm_name))
        if game["game_id"] is None:
            notes.append(f"{game['game']}: could not find this game in the nflverse schedule")

        # vig on the Yes-only touchdown list: each book's list is brought down to the expected number of scorers
        td_rows = rows[(rows["market"] == "player_anytime_td") & (rows["side"] == "Yes")]
        td_fair = {book: td_devig(grp["price"].map(american_to_prob), game["total"]) for book, grp in td_rows.groupby("book")}

        # who is being priced, and what the model projects for each
        players: dict[str, dict] = {}
        for name in sorted(rows["player"].dropna().unique()):
            if name.endswith(("D/ST", "Defense")):
                continue
            match = roster[roster["key"] == norm_name(name)]
            if len(match) != 1:
                notes.append(f"{game['game']}: {name} " + ("matches no player on either team" if match.empty else "matches more than one player"))
                continue
            who = match.iloc[0]
            team = who["latest_team"]
            opponent = teams[0] if team == teams[1] else teams[1]
            mine = rows[rows["player"] == name]
            proj = project_player(t, who["gsis_id"], team, opponent, game["kick"], game["fav"][team], game["total"],
                                  market=market_volume(mine))
            if proj is None:
                notes.append(f"{game['game']}: {name} has no games with {team} this season, so he is not priced")
                continue
            proj["book_name"] = name
            entry = by_id.get(who["gsis_id"]) or by_status_name.get((norm_name(name), team))
            proj["status"] = entry["status"] if entry else "active"
            proj["drop"], proj["status_flag"] = _availability(entry)
            proj["status_note"] = _status_note(entry)
            players[who["gsis_id"]] = proj
            for market in VOLUME_MARKETS.values():
                for book, offer in _offers(mine[mine["market"] == market]).items():
                    volume_lines.append({"game_id": game["game_id"], "game": game["game"], "kickoff_utc": game["kickoff_utc"],
                                         "player": proj["name"], "player_id": who["gsis_id"], "team": team,
                                         "position": proj["position"], "market_key": market, "book": BOOK_NAME.get(book, book),
                                         "line": offer["line"], "over": offer.get("over"), "under": offer.get("under")})
        # quarterback touchdown props are not priced, so they do not take one of the "popular" places either
        quarterbacks = {p["book_name"] for p in players.values() if p["position"] == "QB"}
        popular_td_rows = td_rows[~td_rows["player"].isin(quarterbacks)]

        # team context: starting QB, and who else on the team has a real role
        team_notes: dict[str, dict] = {}
        for team in teams:
            info = {"drop": None, "flags": [], "notes": [], "roles": []}
            covered = status_teams.get(team)
            if not covered:
                info["flags"].append(f"no status data for {team}")
            else:
                qb = covered["starting_qb"]
                qb_entry = by_id.get(qb.get("gsis_id")) or {"status": qb.get("status", "active"), "practice": {
                    "none_this_week": qb.get("practice_none_this_week"), "seen": []}} if qb.get("status") != "active" else None
                drop, flag = _availability(qb_entry)
                if drop:
                    info["drop"] = f"starting QB {qb['name']} {drop}"
                elif flag:
                    info["flags"].append(f"QB {qb['name']} {flag}")
                if _status_note(by_id.get(qb.get("gsis_id")) or qb):  # a cleared starter: a note on every leg, not a flag
                    info["notes"].append(f"QB {qb['name']} {CLEARED_NOTE}")
                if qb.get("same_as_last_game") is False:
                    info["flags"].append(f"QB change: {qb['name']} is listed first, {qb.get('last_game_passer')} played last game")
            last_kick = t.team_before(team, game["kick"])["kick"].max()
            window = t.team_before(team, game["kick"]).tail(len(TEAM_WEIGHTS))["game_id"]
            mates = t.player_games[(t.player_games["team"] == team) & t.player_games["game_id"].isin(window)]["gsis_id"].unique()
            for mate in mates:
                row = pool[pool["gsis_id"] == mate]
                if row.empty or row.iloc[0]["latest_team"] != team:
                    continue  # no longer with the team
                opponent = teams[0] if team == teams[1] else teams[1]
                role = players.get(mate) or project_player(t, mate, team, opponent, game["kick"], game["fav"][team], game["total"])
                if role is None or role["position"] == "QB" or max(
                        role["carry_share"] / ROLE_SHARE["carry"], role["target_share"] / ROLE_SHARE["target"]) < 1:
                    continue  # quarterbacks are handled by the starting-QB check above
                entry = by_id.get(mate) or by_status_name.get((norm_name(role["name"]), team))
                info["roles"].append({"gsis_id": mate, "name": role["name"], "position": role["position"],
                                      "carry_share": role["carry_share"], "target_share": role["target_share"],
                                      "missed": role["games_missed"], "status": entry["status"] if entry else "active",
                                      "cleared": bool(_status_note(entry))})
            info["last_kick"] = last_kick
            team_notes[team] = info

        for gsis_id, proj in players.items():
            team, info = proj["team"], team_notes[proj["team"]]
            projections.append({"game": game["game"], "typical_rush_yds": proj["typical"]["rush_yds"],
                                "typical_rec_yds": proj["typical"]["rec_yds"], **{k: proj[k] for k in (
                                    "name", "team", "position", "games_used", "carry_share", "target_share", "snap_share",
                                    "rush_att", "rush_yds", "rec", "rec_yds", "td", "status")}})
            player_rows = rows[rows["player"] == proj["book_name"]]
            starter = (proj["snap_share"] or 0) >= STARTER_SNAP_SHARE
            for market, spec in MARKETS.items():
                market_rows = player_rows[player_rows["market"] == market]
                if market_rows.empty or proj["position"] not in spec["positions"]:
                    if not market_rows.empty and spec["stat"] == "td" and proj["position"] == "QB":
                        quarterback_tds += 1
                    continue
                stat, kind = spec["stat"], spec["kind"]
                mean = proj[stat]
                spread = proj["cv2"].get(stat)  # the fitted yards spread; None for counts and touchdowns
                offers = _offers(market_rows)
                td_fairs: dict[str, float] = {}  # book -> the book's own chance of his touchdown, vig removed
                td_priced = None  # the chance his touchdown is priced at: the formula's own moved toward the books'
                if kind == "td":
                    td_fairs = {book: td_fair[book](american_to_prob(offer["yes"])) if book in td_fair else american_to_prob(offer["yes"])
                                for book, offer in offers.items() if "yes" in offer}
                    own = model_probability(stat, None, mean)[0]
                    market_view = sum(td_fairs.values()) / len(td_fairs) if td_fairs else None
                    mixed = td_blend(own, market_view)
                    td_priced = recalibrated(market, mixed, 1.0 - mixed)[0]
                    proj["td_view"] = {"own": own, "market": market_view, "used": mixed}
                    for book, fair in td_fairs.items():
                        td_lines.append({"game_id": game["game_id"], "game": game["game"], "kickoff_utc": game["kickoff_utc"],
                                         "player": proj["name"], "player_id": gsis_id, "team": team, "position": proj["position"],
                                         "book": BOOK_NAME.get(book, book), "price": int(offers[book]["yes"]), "fair_prob": round(fair, 4),
                                         "own_prob": round(own, 4), "model_prob": round(td_priced, 4),
                                         "snap_share": None if proj["snap_share"] is None else round(proj["snap_share"], 3)})
                quoted = (game["game_id"], gsis_id, market)
                try:  # nothing is priced from the quotes, so prices they cannot take in must never stop the pricing
                    quotes[quoted] = _quotes(offers, td_fairs, player_rows[player_rows["market"] == ALT_OF.get(market, "")])
                except Exception as error:  # noqa: BLE001 - the closing log goes without this player's row for one run
                    quotes_unread[quoted] = f"{type(error).__name__}: {error}"
                if ((stat in ("rush_att", "rush_yds") and proj["raw"]["rush_att"] < MIN_ROLE["carries"])
                        or (stat in ("rec", "rec_yds") and role_targets(stat, proj) < MIN_ROLE["targets"])
                        or (stat == "td" and (proj["snap_share"] or 0.0) < PART_TIME_SNAPS)):
                    too_small += 1
                    continue

                # every (book, side) the player can be bet at, with the model's and the book's probability
                options = []
                for book, offer in offers.items():
                    if kind == "td":
                        if "yes" in offer:
                            options.append(("yes", book, None, offer["yes"], td_priced, td_fairs[book]))
                        continue
                    if offer["line"] is None or "over" not in offer or "under" not in offer:
                        continue
                    fair_over, fair_under = devig_two_way(offer["over"], offer["under"])
                    p_over, p_under = recalibrated(market, *model_probability(stat, offer["line"], mean, spread))
                    options.append(("over", book, offer["line"], offer["over"], p_over, fair_over))
                    options.append(("under", book, offer["line"], offer["under"], p_under, fair_under))
                if not options:
                    continue
                side, book, line, price, model_p, fair_p = max(options, key=lambda o: (o[4] - o[5], o[3]))
                edge = model_p - fair_p
                literal_p = literal_probability(stat, line, proj["literal"][stat])[1 if side == "under" else 0]
                priced.append({"id": f"{gsis_id}|{market}|{side}", "player_id": gsis_id, "player": proj["name"], "team": team,
                               "market_key": market, "market": spec["label"], "side": side, "line": line,
                               "book": BOOK_NAME.get(book, book), "price": int(price), "edge": round(edge, 4)})

                # The calibrated model and the rules as written must point the same way for a leg to be trusted
                # fully: the same side of 50% for an over/under, and both above the book's price for a touchdown.
                agrees = literal_agrees(stat, model_p, literal_p, fair_p)
                flags = list(info["flags"])
                if not agrees:
                    flags.append(FLIP_FLAG)
                if kind == "td" and price > LONGSHOT_PRICE:
                    flags.append(LONGSHOT_FLAG)
                elif kind == "td" and not td_range_open(price):
                    flags.append(td_range_flag(price))
                if hold_flag(market, side):
                    flags.append(hold_flag(market, side))
                if proj["status_flag"]:
                    flags.append(proj["status_flag"])
                book_lines = {b: o["line"] for b, o in offers.items() if o["line"] is not None}
                if kind != "td" and len(book_lines) == 2 and abs(book_lines["draftkings"] - book_lines["fanduel"]) > LINE_GAP[kind]:
                    flags.append(f"books differ: DK {book_lines['draftkings']:g}, FD {book_lines['fanduel']:g}")
                if proj["games_used"] < len(PLAYER_WEIGHTS):
                    flags.append(f"only {proj['games_used']} game{'s' if proj['games_used'] != 1 else ''} of history with {team}")
                if proj["games_missed"]:
                    flags.append(f"did not play in {team}'s last {proj['games_missed']} game{'s' if proj['games_missed'] != 1 else ''}")
                if proj["snap_last"] is not None and proj["snap_before"] is not None and abs(proj["snap_last"] - proj["snap_before"]) >= SNAP_JUMP:
                    flags.append(f"snap share moved {proj['snap_before']:.0%} to {proj['snap_last']:.0%}")
                if side == "over" and proj["snap_share"] is not None and proj["snap_share"] < PART_TIME_SNAPS:
                    flags.append(f"part-time role ({proj['snap_share']:.0%} of snaps)")
                # Shares come from the last three games. If a teammate with a real role sat out or came back
                # inside that window, those shares describe a different line-up. Back-testing showed that
                # re-dividing his share by formula makes projections worse, so the leg is flagged instead.
                share_kind = "carry" if stat in ("rush_att", "rush_yds") or (stat == "td" and proj["position"] == "RB") else "target"
                window = len(PLAYER_WEIGHTS)
                for mate in info["roles"]:
                    if mate["gsis_id"] == gsis_id or mate[f"{share_kind}_share"] < ROLE_SHARE[share_kind]:
                        continue
                    gone = mate["status"] in ("out", "doubtful", "inactive")
                    if gone and mate["missed"] < window:
                        flags.append(f"role change: {mate['name']} is {mate['status']} but played in {window - mate['missed']} of the last {window} games")
                    elif not gone and mate["missed"] > 0:
                        flags.append(f"role change: {mate['name']} missed the last {mate['missed']} and "
                                     + ("returns: he is not on the official inactives" if mate.get("cleared") else "may return"))

                is_favorite = game["favorite"] == team
                # Legs share a game script when the same team being ahead helps all of them: that team's backs
                # run more and its players score, it throws less, and the other side runs less and throws more.
                primary = max((m for m in info["roles"] if m["position"] in ("WR", "TE")), key=lambda m: m["target_share"], default=None)
                other = proj["opponent"]
                if stat == "td":
                    ahead = team
                    role = "rb_td" if proj["position"] == "RB" else (
                        "primary_target_td" if primary and primary["gsis_id"] == gsis_id else "td")
                elif stat in ("rush_att", "rush_yds"):
                    ahead, role = (team, "rb_volume") if side == "over" else (other, "rb_volume_under")
                else:
                    ahead, role = (other, "target_volume") if side == "over" else (team, "target_volume_under")
                group = f"{game['game']}: {ahead} ahead"
                conflict = side == "under" and team in rooting  # wins when a team the owner roots for does badly

                shown = proj["typical"][stat] if kind == "yards" else mean
                leg = {
                    "id": f"{gsis_id}|{market}|{side}", "game_id": game["game_id"], "game": game["game"],
                    "kickoff_utc": game["kickoff_utc"], "player": proj["name"], "player_id": gsis_id,
                    "position": proj["position"], "team": team, "opponent": proj["opponent"], "market": spec["label"],
                    "market_key": market, "side": side, "line": line, "book": BOOK_NAME.get(book, book), "price": int(price),
                    "books": {BOOK_NAME.get(b, b): o for b, o in offers.items()}, "projection": round(shown, 2),
                    "average": round(mean, 2), "model_prob": round(model_p, 4), "implied_prob": round(fair_p, 4),
                    "edge": round(edge, 4), "literal_prob": round(literal_p, 4), "literal_agrees": agrees, "tier": None,
                    "flags": flags,
                    # tags are notes that do not mark a leg down: the rooting conflict, and "active, was questionable"
                    "tags": (["rooting conflict"] if conflict else []) + ([proj["status_note"]] if proj["status_note"] else [])
                            + info["notes"],
                    "rooting_conflict": conflict,
                    "status": proj["status"], "correlation_group": group, "correlation_role": role, "starter": starter,
                    # his share of the team's carries plus targets (as priced) and of its targets, for the ticket rules
                    "touch_share": round(proj["touch_share"], 4), "target_share": round(proj["target_share"], 4),
                    # this side at every book that offers it, so a same-game ticket can be priced at one book
                    "offers": [{"book": BOOK_NAME.get(b, b), "line": ln, "price": int(pr), "model_prob": round(mp, 4),
                                "implied_prob": round(fp, 4), "edge": round(mp - fp, 4)}
                               for s, b, ln, pr, mp, fp in options if s == side],
                    "reasoning": _reasoning(stat, side, line, proj, game),
                }
                drop = proj["drop"] and f"{proj['name']} {proj['drop']}" or info["drop"]
                popular = _is_popular(stat, side, proj, players, popular_td_rows)
                if drop:
                    gated.append({"id": leg["id"], "player": proj["name"], "team": team, "market": spec["label"], "reason": drop})
                    if popular:
                        skips.append({**_brief(leg), "kind": "injury", "reason": f"Injury gate: {drop}."})
                    continue
                if edge >= BIG_EDGE:
                    skips.append({**_brief(leg), "kind": "not trusted", "reason": (
                        f"Model edge of {edge:.0%} is too large to trust; the book probably knows something the model does not."
                        + (f" {'; '.join(flags)}." if flags else ""))})
                    if market in VOLUME_MARKETS.values():
                        benched.setdefault((game["game"], gsis_id), set()).add(side)
                    continue
                if kind == "yards" and game["blowout"] and is_favorite and starter:
                    why = (f"Blowout rule: {team} are favoured by {abs(game['home_spread']):g}, so starters may sit late and "
                           "the main yardage line is not used")
                    alt = _alt_line(leg, player_rows, market, offers, mean, stat, proj["literal"][stat], spread)
                    if alt and MIN_EDGE <= alt["edge"] < BIG_EDGE:
                        # the alt leg is an over whichever side the main leg was on, so the hold is judged on its own side
                        held = hold_flag(market, alt["side"])
                        alt["flags"] = ([flag for flag in flags if flag != FLIP_FLAG and not flag.startswith(HOLD_FLAG)]
                                        + ([] if alt["literal_agrees"] else [FLIP_FLAG]) + ([held] if held else [])
                                        + ["blowout: lower alt line in place of the main line"])
                        alt["reasoning"] = f"{why}. {alt['reasoning']} The first-half version is the other option if your book has it."
                        alt["tier"] = "B"
                        legs.append(alt)
                    elif edge >= MIN_EDGE or popular:
                        skips.append({**_brief(leg), "kind": "blowout", "reason": (
                            f"{why}. No alt line with a 5% edge was priced; the first-half version is the other option if "
                            "your book has it.")})
                    continue
                if edge >= MIN_EDGE:
                    leg["tier"] = "A" if edge >= A_TIER_EDGE and not flags else "B"
                    legs.append(leg)
                elif popular:
                    worst = min((o for o in options if o[0] in ("over", "yes")), key=lambda o: o[4] - o[5], default=None)
                    if worst and worst[4] - worst[5] <= SKIP_EDGE:
                        popular_leg = {**leg, "side": worst[0], "line": worst[2], "book": BOOK_NAME.get(worst[1], worst[1]),
                                       "price": int(worst[3]), "model_prob": round(worst[4], 4), "implied_prob": round(worst[5], 4),
                                       "edge": round(worst[4] - worst[5], 4)}
                        skips.append({**_brief(popular_leg), "kind": "popular", "reason": _skip_reason(stat, popular_leg, shown)})

    doubt_volume(legs, benched)
    legs.sort(key=lambda leg: (leg["tier"], -leg["edge"]))
    order = {"popular": 0, "injury": 1, "blowout": 2, "not trusted": 3}
    skips.sort(key=lambda s: (order[s["kind"]], s["edge"] if s["kind"] != "not trusted" else -s["edge"]))
    if quarterback_tds:
        notes.append(f"{quarterback_tds} quarterback anytime TD props were not priced: the touch-share method does "
                     "not describe how a quarterback scores")
    if too_small:
        notes.append(f"{too_small} posted props were not priced because the player's role is too small to trust "
                     f"(under {MIN_ROLE['carries']:g} carries or {MIN_ROLE['targets']:g} targets a game, or under "
                     f"{PART_TIME_SNAPS:.0%} of snaps for a touchdown)")
    return {
        "generated_utc": utc_now().isoformat(timespec="seconds"), "season": t.season,
        "games": [{k: v for k, v in g.items() if k != "kick"} for g in games],
        "legs": legs, "skips": skips, "gated": gated, "notes": sorted(set(notes)), "projections": projections,
        "priced": priced,  # every prop the model put a number on, leg or not: board.py uses it to explain changes
        "volume_lines": volume_lines,
        "td_lines": td_lines,
        "quotes": quotes,  # every price posted for a player the model can project: board.py's closing log reads it
        "quotes_unread": quotes_unread,  # the player markets whose prices could not be set down, and why: board.py warns
    }


def doubt_volume(legs: list[dict], benched: dict[tuple[str, str], set[str]]) -> None:
    """A player's yards and touchdown legs rest on the same carries and catches as his attempts and receptions legs.
    When one of those was benched as too large to trust (`benched`: (game, player id) -> the sides benched), the book
    disagrees with the model about his volume. Every yards leg of his on a benched side, alt lines included, gets
    VOLUME_FLAG and loses A tier, and board.py keeps it out of tickets and boosts. An anytime TD gets it only when
    an over was benched: the model had more volume than the book, so the doubt cuts against the touchdown."""
    for leg in legs:
        sides = benched.get((leg["game"], leg["player_id"]))
        if not sides or VOLUME_FLAG in leg["flags"]:
            continue
        if (leg["market_key"] in YARDS_MARKETS and leg["side"] in sides) or (leg["market_key"] == "player_anytime_td" and "over" in sides):
            leg["flags"].append(VOLUME_FLAG)
            leg["tier"] = "B"


def _brief(leg: dict) -> dict:
    keep = ("id", "game", "player", "team", "position", "market", "side", "line", "book", "price", "projection",
            "model_prob", "implied_prob", "edge")
    return {k: leg[k] for k in keep}


def _is_popular(stat: str, side: str, proj: dict, players: dict[str, dict], td_rows: pd.DataFrame) -> bool:
    """Popular props are the ones most people bet: the shortest touchdown prices and the lead players' overs."""
    mates = [p for p in players.values() if p["team"] == proj["team"]]
    if stat == "td":
        shortest = td_rows.groupby("player")["price"].min().nsmallest(3).index
        return proj["book_name"] in shortest
    if stat in ("rush_att", "rush_yds"):
        backs = [p for p in mates if p["position"] == "RB"]
        return bool(backs) and max(backs, key=lambda p: p["rush_att"])["gsis_id"] == proj["gsis_id"]
    catchers = sorted((p for p in mates if p["position"] in ("WR", "TE")), key=lambda p: -p["rec_yds"])[:2]
    return proj["gsis_id"] in [p["gsis_id"] for p in catchers]


def _skip_reason(stat: str, leg: dict, shown: float) -> str:
    if stat == "td":
        return f"Model gives {leg['model_prob']:.0%} to score, the price implies {leg['implied_prob']:.0%} after vig."
    return (f"Model gives the over {leg['model_prob']:.0%}, the price implies {leg['implied_prob']:.0%} after vig: "
            f"a typical game is about {shown:.1f} against a line of {leg['line']:g}.")


def _alt_line(leg: dict, player_rows: pd.DataFrame, market: str, offers: dict, mean: float, stat: str,
              literal_mean: float, spread: float | None) -> dict | None:
    """Blowout rule: the best lower alt Over, with the main market's margin taken off its one-sided price."""
    alts = player_rows[(player_rows["market"] == ALT_OF.get(market)) & (player_rows["side"] == "Over")
                       & (player_rows["price"] >= ALT_PRICE_FLOOR)]
    main_line = max((o["line"] for o in offers.values() if o["line"] is not None), default=leg["line"])
    alts = alts[alts["line"] < main_line]
    best = None
    for row in alts.itertuples():
        fair = alt_fair(row.price, offers.get(row.book, {}))
        model_p = recalibrated(market, *model_probability(stat, float(row.line), mean, spread))[0]
        if best is None or model_p - fair > best["edge"]:
            book = BOOK_NAME.get(row.book, row.book)
            literal_p = literal_probability(stat, float(row.line), literal_mean)[0]
            # an alt over is an over, so it never profits from the player's own team doing badly
            ahead = leg["team"] if stat == "rush_yds" else leg["opponent"]
            best = {**leg, "id": leg["id"].rsplit("|", 1)[0] + "|over|alt", "side": "over",
                    "tags": [tag for tag in leg["tags"] if tag != "rooting conflict"],
                    "rooting_conflict": False, "correlation_group": f"{leg['game']}: {ahead} ahead",
                    "correlation_role": "rb_volume" if stat == "rush_yds" else "target_volume",
                    "market": leg["market"] + " (alt line)", "line": float(row.line), "book": book, "price": int(row.price),
                    "model_prob": round(model_p, 4), "implied_prob": round(fair, 4), "edge": round(model_p - fair, 4),
                    "literal_prob": round(literal_p, 4), "literal_agrees": literal_agrees(stat, model_p, literal_p, fair),
                    "offers": [{"book": book, "line": float(row.line), "price": int(row.price), "model_prob": round(model_p, 4),
                                "implied_prob": round(fair, 4), "edge": round(model_p - fair, 4)}],
                    "reasoning": f"Alt line {float(row.line):g} at {int(row.price):+d}: model {model_p:.0%} against {fair:.0%} implied."}
    return best


def _reasoning(stat: str, side: str, line: float | None, p: dict, game: dict) -> str:
    tp, team = p.get("team_used", p["team_proj"]), p["team"]
    fav = game["fav"][team]
    role = "favourites" if fav > 0 else "underdogs"
    n = p["games_used"]
    carries, catches = p["volume"]["rush_att"], p["volume"]
    if stat == "rec_yds" and p.get("passing_on"):  # the passing fix: this market alone is on the league's pass volume
        tp, catches = p["passing"]["team"], {"rec": p["passing"]["catches"]}
        spot = "a pick'em" if fav == 0 else f"{abs(fav):g}-point {role}"
        script = (f" Team targets are the league's average for {spot}, not {team}'s own last five games: "
                  f"{tp['plays']:.0f} plays, {tp['run_rate']:.0%} of them runs.")
    elif tp is not p["team_proj"]:  # the team volume fix: the league's team volume, and receptions anchored on the book
        script = (f" Team volume is the league's average for {abs(fav):g}-point {role}, not {team}'s own last five games: "
                  f"{tp['plays']:.0f} plays, {tp['run_rate']:.0%} of them runs.")
        if stat == "rush_att":
            return (f"Projects {p['rush_att']:.1f} carries against {line:g}: about {tp['runs']:.0f} team runs, and he has taken "
                    f"{p['carry_share']:.0%} of {team}'s over his last {n} games.{script}")
        if stat == "rec":
            return (f"Priced on {p['rec']:.1f} catches against {line:g}: {p['target_share']:.0%} of about {tp['targets']:.0f} team "
                    f"targets ({p['season_target_share']:.0%} of {team}'s this season, {p['recent_target_share']:.0%} over his last {n}), "
                    f"at a {p['catch_rate']:.0%} catch rate.{_volume_note(p, ('rec',))}{script}")
    else:
        usual = f"{abs(tp['usual_fav']):.1f}-point {'favourites' if tp['usual_fav'] > 0 else 'underdogs'}"
        script = "" if abs(tp["script_shift"]) < 0.01 else (
            f" Their run rate was {tp['base_run_rate']:.0%} over five games as {usual} on average; as {abs(fav):g}-point "
            f"{role} it is set at {tp['run_rate']:.0%}.")
    if stat == "rush_att":
        return (f"Projects {p['rush_att']:.1f} carries against {line:g}: {team} run about {tp['runs']:.0f} times and he has "
                f"taken {p['carry_share']:.0%} of them over his last {n} games.{script}")
    if stat == "rush_yds":
        return (f"A typical game is about {p['typical']['rush_yds']:.0f} yards against {line:g}: {carries['used']:.1f} carries "
                f"at {p['ypc']:.1f} a carry (his {p['own_ypc']:.1f} blended with the {p['opp_ypc']:.1f} {p['opponent']} allow)."
                f"{_volume_note(p, ('rush_att',))}{script}")
    if stat == "rec":
        return (f"Projects {p['rec']:.1f} catches against {line:g}: {p['target_share']:.0%} of about {tp['targets']:.0f} team "
                f"targets ({p['season_target_share']:.0%} this season, {p['recent_target_share']:.0%} over his last {n}), at a "
                f"{p['catch_rate']:.0%} catch rate.{script}")
    if stat == "rec_yds":
        return (f"A typical game is about {p['typical']['rec_yds']:.0f} yards against {line:g}: {p['target_share']:.0%} of about "
                f"{tp['targets']:.0f} team targets ({p['season_target_share']:.0%} this season, {p['recent_target_share']:.0%} over "
                f"his last {n}) at {p['ypt']:.1f} a target (his {p['own_ypt']:.1f} blended with the {p['opp_ypt']:.1f} "
                f"{p['opponent']} allow).{_volume_note(p, ('rec',), catches)}{script}")
    pulled = "" if p["rz_prior"] is None or abs(p["rz_share"] - p["rz_raw"]) < 0.01 else (
        f" (his own {p['rz_raw']:.0%} over {p['rz_plays'] / p['rz_effective']:.0f} red-zone plays, pulled toward the "
        f"{p['rz_prior'][0]:.0%} {'an' if p['role'].startswith('RB') else 'a'} {p['role']} usually gets)")
    view = p.get("td_view") or {"own": 1 - math.exp(-p["td"]), "market": None, "used": 1 - math.exp(-p["td"])}
    toward = "" if view["market"] is None or abs(view["used"] - view["own"]) < 0.005 else (
        f" Moved {TD_ANCHOR:.0%} of the way to the books' {view['market']:.0%}: {view['used']:.0%}.")
    return (f"The formula gives {view['own']:.0%} to score: {p['rz_share']:.0%} of {team}'s red-zone chances{pulled} and "
            f"{p['touch_share']:.0%} of their touches, with {team} priced for {p['team_tds']:.1f} touchdowns.{toward}"
            f"{_volume_note(p, ('rush_att', 'rec'))}")


def _volume_note(p: dict, stats: tuple[str, ...], volume: dict | None = None) -> str:
    """A sentence on how far the books' attempts and receptions lines moved the volume a leg is priced on (`volume`
    when the leg is priced on other numbers than the projection's own, as receiving yards are with the passing fix)."""
    unit = {"rush_att": "carries", "rec": "catches"}
    volume = volume or p["volume"]
    moved = [(stat, volume[stat]) for stat in stats
             if volume[stat]["market"] is not None and abs(volume[stat]["used"] - volume[stat]["model"]) >= 0.05]
    if not moved:
        return ""
    parts = [f"{v['model']:.1f} {unit[stat]} to {v['used']:.1f} (the book's line says {v['market']:.1f})" for stat, v in moved]
    return f" Volume moved {VOLUME_ANCHOR:.0%} of the way to the market: " + "; ".join(parts) + "."


# ------------------------------------------------------------------ backtest


def backtest(t: Tables, first_week: int = 5) -> pd.DataFrame:
    """Project every past player-game from `first_week` on, using only earlier games, and line it up with what happened."""
    rows = []
    for game in t.team_games[t.team_games["week"] >= first_week].itertuples():
        played = t.player_games[(t.player_games["game_id"] == game.game_id) & (t.player_games["team"] == game.team)]
        for actual in played.itertuples():
            proj = project_player(t, actual.gsis_id, game.team, game.opponent, game.kick, game.fav, game.total_line)
            if proj is None or proj["games_missed"]:
                continue  # the board only prices players who are in their current role
            rows.append({
                "week": game.week, "position": actual.position, "raw_targets": proj["raw"]["targets"],
                "raw_rush_att": proj["raw"]["rush_att"], "raw_rush_yds": proj["raw"]["rush_yds"], "raw_rec": proj["raw"]["rec"],
                "raw_rec_yds": proj["raw"]["rec_yds"], "p_rush_att": proj["rush_att"], "p_rush_yds": proj["rush_yds"],
                "p_rec": proj["rec"], "p_rec_yds": proj["rec_yds"], "p_td": proj["td"],
                "cv2_rush_yds": proj["cv2"]["rush_yds"], "cv2_rec_yds": proj["cv2"]["rec_yds"],
                "td_red_zone_only": proj["rz_raw"] * proj["team_tds"], "rz_share": proj["rz_share"], "rz_raw": proj["rz_raw"],
                "role": proj["role"], "gsis_id": actual.gsis_id, "game_id": game.game_id, "touch_share": proj["touch_share"],
                "target_share": proj["target_share"],
                "a_rush_att": actual.carries, "a_rush_yds": actual.rushing_yards, "a_rec": actual.receptions,
                "a_rec_yds": actual.receiving_yards, "a_td": float(actual.rushing_tds + actual.receiving_tds > 0),
            })
    return pd.DataFrame(rows)


def print_backtest(t: Tables) -> None:
    bt = backtest(t)
    backs = (bt["position"] == "RB") & (bt["raw_rush_att"] >= 6)
    checks = [("rush attempts", "rush_att", backs, "RB, 6+ carries"), ("rush yards", "rush_yds", backs, "RB, 6+ carries"),
              ("receptions", "rec", bt["position"].isin(["RB", "WR", "TE"]) & (bt["raw_targets"] >= 3), "3+ targets"),
              ("receiving yards", "rec_yds", bt["position"].isin(["WR", "TE"]) & (bt["raw_targets"] >= 3), "WR/TE, 3+ targets")]
    print(f"\nBACKTEST | season {t.season} | weeks {int(bt['week'].min())}-{int(bt['week'].max())} | {len(bt):,} player-games, "
          "each projected from earlier games only")
    print("\n1. are the projections centred? (players with a real role)")
    print(f"  {'stat':<17}{'who':<19}{'n':>5}{'raw rules':>11}{'calibrated':>12}{'actual':>8}{'avg miss':>10}")
    for label, stat, mask, who in checks:
        s = bt[mask]
        print(f"  {label:<17}{who:<19}{len(s):>5}{s[f'raw_{stat}'].mean():>11.2f}{s[f'p_{stat}'].mean():>12.2f}"
              f"{s[f'a_{stat}'].mean():>8.2f}{(s[f'a_{stat}'] - s[f'p_{stat}']).abs().mean():>10.2f}")
    print("\n2. are the probabilities honest? a line set below, at and above each player's projection:")
    print(f"  {'stat':<17}{'line vs projection':<20}{'over happened':>14}{'model said':>12}{'literal rules said':>20}")
    for label, stat, mask, _ in checks:
        s = bt[mask]
        spreads = s[f"cv2_{stat}"] if f"cv2_{stat}" in s else [None] * len(s)
        for offset in (-0.25, 0.0, 0.25):
            lines = np.floor(s[f"p_{stat}"] * (1 + offset)) + 0.5
            said = np.mean([model_probability(stat, line, mean, cv2)[0]
                            for line, mean, cv2 in zip(lines, s[f"p_{stat}"], spreads)])
            if stat in DISPERSION:
                literal = np.mean([count_over_under(line, max(mean, 1e-6))[0] for line, mean in zip(lines, s[f"raw_{stat}"])])
            else:
                literal = np.mean([normal_over_under(line, mean, SIGMA[stat][0] + SIGMA[stat][1] * mean)[0]
                                   for line, mean in zip(lines, s[f"raw_{stat}"])])
            print(f"  {label:<17}{f'{offset:+.0%}':<20}{(s[f'a_{stat}'] > lines).mean():>14.1%}{said:>12.1%}{literal:>20.1%}")
    print("\n3. yards: the right-skewed gamma curve and the normal curve, on the same projections")
    offsets = (-0.5, -0.25, 0.0, 0.25, 0.5)
    for label, stat, mask, _ in checks:
        if stat not in SIGMA:
            continue
        s = bt[mask]
        means, spreads, actual = s[f"p_{stat}"].to_numpy(), s[f"cv2_{stat}"].to_numpy(), s[f"a_{stat}"].to_numpy()
        table = {"happened": [], "gamma": [], "normal": []}
        miss = {"gamma": [], "normal": []}
        for offset in offsets:
            lines = np.floor(means * (1 + offset)) + 0.5
            over = actual > lines
            said = {"gamma": np.array([gamma_over_under(line, max(mean, 1e-6), cv2)[0] for line, mean, cv2 in zip(lines, means, spreads)]),
                    "normal": np.array([normal_yards_over_under(stat, line, mean)[0] for line, mean in zip(lines, means)])}
            table["happened"].append(over.mean())
            for curve in said:
                table[curve].append(said[curve].mean())
                miss[curve].append(((said[curve] - over) ** 2).mean())
        print(f"  {label} (n={len(s)}): chance of the over at a line set this far from the projection")
        print(f"    {'':<22}" + "".join(f"{f'{offset:+.0%}':>9}" for offset in offsets) + f"{'Brier score':>14}")
        print(f"    {'over happened':<22}" + "".join(f"{value:>9.1%}" for value in table["happened"]))
        for curve in ("gamma", "normal"):
            name = f"{curve} ({'in use' if YARDS_CURVE[stat] == curve else 'not in use'})"
            print(f"    {name:<22}" + "".join(f"{value:>9.1%}" for value in table[curve]) + f"{np.mean(miss[curve]):>14.4f}")
        for position, offset in ((3, 0.25), (4, 0.5)):
            print(f"    under at a line {offset:.0%} above the projection: happened {1 - table['happened'][position]:.1%} | "
                  f"gamma says {1 - table['gamma'][position]:.1%} | normal says {1 - table['normal'][position]:.1%}")
    print("  A lower Brier score is better. Under legs sit at lines above the projection, so the last two rows of each")
    print("  block show what the choice of curve does to under edges.")
    print("\n4. anytime TD: how often players the model put in each range actually scored (RB, WR and TE; quarterbacks are not priced)")
    td = bt[bt["position"].isin(MARKETS["player_anytime_td"]["positions"])].copy()
    td["said"], td["literal"] = 1 - np.exp(-td["p_td"]), 1 - np.exp(-td["td_red_zone_only"])
    print(f"  {'model range':<14}{'n':>5}{'model said':>12}{'scored':>9}   |  {'red-zone share only':<21}{'n':>5}{'said':>8}{'scored':>9}")
    edges = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0]
    for lo, hi in zip(edges, edges[1:]):
        a, b = td[(td["said"] > lo) & (td["said"] <= hi)], td[(td["literal"] > lo) & (td["literal"] <= hi)]
        left = f"{len(a):>5}{a['said'].mean():>12.1%}{a['a_td'].mean():>9.1%}" if len(a) else f"{0:>5}{'-':>12}{'-':>9}"
        right = f"{len(b):>5}{b['literal'].mean():>8.1%}{b['a_td'].mean():>9.1%}" if len(b) else f"{0:>5}{'-':>8}{'-':>9}"
        print(f"  {f'{lo:.0%}-{hi:.0%}':<14}{left}   |  {'':<21}{right}")
    print("\n5. tested and not adopted: taking shares only from the games since a long-term absence began")
    for line in absence_window_check(t):
        print(f"  {line}")
    print("\nThe calibration constants were fitted on these same weeks, so this is a fit check, not a forecast test.")


def absence_window_check(t: Tables, first_week: int = 5) -> list[str]:
    """Back-test of an idea that is NOT in the model, kept so it can be re-checked as the season goes on.

    The idea: when a teammate with a real role has been out for at least one game and is still out, take
    everyone else's share only from the games since his absence began (the latest absence if several),
    instead of the model's shares. Each is scored against the share the player actually got.
    """
    rows = []
    for game in t.team_games[t.team_games["week"] >= first_week].itertuples():
        prior = t.player_games[(t.player_games["team"] == game.team) & (t.player_games["kick"] < game.kick)]
        if prior.empty:
            continue
        last_team_kick = prior["kick"].max()
        now = t.player_games[(t.player_games["game_id"] == game.game_id) & (t.player_games["team"] == game.team)]
        per = prior.groupby("gsis_id").agg(position=("position", "last"), carries=("carries", "sum"),
                                           runs=("team_rush_att", "sum"), targets=("targets", "sum"),
                                           throws=("team_targets", "sum"), last=("kick", "max"))
        absent = per[~per.index.isin(now["gsis_id"]) & (per["last"] < last_team_kick)]
        starts = {
            "carry": absent[(absent["position"] == "RB") & (absent["carries"] / absent["runs"] >= ROLE_SHARE["carry"])]["last"].max(),
            "target": absent[absent["targets"] / absent["throws"] >= ROLE_SHARE["target"]]["last"].max(),
        }
        if pd.isna(starts["carry"]) and pd.isna(starts["target"]):
            continue
        for actual in now.itertuples():
            proj = project_player(t, actual.gsis_id, game.team, game.opponent, game.kick, game.fav, game.total_line)
            if proj is None or proj["games_missed"]:
                continue
            mine = prior[prior["gsis_id"] == actual.gsis_id]
            for kind, stat, total, team_now, positions, floor in (
                    ("carry", "carries", "team_rush_att", game.rush_att, ("RB",), 0.08),
                    ("target", "targets", "team_targets", game.targets, ("RB", "WR", "TE"), 0.05)):
                if pd.isna(starts[kind]) or actual.position not in positions or proj[f"{kind}_share"] < floor:
                    continue
                since = mine[mine["kick"] > starts[kind]]
                if since.empty or not since[total].sum():
                    continue
                rows.append({"kind": kind, "model": proj[f"{kind}_share"], "since": since[stat].sum() / since[total].sum(),
                             "actual": getattr(actual, stat) / max(team_now, 1), "games": len(since)})
    found = pd.DataFrame(rows)
    lines = []
    for kind in ("target", "carry"):
        s = found[found["kind"] == kind] if len(found) else found
        if len(s) < 20:
            lines.append(f"{kind} share: too few cases to judge yet ({len(s)})")
            continue
        miss_model, miss_since = (s["model"] - s["actual"]).abs().mean(), (s["since"] - s["actual"]).abs().mean()
        verdict = "the model's shares are closer" if miss_model <= miss_since else "the since-absence window is closer"
        lines.append(f"{kind + ' share':<13} n={len(s):>4}  average miss: model's shares {miss_model:.3f}, since-absence window "
                     f"{miss_since:.3f}  ->  {verdict}")
    return lines


# ----------------------------------------------------------------------- CLI


def print_slate(result: dict) -> None:
    print(f"\nMODEL | {az(utc_now())} | season {result['season']} | {len(result['games'])} game(s) priced from cached odds")
    for game in result["games"]:
        kick = datetime.fromisoformat(game["kickoff_utc"])
        points = ", ".join(f"{team} {pts:.1f}" for team, pts in game["implied_points"].items())
        print(f"\n{game['game']} | {az(kick)} | {game['home']} {game['home_spread']:+g}, total {game['total']:g} | implied points: {points}"
              + (" | BLOWOUT RULE ON" if game["blowout"] else ""))
        table = [p for p in result["projections"] if p["game"] == game["game"]]
        print(f"  {'player':<22}{'pos':<4}{'team':<5}{'gms':>3}{'carry%':>8}{'tgt%':>7}{'snap%':>7}{'carries':>9}{'rush yd':>9}"
              f"{'catches':>9}{'rec yd':>8}{'TD%':>6}  status")
        for p in sorted(table, key=lambda p: (p["team"], -(p["rush_att"] + p["rec"]))):
            snap = f"{p['snap_share']:.0%}" if p["snap_share"] is not None else "-"
            print(f"  {p['name'][:21]:<22}{p['position']:<4}{p['team']:<5}{p['games_used']:>3}{p['carry_share']:>8.0%}"
                  f"{p['target_share']:>7.0%}{snap:>7}{p['rush_att']:>9.1f}{p['typical_rush_yds']:>9.0f}{p['rec']:>9.1f}"
                  f"{p['typical_rec_yds']:>8.0f}{1 - math.exp(-p['td']):>6.0%}  {p['status']}")
    print(f"\nLEGS with an edge of {MIN_EDGE:.0%} or more: {len(result['legs'])}")
    for leg in result["legs"]:
        line = "" if leg["line"] is None else f" {leg['line']:g}"
        print(f"  [{leg['tier']}] {leg['player']} ({leg['team']} {leg['position']}) {leg['side']}{line} {leg['market']} "
              f"{leg['book']} {leg['price']:+d} | model {leg['model_prob']:.1%} vs {leg['implied_prob']:.1%} = edge {leg['edge']:+.1%}"
              f" | literal {leg['literal_prob']:.1%}")
        print(f"        {leg['reasoning']}")
        if leg["flags"]:
            print(f"        flags: {'; '.join(leg['flags'])}")
        if leg["tags"]:
            print(f"        tags: {'; '.join(leg['tags'])}")
        print(f"        script: {leg['correlation_group']} [{leg['correlation_role']}]")
    print(f"\nSKIPS: {len(result['skips'])}")
    for skip in result["skips"]:
        line = "" if skip["line"] is None else f" {skip['line']:g}"
        print(f"  [{skip['kind']}] {skip['player']} ({skip['team']}) {skip['side']}{line} {skip['market']} {skip['book']} "
              f"{skip['price']:+d}: {skip['reason']}")
    print(f"\nDROPPED BY THE INJURY GATE: {len(result['gated'])}")
    for reason in sorted({g["reason"] for g in result["gated"]}):
        print(f"  {reason}")
    if result["notes"]:
        print("\nnotes:")
        for note in result["notes"]:
            print(f"  - {note}")


def shadow_legs(t: Tables, props: pd.DataFrame, lines: pd.DataFrame, status: dict | None,
                rooting: frozenset[str] | set[str] = frozenset()) -> dict | None:
    """The shadow run: the same slate priced with the passing fix on, and the legs that version would list in the
    markets the fix changes (SHADOW_MARKETS; every other leg is the board's own). Returns {"switch", "legs",
    "error"}, or None when there is nothing to shadow: the fix is already on, or the rules as written are in use.
    The board is already priced when this runs and must not be lost to it, so a failure is caught and handed back
    as "error" with "legs" None."""
    if PASSING_FIX or VOLUME_FIX or LITERAL_RULES:
        return None
    globals()["PASSING_FIX"] = True
    try:
        shadow = price_slate(t, props, lines, status, rooting=rooting)
        return {"switch": SHADOW_SWITCH, "legs": [leg for leg in shadow["legs"] if leg["market_key"] in SHADOW_MARKETS], "error": None}
    except Exception as error:  # noqa: BLE001 - whatever went wrong, the board itself stands
        return {"switch": SHADOW_SWITCH, "legs": None, "error": f"{type(error).__name__}: {error}"}
    finally:
        globals()["PASSING_FIX"] = False


def run() -> dict:
    """Price the cached odds with the cached status, and price them again for the shadow run. Used by board.py."""
    try:
        status = fetch_status.load()
    except FileNotFoundError:
        status = None
    config = load_config()
    load_settings(config)
    load_recalibration(config)
    tables, props, lines, rooting = load_tables(), fetch_odds.props(), fetch_odds.game_lines(), frozenset(config["rooting_teams"])
    result = price_slate(tables, props, lines, status, rooting=rooting)
    result["shadow"] = shadow_legs(tables, props, lines, status, rooting)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Price the cached slate, or back-test the projections.")
    parser.add_argument("--backtest", action="store_true", help="check the projections against past weeks")
    parser.add_argument("--literal", action="store_true", help="use the rules exactly as written, with no calibration")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.literal:
        use_literal_rules()
        print("LITERAL RULES: calibration off (last-3 shares only, pure Poisson, normal centred on the average, red-zone share only)")
    if args.backtest:
        print_backtest(load_tables())
        return 0
    print_slate(run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
