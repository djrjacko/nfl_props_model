# NFL prop model and picks board

An automatic board of NFL player prop picks. An outside scheduler starts it on GitHub Actions several
times a day, it writes JSON into `docs/`, and GitHub Pages serves a phone-friendly page that reads that
JSON. It re-runs once inactives are due before each kickoff and says what changed.

This is a personal model. Its probabilities have been checked against results, not against the books'
lines, so whether its edges are real can only be judged from its record over time: the History tab.

## How a run works

Each run does these steps in order, only for games kicking off in the look-ahead window (the `hours` the
run is started with: 60 for every automatic run):

| Step | Script | What it does |
|---|---|---|
| 1 | `src/fetch_nflverse.py` | Downloads nflverse files: weekly player stats, play by play, snap counts, depth charts, injuries, the schedule and the player id table. Stops if a column the model needs has disappeared. |
| 2 | `src/fetch_odds.py --pull` | The Odds API: spreads, totals and moneylines, then props for each game (rush attempts, rush yards, receptions, receiving yards, anytime TD) from DraftKings and FanDuel only. Games with a spread of 10 or more also get alt yardage lines. Logs every credit spent. Each props call also names eight more books at no extra cost; their lines go to the private record and never to the board (see "The private price logs"). |
| 3 | `src/fetch_status.py` | ESPN's public JSON for who is out, doubtful, questionable or inactive and who the starting QB is, with nflverse as the fallback. From 90 minutes before kickoff it also logs ESPN's game-day inactives list, which is not used (see The official inactives). |
| 4 | `src/fetch_weather.py` | Open-Meteo's forecast for the kickoff of each open-air game: temperature, wind, gusts and the chance and amount of rain or snow. One free call, no key. If it fails, the board is built without weather. Nothing is priced with it (see The weather). |
| 5 | `src/board.py` | Runs `src/model.py` and writes the board files. The model prices the slate twice: once for the board, and once with the passing fix on for the shadow log, which is never shown (see "The passing fix"). It also logs the tickets the board suggests and, in the private price logs, where the book that first listed each leg has it priced now (see Grading). |
| 6 | `src/grade.py` | In the 9:07 PM run only: grades every leg and skip whose game is final, the shadow run's legs beside them, which way each leg's line had gone by the close and the suggested tickets as whole tickets (see Grading). No Odds API calls, and a problem here never stops the board. |

Outputs:

- `docs/picks.json` everything the site shows: the slate (each game with its lines, both teams' records, the
  stadium and roof, the forecast for its kickoff, and the skill players who are out or questionable), the legs, the
  skips, the same-game
  tickets for the whole slate and for each game, and the boosts
- `docs/board.txt` the same board as plain text
- `docs/changes.json` what changed since the previous run: each change as a sentence, and the same change in
  pieces (game, player, bet, old, new) so the site can file it under its game
- `docs/notices.json` written by the pregame check, not by a run: a notice when a run after inactives was
  given up on (usually empty)
- `logs/picks_log.csv` one row per recommended leg per run
- `logs/skips_log.csv` one row per skip per run
- `logs/slate_log.csv` one row per game per run, with the spread and total that run saw, any refit it
  priced with, and whether it priced the shadow as well; it tells the grader which run was the last before
  each kickoff, even one that listed no leg
- `logs/graded.csv` every leg and skip the board has listed, graded once its game is final, each leg with
  which way its line had gone by the close (toward it, against it or no move) and not the closing price
- `logs/tickets_log.csv` one row per run for each leg of every ticket the board suggests: the two-leg and
  three-leg lists and each boost's pick, with the ticket's book and price
- `logs/tickets_graded.csv` the tickets from the last run before each kickoff, graded as whole tickets
- `logs/shadow_log.csv` one row per run for each receiving yards leg the shadow run would have listed;
  none of them is shown on the board (see "The passing fix")
- `logs/shadow_graded.csv` the shadow run's legs, graded once their game is final
- `private_logs/volume_log.csv` every priced player's rush attempts and receptions lines, a row each time
  a line is new or moves, for back-testing the volume anchor (see Volume)
- `private_logs/td_log.csv` every anytime TD price for a back, receiver or tight end the model can project,
  a row each time a price is new or moves, for back-testing touchdowns against the books (see Touchdowns
  against the books)
- `private_logs/closing_log.csv` one row per run for every leg the board has ever listed for a game on the
  slate, still listed or not: the line and price at the book that first listed it, as that run saw them.
  The row from the last run before kickoff is the leg's closing price (see Grading)
- `private_logs/closing_graded.csv` written by the grader from that log: every graded leg with its closing
  book, line and price

Those last four hold the books' prices, so they are not in this repository: see "The private price logs".
- `docs/record.json` the official record for the History tab (see Grading)
- `logs/odds_credits.csv` one row per paid Odds API call
- `logs/practice_log.csv` practice participation seen each run, used for the "no practice this week" gate
- `logs/weather_log.csv` one row per game per run: the roof and, for an open-air game, the forecast that
  run showed (see The weather)

## The model

Only these props: RB rushing attempts, RB rushing yards, RB/WR/TE receptions, WR/TE receiving yards, and
anytime touchdown for running backs, receivers and tight ends. No game totals, no QB passing props and no
QB anytime touchdowns.

1. **Team volume.** Plays and run rate over the team's last 5 games, recency weighted. The run rate moves
   0.3 points per point of spread, relative to the spreads those 5 games were played at.
2. **Player volume.** Team volume times the player's share. Carry share is his last 3 games (weights
   50/30/20). Target share is 30% last 3 games and 70% season.
3. **Yards.** Volume times efficiency, where efficiency is 60% the player's own and 40% what the opponent
   has allowed to his position.
4. **Anytime TD.** His share of the team's scoring chances times the touchdowns the spread and total imply.
   His red-zone share is pulled toward what his role usually gets (RB1, RB2, WR1 to WR3, TE1, TE2), so a
   few looks cannot make a backup a big red-zone option (see "Touchdowns" below). The chance a touchdown
   is priced at is that formula's own moved half way toward the books' price with the vig removed (a
   quarter of the way until 2026-12-18; see "Touchdowns against the books"). A quarterback's anytime TD
   is not priced: a share of
   touches does not describe how a quarterback scores, so those props are left off every tier and ticket
   and counted in the board's notes.
5. **Probability and edge.** Counts use a Poisson-family distribution. Rushing yards use a right-skewed
   gamma curve and receiving yards a normal curve centred on the typical game (see "The yards curves"
   below). Edge is the model probability minus the book's probability with the vig removed. Anytime TD is
   priced Yes-only, so its vig is removed by scaling each game's list to the expected number of different
   scorers.
6. **Legs.** Edge of 5% or more, at the better of the two books. A tier is 8% or more with no flags; B tier
   is 5% to 8% or any flag. Edges of 20% or more are listed as "not trusted" instead of offered, and a
   player needs a real role (6 carries or 3 targets a game, 35% of snaps for a touchdown).
   **The two models must agree.** Every leg is also priced by the rules exactly as written. For an over or
   an under, the calibrated probability and the as-written one must fall on the same side of 50%; for a
   touchdown, both must be above the book's probability. A leg that fails gets the flag "calibration
   flips the literal lean", which puts it in B tier and keeps it out of every ticket and boost.
   **Longshot touchdowns.** An anytime TD priced longer than +500 is never A tier: it gets the flag
   "longshot TD: longer than +500".
   **Unproven TD price ranges.** Until the model beats the book on touchdowns at a range of prices, an
   anytime TD priced there is never A tier and never part of a boost. Today that is everything from +200
   up. From +200 to +500 the leg gets the flag "unproven TD price range"; over +500 it already has the
   longshot flag.
   **Legs on hold.** A market and side that is losing for a reason not yet fixed is held: its legs stay on
   the board and are still graded, but they are B tier at most (flag "on hold") and go into no same-game
   ticket or boost. Receptions are held on both sides since 2026-12-07 (see "Receptions on hold"), and
   rush attempts, rush yards and receiving yards overs since 2026-12-18, each flagged with its record in
   the two-season back-test (see "Every over on hold"). So every over is held. An anytime TD is not an
   over and is not held.
7. **Injury gate.** A leg is dropped when the player or his starting QB is out, doubtful, inactive, or
   questionable with practice evidence this week that is all "did not practice". Questionable players are
   flagged. The official inactives are read but not used yet, because no source of the official list is
   trusted (see "The official inactives" under Schedule).
8. **Blowout rule.** With a spread of 10 or more, the favourite's starters do not get the main yardage
   line; the board offers a lower alt line if one has an edge, and says so. TD legs are unaffected.
9. **Game scripts.** Legs are grouped by which team being ahead helps them, and same-game tickets are built
   inside a group, one leg per player, at one book. Tickets are ranked by expected profit per unit staked:
   the chance every leg hits, taken as independent, times the decimal price, less the stake. Each ticket
   shows it. An anytime TD joins a ticket only if the player has at least 8% of his team's touches or of
   its targets.
10. **The anchor rule.** Every ticket starts from an anchor leg: a running back's rush attempts or rush
    yards over, an anytime TD priced +500 or shorter at the ticket's book, or a team moneyline. The other
    legs come from the same game script, so no ticket is made of unders alone. The model has no view on who
    wins a game, so a moneyline is carried at the book's own probability with the vig removed: it adds no
    edge and is marked that way on the ticket. Set `require_anchor` to `false` in `config.json` to go back
    to "any legs that share a game script". A leg on hold goes into no ticket, so while the rush overs are
    held (since 2026-12-18) a ticket starts from an anytime TD or a moneyline, and the board's anchor line
    says so.
11. **Boosts.** The 50% boost goes to the 2-leg ticket priced +150 to +250, and the 100% boost to the 3-leg
    ticket priced +300 to +400, with the most expected profit per unit staked at the boosted price. (Until
    2026-11-30 the 50% boost took the likeliest ticket instead.) The same anchor leg is never on both. A
    ticket holding an anytime TD priced +200 or longer is still listed as a parlay, but it is not offered
    for a boost.

### The calibration layer

The rules above were back-tested on 2026 weeks 5 to 11, projecting each player-game from earlier games
only. As written they ran high and were too sure of themselves, so a calibration layer sits on top:
projections are pulled toward the middle, counts use a negative binomial instead of a pure Poisson, the
yards curves are built around the typical game instead of the average, target share leans on the season,
and the touchdown share blends red-zone share with overall touches. Every leg also carries a "literal"
probability, which is the same bet priced by the rules exactly as written, so the two can be compared over
a season.

```
python src/model.py --backtest   # the evidence, recomputed from current data
python src/model.py --literal    # price the cached slate with the rules as written
```

Two ideas were tested and left out because they made the back-test worse: handing an absent teammate's
share to the others, and taking shares only from the games since a long-term absence began. Those
situations are flagged instead. The second comparison is reprinted by `--backtest`.

### League averages: earlier games only

A player's own yards a carry, catch rate and yards a target are pulled toward the league's averages for his
position, and how much a red-zone look counts as evidence is a league figure too. Since 2026-12-08 those
come from the games before the kickoff being priced. Until then they came from every game in the files.

- **The board is priced exactly as before.** For a game still to be played, every game in the files is
  before it. The cached slate came out the same to the last decimal with the old code and the new.
- **A back-test now sees only what the board would have seen.** A back-test prices games already played,
  and until this change each was priced with averages that included the games after it. The averages
  before each week sit close to the full-season ones (running backs 4.09 to 4.18 yards a carry against
  4.17, receivers 8.05 to 8.32 yards a target against 8.19), except running backs' yards a target early
  on (5.38 before week 5 against 5.80).
- **Every back-test was rerun the same day and no conclusion changed.** Raw projections moved by about a
  tenth of a yard (rushing yards 56.12 to 56.07 a game, receiving yards 46.14 to 46.03). The curve
  comparison, the touchdown back-test's verdicts, the volume anchor's ranking and the autopsy read as they
  did. The team volume back-test has its own account, in its section.
- **The fitted lines were left alone.** `CALIBRATION` and `CALIBRATION_FIX` were fitted with the old
  averages. Fitted again with the new ones they differ by about a tenth of a yard and a hundredth of a
  catch at the average projection. Changing them would change the board's prices for that, so the team
  volume back-test now prints "CHANGE IT" beside three of the four `CALIBRATION_FIX` lines and they stay.

### The yards curves

Yards are lopsided: a few big games pull the average up, and only about 42% of results beat the
projection. Two curves deal with that, and `YARDS_CURVE` in `model.py` says which one each stat uses:

- **Rushing yards use a gamma curve** whose average is the calibrated projection. Its spread is the
  league-wide spread moved toward the player's own game log, with the log counting as its number of games
  against 12 games of the league figure. A game log on its own understates how far a projection can miss,
  and fitting on it alone made the back-test worse.
- **Receiving yards use a normal curve** centred on the typical game (about 0.86 of the average), with the
  league-wide spread.

Both curves were tried for both stats on 2026 weeks 5 to 11 (`--backtest` prints them side by side,
section 3), and so was a log normal, which did worse than either:

- **Rushing yards:** the gamma is closer. At a line 50% above the projection the under hit 80.8% of the
  time; the gamma says 82.2%, the normal 83.5%. For backs projected for 50 yards or more the normal
  overstates unders by 6 to 7 points and the gamma by about 3.5.
- **Receiving yards:** about level overall, but for players projected under 40 yards the gamma makes
  unders more likely than the results support. At a line 25% above the projection the under hit 67.8%;
  the gamma says 71.2%, the normal 66.9%. That is why receiving yards stayed on the normal.
- **Neither curve removes the under lean.** A lopsided curve puts the typical game below the average,
  which is what makes unders likely in the first place. Both still overstate unders at lines well above
  the projection, by 1 to 4 points.
- The gamma is too generous to overs at rushing lines far below the projection (77.6% said, 72.6%
  happened, at a line half the projection). That is where the blowout rule's alt lines sit.

### Touchdowns: the red-zone prior and longshots

A player's red-zone share is his share of his team's red-zone value over his last five games, where a
goal-line look counts for more than one from the 20. Since 2026-11-30 it is pulled toward what his role
usually gets, by empirical Bayes:

- **His role** going into the game is his rank among teammates at his position by carries (backs) or
  targets (receivers and tight ends) a game over the team's last five games: RB1, RB2, WR1 to WR3, TE1,
  TE2. Deeper players take their position's last role.
- **The prior** for each role is that role's pooled share, from every earlier game of the season. Its
  strength is how much players in the role really differ: the spread of their shares beyond what their
  numbers of red-zone plays alone would explain.
- **The pull.** His own share counts as much as the team's red-zone plays in his games. Each play counts
  as 0.64 of a plain one, because value-weighted shares are noisier. The prior counts as its strength. The
  rules as written keep his own share.

Before Sunday 2026-11-29 the priors were:

| Role | RB1 | RB2 | WR1 | WR2 | WR3 | TE1 | TE2 |
|---|---|---|---|---|---|---|---|
| Typical share of red-zone value | 29% | 9% | 14% | 10% | 4% | 10% | 3.5% |
| Strength (effective red-zone plays) | 19 | 7 | 90 | 200 | 21 | 67 | 15 |

Gavin Bartholomew (MIN TE2) had 10.8% over the 30 red-zone plays of his last five games, about 19
effective plays. That share is now 7.5%, and his chance to score falls from 12.3% to 11.0% with the same
inputs. The rest of his number is his 4% of Minnesota's touches and the formula's fixed floor.

Back-tested on 2026-11-30, the prior barely moves calibration:

- **The season,** weeks 5 to 12: 2,268 RB, WR and TE player-games in 114 games, each projected from earlier
  games only. Log loss was 0.3909 without the prior and 0.3915 with it, a difference of +0.0006 with a 95%
  interval of −0.0008 to +0.0020. The prior pulls the many backups with almost no red-zone share up
  toward their role's average as much as it pulls outliers like Bartholomew down.
- **By the book's price:** the first count that day used the 122 player-games with a kept anytime TD
  price, and it misled. Of 41 players priced over +500 only 2 had scored, against the 10% the model gave
  them, so the formula looked far too high on longshots. That count was small, and it mixed in players
  under 35% of snaps, whom the board never prices. The next section has the count on 1,318 player-games:
  over +500 the formula was right on average.

The longshot rules that count led to stay, for the reason the next section gives: when the model and the
book disagree about a long price, the book has been right. An anytime TD longer than +500 is never A tier,
and never anchors a ticket at that price. A TD leg also needs 8% of its team's touches or targets to go
into any same-game ticket or boost. On the 9:45 AM board of 2026-11-29 that removes the eight listed
tickets built with Bartholomew (4% of touches, 7% of targets), including four from +2539 to +7246.

### Touchdowns against the books

The touchdown formula was tested against the books' own prices on 2026-11-30, with `src/backtest_td.py`,
and again on 2026-12-01 with week 12 added. The numbers in parts 1 to 5 below are from the second run, so
"now" in them means the blend chosen that day, a quarter of the way to the book. Part 6 is the run of
2026-12-18, which moved it to half way.

**The prices.** `src/backfill_td.py` bought The Odds API's closing anytime TD prices, from the snapshot
about 10 minutes before kickoff, for 111 games: all 99 of weeks 5 to 11 and 12 of week 12, for 1,119
credits. The other four games of week 12 were still in the live cache from the pull the day before
Thanksgiving. That gives 1,465 priced player-games of the kind the board prices a touchdown for (a back,
receiver or tight end with 35% of snaps) in 114 games; Monday night's CAR@TB waits for its snap counts.
The raw responses stay in `data/odds/history/td/`, uncommitted like the rest of the odds cache. From
2026-12-01 every board run also writes the TD prices it sees to the private TD log: one row per player and
book when a price is new or has moved, with the book's chance once the vig is off, the formula's own
chance, the chance the leg was priced at and his snap share. So later weeks need no purchase, and the
last row before kickoff is the closing price. The bought games are in that log too, written by `--to-log`
in the same form, which is how the nightly grader sees them (see "The private price logs"). Until
2026-12-18 the formula's chance and the snap share in about half of those rows had seen the game itself;
`--rewrite-log` priced them again at the schedule's kickoff (see "A slip this turned up" under "Ten books,
two seasons"). The back-test below does not read those two columns.

```
python src/backfill_td.py --weeks 12                   # dry run: the games, what is cached, the most it can cost
python src/backfill_td.py --weeks 12 --buy             # buy what is not cached, never more than --max-credits
python src/backfill_td.py --to-log                     # write the bought games into the private TD log (free)
python src/backfill_td.py --rewrite-log                # price the bought games again and swap their rows in that log (free)
python src/private_logs.py --push                      # send those rows to the private repository
python src/backtest_td.py                              # every table below, from current data
```

A player-game counts once, in the bucket of his longest price. "The book" is his price with the vig
removed, averaged over the two books. Lower log loss is better, and every interval is a 95% interval from
resampling whole games.

**1. The refit did not beat the formula.** The formula is a floor, plus a weight on red-zone share, plus a
weight on his share of carries and targets. The three numbers were refitted walk-forward: for each week
from 5 on they were fitted on earlier weeks only, on the player-games the board would price, and then
used on that week. Nothing was fitted on the games being scored.

| Week priced | Fitted on | Player-games | Floor | × red-zone share | × touch share |
|---|---|---|---|---|---|
| 5 | weeks 2-4 | 595 | 0.033 | 0.00 | 0.62 |
| 6 | weeks 2-5 | 784 | 0.028 | 0.00 | 0.71 |
| 7 | weeks 2-6 | 965 | 0.030 | 0.00 | 0.70 |
| 8 | weeks 2-7 | 1,147 | 0.026 | 0.09 | 0.66 |
| 9 | weeks 2-8 | 1,330 | 0.026 | 0.05 | 0.74 |
| 10 | weeks 2-9 | 1,520 | 0.025 | 0.00 | 0.78 |
| 11 | weeks 2-10 | 1,701 | 0.029 | 0.00 | 0.75 |
| 12 | weeks 2-11 | 1,873 | 0.030 | 0.00 | 0.74 |
| next | weeks 2-12 | 2,069 | 0.027 | 0.00 | 0.76 |
| in force | | | 0.015 | 0.20 | 0.60 |

On the 1,474 player-games of weeks 5 to 12 the refit's log loss was 0.5005 against 0.5001 for the formula
in force, a difference of +0.0003 with an interval of −0.0026 to +0.0036. So the formula stays as it was,
which is also the owner's decision of 2026-12-01. The refit wanted a higher floor, not a lower one, and no
weight on red-zone share once touch share is known, but neither made it more accurate. (The formula in
force was fitted on weeks 5 to 11 themselves on 2026-11-24, which flatters it a little here.)

**2. The formula and the book are about equally good, and a mix beats both.** Log loss by the book's
price, with the formula's chance moved part of the way to the book's:

| | All (1,465) | Under +200 (401) | +200 to +500 (656) | Over +500 (408) |
|---|---|---|---|---|
| Formula alone (before) | 0.5026 | 0.6899 | 0.5078 | 0.3101 |
| 25% of the way to the book (chosen then) | 0.4997 | 0.6852 | 0.5040 | 0.3106 |
| 50% of the way | 0.4983 | 0.6825 | 0.5016 | 0.3120 |
| 75% of the way | 0.4982 | 0.6817 | 0.5005 | 0.3143 |
| The book alone | 0.4995 | 0.6827 | 0.5004 | 0.3178 |

The weight was chosen by the volume anchor's rule: another weight replaces the current one only when it
is clearly better, and then the nearest one that is. A quarter of the way beat no blend by 0.0029
(interval 0.0010 to 0.0049). Half way was better again by 0.0014, but not clearly (−0.0032 to +0.0004).
So `TD_ANCHOR` became 0.25: a touchdown was priced at the formula's chance moved a quarter of the way to
the books', and the leg's reasoning shows both numbers. The rules as written never see the book. On
2026-12-18 the weight moved to 0.5 (part 6).

**3. Calibration by the book's price, before and now.**

| Price | Player-games | Book said | Before | Now | Scored |
|---|---|---|---|---|---|
| Under +200 | 401 | 41.5% | 39.4% | 39.9% | 46.9% |
| +200 to +500 | 656 | 21.0% | 19.4% | 19.8% | 20.1% |
| Over +500 | 408 | 9.2% | 9.9% | 9.7% | 9.6% |

The walk-forward refit alone said 39.7%, 20.6% and 11.8%. Two things stand out:

- **Over +500 the formula was right on average.** The 4.9% of the first count does not hold up. Players
  under 35% of snaps are a different matter: over +500 the formula gives them 7.5% and 4.0% scored, on
  865 player-games. The board does not price them.
- **Under +200 the formula and the book's price with the vig removed were both well short.** Favourites
  scored 46.9%. Taking the vig evenly off every price takes too much off favourites. Two other ways of
  removing it were tried and neither was clearly better (the best, by 0.0007 with an interval of −0.0027
  to +0.0013), so the even way stays for now. This was noticed on the games through Thanksgiving (48%
  against 42%), and the first 31 favourites after that went the other way: 9 scored. The History tab
  keeps count from here (see Grading).

**4. Where the model's own legs went wrong.** These are the touchdowns the board's rule would have made
legs of, the ones it put 5% up to 20% above the book, before the blend and now:

| Price | Before: legs | Model said | Book said | Scored | Return | Now: legs | Model said | Book said | Scored | Return |
|---|---|---|---|---|---|---|---|---|---|---|
| Under +200 | 85 | 51% | 41% | 51% | +7% | 69 | 49% | 41% | 54% | +14% |
| +200 to +500 | 58 | 30% | 20% | 22% | +3% | 44 | 29% | 20% | 25% | +11% |
| Over +500 | 41 | 16% | 8% | 5% | −66% | 21 | 16% | 9% | 10% | −33% |

Returns are at a flat unit each at the closing price, and on this few legs they are mostly noise: for all
the legs as priced now, +6% with an interval of −18% to +32%. The hit rates are the point. Under +200 the
legs scored as often as the model said. From +200 up they scored about as often as the book said: 22%
against the model's 30%, and over +500 2 of 41 against the model's 16%. When the model and the book
disagree about a longer price, the book has been right.

**5. The price-range gate.** Until the model beats the book out of sample in a price range, an anytime TD
priced there is never A tier, and a ticket holding it at that price is not offered for a boost. It can
still be a B tier leg and part of a listed parlay. The state was set by the owner on 2026-11-30: closed
from +200 up, open under +200 (`TD_OPEN` in `src/model.py`). On log loss no range is settled either way:

| Price | Player-games | Model as priced | Book | Model minus book | State |
|---|---|---|---|---|---|
| Under +200 | 401 | 0.6852 | 0.6827 | +0.0025 (−0.0100 to +0.0157) | open |
| +200 to +500 | 656 | 0.5040 | 0.5004 | +0.0036 (−0.0045 to +0.0117) | closed |
| Over +500 | 408 | 0.3106 | 0.3178 | −0.0072 (−0.0162 to +0.0014) | closed |

`backtest_td.py` says when the state should change. A closed range opens when the model clearly beats the
book there on at least 100 player-games, however the vig is removed. An open one closes when the book
clearly beats the model. It prints what `TD_SHARE`, `TD_ANCHOR` and `TD_OPEN` should be and whether
`src/model.py` already agrees, and changes nothing itself. It needs the bought prices, so it is run by
hand on the machine that holds them, not in the automatic runs.

**6. The blend moved to half way on 2026-12-18.** With weeks 13 and 14 added the test had 1,850 priced
player-games in 144 games (weeks 5 to 14), and half way was now clearly better than a quarter. Log loss at
each blend, and its difference from the 25% then in force and from 50%:

| Blend toward the book | Log loss | Minus 25% (95% interval) | Minus 50% (95% interval) |
|---|---|---|---|
| Formula alone | 0.5081 | +0.0036 (+0.0018 to +0.0054) | +0.0057 (+0.0023 to +0.0090) |
| 25% (in force until then) | 0.5045 | – | +0.0021 (+0.0005 to +0.0037) |
| 50% (in force now) | 0.5024 | −0.0021 (−0.0037 to −0.0004) | – |
| 75% | 0.5017 | −0.0028 (−0.0060 to +0.0007) | −0.0007 (−0.0024 to +0.0009) |
| The book alone | 0.5024 | −0.0021 (−0.0068 to +0.0027) | −0.0001 (−0.0034 to +0.0033) |

The owner's rule that day: move to 50% if it is the best, or if nothing is clearly better than it; change
nothing if 75% or the book alone is clearly better than 50%, because that would mean the formula adds
little to the book's price. 75% scored lowest, by 0.0007 with an interval that holds zero, so nothing is
clearly better than 50% and `TD_ANCHOR` is 0.5. The walk-forward refit agrees (50% against 25%: −0.0019,
−0.0036 to −0.0001). `backtest_td.py` now prints every weight against the one in force each time it runs,
and says so if a weight further toward the book clearly beats it. The intervals come from resampling, so
their last digit can differ from one printing to the next.

- **The table does not show the formula adding to the book at 50%.** The book alone scored the same
  0.5024. The half-way mix is not worse than the book, and these games cannot tell the two apart. A TD
  leg's edge is now half of the gap between the formula and the books' average, plus whatever the
  listed book is priced longer than that average.
- **Fewer TD legs, and fewer in A tier.** On a TD leg the formula's chance is above the books', so moving
  further toward the books takes edge off every one. On the last board priced at 25% (Fri Dec 18, 9:07
  PM: 18 TD legs, 4 in A tier and 14 in B tier), pricing at 50% leaves 1 leg in A tier, moves 3 from A to
  B, keeps 7 in B and takes 7 off the board with edges under 5%. No leg is added. Two of the four A tier
  legs land within a tenth of a point of the 8% line, one on each side of it. The move also narrows the
  gap on the touchdowns the model has under the book, so 2 of that board's 17 TD skips would not be
  listed: they fall inside the 3% a skip needs.
- **Nothing else moves.** The book's side of the edge, the leg's flags, the price ranges, the rules as
  written and every other market are as they were.

**The date on the History tab.** The card "TD blend at 50% from Sat Dec 19" counts the anytime TD legs by
the weight their board was priced with: at 25% (the boards of Dec 1 to Dec 18), at 50% (the boards since),
the A tier among each, and the legs from before any blend (the boards through Nov 30). A leg counts by the
board it is graded on, the last one before its kickoff. The lines between them are `TD_BLEND_FIRST_UTC` and
`TD_BLEND_UTC` in `src/grade.py`. The second is the overs hold's own moment, 10 PM Arizona time on Fri Dec
18, because both changes began on Saturday's first board. The card ignores the period toggle. When the
blend moved, the TD legs priced at 25% stood at 10-18 (−4.80 units), none of them A tier on the board it
was graded on, and the legs from before any blend at 12-12 (+3.64 units). Those are 52 legs in all, too
few to judge either weight by.

### Receptions on hold

Through week 13 the A tier receptions unders went 5-14 (−8.71 units): the model gave them 60%, the book's
price 47%, and 26% hit. On 2026-12-07 the owner put receptions unders on hold (`HELD` in `src/model.py`):
never A tier, never in a same-game ticket or boost, still listed and graded. Pricing itself was not changed.
The same day the overs went on the same hold "until this is settled": they were 14-23 for the same reason.
`src/autopsy.py` takes any set of graded legs apart, and with nothing asked for it prints these 19:

```
python src/autopsy.py                                  # the legs on hold: A tier receptions unders
python src/autopsy.py --market receptions --side over  # any market, side and tier; --list prints every leg
```

- **By flag:** none of the 19 had a flag at the last run before kickoff, which is what A tier means. Among
  all 95 receptions unders (45-50) the unflagged ones did worst, 7-16; the flagged ones went 38-34.
- **By how far the model was from the line:** no distance worked, and more distance was worse.

| Model's catches against the line | Legs | W-L | | Against what the book's line stood for | Legs | W-L |
|---|---|---|---|---|---|---|
| Over it (an under taken at plus money) | 5 | 2-3 | | 0.3 to 0.6 catches under the book | 7 | 2-5 |
| 0 to 0.5 under | 8 | 2-6 | | 0.6 to 0.9 under | 9 | 2-7 |
| 0.5 to 1 under | 5 | 0-5 | | 0.9 or more under | 3 | 1-2 |
| 1 or more under | 1 | 1-0 | | | | |

  The same holds for all 95 unders by edge: 14-10 at 5 to 8%, 18-19 at 8 to 12%, 8-14 at 12 to 16% and 5-7
  at 16 to 20%. On the 19, the book's number missed what happened by 1.57 catches on average and the
  model's by 1.87; the book was closer on 14.
- **By game script:** trailing is half the story. Script is the share of his team's plays run while behind.

| His team | Legs | W-L | Team targets: model | Happened | His targets: model | Happened |
|---|---|---|---|---|---|---|
| Trailing most of the game | 9 | 3-6 | 28.3 | 37.9 | 4.8 | 6.6 |
| In between | 1 | 0-1 | 26.7 | 28.0 | 3.5 | 3.0 |
| Ahead or level nearly throughout | 9 | 2-7 | 30.8 | 27.4 | 5.8 | 6.0 |

  Teams that fell behind threw a third more than the model expected, and those unders lost. But the unders
  on teams that led lost too, with team volume lower than projected. Five of the 14 losses are Tampa Bay
  receivers in two games, and the 19 legs come from only 10 games.

**The cause underneath: team volume.** The model builds a player's catches on his team's plays and run rate
over its last five games. On every team-game from week 5 on (256), each projected from earlier games only,
those projections barely track what the team then did, and the league's average would have been closer:

| | Tracks what happened (1 is perfect, 0 is none) | Model's average miss | League average so far | League plus the spread |
|---|---|---|---|---|
| Team plays | +0.08 | 6.74 | 6.09 | 6.09 |
| Run rate | +0.09 | 0.095 | 0.088 | 0.085 |
| Team runs | +0.15 | 6.46 | 5.83 | 5.65 |
| Team targets | +0.08 | 6.82 | 6.11 | 6.09 |

When the model had a team 5.5 targets under the league's average it threw 30.2, not the 26.0 projected; at
6.6 over, 33.2, not 38.2. A leg is chosen where the model disagrees most with the book, which is where its
team number is most extreme, and that number falls back. The A tier unders sat on teams projected for 29.4
targets that threw 32.4. The receptions overs (14-23) sat on teams projected for 34.0 that threw 26.1.

Nothing in the pricing has been changed for this. The fix that follows from it was built and back-tested
the same day; the next section has it.

### Every over on hold

On 2026-12-18 the owner put the other three overs on the hold receptions overs were already on: "Put every
over on hold the way receptions overs already are." Rush attempts, rush yards and receiving yards overs
are B tier at most, carry the flag "on hold" with their record in the two-season back-test, go into no
same-game ticket or boost, and are still listed and graded. Nothing is priced differently: the same legs
are listed at the same numbers. An anytime TD is not an over and is untouched, and so is every under but
receptions.

The reason is the back-test on two seasons of closing lines (see "Ten books, two seasons"). The model's
overs lost in every market, and lost more than every over bet blind (−12.6%):

| Over | Every leg, both seasons | Of those, A tier | Its flag |
|---|---|---|---|
| Rush attempts | 37-64, −29.5% (−47.7% to −10.9%) | 8-22, −47.9% | on hold: rush attempts overs went 37-64 in the two-season back-test (8-22 in A tier) |
| Rush yards | 55-65, −13.3% (−29.2% to +2.3%) | 7-14, −36.8% | on hold: rush yards overs went 55-65 in the two-season back-test (7-14 in A tier) |
| Receiving yards | 138-181, −18.0% (−28.5% to −7.6%) | 30-33, −9.7% | on hold: receiving yards overs went 138-181 in the two-season back-test (30-33 in A tier) |
| Receptions, held since 2026-12-07 | 134-197, −22.3% (−33.9% to −11.1%) | 36-50, −21.7% | on hold: receptions overs went 14-23 through week 13 |

What follows from it:

- **The A tier is unders and touchdowns.** On the board of Fri Dec 18, 3:38 PM, the hold would have moved
  4 of the 16 A tier legs to B tier, all four of them receiving yards overs.
- **A ticket starts from a touchdown or a moneyline.** A running back's rush over was one of the three
  kinds of anchor (rule 10), and a leg on hold reaches no ticket. On that same board both boosts' tickets
  held an over, and so did 30 of the 46 tickets on the game cards. The text board's anchor line reads "an
  anytime TD or a team moneyline (RB rush attempts and rush yards overs are on hold)", and the Tickets tab
  says so whenever every over on the board is held.
- **The blowout rule's alt line is an over,** so the lower alt over it lists for a big favourite's starter
  carries the hold too, whichever way the model leaned on his main line.
- **The live board had not shown the same loss.** On the games graded when the hold began (weeks 12 to 14
  and the Thursday game of week 15) the three overs went 59-52, −0.1% (−17.7% to +15.7%): receiving yards
  44-34, rush yards 10-8, rush attempts 5-10. That is three weeks against two seasons, with a wide range.
  The held legs are still graded, so the History tab keeps the count.

**The date on the History tab.** The card "Every over on hold from Sat Dec 19" counts the A tier on the
boards from before the hold and on the boards since, so the two records can be told apart. It has five
rows: the A tier before, the overs that were in it (they could not be A tier now), its unders and
touchdowns, the A tier since, and the held overs since. A leg counts by the board it is graded on, the last
one before its kickoff. The line between the two is `OVERS_HELD_UTC` in `src/grade.py`, 10 PM Arizona time
on Fri Dec 18: after that night's board, the last made without the hold, and before Saturday's first. The
card ignores the period toggle. When the hold began the A tier stood at 47-46 (+0.85 units): its overs
15-16 (−2.98 units), its unders and touchdowns 32-30 (+3.83 units).

### The team volume fix: built, back-tested, switched off

`"volume_fix": true` in `config.json` turns on two changes, and nothing else. It is `false`: the owner
read the back-test below and left it off (2026-12-07).

- **Team volume from the league.** A team's plays and run rate come from the league's average over every
  game before kickoff, with the run rate moved 0.3 points per point of spread, instead of from the team's
  own last five games. Targets per dropback are the league's too (the team's own tracks even less). A
  player's share of his team's carries and targets is still his own, and the straight lines that centre
  the projections are refitted for it on the same weeks 5 to 11 (`CALIBRATION_FIX`).
- **Receptions anchored on the book.** The receptions market is priced on catches moved half way to what
  the book's line stands for, the way yards and touchdowns already are. Rush attempts keep the model's own
  carries.

The rules as written never use it. `src/backtest_team_volume.py` re-prices every graded leg both ways:

```
python src/backtest_team_volume.py     # needs the private volume log and the bought lines; changes nothing
```

**Projections, out of sample (weeks 12 and 13).** A little closer everywhere, and clearly so nowhere: every
interval reaches past zero. Intervals are 95%, from resampling whole games. (Before Monday night's week 13
game was in the files the receiving yards row read −0.69, −1.18 to −0.20, on 184 player-games, and this
line said "clearly so only for receiving yards". That one game moved it; see the rerun below.)

| Average miss per player-game | Player-games | Switch off | Switch on | Difference |
|---|---|---|---|---|
| Carries | 81 | 4.987 | 4.818 | −0.170 (−0.508 to +0.146) |
| Rush yards | 81 | 31.412 | 31.249 | −0.163 (−1.377 to +0.986) |
| Catches | 226 | 1.710 | 1.687 | −0.023 (−0.074 to +0.032) |
| Receiving yards | 190 | 26.876 | 26.365 | −0.510 (−1.085 to +0.081) |

**The 306 graded legs in the four volume markets,** as graded, and re-priced with the switch on at their own
line, price and spread. A leg is "still a leg" at an edge of 5% up to 20%. Tiers are the rules' with the
holds left aside. (Re-priced by today's code with the switch off, 290 of the 306 are still legs, and every
rush attempts and receptions leg comes out exactly as it was graded.)

| Market and side | Graded legs | A tier | B tier | Switch on: still legs | A tier | B tier | No longer legs |
|---|---|---|---|---|---|---|---|
| Rush attempts overs | 10 | 3-3 | 1-3 | 7 | 3-1 | 0-3 | 1-2 |
| Rush attempts unders | 24 | 10-2 | 7-5 | 11 | 5-0 | 2-4 | 10-3 |
| Rush yards overs | 12 | 4-3 | 3-2 | 8 | 2-1 | 3-2 | 2-2 |
| Rush yards unders | 28 | 4-2 | 11-11 | 18 | 2-0 | 8-8 | 5-5 |
| Receptions overs | 37 | 1-0 | 13-23 | 14 | none | 3-11 | 11-12 |
| Receptions unders | 95 | 5-14 | 40-36 | 45 | none | 19-26 | 26-24 |
| Receiving yards overs | 53 | 6-4 | 22-21 | 46 | 7-4 | 19-16 | 2-5 |
| Receiving yards unders | 47 | 4-1 | 19-23 | 35 | 4-1 | 15-15 | 4-8 |
| All four markets | 306 | 37-29 | 116-124 | 184 | 23-7 | 69-85 | 61-61 |

**How firm.** The legs the fix keeps against the ones it drops:

| Market | Kept | Record | Dropped | Record | Hit rate, kept minus dropped | Return a leg, kept |
|---|---|---|---|---|---|---|
| Rush attempts | 18 | 10-8 | 16 | 11-5 | −13% (−45% to +18%) | +5% (−45% to +52%) |
| Rush yards | 26 | 15-11 | 14 | 7-7 | +8% (−31% to +42%) | +9% (−24% to +43%) |
| Receptions | 59 | 22-37 | 73 | 37-36 | −13% (−30% to +3%) | −29% (−56% to −2%) |
| Receiving yards | 81 | 45-36 | 19 | 6-13 | +24% (−2% to +50%) | +5% (−17% to +25%) |
| All four markets | 184 | 92-92 | 122 | 61-61 | 0% (−14% to +14%) | −5% (−23% to +12%) |

- **Rush attempts unders are cut in half.** Of the 12 A tier ones (10-2), 6 are still legs (5-1), 5 of them
  A tier (5-0); the 6 that drop went 5-1. Across both tiers the 13 dropped unders went 10-3.
- **Receptions are not rescued.** The receptions legs that survive are the ones still far from the book
  after moving half way to it, and they went 22-37.
- **Receiving yards is the one market it helps:** it keeps 45-36 and drops 6-13.
- **It brings back benched bets.** Of the 67 graded bets benched as too large to trust, 38 would become
  legs with the switch on, and they went 17-21 (rush attempts 1-5, receptions 9-12, receiving yards 5-2,
  rush yards 2-2).
- **Touchdown legs are not disturbed:** 30 of the 37 are still legs either way (12-18 off, 13-17 on).

**Every rush attempts and receptions line the books posted,** leg or not, for the games whose lines are
kept. This has no tilt toward either version, and it shows the legs the fix would add as well as drop.

| Legs each version would list | Weeks 12-13, off | On | Weeks 10-11, off | On |
|---|---|---|---|---|
| Rush attempts overs | 5-7 | 7-6 | 4-15 | 4-9 |
| Rush attempts unders | 18-6 | 13-15 | 15-14 | 14-12 |
| Receptions overs | 17-25 | 16-20 | 13-25 | 10-22 |
| Receptions unders | 51-61 | 36-38 | 62-44 | 37-35 |

On those lines the fix's chances were clearly closer for receptions in weeks 12 and 13 (log loss 0.689
against 0.730, a difference of −0.041 with an interval of −0.063 to −0.018) and closer inside the noise in
weeks 10 and 11 (−0.021, −0.049 to +0.007). For rush attempts there is no firm difference in either pair
of weeks (−0.039, −0.103 to +0.021; then +0.008, −0.055 to +0.080).

**Where that leaves it (2026-12-07).** The diagnosis holds: the league's team volume is closer than the
team's own, for runs as well as targets, and the projections built on it are a little closer. But closer
projections did not make better legs. The legs the fix keeps did no better than the ones it drops; it
halves the rush attempts unders, which are the best thing on the board; it leaves receptions a losing
market; and it brings back benched bets that lose. Only receiving yards improves, and that market depends
on the passing side alone. The owner left the switch off the same day and asked for the narrow version;
the section after this one has it.

**Rerun on 2026-12-08, with league averages from earlier games only.** The numbers in this section are
that rerun's. Two things had changed since 2026-12-07, and they are kept apart here.

- **Monday night's game came into the files.** That alone, on the code as it was, moved the out-of-sample
  table: receiving yards went from −0.69 (−1.18 to −0.20) on 184 player-games to −0.51 (−1.09 to +0.08) on
  190. It also tipped one receptions over under the 5% edge (183 legs still standing with the switch on,
  receptions keeping 21-37), because a player's rates were pulled toward league averages over every game
  in the files, so one more game moved every old projection by a hair.
- **The league averages now stop at the game being priced** (see "League averages: earlier games only").
  That moved nothing in the out-of-sample table past the third decimal (receiving yards −0.511 to −0.510).
  On the graded legs it put back the 184 and the 22-37, and one more receiving yards under is still a leg
  with the switch off (290 of 306, from 289). Among every posted line, a few receptions legs crossed the
  5% edge with the switch on: 36 overs in weeks 12 and 13 where there were 33, 74 unders where there were
  73; 32 overs and 72 unders in weeks 10 and 11 where there were 31 and 74. The log losses did not move
  (receptions −0.0408 to −0.0409, and −0.0212 to −0.0211).

No conclusion above changes with the fix. The one that weakened did so because of the added game: the
closer receiving yards projections are no longer clear of chance out of sample. The legs' own record,
which is what "Where that leaves it" rests on, is what it was: receiving yards keep 45-36 and drop 6-13,
receptions keep 22-37, the rush attempts unders are cut in half.

### The passing fix: built, switched off, and shadowed

`"passing_fix": true` in `config.json` turns on the one part of the team volume fix that its back-test
spoke for, and nothing else. It is `false`, and stays `false` until the owner decides (built 2026-12-07).

- **Receiving yards on the league's team pass volume.** A receiving yards leg is priced exactly as the
  full fix prices it: the player's own share of the league's average team targets for that spread, his
  catches centred by `CALIBRATION_FIX` and moved half way to the book's receptions line, then yards at
  his own efficiency. The leg's reasoning says the team targets are the league's.
- **Everything else as it is.** Rush attempts, rush yards, receptions and touchdowns are priced on each
  team's own last five games, to the last decimal. Receptions stay on hold on both sides. The rules as
  written never use it.

The last part of `src/backtest_team_volume.py` checks both halves on the 306 graded legs. All 206 rush
attempts, rush yards and receptions legs come out exactly as with the switches off, and all 100 receiving
yards legs exactly as the full fix prices them: 81 are still legs (45-36) and 19 are not (6-13), a
difference of +24% in hit rate with an interval of −2% to +50%.

That is not enough to turn it on. It is 100 legs, the interval reaches past zero, and every one of them
was a leg the board had already picked: the back-test cannot see the legs the fix would add. So the
question goes to games that have not been played yet.

**The shadow run.** While the switch is off, every board run prices the slate twice: once for the board,
and once more with the passing fix on. The second pass is the shadow. The receiving yards legs it would
list are written to `logs/shadow_log.csv`, in the columns of `logs/picks_log.csv` plus the switch's name.
They are never shown: not on the board, not in `picks.json` or `board.txt`, not on a ticket. Every other
market is priced the same in both passes, so receiving yards is all there is to log. The run's log says
how many legs were added, and `logs/slate_log.csv` marks each run that priced both ways in its `shadow`
column.

It spends no Odds API credits, because the same cached prices are priced twice, and it takes about a
second a game. If the shadow pass fails, the board is published as usual and the run's log carries a
warning. That run is not marked, so a game whose last run before kickoff it was stays out of the
comparison.

**Graded side by side.** The nightly grader grades the shadow's legs by the same rules as the board's,
into `logs/shadow_graded.csv`. The History tab's card "Watching: receiving yards, live against shadow"
has four rows, each with its legs, won-lost, units and ROI at flat one-unit stakes:

| Row | What it counts |
|---|---|
| Live | The board's receiving yards legs, as on the official record |
| Shadow | The receiving yards legs the shadow would have listed |
| Only live lists | Legs on the board that the shadow would not list: what turning the switch on drops |
| Only shadow lists | Legs the shadow would list that the board did not: what turning it on adds |

- **Both on the same games.** A game counts only when its official run, the last board run before
  kickoff, priced both ways, and the game is graded. So the count starts with the first board run after
  the push, on 2026-12-08, and the card says how many games it rests on. It does not follow the 7 days,
  30 days, season toggle.
- **The same leg** is the same game, player and side. The two versions can hold it at a different edge
  and tier. It then counts in "Live" and in "Shadow", and in neither "Only" row.
- **Tiers are not quite the full fix's.** The flag "book disagrees on his volume" comes from a player's
  benched receptions bet, and the shadow prices receptions as the board does. So a shadow leg can carry
  that flag and sit in B tier where the full fix had it in A tier.
- **Once the switch is on** there is nothing to shadow. The log stops growing and the card keeps its last
  numbers.
- **The shadow log is in this repository,** like `logs/picks_log.csv`. It holds the model's own picks at
  the price each was listed at, not the books' price lists. Those stay private (see "The private price
  logs").

**Tried end to end before the push,** on the four cached games of Thanksgiving week with the clock set
back: the board listed its 47 legs, 16 of them receiving yards, and the shadow log took 21. All 16 of the
board's were among the 21, and the grader filled the card's four rows from them. That shows the pieces
work together. Four games priced by today's code are not a result.

### Volume: the books' attempts and receptions lines

A player's rush yards, receiving yards and anytime TD rest on the same carries and catches as his rush
attempts and receptions props. Two rules keep them consistent:

- **A benched volume leg casts doubt on the rest.** When a player's attempts or receptions leg is benched
  as too large to trust, every yards leg of his on the same side, alt lines included, loses A tier. It
  also gets the flag "book disagrees on his volume" and is kept out of same-game parlays and boosts. An
  anytime TD gets the flag only when the benched side was an over. Then the model had more volume than
  the book, so the doubt cuts against the touchdown. On 2026-11-29 this would have caught Quinshon
  Judkins, Derrick Henry and Ashton Jeanty: each had a rush yards under in A tier, priced on the same
  carries as his benched attempts under.
- **The books' lines anchor the volume.** The model turns each book's attempts or receptions price,
  with the vig removed, into the average carries or catches it stands for on the model's own count
  curve. It then averages the books; only DraftKings posts rush attempts. Yards and touchdowns are
  priced on the model's carries and catches moved `VOLUME_ANCHOR` (0.5) of the way toward that average,
  and each leg's reasoning says how far. The attempts and receptions markets keep the model's own
  numbers, so a disagreement with the book still shows there. The rules as written never use the
  anchor.

**The lines are kept.** Every board run writes each priced player's rush attempts and receptions lines
to the private volume log (`private_logs/volume_log.csv`, see "The private price logs"), one row whenever
a line is new or moves. So the line in force at any run is the latest row for it at or before that run,
and the last row before kickoff is the closing line. On top of
that, `src/backfill_volume.py` bought The Odds API's historical lines for the two markets, from the
snapshot 10 minutes before kickoff, for every game of weeks 10 to 12 not already cached. That was 38
games for 764 credits on 2026-11-30, and the raw responses stay in `data/odds/history/`, uncommitted
like the rest of the odds cache.

```
python src/backfill_volume.py --weeks 10 11 12          # dry run: the games, what is cached, the most it can cost
python src/backfill_volume.py --weeks 13 --buy          # buy what is not cached, never more than --max-credits
python src/backtest_volume.py                           # the weight back-test on everything kept
```

**The weight.** `src/backtest_volume.py` projects every player who had an attempts or receptions line from
his games before kickoff, with the volume moved 0, 25, 50, 75 and 100% toward the line, and scores the
projections against what happened. Its rule was fixed before the numbers were seen. Another weight
replaces the current one only if it beats it on both carries and catches, clearly on at least one, and
is clearly worse on nothing. "Clearly" means a 95% interval, from resampling whole games, that is clear of
zero. When several weights qualify, the nearest one wins. Run on 2026-11-30 over 32 games, the 27 of
weeks 10 and 11, Friday's DEN@PIT and the four Thanksgiving games in the live cache (n is the number
scored at each weight):

| Weight | Carries, mean error (n=84) | Catches, mean error (n=267) | Rush yards, mean error (n=84) | Receiving yards, mean error (n=225) | TD log loss (n=375) | Props log loss, book lines (n=158) |
|---|---|---|---|---|---|---|
| 0 (model only) | 4.615 | 1.778 | 28.53 | 25.93 | 0.5036 | 0.5578 |
| 0.25 (before) | 4.389 | 1.749 | 27.72 | 25.61 | 0.5012 | 0.5589 |
| 0.5 (now) | 4.228 | 1.729 | 27.03 | 25.44 | 0.4994 | 0.5616 |
| 0.75 | 4.081 | 1.715 | 26.51 | 25.49 | 0.4979 | 0.5655 |
| 1 (book only) | 3.982 | 1.720 | 26.05 | 25.64 | 0.4969 | 0.5704 |

The last column is the four Thanksgiving games only, the one place the book's yards and TD lines were
kept. Against 0.25, the move to 0.5 was clearly better on carries (−0.16, interval −0.31 to −0.02) and on
rush yards (−0.69 yards). It was better on catches, receiving yards and touchdowns with intervals that
cross zero, and its props log loss was worse by 0.0035, also inside its interval. So the weight went from
0.25 to 0.5.

0.75 also passed against 0.25, and it passes against 0.5 too, but only because of carries. Catches, yards
and touchdowns are level within noise from 0.5 to 0.75, and the props measure against the book's own
lines keeps getting worse as the weight rises. The weight stays at 0.5, the smallest step that is
clearly better. The ten Sunday games of week 12 are bought, but they wait for nflverse's snap counts,
which separate a player who played and caught nothing from one who did not play. Scored from stat lines
alone (`--include-unsnapped`, 42 games), they give the same answer.

Re-priced on the same lines at 0.5, the final boards of Sunday 2026-11-29 change 5 of their 20 A tier
yards and TD legs. Judkins, Jeanty, Jordan Mason and Isaiah Likely drop to B, and Derrick Henry's rush
yards under falls off the board (he ran for 83 yards). Henry, Judkins and Jeanty also carry the
benched-volume flag. One B tier leg rises to A (Xavier Hutchinson's anytime TD), and eight B tier unders
fall below the 5% edge.

### Ten books, two seasons: the closing lines bought on 2026-12-17

On 2026-12-17 the month's spare Odds API credits bought closing lines for all five markets the board
prices (rush attempts, rush yards, receptions, receiving yards and anytime TD), for last season's weeks 5
to 18 (208 games) and this season's weeks 5 to 9 (72 games). It cost 13,969 credits and left 3,319, above
the 3,000 held back for the live runs. Every call named ten books, which costs what two do, 10 credits a
market a game: DraftKings, FanDuel, BetMGM, Caesars, BetRivers, Fanatics, theScore Bet, Courtside, Circa
Sports and BetOnline.ag. The lines are from the snapshot about ten minutes before each kickoff. They are
kept in the private repository (`history/`, see "The private price logs"). The two-book purchases of
2026-11-30 were copied in beside them, so rush attempts, receptions and touchdowns run to week 12 of this
season.

```
python src/buy_history.py --season 2025 --weeks 5-18 --markets attempts         # dry run: the games, what is bought, the most it can cost
python src/buy_history.py --season 2025 --weeks 5-18 --markets attempts --buy   # buy what is missing, never below --reserve (3,000 credits)
python src/private_logs.py --push                                               # send the bought files to the private repository
python src/backtest_history.py                                                  # every table below, from the bought lines
python src/backtest_history.py --only live                                      # which books the live pulls find, from the board runs' record
```

**Which books post what.** The share of the bought games in which each book had the market up in that
snapshot, last season then this season (the 72 games bought with ten books):

| Book | Rush attempts | Rush yards | Receptions | Receiving yards | Anytime TD |
|---|---|---|---|---|---|
| DraftKings | 99% / 100% | 99% / 100% | 99% / 100% | 99% / 100% | 100% / 100% |
| FanDuel | 98% / none | 98% / 100% | 98% / 100% | 98% / 100% | 99% / 100% |
| BetMGM | 93% / 88% | 93% / 99% | 93% / 99% | 93% / 99% | 90% / 99% |
| Caesars | none / none | 99% / none | 99% / none | 99% / none | 100% / 99% |
| BetRivers | 98% / none | 99% / 100% | 99% / 100% | 98% / 100% | 97% / 100% |
| Fanatics | 77% / 99% | 81% / 100% | 81% / 100% | 80% / 100% | 100% / 100% |
| theScore Bet | 98% / 100% | 98% / 100% | 98% / 100% | 98% / 100% | none / none |
| Courtside | none / none | none / none | none / none | none / none | none / 100% |
| Circa Sports | none / none | none / none | none / none | none / none | none / none |
| BetOnline.ag | 98% / 100% | 99% / 100% | 99% / 100% | 98% / 100% | 100% / 100% |

FanDuel had a rush attempts line in 98% of last season's games and in none of this season's, so this
season the board prices rush attempts at DraftKings alone. This season Fanatics listed one player a game
in the four line markets, against 3 to 12 last season. The table is what The Odds API's archive
returned, which is not always what a book had up: Caesars shows no line markets this season, and a live
call on 2026-12-17 did return its receptions lines.

**The back-test.** `src/backtest_history.py` prices every bought game with today's model and switches,
from only the games that kicked off before it. It shows the model DraftKings' and FanDuel's lines and no
others, takes the legs the board would have listed, and grades them as the nightly grader does: one unit
at the listed price, a push returned, a player who did not play left out. As a check on the method, 71
legs of week 12 were listed at the same line by the back-test and by the live board at the time. The two
chances agree to the third decimal for rush attempts and receptions, differ by up to 0.04 for touchdowns
(the blend toward the book came later), and all 71 grade the same.

What it leaves out:

- **These are closing lines.** The board's last look is usually an hour or more before kickoff, and the
  closing line is the hardest one to beat.
- **No injury report, depth chart or inactives for past weeks.** Every player is treated as active. On
  the live board a flag holds a leg at B tier, so some A tier legs here would have been B there.
- **No alt lines**, and the schedule's closing spread and total stand in for the books' game lines.
- **Today's fitted numbers.** They were fitted on this season's weeks 5 to 11, so this season's rows have
  seen some of the answers. Last season is the clean test.
- **Holds are left out of the tier**, so the table shows what the held legs (receptions on both sides and,
  since 2026-12-18, every other over) would have done.

Won-lost and return by market, side and tier. The last column's range is where the return lands 19 times
in 20 when the games are drawn again 10,000 times; a range that holds zero is not a firm edge.

| Market and side | 2025, A tier | 2025, B tier | 2026, A tier | 2026, B tier | Both seasons, A tier |
|---|---|---|---|---|---|
| Rush attempts over | 5-10, −34.1% | 19-19, −4.1% | 3-12, −61.8% | 10-23, −41.8% | 8-22, −47.9% (−80.1% to −12.7%) |
| Rush attempts under | 36-25, +11.8% | 70-66, −1.9% | 19-18, −3.1% | 30-34, −11.5% | 55-43, +6.2% (−12.7% to +24.9%) |
| Rush yards over | 7-10, −22.0% | 34-38, −10.6% | 0-4, −100.0% | 14-13, −2.1% | 7-14, −36.8% (−81.0% to +3.4%) |
| Rush yards under | 17-14, +4.0% | 82-79, −3.7% | 7-8, −11.8% | 36-26, +9.8% | 24-22, −1.2% (−27.7% to +25.1%) |
| Receptions over | 16-22, −20.0% | 39-83, −38.7% | 20-28, −23.1% | 59-64, −6.5% | 36-50, −21.7% (−40.5% to −1.7%) |
| Receptions under | 120-91, +5.0% | 289-255, −0.0% | 56-34, +14.8% | 160-139, −0.2% | 176-125, +7.9% (−2.5% to +18.6%) |
| Receiving yards over | 18-26, −22.5% | 71-93, −18.1% | 12-7, +19.8% | 37-55, −23.7% | 30-33, −9.7% (−36.8% to +18.8%) |
| Receiving yards under | 29-25, +1.7% | 223-196, +0.7% | 7-13, −33.9% | 76-66, +1.3% | 36-38, −7.9% (−29.6% to +13.7%) |
| Anytime TD | 16-20, −9.8% | 84-157, −4.9% | 15-6, +31.3% | 33-82, −5.7% | 31-26, +5.3% (−20.1% to +30.7%) |
| Every over | 46-68, −23.1% | 163-233, −21.7% | 35-51, −23.9% | 120-155, −16.0% | 81-119, −23.5% (−39.6% to −7.2%) |
| Every under | 202-155, +5.6% | 664-596, −0.4% | 89-73, +2.2% | 302-265, −0.0% | 291-228, +4.5% (−4.0% to +13.2%) |
| Every market | 264-243, −2.0% | 911-986, −5.5% | 139-130, −3.9% | 455-502, −5.3% | 403-373, −2.6% (−10.2% to +4.9%) |

2025 is weeks 5 to 18 (204 games with a leg). 2026 is weeks 5 to 12 (111 games); its yards rows stop at
week 9, where the ten-book purchase stops. The yardstick is every line the two books posted for a player
the model could project, each side bet blind at the posted price:

| Bet blind | 2025 | 2026 |
|---|---|---|
| Every over | 4,520-5,330, −12.7% (−15.7% to −9.7%) | 2,296-2,708, −12.4% (−16.5% to −8.4%) |
| Every under | 5,330-4,520, +1.2% (−1.8% to +4.1%) | 2,708-2,296, +0.6% (−3.5% to +4.6%) |
| Every anytime TD | 1,499-7,384, −19.6% (−26.6% to −12.1%) | 824-4,059, −19.5% (−30.1% to −8.4%) |

What it says:

- **Nothing is firmly ahead of the closing line.** A tier lost 2.6% over 776 legs and B tier lost 5.4%
  over 2,854. B tier's range (−9.3% to −1.4%) is clear of zero on the losing side.
- **Overs lose, and the model's overs lose more than overs bet blind.** A tier overs returned −23.5% and
  B tier −19.4%, against −12.6% for every over at the posted price. Where the model liked an over and the
  closing line did not, the closing line was right.
- **Unders about break even, as they do bet blind.** A tier unders returned +4.5% against +1.0% for
  every under bet blind, and the range holds zero. B tier unders returned −0.3%.
- **Rush attempts unders, the leg this purchase was for, are not firm.** A tier went 36-25 (+11.8%) last
  season and 19-18 (−3.1%) this season, 55-43 (+6.2%) together. Drawing the games again puts that
  between −12.7% and +24.9% 19 times in 20, and at or below zero 26% of the time. Last season alone is
  ahead, between −12.4% and +36.1%, at or below zero 18% of the time. Three things count against
  reading more into it. B tier lost in both seasons (100-100, −5.0%). A bigger edge did not win more:
  unders the model gave 12 to 20% went 83-82 and those over 20% went 69-72. And half of last season's A
  tier legs were priced at FanDuel (18-13, DraftKings 18-12), which has no rush attempts line this
  season.
- **Receptions unders in A tier were the steadiest leg**: 120-91 last season and 56-34 this season, +7.9%
  together (−2.5% to +18.6%). They are on hold on the live board (see "Receptions on hold"). Receptions
  overs lost in both tiers of both seasons.
- **Anytime TD in A tier** went 15-6 this season and 16-20 last season.

No price, rule or switch was changed for any of it. On 2026-12-18 the owner put the three overs that were
not yet held on hold on the strength of the overs rows (see "Every over on hold").

**Unders by half of a season.** The live board's receptions unders went 6-14 in A tier and 64-71 in B tier
from week 12 on, while the table above has them as the steadiest leg. So on 2026-12-18 the same back-test
was cut at week 12 (`python src/backtest_history.py --only backtest` prints it for every season, with the
blind yardstick and receptions week by week). Last season, the clean test; "change" is the second half's
return less the first's, in points, with where it lands 19 times in 20 when each half's games are drawn
again:

| Unders, 2025 | Weeks 5 to 11 | Weeks 12 to 18 | Change |
|---|---|---|---|
| Rush attempts, A tier | 16-9, +21.5% | 20-16, +5.1% | −16.4 (−65.9 to +32.8) |
| Rush attempts, B tier | 40-36, +1.4% | 30-30, −6.0% | −7.4 (−39.3 to +24.6) |
| Rush yards, A tier | 8-6, +8.2% | 9-8, +0.5% | −7.7 (−76.8 to +56.5) |
| Rush yards, B tier | 45-41, −1.0% | 37-38, −6.7% | −5.6 (−34.6 to +22.6) |
| Receptions, A tier | 60-42, +8.7% | 60-49, +1.6% | −7.1 (−31.5 to +17.5) |
| Receptions, B tier | 160-129, +4.7% | 129-126, −5.4% | −10.1 (−25.2 to +4.5) |
| Receiving yards, A tier | 19-16, +2.8% | 10-9, −0.3% | −3.0 (−55.0 to +48.1) |
| Receiving yards, B tier | 108-107, −4.9% | 115-89, +6.7% | +11.6 (−4.8 to +28.0) |
| Every under, A tier | 103-73, +9.3% | 99-82, +2.0% | −7.3 (−27.2 to +12.9) |
| Every under, B tier | 353-313, +0.5% | 311-283, −1.5% | −1.9 (−11.9 to +8.2) |
| Every receptions under posted, bet blind | 1,171-903, +5.4% | 1,165-959, +0.1% | −5.3 (−13.4 to +2.7) |
| Every under posted, bet blind | 2,638-2,210, +2.3% | 2,692-2,310, +0.1% | −2.2 (−7.8 to +3.5) |

- **Last season's late weeks were lower, and not firmly.** Seven of the eight market and tier rows fell,
  and every range holds zero. Receptions unders fell by 7.1 points in A tier and 10.1 in B tier, and
  every receptions under the books posted, bet blind, fell by 5.3. So much of the fall belongs to the
  whole market, which paid receptions unders less late in the season, and the rest is inside the ranges.
- **The live board's fall is far larger than last season's.** Weeks 12 to 14 this season on the live
  board, with the hold left out of the tier: 12-23 in A tier (−36.8%, −65.7% to −2.8%) and 58-62 in B tier.
  The same three weeks last season in the back-test: 22-16 and 60-63.
- **The back-test repeats the live loss where the two meet.** Week 12 of this season is the one week both
  cover. On the 10 games in both, the back-test's receptions unders went 17-24 and the live board's 15-20,
  and the 35 legs both listed went 15-20 in each, at the same lines. So the loss is not the hour the board
  looks at prices, and not the model as it was then.
- **What is left of "the steadiest leg".** Last season's +5.0% in A tier has a range that holds zero and
  was earned mostly in weeks 5 to 11. This season's weeks 5 to 11 are the weeks the fitted numbers were
  made on. The first weeks after them lost, on the live board and in the back-test alike, and on the live
  board of weeks 12 to 14 a bigger edge did worse: 21-23 at 5 to 8%, 25-26 at 8 to 12%, 24-36 at 12 to 20%.

The receptions unders hold was not changed.

**A line apart from the other books.** For each player and market that at least three of the ten books
had up in the same snapshot, a book is an outlier when its line is a point or more from the median of
the others'. The bet is the side the others imply, at the outlier's own line and price: the under when
its line is the higher one, the over when it is the lower.

| | Bets | Landed on the others' side | The prices needed | Return | 19 times in 20 |
|---|---|---|---|---|---|
| One book alone, 2025 | 861 | 59.9% | 61.7% | −2.9% | −8.5% to +2.4% |
| One book alone, 2026 | 349 | 64.5% | 58.8% | +10.1% | +2.4% to +18.0% |
| One book alone, both seasons | 1,210 | 61.2% | 60.8% | +0.8% | −3.7% to +5.2% |
| of those, its line the higher one (the under) | 674 | 66.3% | 62.3% | +6.8% | +0.8% to +12.7% |
| of those, its line the lower one (the over) | 536 | 54.9% | 58.9% | −6.7% | −13.4% to −0.0% |
| Every book that is apart, both seasons | 19,669 | 53.0% | 54.9% | −3.4% | −4.4% to −2.4% |

The result lands on the others' side more often than not, and the outlier's price already charges for
it: together the lone outliers about break even. This season's count on its own looked like an edge and
last season's does not repeat it. The one cut that ends ahead is the under at a lone high line, +3.6%
last season (−2.9% to +10.0%) and +17.4% this season. It is one of several cuts looked at, and 837 of
the 1,210 lone outliers were at BetMGM, Fanatics or theScore Bet, which the board does not price. Where
DraftKings or FanDuel was the lone book, the under went 61-41 (+5.9%, −12.3% to +22.6%) and the over
80-57 (+1.6%). The lone lines were live ones, updated a median of 0.4 minutes before the snapshot. On the
yards markets a point is a small gap, so nearly every player has some book that far away, and that is
why "every book that is apart" is so large.

**A slip this turned up.** The Odds API lists a kickoff two to five minutes later than the schedule
does for about half the games. The model counts a game as history once its kickoff is before the time
being priced, so pricing a finished game at the API's time counts that game's own box score. The live
board cannot do this, because the game has not been played, and the TD and volume back-tests price at the
schedule's kickoff. But `backfill_td.py --to-log` priced the bought games at the API's time when it
wrote them into the private TD log. For 50 of those 115 games the formula's chance and the snap share in
that log had seen the game. The History tab's "TD favourites" card reads those rows for its second line.
`backtest_history.py` prices at the schedule's kickoff, and a test holds it there.

On 2026-12-18 the owner said to rewrite the rows. `backfill_td.py --rewrite-log` prices each bought game
again at the schedule's kickoff and swaps its rows in the private log, leaving every other line as it was:

- **5,010 rows out, 5,089 in:** 1,647 the same, 3,322 changed, 120 new and 41 gone. The 8,326 rows from
  board runs are byte for byte what they were. No price and no book's chance changed anywhere.
- **In the 50 games listed late,** 2,151 of 2,184 rows have a different formula's chance (0.017 on average,
  0.23 at most) and 2,046 a different snap share (0.06 on average). In the 65 listed on time, 883 rows
  moved by 0.001 at most: the small changes the model and its data have had since those rows were
  written, the league-average fix of 2026-12-08 among them.
- **Each game is priced on the roster going into it,** not today's. `--to-log` used the player table as it
  stood on the day it ran, so a player no longer listed with a team by then was missing from its earlier
  games. That is the 120 new rows: 19 players in 45 games, Keenan Allen and Josh Downs in 5 each. The 41
  gone are all in the 50 games listed late: players priced only because the game itself had been seen.
  `--to-log` now prices a played game the same way.
- **The card's second line went from 181 of 372 to 179 of 370,** not to the 178 of 368 estimated before
  the rewrite. The estimate swapped three columns in the rows both versions had; the rewrite also changes
  which players are in the log. The first line, the games since it was noticed, does not read these rows.
- **No fitted number came from these rows.** The TD formula's share is fitted from box scores; the blend,
  the de-vig and the price ranges are judged on the purchase files, which win over the log; the
  calibration layers and the monthly refit never read the TD log. `backtest_td.py` prints the same output
  to the byte before and after the rewrite.

### What is still unverified

- The blowout rule has only run in a unit test with a made-up alt line.
- Same-game ticket prices are the legs multiplied together. A book prices a same-game parlay shorter than
  that when the legs move together, so check the real price before using a boost. The History tab's
  tickets record is graded at the multiplied price too, so it is better than what a book would have paid.
- A moneyline on a ticket is priced from the book's own odds. The model does not predict winners, so a
  ticket's edge comes only from its other legs.
- Touchdown favourites: under +200, players scored 47% of the time against the 42% the book's price says
  once the vig is taken off evenly, and the 40% the model says (see "Touchdowns against the books"). If
  that holds, an edge on a favourite's touchdown is measured against a book number that is too low. The
  first 31 favourites after it was noticed did not follow it (9 scored), and the History tab keeps count.
- The ten-book record of the live pulls (`private_logs/books/`) has two real runs behind it, both on
  2026-12-18: each kept all 14 games with ten books named and was billed 77 credits, the 74 markets that
  came back and 3 for the game lines, so no call cost more than it would have with two. A full week has
  not been seen yet.
- The overs hold of 2026-12-18 rests on closing lines, which are harder to beat than the prices the board
  lists. On the live board's first three weeks the three overs it added had about broken even (59-52),
  and receiving yards overs were 44-34 (see "Every over on hold"). The held legs are still graded.
- With every over held, most tickets are unders and a touchdown around a moneyline, which has no model
  edge of its own. How those tickets do has not been seen: the Tickets tab's record starts counting them
  with the games of Sat Dec 19.
- No touchdown price range is settled on log loss yet. The gate from +200 up rests on how the model's own
  legs did there, on eight weeks of games.
- The TD blend moved to 50% on 2026-12-18 on log loss over 1,850 player-games. On those games the book
  alone scores the same as the half-way mix, so they do not show the formula adding to the book's price,
  and the live TD legs priced at 25% were 10-18. The first board priced at 50% is Sat Dec 19's, and the
  History tab counts its TD legs apart from then on (see part 6 of "Touchdowns against the books").
- Team volume: the model's team plays, run rate and targets barely track what teams then do (see
  "Receptions on hold"). Every volume and yards projection rests on them. The fix for it is built and
  switched off, because its back-test did not show better legs (see "The team volume fix"). Receptions are
  on hold on both sides, and nothing in the back-test says they should come off it.
- The passing fix: its back-test judged 100 receiving yards legs the board had already picked, and the
  interval on kept against dropped reaches past zero. The legs it would add have never been graded. The
  shadow run collects them from 2026-12-08 on, and the switch stays off meanwhile (see "The passing fix").
- The straight lines in `CALIBRATION` and `CALIBRATION_FIX` were fitted while league averages still took
  in later games (see "League averages: earlier games only"). They were not refitted: the difference is
  about a tenth of a yard at the average projection.
- The closing line record is whole only from 2026-12-09. For earlier games a closing price exists only for
  legs still on the last board, which may lean against the model, and the legs that had left the board
  are counted as "no closing price kept". Whether a leg leaving the board mostly means the line moved its
  way has not been measured; the full log will show it.
- The weather: nothing is priced with it. The back-test covers 2022 to 2026, players included, but snow
  is 12 games and the card's rain and snow flags can be checked on three seasons only. The card's wind
  flag is the gust rule (wind above 15 mph, or gusts of 35 mph or more). A steady line of 14 mph or more,
  which the card held for part of 2026-12-09, matches the gamebooks' windy games better, but its games
  did not show the drop in receiving yards that the gust rule's games show. The rule was chosen after
  seeing that, so it has not been tested on games it was not picked on. The rain flag goes by the chance
  of rain. Set against a flag by the forecast's amount on 2024 to 2026, neither rule's games showed a
  firm miss in the model's projections, so nothing says which is the better flag (see "The weather").
  How the forecast from two and a half days out compares with the one near kickoff has not been
  measured, and neither has how often Open-Meteo refuses a pull from GitHub; the weather log collects
  both.

**Games** is one card per game, in kickoff order. A card shows the kickoff, the count of A and B legs, both
teams with their records, the total and the home spread, the stadium with its roof and, for an open-air
game, the forecast for kickoff, a badge when a skill player is out or questionable, and a "Weather:" badge
when the wind or rain flag is up (see The weather). The next kickoff has an accent border; games that have kicked off go grey and move to
the bottom. Four buttons open a card in place:

- **Picks** A tier, then B tier, one row per leg: the best price and its book, the other book's price, the
  model's chance against the book's, the edge, and badges for the tier and each flag. Tap a row for the
  reasoning. Tap its star to put it in "My ticket".
- **Parlays** that game's best same-game tickets of two and three legs.
- **Skips** the popular props the model does not like, each with its reason.
- **Changes** what moved in that game since the previous run, drawn old to new.

Only the next kickoff starts open. What you open and close is remembered on that phone, and every card has
its own address (the page address followed by `#KC-BUF`, away team first) so a game can be linked.

The filter bar above the cards is remembered too: tier, side, market, which book has the best price, "both
halves agree only" (hides legs flagged "calibration flips the literal lean"), hide rooting conflicts, hide
questionable players, a search by player or team, and a sort. The counts on each card follow the filters
and a card with nothing left is hidden. Sorting by edge or price also moves the best card to the top.

**Tickets** has the two boost suggestions, the board's best same-game parlays and "My ticket": every
starred leg, with a button that copies them as plain text, one per line (player, market, line, price,
book). The model builds no multi-game parlays, so that part says so. Beside the Boosts, 2 legs and 3 legs
headings is that ticket type's graded record, won-lost and units ("record 7-19, −1.13u"): every graded
ticket of that type at one unit each, the same count as the History tab's "Suggested tickets" card over
the whole record, whatever period History is set to. It appears a moment after the tab opens, because
the record file is only fetched when the Tickets or History tab is opened, and a type with no graded
ticket shows nothing.

**Changes** shows the same cards with only what changed. **Re-run** starts a run with one tap and lists the
next runs.

**History** reads `docs/record.json` (see Grading). A toggle at the top picks the last 7 days, the last 30
days or the season, and everything below it follows the toggle except "What's hitting lately" and the two
"Watching" cards:

- **The record** at flat one-unit stakes: won-lost, hit rate and ROI. A push counts as a unit staked and
  returned; a void (the player did not play) does not count. Hit rate leaves pushes out.
- **By market and side, in each tier** one row for each market and side (attempts overs, attempts unders,
  and so on down to TD), with the A tier record and hit rate beside the B tier ones. A hit rate is green
  when it beats the breakeven for those legs' average price and red when it does not.
- **What's hitting lately** the three best and three worst buckets by ROI over the last 30 days, among
  buckets with at least 15 graded legs.
- **Skips** how the skipped bets did, by kind: a skipped bet that lost saved a unit, one that won cost what
  it paid.
- **Closing line** how often the market moved the model's way after a leg was first listed: toward, against
  and no move, for every leg, by the tier it was first listed in, by market, and for the legs still on the
  last board beside the ones that had left it (see Grading).
- **Suggested tickets** the Tickets tab's two-leg and three-leg lists and its boost picks, each graded as a
  whole ticket: how many, won-lost, units and ROI (see Grading).
- **Watching** two cards about open questions rather than the record (see Grading): TD favourites under
  +200 against the book's number, and receiving yards on the board against the shadow run.
- **Splits** by tier, market, over/under/TD, whether the calibrated and literal numbers agreed, book,
  favorite or underdog, and game total (under 42, 42 to 48, over 48). Each bucket shows its sample size,
  and its hit rate is green or red against the breakeven for that bucket's average price.
- **Calibration** the model's probability in five-point buckets against how often those legs hit, with the
  literal model's average for the same legs.
- **Every graded leg**, newest game first, in the same cards as Games with a Picks and a Skips section and
  the same filter bar (one set of filters for both tabs). Each row has the result, the actual stat and the
  margin, the price and its tier, and the first price the board listed it at, so line moves show. Open a
  leg to see which way the book that first listed it had moved by the last board (the closing price itself
  is not published).

A leg that is new, or whose line or price moved, since the board that phone last showed is marked "new" or
"moved". All of this memory (filters, open cards, starred legs, the last board seen, the theme) is kept in
that browser only.

## The weather: shown and logged, not priced

Every run pulls a forecast for each open-air game in its window (`src/fetch_weather.py`) and puts it on that
game's card. Nothing is priced with it. No probability, edge, tier or ticket reads the weather: one test
builds the same board with a storm in the forecast and with no forecast, and checks that every leg, ticket
and boost comes out the same; another checks that the files that price and grade never mention it.

### What a card shows

The source is [Open-Meteo](https://open-meteo.com/)'s forecast: free, no key, no sign-up, and one call a
run for every stadium on the board. For each open-air game the board keeps:

- the temperature at kickoff, in Fahrenheit
- the wind at kickoff, in miles an hour: the steady wind 10 metres above the ground, not the gusts
- the strongest gust forecast during the game, which the card names from 20 mph up
- the chance of rain or snow during the game (the highest of the game's hours) and how much is forecast,
  in inches of water, or inches of snow when it is snow

"At kickoff" is the hour kickoff falls in: Open-Meteo forecasts by the hour, so a 4:25 kickoff reads the
4:00 numbers. "During the game" is the four hours from the start of that hour.

A card is flagged, with a "Weather:" badge that shows without opening the card, when

- the wind at kickoff is above 15 mph (the whole number the card shows, so 16 and up), or
- the strongest gust forecast during the game is 35 mph or more, or
- rain or snow is likely: a chance of 50% or more in one of the game's hours. Open-Meteo counts an hour as
  wet from 0.1 mm of rain, so "likely" says that some rain is expected, not how much; the amount is beside it.

The wind badge names the rule that raised it: "wind above 15 mph" or "gusts of 35 mph or more". The gust
rule is there because the forecast's steady wind reads lower than the wind a stadium records. Over 2022 to
2025 the official gamebooks had wind above 15 mph in 45 open-air games, and the forecast's wind at kickoff
was above 15 in 16 of them. 35 mph is the gust level at which the flag matched those gamebooks best (see
"The gust level" below). For part of 2026-12-09 the card held another rule, a steady wind of 14 mph or
more with no gusts in it. That line matches the gamebooks better still, but the games it marks did not
show the drop in receiving yards that the gust rule's games show, and it was taken off the same day (see
"The card's wind flag" below).

The rain badge reads "rain likely" and goes by the chance. A flag by the forecast's amount instead, at
least 0.01 inches of water over the game, was set against it on 2024 to 2026. Neither rule's games showed
a firm miss in the model's projections for a player, so the flag was left as it is (see "The rain flag:
by the chance or by the amount" below).

Only open-air stadiums get a forecast. A fixed roof needs none. A retractable roof (Arizona, Atlanta,
Dallas, Houston and Indianapolis) is opened or shut on game day and nothing here knows which, so those
cards say "retractable roof" and are never flagged. A game at a neutral site gets no forecast: the table of
stadiums in `fetch_weather.py` holds the 30 home stadiums and nothing else.

The forecast is on the Games tab's cards and in `docs/board.txt`. If Open-Meteo cannot be reached the run
goes on, the board is built without weather and a note on it says so. A forecast pulled more than three
hours before the board was built, or for another kickoff time, is not shown.

Every run adds one row per game to `logs/weather_log.csv`: the roof, the numbers above, the flag, when the
forecast was pulled, and a note when there was no forecast. Weather is not a book's price, so this log is
public like the picks log. It is there to check later how the forecast from two and a half days out
compares with the one near kickoff. A game comes onto the board up to 60 hours before kickoff, so its
first row is its forecast from about two to two and a half days out, and its last usually comes from the
run the pregame check starts 70 to 85 minutes before its kickoff (see Schedule). A row is written whether
or not a flag is up, and how far ahead it was pulled is the kickoff time minus the pull time, both in the
row. Nothing reads the log yet. It began on 2026-12-09, so the comparison needs some weeks of games
before it can say anything.

Open-Meteo keeps earlier forecasts of its own as well. Its "Previous Runs" service, by its documentation
page as read on 2026-12-09, gives the wind, the rain and snow amounts and the temperature as they were
forecast one to seven days ahead, for most of its models from January 2024. That page lists no gusts and
no chance of rain, which are what the gust rule and the rain flag go by, so for those two this log is the
only record. Nothing has been pulled from that service.

Open-Meteo's terms, read on 2026-12-08: the free service is for non-commercial use and under 10,000 calls a
day, and the data is licensed CC BY 4.0, which asks for a credit and a link wherever it is shown. The Games
tab, `board.txt` and this file carry it: [Weather data by Open-Meteo.com](https://open-meteo.com/). Its
limits are counted by address, and GitHub's machines share theirs with other people's jobs, so a pull may
be refused now and then. How often is not known yet; the log's note column will show it.

### The back-test: did rain, snow or wind move what teams and players did?

    python src/backtest_weather.py

It asks whether rain, snow or wind shifted a team's receiving yards, run rate and pass attempts, how firm
each answer is, and whether the model's own projections, for a team and for a player, miss in that
weather. It also finds the gust level for the card's wind flag, and sets the two rules its rain flag could
go by against each other. It changes nothing the board reads. The numbers below are from 2026-12-09:
seasons 2022 to 2026, the last through week 13.

**The earlier seasons.** A board run fetches this season's files only. The files of 2022 to 2025 are
fetched once, by hand:

    python src/backtest_weather.py --download
    python src/backtest_weather.py --download players

The first is the play-by-play: four files from nflverse, about 85 MB. The second is the same seasons' snap
counts and weekly player stats: eight files, about 4 MB, which the model needs before it can project a
player. Both are kept in `data/nflverse/past/` and not committed. Without the first the back-test runs on
this season alone and says so. Without the second it measures the teams and says the players are not
measured. The first run also pulls each season's past weather for the 20 open-air stadiums (20 free calls
a season) and keeps it in `data/weather/`. 2022 is as far back as the source's archive of forecasts goes.

**The games.** Every game played at a team's own stadium, regular season and playoffs: 1,295 games, 854 in
the open air and 441 under a roof (a retractable roof counts as a roof, open or shut). Neutral-site games
are left out. The playoffs are in because they hold 4 of the 12 snow games; every fit gives them a term of
their own.

**The weather, measured three ways.**

- *The gamebook*: the line the home team writes for the official gamebook before kickoff (a description,
  the temperature and the wind), which nflverse carries in its play-by-play file. Rain is a description
  that names rain, drizzle or showers. Snow is one that names snow, flurries, sleet or a wintry mix. A
  line that only expects it ("chance of rain") counts as neither. Wind is above 15 mph.
- *The source*: Open-Meteo's archive of its own forecasts, read by the same code as the game cards. Rain
  is at least 0.01 inches of water during the game and no snow. Snow is at least 0.1 inches of snow.
- *The card's flag*: the card's own rules, as above. For wind that is the source's wind at kickoff above
  15 mph, or a gust of 35 mph or more during the game. This is the one a board could act on.

| Open-air games with | By the gamebook | By the source | The card's flag |
|---|---|---|---|
| Wind | 50 above 15 mph | 28 above 15 mph | 49 |
| Rain | 62 | 84 | 46 (2024 to 2026) |
| Snow | 12 | 10 | 3 (2024 to 2026) |

The source's archive holds the chance of rain or snow only from 2024, so the card's rain and snow flags
can be counted and checked on three seasons, 488 open-air games. The wind flag needs no chance and is
checked on all five.

The source and the gamebook agree on temperature (correlation 0.99) and less well on wind (0.80). The
source averages 7.2 mph and the gamebook 8.1, and the 50 games the gamebook had above 15 mph averaged 18.1
there and 14.4 by the source, which had 17 of them above 15. Of the 74 games where the gamebook names rain
or snow, the source had 47 as wet. One gamebook wind is left out as a misprint: 44 mph on a day the source
had 4 mph and gusts of 9.

**The gust level.** Found on 2022 to 2025 and checked on 2026. In those four seasons the gamebook had wind
above 15 mph in 45 of 733 open-air games. The forecast's wind at kickoff was above 15 in 27 games, 16 of
them among the 45. For each gust level from 20 to 45 mph the flag was taken as "wind at kickoff above 15,
or a gust at or above the level", and scored by its match with the gamebook: twice the games both mark,
over the games the flag marks plus the games the gamebook marks.

| Gust level, in mph | Flagged | Windy in the gamebook too | False alarms | Missed | False alarms, share | Match |
|---|---|---|---|---|---|---|
| No gust rule | 27 | 16 | 11 | 29 | 41% | 0.444 |
| 40 | 30 | 16 | 14 | 29 | 47% | 0.427 |
| **35** | 45 | 21 | 24 | 24 | 53% | **0.467** |
| 30 | 68 | 24 | 44 | 21 | 65% | 0.425 |
| 28 | 92 | 31 | 61 | 14 | 66% | 0.453 |
| 25 | 126 | 37 | 89 | 8 | 71% | 0.433 |
| 20 | 232 | 42 | 190 | 3 | 82% | 0.303 |
| A steady line instead, with no gusts in it: 14 mph or more | 62 | 29 | 33 | 16 | 53% | 0.542 |

35 mph matches best of the gust levels, and it is the level the card uses. Three things to know about it:

- The games do not pin it down. Every level from 32 to 36, and 28 and 29, matches within 0.02 of the best,
  and resampling the games puts the best level anywhere from 25 to 42 nine times in ten.
- Gusts are a rough stand-in. At 35 the flag marks as many games as the gamebook does, 45, and 21 are the
  same games. The 18 games the gust rule adds averaged 13.8 mph in the gamebook, and 5 were above 15.
- A steady line with no gusts in it matches the gamebook better. "Wind at kickoff of 14 mph or more"
  marks 62 games and 29 of them are the gamebook's (match 0.542, the best of the lines from 10 to 20
  mph). The card held that line for part of 2026-12-09. A better match with the gamebook's wind did not
  make it the better flag: the games it adds are not games where the passing game suffered (see "The
  card's wind flag" below), and it was taken off.

On 2026, which the level was not found on: 119 open-air games, 5 windy by the gamebook; the flag marks 4
and 3 of them are right (the 14 mph line: 4, and 2 right). The back-test prints the level `GUST_FLAG_MPH`
in `fetch_weather.py` should hold, and says so in capitals when the two differ.

**Two comparisons.** *Within each team*: a straight-line fit that takes out each team's own level that
season, each opponent's own level that season, the spread, the week and the playoffs, so a team's games in
the weather are set against its own open-air games without it. Rain, snow and wind go into the fit
together, so each is measured with the other two held fixed. *Against the model*: what happened minus what
the model projected from earlier games only (weeks 5 on), with each season's own average miss taken out.
Here each kind of weather is set against two things: roofed games, and open-air games without it. A
weather game is an open-air game, so the second cannot be a roof's doing. The first shows whether the miss
is also there against games with no weather at all, and the gap between the two baselines, the roof
itself, is given with them. A shift that showed against roofed games alone would be the roof and not the
weather. This comparison is the one that matters for pricing, because it is the miss a weather term would
remove.

**How firm.** Two checks that have to agree. The 95% interval comes from resampling whole games 2,000
times, as in the other back-tests. "By luck" is how often a shift that big turns up when the open-air
games of each season swap their weather at random; against roofed games the swaps are among every game of
the season, each trading its roof and its weather with another. FIRM is an interval clear of zero and luck
under 5%; "leaning" is one of the two; a group of fewer than 5 games is not measured. Within teams the
yardstick is roofed games against open-air games with none of that weather. A roof also takes away the
light wind and the cold of an ordinary day, so the yardstick need not be zero. A weather shift no bigger
than it is not evidence.

Within each team, 2022 to 2026 (the card's rain and snow flags: 2024 to 2026). In open-air games without
weather a team averaged 233 receiving yards, a run rate of 43.0% and 32.9 pass attempts:

| | Weather | Games | Shift | 95% interval | By luck | |
|---|---|---|---|---|---|---|
| Receiving yards, a team | Rain, by the gamebook | 62 | −25.7 | −41.0 to −10.3 | under 0.1% | FIRM |
| | Rain, by the source | 84 | −20.1 | −32.9 to −7.2 | 0.1% | FIRM |
| | Rain, the card's flag | 46 | −13.2 | −31.7 to +7.2 | 12.4% | not firm |
| | Snow, by the gamebook | 12 | −26.2 | −57.7 to +6.7 | 9.5% | not firm |
| | Snow, by the source | 10 | −29.0 | −72.4 to +11.5 | 7.4% | not firm |
| | Snow, the card's flag | 3 | | | | too few games |
| | Wind above 15, by the gamebook | 50 | −21.1 | −37.1 to −4.1 | 0.6% | FIRM |
| | Wind, the card's flag | 49 | −19.3 | −32.8 to −4.9 | 1.7% | FIRM |
| | Yardstick: roofed | 441 | +8.8 | +1.1 to +16.7 | | not zero |
| Run rate, in points | Rain, by the gamebook | 62 | +2.5 | +0.5 to +4.3 | 0.1% | FIRM |
| | Rain, by the source | 84 | +1.8 | +0.3 to +3.3 | 1.1% | FIRM |
| | Rain, the card's flag | 46 | +1.5 | −1.0 to +4.1 | 12.5% | not firm |
| | Snow, by the gamebook | 12 | +2.5 | −1.6 to +6.3 | 12.7% | not firm |
| | Snow, by the source | 10 | +3.0 | −1.2 to +7.1 | 9.3% | not firm |
| | Snow, the card's flag | 3 | | | | too few games |
| | Wind above 15, by the gamebook | 50 | +1.5 | −0.3 to +3.1 | 8.6% | not firm |
| | Wind, the card's flag | 49 | +2.1 | +0.4 to +3.8 | 2.1% | FIRM |
| | Yardstick: roofed | 441 | −0.1 | −1.1 to +0.7 | | about zero |
| Pass attempts | Rain, by the gamebook | 62 | −1.2 | −2.8 to +0.4 | 10.1% | not firm |
| | Rain, by the source | 84 | −1.0 | −2.2 to +0.3 | 9.8% | not firm |
| | Rain, the card's flag | 46 | −1.0 | −2.9 to +0.7 | 23.0% | not firm |
| | Snow, by the gamebook | 12 | −1.6 | −4.6 to +1.9 | 29.9% | not firm |
| | Snow, by the source | 10 | −1.8 | −5.6 to +2.2 | 26.5% | not firm |
| | Snow, the card's flag | 3 | | | | too few games |
| | Wind above 15, by the gamebook | 50 | −1.4 | −3.0 to +0.3 | 5.8% | not firm |
| | Wind, the card's flag | 49 | −1.1 | −2.7 to +0.4 | 13.4% | not firm |
| | Yardstick: roofed | 441 | +0.5 | −0.3 to +1.3 | | about zero |

The yards went with each throw being worth less, not with fewer throws. Receiving yards per attempt fell
0.7 in rain by the gamebook, 0.4 in rain by the source, 0.4 in wind by the gamebook and 0.5 in the games of
the card's wind flag, all firm, against 7.1 in open-air games without weather. Pass attempts fell by 1.0
to 1.4 in those rows and are firm in none.

With the wind as a number instead of a line at 15 mph, every open-air game counts. Each 5 mph more went
with 8.6 fewer receiving yards a team by the gamebook's wind (−12.9 to −4.5) and 7.1 fewer by the source's
(−11.5 to −2.6), both firm; with 0.5 points more run rate by the gamebook's wind (−0.0 to +0.9, leaning);
and with 0.3 fewer pass attempts (not firm).

Three checks. *Season by season*: the gamebook's rows with each season fitted on its own, the games in
brackets:

| | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| Receiving yards in rain | −21.9 (15) | −31.9 (17) | −43.5 (5) | +24.8 (8) | −43.4 (17) |
| Receiving yards in snow | −13.3 (1) | −43.9 (3) | −28.0 (3) | −14.8 (5) | no games |
| Receiving yards in wind | −1.5 (13) | −49.1 (7) | −26.1 (9) | −20.3 (16) | −36.2 (5) |
| Run rate in rain, points | +2.3 (15) | +2.3 (17) | +0.9 (5) | −1.6 (8) | +5.2 (17) |
| Run rate in snow | +3.8 (1) | +3.5 (3) | +5.9 (3) | −0.6 (5) | no games |
| Run rate in wind | −1.1 (13) | +1.2 (7) | +1.8 (9) | +2.7 (16) | +3.6 (5) |
| Pass attempts in rain | −1.2 (15) | −1.3 (17) | +0.1 (5) | +2.7 (8) | −3.1 (17) |
| Pass attempts in snow | −1.0 (1) | −3.3 (3) | −5.1 (3) | +1.9 (5) | no games |
| Pass attempts in wind | +0.9 (13) | −2.5 (7) | −1.9 (9) | −1.6 (16) | −4.2 (5) |

Receiving yards fell in rain in four seasons of five; 2025's eight rain games went the other way on all
three measures. They fell in wind in every season, though 2022's 13 games show next to nothing. *Within
the stadium*: the same fit with each stadium's own level taken out as well, so a shift that belonged to
the place and not to the weather would go away. It stays: rain −25.3 receiving yards (−40.3 to −9.2,
firm) and +2.5 points of run rate (+0.5 to +4.3, firm); wind −20.3 yards (−37.7 to −2.5, firm); snow
−25.2 yards (−57.6 to +9.0, not firm).

*The card's wind flag*, which is the part of the wind a board could act on. Its row above is 49 games and
19.3 fewer receiving yards a team, firm. Below, the games it marks are split two ways, and beside them is
the steady line the card held for part of 2026-12-09 (the source's wind at kickoff of 14 mph or more,
whatever the gusts), whole and split the same two ways. Each group is fitted with the source's rain and
snow:

| Receiving yards, a team | Games | Shift | 95% interval | By luck | |
|---|---|---|---|---|---|
| The card's flag: all it marks | 49 | −19.3 | −32.8 to −4.9 | 1.7% | FIRM |
| The card's flag, the gamebook above 15 too | 24 | −23.3 | −42.5 to −1.4 | 3.7% | FIRM |
| The card's flag, the gamebook at 15 or less | 25 | −15.6 | −33.7 to +2.7 | 14.5% | not firm |
| The card's flag, the source's wind above 15 | 28 | −16.2 | −32.7 to +1.2 | 11.8% | not firm |
| The card's flag, by its gusts alone | 21 | −23.5 | −46.0 to +1.3 | 4.4% | leaning |
| The steady 14 mph line: all it marks | 66 | −8.0 | −21.3 to +5.9 | 24.7% | not firm |
| The 14 mph line, the gamebook above 15 | 31 | −16.3 | −36.9 to +5.6 | 8.7% | not firm |
| The 14 mph line, the gamebook at 15 or less | 35 | −1.0 | −18.7 to +16.4 | 91.2% | not firm |
| The 14 mph line, the source's wind above 15 | 28 | −15.6 | −32.1 to +1.5 | 13.1% | not firm |
| The 14 mph line, the source at 14 or 15: what the lower line adds | 38 | −2.5 | −22.3 to +18.4 | 78.0% | not firm |

The two rules share 38 games; 11 are marked by the gust rule alone and 28 by the 14 mph line alone. The
line does what it was chosen for and catches more of the gamebook's windy games, 31 of the 50 where the
gust rule catches 24. But the games it adds are not games where receiving yards fell: the 38 the source
had at 14 or 15 mph show next to nothing (−2.5), and so do the 35 the gamebook had at 15 or less (−1.0).
The gust rule's games show the drop, 19.3 yards and firm, and it is there in each half: 23.3 where the
gamebook agrees and 15.6 where it does not, 16.2 where the steady wind is above 15 and 23.5 where the
gusts alone raise the flag. On their own the first of those four is firm, the last is leaning and the
other two are not firm. The run rate says the same: +2.1 points and firm for the gust rule's games (+0.4
to +3.8), +3.8 and firm where the gusts alone raise it (+1.0 to +6.4), and −0.2 for the 14 mph line's.
One reading is that a strong gust says more about a passing game than one or two more miles an hour of
steady wind do, whatever the gamebook's own wind line says. It is only a reading: these are two rules
tried on the same games, and picking the one with the bigger drop is itself a test that luck can win. On
this table the card went back to the gust rule on 2026-12-09.

Against the model, weeks 5 on, all five seasons: 983 games. A player counts where the model's own
back-test gives him a real role: receiving yards for receivers and tight ends projected for 3 or more
targets (6,280 player-games), receptions for those and for running backs projected for 3 or more (7,551),
and rush attempts for running backs projected for 6 or more carries (2,623). In roofed games and in
open-air games without weather the model's average miss was +4.1 and +3.3 receiving yards, +0.2 and +0.2
receptions, and 0.0 and −0.1 rush attempts. Each cell is the shift, its 95% interval and how often luck
matches it:

| A player | Weather | Games | Against roofed games | | Against open-air games without it | |
|---|---|---|---|---|---|---|
| Receiving yards | Rain, by the gamebook | 46 | −7.0 (−11.0 to −2.6), 0.1% | FIRM | −6.0 (−10.1 to −1.8), 0.6% | FIRM |
| | Rain, by the source | 63 | −5.1 (−8.6 to −1.5), 0.8% | FIRM | −4.1 (−7.4 to −0.7), 2.6% | FIRM |
| | Rain, the card's flag | 29 | −1.2 (−6.7 to +4.1), 68.4% | not firm | −1.0 (−6.3 to +3.8), 71.1% | not firm |
| | Snow, by the gamebook | 12 | −11.0 (−17.9 to −4.1), 1.0% | FIRM | −10.1 (−17.0 to −3.2), 1.1% | FIRM |
| | Snow, by the source | 10 | −6.1 (−13.2 to +0.5), 20.8% | not firm | −5.0 (−12.1 to +1.4), 24.9% | not firm |
| | Wind above 15, by the gamebook | 46 | −4.5 (−9.4 to +0.6), 4.0% | leaning | −3.6 (−8.5 to +1.5), 9.2% | not firm |
| | Wind, the card's flag | 44 | −4.8 (−8.5 to −0.9), 3.8% | FIRM | −3.8 (−7.4 to −0.1), 7.1% | leaning |
| | The roof itself | 333 | | | +0.9 (−1.0 to +2.9) | about zero |
| Receptions | Rain, by the gamebook | 46 | −0.4 (−0.7 to −0.2), 0.1% | FIRM | −0.4 (−0.6 to −0.2), 0.3% | FIRM |
| | Rain, by the source | 63 | −0.2 (−0.4 to +0.0), 6.9% | not firm | −0.2 (−0.4 to +0.0), 14.9% | not firm |
| | Rain, the card's flag | 29 | −0.0 (−0.4 to +0.3), 88.1% | not firm | −0.1 (−0.4 to +0.3), 73.3% | not firm |
| | Snow, by the gamebook | 12 | −0.9 (−1.2 to −0.5), 0.1% | FIRM | −0.9 (−1.2 to −0.4), under 0.1% | FIRM |
| | Snow, by the source | 10 | −0.4 (−0.8 to +0.0), 18.1% | not firm | −0.3 (−0.7 to +0.1), 22.0% | not firm |
| | Wind above 15, by the gamebook | 46 | −0.2 (−0.4 to +0.1), 15.0% | not firm | −0.2 (−0.4 to +0.1), 22.1% | not firm |
| | Wind, the card's flag | 44 | −0.3 (−0.5 to −0.0), 3.1% | FIRM | −0.2 (−0.4 to +0.0), 6.7% | not firm |
| | The roof itself | 333 | | | +0.0 (−0.1 to +0.1) | about zero |
| Rush attempts | Rain, by the gamebook | 46 | +1.2 (+0.3 to +2.3), 1.0% | FIRM | +1.3 (+0.4 to +2.3), 0.6% | FIRM |
| | Rain, by the source | 63 | +0.2 (−0.6 to +1.0), 58.6% | not firm | +0.2 (−0.6 to +1.0), 62.0% | not firm |
| | Rain, the card's flag | 29 | +0.8 (−0.6 to +2.4), 17.8% | not firm | +1.0 (−0.3 to +2.5), 9.4% | not firm |
| | Snow, by the gamebook | 12 | +2.2 (+0.2 to +4.0), 1.3% | FIRM | +2.2 (+0.3 to +4.1), 1.5% | FIRM |
| | Snow, by the source | 10 | +2.7 (+0.8 to +4.7), 0.5% | FIRM | +2.7 (+0.8 to +4.7), 0.6% | FIRM |
| | Wind above 15, by the gamebook | 46 | +0.6 (−0.4 to +1.5), 22.0% | not firm | +0.6 (−0.4 to +1.6), 16.9% | not firm |
| | Wind, the card's flag | 44 | +0.7 (−0.4 to +1.7), 14.5% | not firm | +0.6 (−0.4 to +1.6), 15.9% | not firm |
| | The roof itself | 332 | | | +0.1 (−0.3 to +0.5) | about zero |

The card's rain flag is 2024 to 2026 only, and its snow flag went up in 3 of those games, too few to
measure. The same for the teams, where the model projects a run rate and dropbacks (pass attempts plus
sacks); their average miss in roofed games and in open-air games without weather was +0.3 and −0.4 points
of run rate, and −0.1 and +0.2 dropbacks:

| A team | Weather | Games | Against roofed games | | Against open-air games without it | |
|---|---|---|---|---|---|---|
| Run rate, in points | Rain, by the gamebook | 46 | +1.8 (−0.4 to +4.0), 10.4% | not firm | +2.4 (+0.1 to +4.6), 2.7% | FIRM |
| | Rain, by the source | 63 | +1.2 (−0.9 to +3.4), 17.7% | not firm | +1.8 (−0.2 to +3.9), 4.9% | leaning |
| | Rain, the card's flag | 29 | +1.4 (−1.6 to +4.8), 32.3% | not firm | +1.6 (−1.4 to +4.9), 26.3% | not firm |
| | Snow, by the gamebook | 12 | +4.1 (−0.5 to +9.0), 3.7% | leaning | +4.7 (+0.2 to +9.5), 1.5% | FIRM |
| | Snow, by the source | 10 | +2.5 (−1.6 to +6.0), 24.1% | not firm | +3.0 (−0.9 to +6.5), 15.3% | not firm |
| | Wind above 15, by the gamebook | 46 | +1.3 (−1.1 to +3.8), 20.0% | not firm | +1.9 (−0.4 to +4.3), 6.3% | not firm |
| | Wind, the card's flag | 44 | +1.1 (−1.0 to +3.2), 28.8% | not firm | +1.7 (−0.4 to +3.7), 10.6% | not firm |
| | The roof itself | 333 | | | +0.6 (−0.3 to +1.4) | about zero |
| Dropbacks | Rain, by the gamebook | 46 | −1.3 (−3.3 to +0.7), 15.7% | not firm | −1.5 (−3.5 to +0.4), 9.8% | not firm |
| | Rain, by the source | 63 | −1.1 (−2.8 to +0.6), 15.7% | not firm | −1.2 (−3.0 to +0.5), 11.5% | not firm |
| | Rain, the card's flag | 29 | −1.3 (−4.1 to +1.4), 29.8% | not firm | −1.1 (−3.8 to +1.5), 38.5% | not firm |
| | Snow, by the gamebook | 12 | −2.9 (−7.1 to +1.1), 8.0% | not firm | −3.1 (−7.3 to +0.9), 5.9% | not firm |
| | Snow, by the source | 10 | −1.2 (−5.0 to +2.7), 50.3% | not firm | −1.4 (−5.3 to +2.6), 46.6% | not firm |
| | Wind above 15, by the gamebook | 46 | −1.3 (−3.3 to +0.6), 13.5% | not firm | −1.6 (−3.4 to +0.3), 7.5% | not firm |
| | Wind, the card's flag | 44 | −0.8 (−2.4 to +0.9), 37.4% | not firm | −1.0 (−2.5 to +0.7), 29.0% | not firm |
| | The roof itself | 333 | | | −0.2 (−0.9 to +0.6) | about zero |

**The rain flag: by the chance or by the amount.** The card's rain flag goes by the chance: 50% or more in
one of the game's hours, when what is forecast is rain and not snow. The other rule it could go by is the
amount: at least 0.01 inches of water forecast over the game and under 0.1 inches of snow, which is the
back-test's "rain by the source". The two were set against each other on 2024 to 2026, the seasons whose
chance is in the source's archive, so both are read on the same 488 open-air games. The gamebook names
rain in 30 of them:

| The rain flag | Flagged | Rain in the gamebook too | False alarms | Missed | False alarms, share | Match |
|---|---|---|---|---|---|---|
| By the chance | 46 | 22 | 24 | 8 | 52% | 0.579 |
| By the amount | 49 | 21 | 28 | 9 | 57% | 0.532 |

Both rules mark 30 games (the gamebook names rain in 18 of them), the amount alone marks 19 (3) and the
chance alone 16 (4). Against the model's projection for a player, weeks 5 on, each rule is fitted with the
card's snow flag and wind flag, so that the rain rule is all that differs between them. The first row of
each stat is the gamebook's own rain on these seasons, and the last three are the same games split three
ways in one fit:

| A player, 2024 to 2026 | Games | Against roofed games | | Against open-air games without it | |
|---|---|---|---|---|---|
| Receiving yards: rain, by the gamebook | 23 | −4.0 (−10.1 to +2.0), 18.4% | not firm | −4.4 (−10.1 to +1.4), 10.8% | not firm |
| Receiving yards: the flag by the chance | 29 | −1.2 (−6.7 to +4.1), 68.4% | not firm | −1.0 (−6.3 to +3.8), 71.1% | not firm |
| Receiving yards: the flag by the amount | 37 | −3.2 (−7.8 to +1.4), 20.2% | not firm | −3.2 (−7.4 to +1.1), 15.4% | not firm |
| Receiving yards: games both rules mark | 23 | −4.0 (−9.6 to +1.3), 18.9% | not firm | −3.8 (−9.1 to +1.1), 17.6% | not firm |
| Receiving yards: games the amount alone marks | 14 | −1.7 (−9.4 to +6.0), 65.0% | not firm | −1.6 (−8.8 to +6.3), 63.1% | not firm |
| Receiving yards: games the chance alone marks | 6 | +9.9 (−0.8 to +18.3), 9.5% | not firm | +10.0 (−0.4 to +18.4), 6.4% | not firm |
| Receptions: rain, by the gamebook | 23 | −0.4 (−0.7 to −0.0), 5.9% | leaning | −0.4 (−0.8 to −0.1), 2.1% | FIRM |
| Receptions: the flag by the chance | 29 | −0.0 (−0.4 to +0.3), 88.1% | not firm | −0.1 (−0.4 to +0.3), 73.3% | not firm |
| Receptions: the flag by the amount | 37 | −0.1 (−0.4 to +0.2), 39.5% | not firm | −0.2 (−0.5 to +0.1), 24.4% | not firm |
| Receptions: games both rules mark | 23 | −0.2 (−0.5 to +0.2), 37.4% | not firm | −0.2 (−0.6 to +0.2), 29.9% | not firm |
| Receptions: games the amount alone marks | 14 | −0.1 (−0.5 to +0.4), 77.6% | not firm | −0.1 (−0.6 to +0.4), 63.3% | not firm |
| Receptions: games the chance alone marks | 6 | +0.5 (−0.3 to +1.3), 14.1% | not firm | +0.5 (−0.3 to +1.2), 15.6% | not firm |
| Rush attempts: rain, by the gamebook | 23 | +1.4 (−0.2 to +3.2), 5.0% | not firm | +1.7 (+0.1 to +3.4), 1.2% | FIRM |
| Rush attempts: the flag by the chance | 29 | +0.8 (−0.6 to +2.4), 17.8% | not firm | +1.0 (−0.3 to +2.5), 9.4% | not firm |
| Rush attempts: the flag by the amount | 37 | +0.1 (−1.2 to +1.4), 92.1% | not firm | +0.2 (−1.0 to +1.5), 74.8% | not firm |
| Rush attempts: games both rules mark | 23 | +0.9 (−0.6 to +2.6), 20.0% | not firm | +1.0 (−0.4 to +2.7), 12.5% | not firm |
| Rush attempts: games the amount alone marks | 14 | −1.4 (−3.3 to +0.8), 10.3% | not firm | −1.2 (−3.1 to +1.0), 12.5% | not firm |
| Rush attempts: games the chance alone marks | 6 | +0.5 (−3.8 to +3.7), 72.3% | not firm | +0.6 (−3.7 to +3.8), 66.0% | not firm |

How the two would be compared was written into the back-test before the numbers were run. On each of the
three stats a rule scores 2 when its shift is firm against both baselines, 1 when it is at least leaning
against both, and 0 otherwise, or when it points the other way from the gamebook's rain. A rule is firmer
when it scores higher on at least one stat and lower on none. Both rules score 0 on all three, so neither
is firmer and the flag stays by the chance. What the table does show, none of it firm:

- The amount's games lean the right way more on receiving yards (3.2 under projection, against 1.0 to 1.2
  for the chance's) and on receptions (0.1 to 0.2 under, against 0.0 to 0.1). The chance's games lean
  more on rush attempts (0.8 to 1.0 over, against 0.1 to 0.2).
- The games both rules mark carry what there is: 3.8 to 4.0 fewer receiving yards, about what the
  gamebook's own rain shows on these seasons. The 6 games from week 5 on that the chance alone marks
  went the other way, about 10 yards over projection, and the 14 that the amount alone marks show next
  to nothing.
- Three seasons are too few to tell two rules apart. The gamebook's own rain, which is firm for
  receiving yards on the five seasons together, is not firm on these three (23 games from week 5 on).
- The chance matches the gamebook's rain a little better, 0.579 against 0.532.

On 2022 and 2023, which have no chance on file, only the amount rule can be read (fitted with the source's
snow and the card's wind flag):

| A player, 2022 and 2023 | Games | Against roofed games | | Against open-air games without it | |
|---|---|---|---|---|---|
| Receiving yards: the flag by the amount | 26 | −7.8 (−13.0 to −2.5), 1.3% | FIRM | −5.3 (−10.2 to +0.0), 7.3% | not firm |
| Receptions: the flag by the amount | 26 | −0.3 (−0.7 to −0.0), 6.5% | leaning | −0.2 (−0.5 to +0.1), 35.2% | not firm |
| Rush attempts: the flag by the amount | 26 | +0.4 (−0.5 to +1.3), 49.1% | not firm | +0.2 (−0.6 to +1.1), 73.1% | not firm |

There its receiving yards are firm against roofed games and just short against open-air ones. On all five
seasons together the same rule is the "Rain, by the source" row further up: a receiver 5.1 and 4.1 yards
under his projection, firm against both baselines, with receptions and rush attempts firm against
neither. So the amount rule has a firm record for receiving yards over five seasons, and the two seasons
where the chance cannot be read carry more of it than the three where it can (7.8 yards against 3.2,
against roofed games). That is not a comparison of the two rules and it was not counted as one: on the
seasons where both can be read, neither is firm.

What it says:

- **Rain took receiving yards off a team, and that is firm.** 20 to 26 yards a team, by the source and by
  the gamebook, in four seasons of five and within the stadium. The run rate went up 1.8 to 2.5 points,
  firm by both. Pass attempts fell by about one and that is not firm.
- **The model's projections miss in the rain, and over the five seasons together that is firm.** By the
  gamebook a receiver or tight end finished 6 to 7 yards under his projection, a pass catcher 0.4
  receptions under his, and a running back 1.2 to 1.3 carries over his, each firm against roofed games
  and against open-air games without rain. By the source the yards are firm against both (4.1 to 5.1),
  and receptions and rush attempts against neither.
- **Snow points the same way, on 12 games.** Within teams every interval crosses zero. Against the model
  the gamebook's rows for a player are firm against both baselines: 10 to 11 yards and 0.9 receptions
  under for a receiver, 2.2 carries over for a back (2.7 by the source, 10 games). Twelve games is
  still twelve games.
- **Wind took receiving yards off a team, and that is firm by the gamebook and by the card's flag.** 21
  yards a team where the gamebook had it above 15 mph, 19 in the games of the card's flag, and 7 to 9 for
  each 5 mph. Against the model it is weaker. A receiver was 3.6 to 4.5 yards under his projection by the
  gamebook, leaning against roofed games and not firm against open-air ones, and 3.8 to 4.8 under in the
  games of the card's flag, firm against roofed games and leaning against open-air ones (luck matches
  that one 7.1% of the time). Receptions in the flag's games were 0.2 to 0.3 under, firm against roofed
  games only. Rush attempts show nothing firm in wind.
- **The roof is not what these are.** Against the model the roof itself is about zero on every measure
  (+0.9 receiving yards a player, 0.0 receptions, +0.1 rush attempts), so each shift is about the same
  size against roofed games as against open-air games without the weather. Where the two verdicts differ
  (a team's run rate in rain and snow, a player's receiving yards in wind, a player's receptions in the
  games of the card's wind flag) the two shifts are within 0.6 points, 1.0 yards and 0.1 receptions of
  each other, and one of them falls just short.
- **The card's rain flag is firm nowhere.** On 2024 to 2026 (46 games, 29 from week 5 on): 13.2 fewer
  receiving yards a team (−31.7 to +7.2), and against the model 1.0 to 1.2 fewer yards and 0.0 to 0.1
  fewer receptions for a receiver and about one more carry for a back, none of it firm. A flag by the
  forecast's amount is not firm on those seasons either. The rain or snow flag went up in 49 games where
  the gamebook names rain or snow in 38, and 25 are the same games. The snow flag would have gone up in 3
  of the gamebook's 8 snow games since 2024: the source misses light snow and lake-effect snow.
- **The card's wind flag is the one flag whose games show a drop.** 19.3 fewer receiving yards a team
  (−32.8 to −4.9) and 2.1 points more run rate (+0.4 to +3.8), both firm within teams. Against the model,
  which is what pricing would need, a receiver's yards are firm against roofed games and short of it
  against open-air ones. The gust level was chosen by its match with the gamebooks and not by these
  drops. The choice between the gust rule and the 14 mph line was made after seeing them, so the rule
  has not been tested on games it was not picked on.
- **The roofed yardstick is not zero for a team's receiving yards** (+8.8, +1.1 to +16.7): a team gains a
  little under a roof against its own open-air games with no rain, no snow and no wind above 15 mph. The
  gamebook's rain and wind shifts, and the card's wind flag's, are two to three times its size.

Six limits. Every row is its own test, and among this many a few come out firm by luck alone; a kind of
weather counts as settled only where the gamebook's row and the card's agree. For rain and snow the
card's row is not firm. For wind the two agree within teams, and against the model neither is firm
against both baselines. The card's wind rule was picked from two after seeing which one's games showed
the drop, so its firm row is not a test of it. The gamebook says what the weather was, which no board can
know two days ahead. Snow is 12 games. The card's rain and snow flags can only be checked from 2024. And
the past weather here is what the source said within hours of kickoff, where the board's forecast is
pulled up to 60 hours ahead and will be less exact; the weather log is there to measure that.

So nothing is priced with the weather. It is shown, flagged and logged, and whether it goes into pricing
is a decision that has not been made.

## Grading

`src/grade.py` grades from the logs and nflverse's player stats; it never calls The Odds API. The nightly
board run (the 9:07 PM one, the only run that starts between 8 PM and 4 AM Arizona time) runs it after the
board is built. A game is graded once nflverse has its final score, player stats and snap counts, usually
the next day; until then it waits quietly and the History tab lists it as waiting.

```
python src/grade.py           # grade what can be graded, and print each game's record
```

- **The official record** for a game is the last board run before its kickoff. A leg listed in earlier
  runs but not that one is still graded in `logs/graded.csv` but stays out of the record. The first run
  that listed a leg gives its first line, book and price, so the History tab shows which way the line moved.
- **Overs and unders** against the line; equal is a push. **Anytime TD** is any rushing, receiving or return
  touchdown (nflverse's `special_teams_tds`).
- **Void** when the player did not play: no snap on offense or special teams.
- **The actual stat and the margin** are kept with each leg: Monangai over 8.5 attempts with 7 carries is
  "missed by 2 carries".
- **Skips are graded on the bet that was skipped**, so the record shows whether skipping was right.
- Profit is at flat one-unit stakes at the listed price.
- **A leg is graded as it stood at that last run**, flags included. Until 2026-12-07 a flag that had
  cleared by the last run was still shown on the graded leg (16 of the 75 A tier legs carried one they did
  not have at kickoff), and a flag with a semicolon inside its brackets was shown as two. Wins and losses
  were never affected.

**The closing line.** Every board run writes a row to `private_logs/closing_log.csv` for each leg the board
has ever listed for a game on its slate, still listed or not: the line and price for that side at the book
that first listed it, as that run saw them. A leg's closing price is its row from the game's official run,
the last prices pulled before kickoff. The grader sets it beside the first listing:

- **A moved line decides it.** Up is toward an over and down is toward an under. When the line stayed, a
  shorter price is toward the leg and a longer one against it. An anytime TD has only its price.
- **Same book, first to last.** A leg first listed at DraftKings is followed at DraftKings, whichever book
  had the better price later. An alt-line leg is followed at its own alt line.
- **Every leg the board listed counts, in the tier it was first listed in,** including one that left the
  board before kickoff. A leg can leave because the line moved its way and took the edge with it, so
  counting only the ones that stayed could count against the model. The card shows both groups.
- **Not counted as a move:** a leg first listed at the official run (nothing later to move to), a leg whose
  book had taken the price down, and a leg with no closing price kept. The card says how many of each.
- **Before 2026-12-09 the record is partial.** The log starts with the first run after it was built. For
  earlier games the closing price was rebuilt from the boards saved in this repository, and a board only
  has prices for the legs on it. So those games have a closing price only for legs still on the last
  board, and the card says so whenever the period it shows includes them.

Neither log can stop a board run: a problem writing one, or a price that cannot be read, is a warning in
the run's log, and the leg goes without a row for that run.

**What is public and what is not (since 2026-12-08).** The closing log follows a leg after it has left
the board, so it holds book prices the board never showed. It is kept with the other price logs in the
private repository (see "The private price logs"), and so is `closing_graded.csv`, which the grader
writes there each night: every graded leg with its closing book, line, price and implied chance beside
its first listing, its move and its result. This repository gets only the direction:

- `logs/graded.csv` keeps each leg's implied chance and tier at first listing and its `move` (toward,
  against, same, new, off or empty). It has no closing price column.
- `docs/record.json` carries the move for the legs on the official record, and one short row per graded
  leg for the card (game, tier, market, still on the last board or not, move). The History card is built
  from those rows alone, so it is as public as before.

**If the private log is out of reach** (its checkout failed in a board run, or the grader is run on a PC
with no clone), the grader does not empty the card. Every leg keeps the move the last `logs/graded.csv`
has for it, a leg graded for the first time that night has none until a later run can read the log, and
nothing is written to the private folder. The run's log carries a warning. A board run whose checkout
failed still writes that run's rows into a `private_logs/` folder of its own making, which is not the
log; so the grader reads the folder only when it is the repository's own checkout (it has a `.git`), and
the same holds for the TD log behind the "TD favourites" card. On a PC, run `python src/private_logs.py`
before `python src/grade.py` so the copy it reads is the latest.

**The suggested tickets.** Every board run also writes the tickets it suggests to `logs/tickets_log.csv`, one
row per leg: the Tickets tab's two-leg and three-leg lists and the pick for each boost. The stand-in shown
beside a boost pick with a rooting conflict is not logged, and neither is each game's own Parlays section.
The grader settles the tickets from each game's official run as whole bets, into `logs/tickets_graded.csv`:

- One unit a ticket, and every leg has to win. A boost ticket is paid at its boosted price.
- A leg that pushed or did not play is taken out and the ticket pays on the legs left, the way a book
  settles a parlay. With no leg left it is a push, or a void when no leg played.
- A prop leg is graded at the ticket's own line, which is its book's and can differ from the line the
  board lists the leg at. A moneyline leg is graded on the final score, and a tie is a push.
- The price is the legs multiplied together, the number the Tickets tab shows. A book's real same-game
  price is usually shorter, so this record is better than what a book would have paid.
- When the lists show the same legs at both books, each is a ticket of its own. Of the 68 tickets graded
  by 2026-12-08, 16 were 8 such pairs.

Tickets from before 2026-12-09 were rebuilt from the boards saved in this repository, which hold every
ticket in full, so that record is whole from the first board.

**Watching: TD favourites under +200.** One card on the History tab is not about the board's picks. The
touchdown back-test noticed that players priced under +200 to score had scored more often than the book's
price says once the vig is off: 48% against 42% on the games through Thanksgiving. The card counts every
such player the board would price a touchdown for (35% of snaps, his longest price before kickoff under
+200, and he played), whether or not he was a leg. Its first line is the games since it was noticed, from
Friday 2026-11-27 on, and its second the games it was noticed on, each with how many scored, what the
book's number said, and the gap with a ± for how far luck alone could move it. The grader works it out
each night from the private TD log; on a night it cannot read that log the card keeps its last numbers.

**Watching: receiving yards, live against shadow.** The second such card sets the board's receiving
yards legs beside the ones the shadow run would have listed with the passing fix on (see "The passing
fix"). The grader reads `logs/shadow_log.csv`, grades each leg as it stood at the last run before kickoff
by the rules above, and keeps the graded rows in `logs/shadow_graded.csv`. It writes four rows to
`docs/record.json`: live, shadow, and the legs only one of them listed, each with its legs, won-lost,
units and ROI. A game counts only when that last run priced both ways, so both are judged on the same
games.

**Every over on hold from Sat Dec 19.** This card dates a rule change, so the A tier's record before it
and since can be told apart (see "Every over on hold" under The model). The grader writes five rows to
`docs/record.json`: the A tier on the boards made before the hold, the overs in it, its unders and
touchdowns, the A tier on the boards since, and the overs listed since, which are held and still graded.
Each has its legs, won-lost, units and ROI. A leg belongs to the board it is graded on, so a game whose
last board was made before the hold counts as before, whenever it kicked off. It is counted on every
graded game, whatever the period toggle says.

**TD blend at 50% from Sat Dec 19.** The second change that began on that board, dated the same way (see
part 6 of "Touchdowns against the books"). The grader writes five rows to `docs/record.json`: the anytime
TD legs on the boards priced at 25% (Dec 1 to Dec 18) and the A tier among them, the same two for the
boards priced at 50% since, and the TD legs from before any blend. A leg belongs to the board it is graded
on, and the card is counted on every graded game, whatever the period toggle says.

### Grading a list of your own picks

`src/grade_reads.py` grades picks that are not in this repository, such as reads of the board kept in
notes, by the rules above, and sets the result beside the model's A tier. It reads the list, grades it and
prints. It writes nothing, fetches nothing and never calls The Odds API, and no board run uses it.

```
python src/grade_reads.py reads/week15.txt          # a file of picks, one a line
Get-Clipboard | python src/grade_reads.py           # the list you just copied (PowerShell)
python src/grade_reads.py                           # paste the list, press Enter, then Ctrl+Z and Enter
python src/grade_reads.py reads/dec.txt --week 15   # the week for picks whose game names none
```

One pick a line, six parts in this order, with commas between them. Tabs, semicolons and the bars of a
table work too, and bullets, numbering and bold marks are ignored:

```
player, market, side, line, price, game
Bijan Robinson, rush attempts, under, 18.5, -115, ATL@NO
Puka Nacua, receiving yards, over, 84.5, -110, LA@SF week 14
Amon-Ra St. Brown, anytime TD, yes, , +105, DET@CHI
```

- **Market:** one of the board's five (rush attempts, rush yards, receptions, receiving yards, anytime
  TD), by the board's name, a book's ("Rushing Yds", "Total Receptions", "Anytime Touchdown Scorer"),
  "carries" or the API's key. An alt line is the same market at its own line.
- **Side and line:** over or under and the number, as two parts or as one ("under 18.5"). A touchdown is
  "yes" with no line, and the side, the line or both can be left out.
- **Price:** American odds: -115, +105, even.
- **Game:** the two teams, the away team first with an @, as the board writes it. Abbreviations, full
  names and nicknames are read ("Vikings at Patriots"). The week or the date can follow ("week 14",
  "12/6"); it is needed only when the two teams meet twice and the @ does not settle which game.
- **A line that says only "Week 15"** sets the week for the picks under it, and `--week` sets it for the
  whole list. A heading line is skipped, and so is anything after a `# `.
- **Two players with one name in the same game** are told apart by the team after the name:
  "Josh Allen (BUF)".

**Which way in.** A list pasted into the running script and a list in a file keep every character. A pipe
in Windows PowerShell (the `Get-Clipboard` line) can send a `?` in place of a character that is not plain
typing, which is what the curly apostrophe, the long dash and the real minus sign of a notes app are. A
name still matches without its apostrophe. A price or a game with a `?` in it is listed as not read, with
that as the reason, and never guessed.

**The rules are the grader's own**, called through `grade.py`'s functions: overs and unders against the
line with equal a push, any rushing, receiving or return touchdown for an anytime TD, a void when the
player took no snap on offense or special teams, and one unit a pick at the price written with it. A void
is left out of the record and a push counts as a pick that got its stake back, as on the History tab. A
game whose final score, stats or snap counts are not in yet is listed as waiting.

**Nothing is guessed.** A row that cannot be read, a game that cannot be told from another, a week the two
teams do not meet in, or a name that matches no one in that game is listed under the record with the
reason, and left out of it. A near miss on a name is offered ("the closest there: Chase Brown") and never
taken.

**What it prints.** Each pick with the stat, the result and the units. Then the record (picks, won-lost,
hit rate, the breakeven at those picks' average price, units and ROI) in three lines: the reads, the
model's A tier on the same games, and the model's A tier on every game of the same weeks. The A tier is
the official record's: the A tier legs on the last board before each kickoff, from `logs/graded.csv`.
Under that the reads are split by where that last board had them: an A tier leg on the same side
(whatever its line and price were there), a B tier leg, the other side of a leg, a bet the board listed
as a skip, nothing listed for that player and market, or a game the model's record does not have. Each
pick's row ends with the same in a word: A, B, other side, skip, `-` for nothing listed, `?` for a game
the record does not have. A read is graded at the line and price written with it, so a read and the leg
it matches can finish differently.

**Before running it:** `python src/fetch_nflverse.py` for fresh box scores, and `git pull` for the model's
latest graded games. The last two lines it prints say how far each goes.

**Keeping the lists out of this repository.** This repository is public. A `reads/` folder here is in
`.gitignore`, so a list saved there is never committed, and a list piped or pasted in is not saved
anywhere.

**Checked on 2026-12-17:** all 1,096 rows of `logs/graded.csv` (every leg and skip of weeks 12 to 14),
written out as picks and run through it, came back with the player, stat, result and profit the board's
grader gave them.

### The monthly refit

```
python src/recalibrate.py           # print what a refit would change; changes nothing
python src/recalibrate.py --apply   # after reading it: write the refits it marks "would apply" to config.json
python src/recalibrate.py --markets receptions "receiving yards"   # only these markets, for the look and for --apply
```

Nothing runs this automatically. For each market it fits two numbers that map the model's probability of
the over (of a touchdown, for anytime TD) to how often the over really hit, on the official record's legs
that won or lost. A market needs at least 100 of those first; until then it is priced as it is. The print-out
shows the fit, how it moves 30%, 40%, 50%, 60% and 70%, whether it predicts better on legs it was not fitted
on (five blocks by kickoff), and how the graded legs that would have kept a 5% edge did against the ones
that would have dropped. A refit is marked "would apply" only if it predicts better out of sample than what
is priced now and does not turn the model's order around. The gain is printed with a 95% interval from
resampling whole games, and called "inside the noise" when the interval crosses zero. A refit is fitted on
legs only, so the print-out also counts the bets benched as too large to trust that it would bring back as
legs: it never saw those.

**Run on 2026-12-07** for the two markets past 100 legs, and nothing was applied:

| Market | Legs | Fit | What it does to the chance of the over | Out of sample against now | Verdict |
|---|---|---|---|---|---|
| Receptions | 132 | a = −0.087, b = −0.145 | 30% becomes 51%, 70% becomes 45% | −0.0075 (−0.0560 to +0.0414) | Not applied: the slope is below zero, so the more sure the model was, the less often the leg hit. That is a fault in the model, not something a refit can fix |
| Receiving yards | 100 | a = 0.075, b = 0.225 | 30% becomes 47%, 70% becomes 57% | −0.0007 (−0.0414 to +0.0414) | Passes the rule, by far less than the noise. Waiting for the owner |

The receiving yards refit would pull every leg most of the way to a coin flip: 95 of the 100 graded legs
would not have been listed (they went 48-47), 5 would (3-2), and 4 of the 12 bets benched as too large to
trust would have come back as legs (2-2).

`--apply` writes `recalibration` in `config.json`, one line per market. Commit and push it for the GitHub
runs to use it; the board's footer then names the refitted markets. Every run records the refits it
priced with in `logs/slate_log.csv`, and the next refit undoes them first, so a refit always starts from the
model's own probabilities. The literal probability is never refitted: it stays the unchanged comparison. To
undo a refit, delete its line from `config.json`.

## Re-running by hand

**From the site:** the Re-run tab has a "Run now" button once a token is saved on the phone (see below).

**On GitHub:** open the Actions tab, pick "Run the prop board", press "Run workflow". The Re-run tab
links straight to that page.

### The one-tap button and its token

Starting a run needs a GitHub token. A token written into the page would be readable by anyone, so the
page asks for one once and keeps it in that browser's storage on that device only. It is sent to
`api.github.com` and nowhere else.

1. On the phone, open the Re-run tab and tap "Create the token on GitHub". The form opens with the name,
   a 90-day expiry and the Actions permission filled in.
2. Under "Repository access" choose "Only select repositories" and pick this repository.
3. Check that Permissions shows Actions: Read and write (Metadata: Read-only is added automatically).
4. Tap "Generate token", copy it, go back to the Re-run tab, paste it and tap "Save on this phone".

What that token can do: start, cancel and read workflow runs in this one repository. It cannot read or
change code, secrets or settings. To revoke it, delete it on GitHub under Settings, Developer settings,
Personal access tokens, Fine-grained tokens. When it expires, create a new one the same way.

One thing to know: every GitHub Pages site under the same account shares one web address origin, so a
script on another Pages site of yours could read this browser storage. Keep that in mind before adding
third-party scripts to any of them.

**On your PC** (PowerShell, from the project folder):

```
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and put your Odds API key after `ODDS_API_KEY=`. Then:

```
.\.venv\Scripts\python.exe src\fetch_nflverse.py
.\.venv\Scripts\python.exe src\fetch_odds.py          # free dry run: what a pull would cost
.\.venv\Scripts\python.exe src\fetch_odds.py --pull   # spends credits
.\.venv\Scripts\python.exe src\fetch_status.py
.\.venv\Scripts\python.exe src\board.py
```

Add `--hours 60` to the last three to look further ahead. Commit and push `docs/` and `logs/` to publish.

Tests: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`

The tests for the page (`tests/test_site.py`) check that `index.html` reads only keys that exist in the
published `picks.json` and `changes.json`, that it stays under 100 KB, and, in a real browser, that every
game gets a card and the filters hide and show rows. The browser part needs one more package and uses the
Edge or Chrome already on the PC:

```
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Without it that part is skipped. None of the page tests run inside GitHub Actions, so a problem with the
page can never stop a board run.

## Schedule

GitHub's own cron never started a run in this repository, so neither workflow has a schedule. An outside
scheduler (cron-job.org) is the only thing that starts runs, and it has two jobs. Times are Arizona time
(`America/Phoenix`, UTC-7 all year).

| Job | When | What it starts |
|---|---|---|
| Board | Every day at 6:37 AM, 3:37 PM and 9:07 PM | `run.yml` with `hours` 60: the board for every game kicking off in the next 60 hours |
| Check | Every 15 minutes, at :00, :15, :30 and :45 | `pregame.yml`: a free look at the kickoffs, which starts a board run once inactives are due |

`config.json` repeats those facts under `outside_schedule`, so that the board can list the next runs and a
run started by the check asks for the same `hours`. Changing them there does not change the scheduler:
when a job changes at cron-job.org, change `config.json` to match.

### Runs after inactives

Inactives come out 90 minutes before kickoff. Each check runs `src/pregame.py`, which reads the upcoming
games from The Odds API's free events feed. A game is due from 85 minutes before kickoff (five minutes
after its inactives are due) until 25 minutes before. The first check inside that window starts "Run the
prop board", which puts the run 70 to 85 minutes before kickoff. Nothing waits for a daily run.

| Kickoff | Inactives due | Check that starts the run |
|---|---|---|
| 11:00 AM | 9:30 AM | 9:45 AM |
| 2:05 PM | 12:35 PM | 12:45 PM |
| 2:25 PM | 12:55 PM | 1:00 PM |
| 6:00 PM | 4:30 PM | 4:45 PM |
| 6:15 PM or 6:20 PM | 4:45 PM or 4:50 PM | 5:00 PM |

### The official inactives

Teams name their inactives 90 minutes before kickoff. **The board does not use them at the moment,**
because no free source of the complete official list has been found:

- **ESPN's game-day roster** (one entry per player, each with `didNotPlay`) was used from 2026-11-28,
  because on 2026-11-25 its list 75 minutes before kickoff looked like the Packers' official one. On
  2026-11-29 it was not the official list. At 9:45 AM it named 8 to 12 players for each of 12 teams,
  with two or three quarterbacks on several. It marked Woody Marks, Marvin Harrison Jr., Davis Mills,
  Kyler Murray and Andy Dalton out, and all five were active. ESPN's own data after the games shows at
  least 40 of the 119 names played. Before kickoff the flag seems to carry players who did not play last
  game and backups not expected to play, and nothing in the response says when it has been updated.
- **ESPN's game summary** has no inactives section. Its injury list marks some players INACTIVE (status
  Out, often "Coach's Decision") within about 40 minutes of the deadline. That day it had only 0 to 5 per
  team, and Tee Higgins, who was correctly inactive, was not among them. Those ESPN entries already reach
  the board as plain "out" through the status step's team rosters.
- **NFL.com's game center** loads its inactives from a private API that needs a token; the page itself
  has none.

So each team's game-day list is written to the run's log, with what two checks found, and nothing is done
with it. The checks are the ones a list from a trusted source would have to pass before it is used. A
list that fails either is logged and not used:

- **Size:** an official list is at most 8 players plus the emergency third QB.
- **Expected to play:** nobody on it is on the official injury report with no designation.

All twelve 9:45 AM lists from 2026-11-29 fail at least one. Houston's had 11 players, and Marks, Harrison
and Blake Fisher were on the injury report with no designation. Minnesota's had Kyler Murray, also with
no designation, and Atlanta's had 11 players.

`TRUSTED_LISTS` in `src/fetch_status.py` names the sources whose list may be used, and it is empty. Until
a source is added there, the board's notes say the lists are not used, questionable players keep their
flag, and nobody is marked out from a list. The run after inactives still matters: ESPN's own game-day
"out" entries and late changes reach the board through it. The list is read no sooner than 10 minutes
after it is due, and a run that gets there sooner waits in its status step.

When a list is used, a player on it is marked out (designation "Inactive") whatever the injury report
said, and What Changed has one line per skill player the list newly marks out, for example:

> Inactive: Josh Jacobs (GB RB) is on the official inactives list for GB@LA, so he is marked out and his
> 2 legs are off the board.

A player who was already out on the previous board gets no line, because nothing changed. The game cards
show these players on their own "Inactive (official list)" line.

**Questionable players who are not on a used list.** Once a team's official list has been used, its
questionable players who are not on it will play, so each is marked active:

- **His own legs:** the questionable flag is gone, so they are no longer marked down for it and can be A
  tier again. They keep the note "active, was questionable" (a tag, like "rooting conflict"), because a
  player coming off an injury can still be on a snap count. It shows in `board.txt`, the picks log and as a
  "was Q" badge on the site.
- **Legs that come back:** a questionable player whose practice this week was all "did not practice" was
  dropped by the injury gate. Once the list clears him, his legs are back, with the same note.
- **A cleared starting QB:** his teammates' legs swap the flag "QB ... questionable" for the note "QB ...
  active, was questionable".
- **A cleared teammate who missed games:** his role-change flag says he "returns" instead of "may return".
  It is still a flag, because his return changes everyone else's share.
- **What Changed:** one line per cleared player, for example: Active: Josh Jacobs (GB RB) is not on the
  official inactives list for GB@LA, so he plays: the questionable flag is replaced by the note "active,
  was questionable".

Until a team's list has been used, its questionable players stay questionable exactly as before. Doubtful
players who turn out to be active stay dropped.

**No second run since inactives.** Once a board run that started inside a game's window has finished
successfully, every later check leaves that game alone, so a kickoff time gets one good run however many
checks follow. Any board run counts, whoever started it: a daily run that happens to land in the window,
or a tap on the Re-run tab. A run from before the window does not count. Games that kick off together
share one run. Kickoffs 20 minutes apart get one each, because their inactives come out 20 minutes apart.

**A failed run is retried, twice at most.** A run that fails or is cancelled does not count. The next
check inside the window starts another one, up to two retries per kickoff: for a 6:00 PM kickoff that is
4:45 PM, then 5:00 PM, then 5:15 PM. A run that is still going is waited for. If the third run fails too,
or a run fails with no check left inside the window, the check stops and writes a notice to
`docs/notices.json`. The site shows the notice above the board and in its notes a minute or two later, and
boards built after that kickoff repeat it in their notes for twelve hours. A run that succeeds before
kickoff after all, such as a tap on the Re-run tab, takes the notice down.

A run that fails before the odds pull costs nothing. One that fails after it costs what any run costs, so
the most a kickoff can cost is three runs.

If a check cannot start the run at all because GitHub refuses the call, the next check tries again, until
25 minutes before kickoff.

```
python src/pregame.py   # show each upcoming game and the check that will start its run
```

### What it costs

A run costs 3 credits for the game lines (spreads, totals, moneylines) plus 5 to 7 for each game in its
window, and nothing when no game is in the window. A check is free. With the two jobs above a week has 21
daily runs and 6 to 10 runs after inactives, and costs roughly 750 to 1,000 Odds API credits.

Since 2026-12-17 each game's props call names ten books, not two (see "The private price logs"). The Odds
API counts up to ten named books as one group, so the price is the same: a first call with ten named cost
1 credit for one market, as it did with two. A call is billed for the markets that came back at any named
book, so it costs a credit more only when one of the eight extra books has a market up that neither
DraftKings nor FanDuel has. In the 449 props calls logged before the change, the two had every market
asked for in all but one. A pull that is billed more than the markets that came back says so in the run's
log and names two books for the rest of that run.

### The calls the scheduler sends

Both jobs use GitHub's "create a workflow dispatch event" call. For the board:

```
POST https://api.github.com/repos/djrjacko/nfl_props_model/actions/workflows/run.yml/dispatches

Accept: application/vnd.github+json
Authorization: Bearer YOUR_TOKEN
X-GitHub-Api-Version: 2026-03-10
Content-Type: application/json

{"ref":"main","inputs":{"hours":"60"}}
```

For the check, which takes no inputs (GitHub refuses a body that names one):

```
POST https://api.github.com/repos/djrjacko/nfl_props_model/actions/workflows/pregame.yml/dispatches

Accept: application/vnd.github+json
Authorization: Bearer YOUR_TOKEN
X-GitHub-Api-Version: 2026-03-10
Content-Type: application/json

{"ref":"main"}
```

GitHub answers `200` when the run has started, with the run's id and address in the reply. Without the
`X-GitHub-Api-Version` line it answers `204` with an empty reply instead; both mean started. `401` means
the token is wrong, expired or missing, and `422` that the body is wrong, such as `hours` sent to
`pregame.yml`. Those four were seen on this repository on 2026-11-25. `403` or `404` is what GitHub
answers when a token does not cover the repository or lacks Actions write.

**The token** is a fine-grained personal access token limited to this repository with Actions set to Read
and write, made the same way as the one for the Re-run tab. Keep a separate one for the scheduler, so that
either can be deleted without breaking the other. Whoever holds it can start and cancel runs here, which
spends Odds API credits, and nothing else.

**If the scheduler stops,** nothing runs. The board's "Updated" time on the site and the Actions tab show
it; the Re-run tab starts a run by hand. Do not put a `schedule:` block back into a workflow as a spare:
if GitHub's cron ever does fire, every time would get two runs and cost twice the credits.

## Settings

`config.json`:

- `rooting_teams` teams you root for. A leg that wins when one of them does badly (an under on one of
  their players) is tagged "rooting conflict". Tagged legs stay on the board; the site has a switch to hide
  them. Use nflverse team codes such as `GB`.
- `boosts` the boosts you usually have: size, maximum stake, number of legs and price range. Each takes the
  ticket with the most expected profit per unit staked at the boosted price.
- `volume_fix` `false` (the default) prices on each team's own last five games. `true` turns on the team
  volume fix: team plays and run rate from the league's average plus the spread, and receptions anchored on
  the book's line (see "The team volume fix"). It was built and back-tested on 2026-12-07 and left off.
- `passing_fix` `false` (the default) leaves receiving yards on each team's own last five games. `true`
  prices receiving yards, and nothing else, on the league's average team pass volume (see "The passing
  fix"). While it is `false`, every board run also prices the slate with it on and logs the receiving
  yards legs that version would list, unseen, for the History tab's comparison. Built on 2026-12-07 and
  left off.
- `log_books` `true` (the default, also when the line is left out) makes every props call of a board run
  name ten books and keep the whole answer in the private repository (see "The private price logs"). The
  board is priced on DraftKings and FanDuel alone either way. `false` goes back to naming the two.
- `require_anchor` `true` (the default) makes every same-game ticket and boost start from an anchor leg: an
  RB rush attempts or rush yards over, an anytime TD, or a team moneyline. `false` turns the rule off and
  moneylines are no longer used. A rush over on hold anchors nothing (see "Every over on hold").
- `outside_schedule` what the outside scheduler is set to do (see Schedule): `board_runs` are its daily
  times in Arizona time on a 24-hour clock, `board_hours` the `hours` its runs ask for, and `check_minutes`
  the minutes of the hour at which it starts the check. It describes the jobs; it does not create them.
- `recalibration` written by `python src/recalibrate.py --apply`, never by hand: the approved refit for each
  market (see The monthly refit). Leave it out for none.

The Odds API key lives in `.env` locally and in the repository secret `ODDS_API_KEY` for Actions. It is
never printed, logged or cached. The only other secret is `PRIVATE_LOGS_KEY`, the deploy key the board
runs use to reach the private price logs (next section).

## The private price logs

Three of the board's logs are the books' own prices: `volume_log.csv` (rush attempts and receptions
lines), `td_log.csv` (anytime TD prices) and, since 2026-12-08, `closing_log.csv` (where each leg the board
has listed stands at every run, at the book that first listed it). The Odds API's terms do not allow
republishing its data, so they are kept out of this public repository, the first two since 2026-12-01.
They live in a private repository with this one's name and `_logs` on the end, with one file the grader
makes from the closing log: `closing_graded.csv`, each graded leg's closing price.

- **The board runs** check that repository out into `private_logs/` and push their new rows back after
  the board is built. They reach it with a deploy key: its private half is the Actions secret
  `PRIVATE_LOGS_KEY` here, its public half is under Settings, Deploy keys in the private repository with
  write access. The key opens that one repository and nothing else. If the checkout or the push fails,
  the board is still published; that run's lines are simply not kept, and the run's log says so.
- **On your PC** `private_logs/` is an ordinary clone made with your own GitHub sign-in. The two
  back-tests bring it up to date before they read it, and `python src/private_logs.py` does the same by
  hand. The folder is in `.gitignore`, so nothing in it can be committed here by accident.
- **The nightly grader** reads the TD log there for the History tab's "TD favourites" card and the closing
  log for its "Closing line" card, and writes `closing_graded.csv` there. Its step runs before the push,
  so that file goes up in the same run. Without the folder both cards keep their last numbers (see
  Grading).
- **If the key is lost or leaked,** delete it under Settings, Deploy keys in the private repository, make
  a new pair with `ssh-keygen -t ed25519`, add the `.pub` file there as a deploy key with write access,
  and put the private file's contents in the `PRIVATE_LOGS_KEY` secret here.

Two folders there hold The Odds API's answers as they came, gzipped, not logs the board writes:

- **`history/`** the closing lines bought with `src/buy_history.py`: one file for each game and purchase,
  ten books named in each, and the earlier two-book purchases copied in beside them (see "Ten books, two
  seasons").
- **`books/`** since 2026-12-17, every props answer a board run gets, with all ten named books' lines:
  one file for each game and pull. The eight extra books are DraftKings' and FanDuel's company on the
  record only. `fetch_odds.py` passes on the two board books' part of each answer and nothing else, so
  the cache the model reads, and with it every price and leg on the board, is what it was with two books
  named. `python src/backtest_history.py --only live` counts which books had which markets up at each
  game's last pull. A week has about 150 props pulls; at the size of the bought files (about 5 KB for a
  game's five markets, more with alt lines) the folder should grow by 1 to 2 MB a week. That is an
  estimate until the first week is in: the first two runs, on 2026-12-18, kept 28 files for 14 games.

The board's own picks, skips and graded results stay in `logs/` here: the grader and the site need them.
So do the tickets log and the graded tickets: they are the board's own suggestions at the prices it
showed.

The closing log was public for a few hours on 2026-12-08, as `logs/closing_log.csv`, and that file is
still in this repository's history. It held 350 rows, all rebuilt from the boards already saved here, so
every price in it had been shown on a board. The same is true of the closing line and price columns that
`logs/graded.csv` and `docs/record.json` carried for those hours. No board run added a row to the public
file: the first run that logs live closing prices came after the move.

## Data sources

- [nflverse](https://github.com/nflverse/nflverse-data) release files for usage data; the weather
  back-test also reads the play-by-play, snap counts and weekly player stats of 2022 to 2025, fetched
  once by hand into `data/nflverse/past/`
- [The Odds API](https://the-odds-api.com) for lines; raw responses are cached in `data/odds/` and not
  committed, because its terms do not allow republishing the data as files. The logs of its prices, the
  bought closing lines and the ten-book record are kept in a private repository for the same reason (see
  "The private price logs")
- ESPN's public JSON endpoints for player status; they are unofficial and may change without notice
- [Open-Meteo](https://open-meteo.com/) for the forecast on the game cards and the past weather in the
  weather back-test, free for non-commercial use and licensed CC BY 4.0:
  [Weather data by Open-Meteo.com](https://open-meteo.com/)
