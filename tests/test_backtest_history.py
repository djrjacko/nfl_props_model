"""Tests for src/backtest_history.py: the walk-forward back-test on bought closing lines, which books post what, and
the outlier count. No network and no bought prices: the model's tables come from the GB@LA fixture, and the game
priced is one the Rams had already played when the fixture was made (week 9 at Washington).

    python -m unittest discover -s tests -v
"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import backtest_history as bh  # noqa: E402
import fetch_odds  # noqa: E402
import grade  # noqa: E402
import model  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "gb_la"
GAME_ID = "2026_09_LA_WAS"  # Sunday 2026-11-08, 1:00 PM Eastern: 18:00 UTC
LATER = "2026-11-08T18:05:00Z"  # the kickoff The Odds API would list: five minutes after the schedule's


def quote(book: str, player: str, market: str, line: float | None, first: int, second: int | None = None, event: str = "evla") -> list[dict]:
    """One player's rows in one market at one book, as buy_history.props() hands them over."""
    base = {"event_id": event, "commence_time": LATER, "away": "LA", "home": "WAS", "book": book, "market": market, "player": player,
            "line": line, "last_update": "2026-11-08T17:50:00Z", "fetched_utc": "2026-12-18T06:00:00+00:00",
            "snapshot_utc": "2026-11-08T17:50:36Z", "season": 2026, "named": 10}
    if line is None:
        return [{**base, "side": "Yes", "price": first}]
    return [{**base, "side": "Over", "price": first}, {**base, "side": "Under", "price": second}]


def table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=bh.buy_history.PROPS_COLUMNS)


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read = lambda name: pd.read_parquet(FIXTURE / f"{name}.parquet")  # noqa: E731
        frames = {name: read(name) for name in ("pbp", "player_week", "snaps", "games", "players")}
        cls.season = int((FIXTURE / "season.txt").read_text().strip())
        cls.tables = model.build_tables(pbp=frames["pbp"], player_week=frames["player_week"], snaps=frames["snaps"], games=frames["games"],
                                        players=frames["players"], season=cls.season)
        stats, snaps = frames["player_week"].assign(special_teams_tds=0.0), frames["snaps"].assign(st_snaps=0)
        games = frames["games"][frames["games"]["season"] == cls.season]
        cls.boxes = grade.box_scores(games, stats[grade.STAT_COLUMNS], snaps[grade.SNAP_COLUMNS], frames["players"][grade.PLAYER_COLUMNS])
        cls.game = cls.tables.games[cls.tables.games["game_id"] == GAME_ID].iloc[0]
        cls.box = cls.boxes[GAME_ID]
        # the fixture's lines for the Rams' week 12 game, set down as the closing lines of the week 9 game
        fixture = pd.read_csv(FIXTURE / "props.csv")
        cls.bought = fixture.assign(event_id="evla", commence_time=LATER, away="LA", home="WAS",
                                    snapshot_utc="2026-11-08T17:50:36Z", season=cls.season, named=10)[bh.buy_history.PROPS_COLUMNS]
        played = cls.tables.player_games[cls.tables.player_games["game_id"] == GAME_ID]
        back = played[played["position"] == "RB"].sort_values("carries", ascending=False).iloc[0]
        cls.back, cls.back_id, cls.carries = back["name"], back["gsis_id"], float(back["carries"])


class PricingTests(Fixture):
    def test_a_game_is_priced_at_the_schedule_s_kickoff_never_the_later_one_the_odds_api_lists(self):
        kick, seen, real = self.game["kick"], {}, model.price_slate

        def spy(t, props, lines, status, **more):
            seen.update(props=props, lines=lines, status=status, roster=t.players)
            return real(t, props, lines, status, **more)

        with mock.patch.object(bh.model, "price_slate", spy):
            bh.price_game(self.tables, self.game, self.bought[self.bought["book"].isin(fetch_odds.BOOKMAKERS)])
        self.assertEqual(kick, pd.Timestamp("2026-11-08T18:00:00Z"))
        self.assertEqual(set(seen["props"]["commence_time"]), {kick.isoformat()})
        self.assertEqual(seen["lines"]["commence_time"].tolist(), [kick.isoformat()])
        self.assertEqual(list(seen["props"].columns), fetch_odds.PROP_COLUMNS)
        # at the later time this very game would have counted as one of the games before it
        self.assertEqual(len(self.tables.player_before(self.back_id, pd.Timestamp(LATER))), len(self.tables.player_before(self.back_id, kick)) + 1)
        self.assertNotIn(GAME_ID, set(self.tables.player_before(self.back_id, kick)["game_id"]))

    def test_the_schedule_s_closing_spread_and_total_stand_in_for_the_books_game_lines(self):
        seen, real = {}, model.price_slate

        def spy(t, props, lines, status, **more):
            seen["lines"] = lines
            return real(t, props, lines, status, **more)

        with mock.patch.object(bh.model, "price_slate", spy):
            priced = bh.price_game(self.tables, self.game, self.bought)
        line = seen["lines"].iloc[0]
        self.assertEqual((self.game["spread_line"], self.game["total_line"]), (-4.5, 48.5))  # the schedule: the home team favoured by -4.5
        self.assertEqual((line["home_spread"], line["total"], line["book"]), (4.5, 48.5, "schedule"))  # the board's way up: Washington +4.5
        self.assertEqual(priced["games"][0]["favorite"], "LA")
        self.assertEqual(priced["games"][0]["game_id"], GAME_ID)

    def test_every_player_is_treated_as_active_so_a_leg_can_be_a_tier(self):
        priced = bh.price_game(self.tables, self.game, self.bought)
        self.assertTrue(priced["legs"])
        flags = [flag for leg in priced["legs"] for flag in leg["flags"]]
        self.assertFalse([flag for flag in flags if flag.startswith("no status data") or flag.startswith("QB")])
        self.assertEqual(priced["gated"], [])
        self.assertEqual(bh.all_active(("LA", "WAS"))["players"], [])

    def test_the_model_s_own_player_table_is_put_back_even_when_pricing_fails(self):
        kept = self.tables.players
        bh.price_game(self.tables, self.game, self.bought)
        self.assertIs(self.tables.players, kept)
        with mock.patch.object(bh.model, "price_slate", side_effect=RuntimeError("no")), self.assertRaises(RuntimeError):
            bh.price_game(self.tables, self.game, self.bought)
        self.assertIs(self.tables.players, kept)

    def test_a_bought_game_is_found_in_the_schedule_by_its_teams_within_three_days(self):
        self.assertEqual(bh.schedule_game(self.tables, "LA", "WAS", LATER)["game_id"], GAME_ID)
        self.assertIsNone(bh.schedule_game(self.tables, "WAS", "LA", LATER))  # the other way round is another game
        self.assertIsNone(bh.schedule_game(self.tables, "LA", "WAS", "2026-11-15T18:00:00Z"))


class RosterTests(Fixture):
    def test_the_roster_is_each_player_on_the_team_of_his_last_game_before_kickoff(self):
        kick = self.game["kick"]
        roster = bh.roster_before(self.tables, kick, GAME_ID)
        self.assertEqual(list(roster.columns), ["gsis_id", "display_name", "position", "latest_team", "status", "last_season", "pfr_id"])
        self.assertFalse(roster["gsis_id"].duplicated().any())
        self.assertEqual(set(roster["last_season"]), {self.season})
        before = self.tables.player_games[self.tables.player_games["kick"] < kick]
        self.assertEqual(set(roster["gsis_id"]) - set(before["gsis_id"]), set())  # nobody whose first game is this one or later
        me = roster[roster["gsis_id"] == self.back_id].iloc[0]
        self.assertEqual((me["latest_team"], me["display_name"]), ("LA", self.back))

    def test_a_player_who_turned_out_for_another_team_in_this_game_is_left_out(self):
        first, second = pd.Timestamp("2026-10-01T17:00:00Z"), pd.Timestamp("2026-10-08T17:00:00Z")
        games = pd.DataFrame([
            {"gsis_id": "stayed", "name": "Stayed Put", "position": "RB", "team": "AAA", "game_id": "g1", "kick": first},
            {"gsis_id": "stayed", "name": "Stayed Put", "position": "RB", "team": "AAA", "game_id": "g2", "kick": second},
            {"gsis_id": "moved", "name": "Moved On", "position": "WR", "team": "AAA", "game_id": "g1", "kick": first},
            {"gsis_id": "moved", "name": "Moved On", "position": "WR", "team": "BBB", "game_id": "g2", "kick": second},
            {"gsis_id": "sat", "name": "Sat Out", "position": "TE", "team": "AAA", "game_id": "g1", "kick": first},
            {"gsis_id": "new", "name": "Brand New", "position": "RB", "team": "BBB", "game_id": "g2", "kick": second},
        ])
        players = pd.DataFrame({"gsis_id": ["stayed", "moved"], "display_name": ["Stayed Put Jr.", "Moved On"]})
        stub = SimpleNamespace(player_games=games, players=players, season=2026)
        roster = bh.roster_before(stub, second, "g2").set_index("gsis_id")
        self.assertEqual(sorted(roster.index), ["sat", "stayed"])  # "moved" changed teams; "new" has no game before this one
        self.assertEqual(roster.loc["stayed", "display_name"], "Stayed Put Jr.")  # the player table's name when it has one
        self.assertEqual(roster.loc["sat", "display_name"], "Sat Out")
        unchecked = bh.roster_before(stub, second).set_index("gsis_id")  # without the game to check against, he is still on his old team
        self.assertEqual((sorted(unchecked.index), unchecked.loc["moved", "latest_team"]), (["moved", "sat", "stayed"], "AAA"))
        self.assertEqual(bh.roster_before(stub, first, "g1").empty, True)
        later = bh.roster_before(stub, pd.Timestamp("2026-10-15T17:00:00Z")).set_index("gsis_id")  # after both games
        self.assertEqual(later.loc["moved", "latest_team"], "BBB")  # the team of his last game, not his first
        self.assertEqual(later.loc["sat", "latest_team"], "AAA")
        shuffled = SimpleNamespace(player_games=games.iloc[::-1], players=players, season=2026)  # the rows in any order
        self.assertEqual(bh.roster_before(shuffled, pd.Timestamp("2026-10-15T17:00:00Z")).set_index("gsis_id").loc["moved", "latest_team"], "BBB")


class TierTests(unittest.TestCase):
    def test_the_hold_is_left_out_of_the_tier_and_every_other_flag_counts(self):
        hold = model.hold_flag("player_receptions", "under")
        self.assertTrue(hold.startswith(model.HOLD_FLAG))
        self.assertEqual(bh.open_tier({"edge": 0.09, "flags": [hold]}), "A")
        self.assertEqual(bh.open_tier({"edge": 0.09, "flags": []}), "A")
        self.assertEqual(bh.open_tier({"edge": model.A_TIER_EDGE, "flags": []}), "A")
        self.assertEqual(bh.open_tier({"edge": 0.079, "flags": []}), "B")
        self.assertEqual(bh.open_tier({"edge": 0.15, "flags": [hold, model.FLIP_FLAG]}), "B")
        self.assertEqual(bh.open_tier({"edge": 0.15, "flags": ["only 2 games of history with LA"]}), "B")


class BacktestTests(Fixture):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.legs, cls.leans, cls.blind, cls.notes = bh.backtest_season(cls.tables, cls.boxes, cls.bought)

    def test_every_leg_is_graded_against_the_box_score_as_the_grader_would(self):
        self.assertGreater(len(self.legs), 3)
        self.assertEqual(set(self.legs["game_id"]), {GAME_ID})
        self.assertEqual((set(self.legs["season"]), set(self.legs["week"])), ({self.season}, {9}))
        for leg in self.legs.itertuples():
            actual = grade.actual_of(self.box, leg.player_id, leg.market)
            line = None if pd.isna(leg.line) else leg.line
            self.assertEqual(leg.result, grade.result_of(leg.side, line, actual))
            self.assertEqual(leg.profit, grade.profit_of(leg.result, leg.price))
            self.assertIn(leg.tier, ("A", "B"))
            self.assertGreaterEqual(leg.edge, model.MIN_EDGE)
        self.assertEqual(set(self.legs["team"]), {"LA"})  # the fixture holds no Washington history, so only Rams are priced

    def test_only_the_two_board_books_ever_reach_the_model(self):
        wild = table([row for player in self.bought["player"].dropna().unique()
                      for row in quote("betmgm", player, "player_rush_attempts", 2.5, -5000, 4000)])
        legs, leans, blind, notes = bh.backtest_season(self.tables, self.boxes, pd.concat([self.bought, wild], ignore_index=True))
        pd.testing.assert_frame_equal(legs, self.legs)
        pd.testing.assert_frame_equal(blind, self.blind)
        self.assertEqual(set(self.blind["book"]), {"DK", "FD"})

    def test_the_blind_yardstick_has_both_sides_of_every_line_the_books_posted(self):
        attempts = self.blind[(self.blind["market"] == "player_rush_attempts") & (self.blind["player_id"] == self.back_id)]
        self.assertEqual(sorted(attempts["side"]), ["over", "under"])
        self.assertEqual(set(attempts["book"]), {"DK"})  # FanDuel posts no rush attempts
        line = attempts["line"].iloc[0]
        want = {"over": "win" if self.carries > line else "loss", "under": "win" if self.carries < line else "loss"}
        self.assertEqual(dict(zip(attempts["side"], attempts["result"])), want)
        yes = self.blind[self.blind["market"] == "player_anytime_td"]
        self.assertEqual(set(yes["side"]), {"yes"})

    def test_every_lean_carries_the_model_s_edge_and_a_result(self):
        self.assertGreaterEqual(len(self.leans), len(self.legs))
        self.assertTrue({"edge", "result", "profit", "side", "market"} <= set(self.leans.columns))
        keys = set(zip(self.leans["player_id"], self.leans["market"], self.leans["side"]))
        mains = self.legs[~self.legs["alt"]]
        self.assertTrue(set(zip(mains["player_id"], mains["market"], mains["side"])) <= keys)

    def test_a_game_the_schedule_does_not_have_or_that_has_no_box_score_is_left_out_and_said(self):
        stray = self.bought.assign(event_id="evx", away="LA", home="SEA")
        legs, leans, blind, notes = bh.backtest_season(self.tables, self.boxes, stray)
        self.assertTrue(legs.empty)
        self.assertEqual(notes, ["LA@SEA 2026-11-08: not in the schedule with a closing spread and total, left out"])
        legs, leans, blind, notes = bh.backtest_season(self.tables, {}, self.bought)
        self.assertEqual(notes, [f"{GAME_ID}: no box score to grade it with, left out"])

    def test_the_reports_are_written_from_the_graded_rows(self):
        text = "\n".join(bh.backtest_report(self.legs, self.leans, self.blind, ["a note"]) + bh.attempts_unders_report(self.legs, self.leans, self.blind))
        self.assertIn(f"SEASON {self.season} | 1 games with a leg, weeks 9", text)
        self.assertNotIn("EVERY SEASON", text)  # one season: the block for all of them would only repeat it
        both = pd.concat([self.legs, self.legs.assign(season=self.season - 1, game_id="earlier")], ignore_index=True)
        seen = pd.concat([self.blind, self.blind.assign(season=self.season - 1, game_id="earlier")], ignore_index=True)
        text_both = "\n".join(bh.backtest_report(both, self.leans, seen, []))
        self.assertIn("EVERY SEASON | 2 games with a leg", text_both)
        totals = [line.split() for line in text.splitlines() if line.strip().startswith(("every over", "every under"))]
        of_legs = {(cells[1], cells[2]): cells[4] for cells in totals if cells[2] in ("A", "B")}  # side and tier -> bets, after the weeks
        of_blind = {cells[1]: cells[2:4] for cells in totals if cells[2] not in ("A", "B")}  # side -> bets and W-L
        expected = {}
        for side in ("over", "under"):  # the four markets with a line together: a touchdown is a "yes", in neither
            for tier in ("A", "B"):
                rows = self.legs[(self.legs["side"] == side) & (self.legs["tier"] == tier)]
                if len(rows):
                    expected[(side, tier)] = bh.record_cells(rows)[0]
            self.assertEqual(of_blind[side], bh.record_cells(self.blind[self.blind["side"] == side])[:2])
        self.assertEqual(of_legs, expected)
        self.assertGreaterEqual(len(expected), 2)
        self.assertIn(f"every line the two books posted, bet blind (every season):", text_both)
        self.assertIn("19 times in 20", text_both)
        self.assertIn("every line the two books posted, bet blind", text)
        self.assertIn("note: a note", text)
        self.assertIn("RUSH ATTEMPTS UNDERS | how firm the edge is", text)
        empty = pd.DataFrame()
        self.assertIn("No legs: nothing bought could be priced.", "\n".join(bh.backtest_report(empty, empty, empty, [])))
        self.assertIn("No rush attempts under was a leg", "\n".join(bh.attempts_unders_report(empty, empty, empty)))

    def test_the_rush_attempts_unders_are_split_by_season_tier_edge_half_and_book(self):
        def bet(season, week, game, book, tier, result, edge=0.1, side="under", market="player_rush_attempts"):
            return {"season": season, "week": week, "game_id": game, "book": book, "tier": tier, "side": side, "market": market, "edge": edge,
                    "result": result, "price": -110, "profit": grade.profit_of(result, -110)}
        legs = pd.DataFrame([bet(2025, 5, "a", "DK", "A", "win"), bet(2025, 6, "b", "FD", "A", "loss"), bet(2025, 9, "c", "FD", "A", "win"),
                             bet(2025, 9, "d", "DK", "B", "loss"), bet(2026, 5, "e", "DK", "A", "loss"), bet(2026, 6, "f", "DK", "A", "win"),
                             bet(2026, 6, "f", "DK", "A", "win", side="over"),  # an over: in no line of this report
                             bet(2026, 6, "f", "DK", "A", "win", market="player_receptions")])  # nor is another market
        self.assertEqual(set(self.legs["book"]) - {"DK", "FD"}, set())  # a leg carries the board's short name for its book
        text = bh.attempts_unders_report(legs, legs.assign(edge=[0.01, 0.03, 0.06, 0.1, 0.15, 0.3, 0.1, 0.1]), legs)
        table_of = lambda title: [line.split() for line in text[text.index(next(line for line in text if title in line)) + 3:]]  # noqa: E731
        rows = {" ".join(cells[:3]): cells[3:5] for cells in table_of("RUSH ATTEMPTS UNDERS")[:8]}
        self.assertEqual(rows["2025, A tier"], ["3", "2-1"])
        self.assertEqual((rows["2026, A tier"], rows["2025, B tier"], rows["2025, both tiers"]), (["2", "1-1"], ["1", "0-1"], ["4", "2-2"]))
        whole = {" ".join(cells[:4]): cells[4:6] for cells in table_of("RUSH ATTEMPTS UNDERS")[:8]}
        self.assertEqual((whole["every season, A tier"], whole["every season, both tiers"]), (["5", "3-2"], ["6", "3-3"]))
        by_book = {tuple(cells[:2]): cells[2:4] for cells in table_of("by the book the leg was priced at")[:3]}
        self.assertEqual(by_book, {("2025", "DraftKings"): ["1", "1-0"], ("2025", "FanDuel"): ["2", "1-1"], ("2026", "DraftKings"): ["2", "1-1"]})
        halves = [cells[:6] for cells in table_of("by half of a season")[:4]]
        self.assertEqual(halves, [["2025", "weeks", "5", "to", "6", "2"], ["2025", "weeks", "9", "1", "1-0", "100.0%"],
                                  ["2026", "weeks", "5", "1", "0-1", "0.0%"], ["2026", "weeks", "6", "1", "1-0", "100.0%"]])
        edges = [cells for cells in table_of("by the size of the model's edge")[:4]]  # 2025's four: one bet in each of the first four sizes
        self.assertEqual({cells[0] for cells in edges}, {"2025"})
        self.assertEqual([cells[1:-6] for cells in edges], [["under", "2%"], ["2", "to", "5%"], ["5", "to", "8%"], ["8", "to", "12%"]])
        blind = [cells[:4] for cells in table_of("the yardstick")[:6]]
        self.assertEqual(blind[:2] + blind[4:], [["2025", "under", "4", "2-2"], ["2025", "over", "0", "-"], ["every", "season", "under", "6"], ["every", "season", "over", "1"]])


class HalvesTests(unittest.TestCase):
    """Unders by half of a season: weeks 5 to 11 against weeks 12 to 18, by market and tier."""

    @staticmethod
    def bet(season, week, game, tier, result, market="player_receptions", side="under", price=-110) -> dict:
        return {"season": season, "week": week, "game_id": game, "tier": tier, "side": side, "market": market, "result": result,
                "price": price, "profit": grade.profit_of(result, price)}

    def legs(self) -> pd.DataFrame:
        bet = self.bet
        return pd.DataFrame([
            bet(2025, 5, "a", "A", "win"), bet(2025, 6, "b", "A", "win"), bet(2025, 6, "b", "A", "loss"),  # early A tier: 2-1 in two games
            bet(2025, 12, "c", "A", "loss"), bet(2025, 14, "d", "A", "loss"), bet(2025, 14, "d", "A", "void"),  # late A tier: 0-2, a void left out
            bet(2025, 11, "e", "B", "loss"), bet(2025, 18, "f", "B", "win"),  # B tier: one game in each half, too few to redraw
            bet(2025, 5, "a", "A", "win", side="over"),  # an over: in no line of this report
            bet(2025, 9, "g", "A", "win", market="player_rush_attempts"),  # another market, early only
            bet(2026, 5, "h", "A", "win"), bet(2026, 12, "i", "A", "loss")])

    def rows(self, text: list[str], title: str, count: int) -> list[list[str]]:
        start = next(i for i, line in enumerate(text) if title in line)
        return [line.split() for line in text[start + 3:start + 3 + count]]

    def test_each_seasons_unders_are_split_at_week_12_by_market_and_tier(self):
        text = bh.unders_by_half_report(self.legs(), self.legs().assign(tier=None))
        self.assertIn("UNDERS BY HALF OF A SEASON | weeks 5 to 11 against weeks 12 to 18", text[1])
        season = self.rows(text, "SEASON 2025 | 7 games with an under leg", 15)
        self.assertEqual([cells[:3] for cells in season[::3]], [["rush", "attempts", "under"], ["receptions", "under", "A"], ["receptions", "under", "B"],
                                                              ["every", "under", "A"], ["every", "under", "B"]])  # the markets with a leg, then the total
        early, late, gap = season[3:6]
        self.assertEqual(early[2:8], ["A", "5", "to", "6", "3", "2-1"])
        self.assertEqual(late[2:7], ["A", "12,", "14", "2", "0-2"])  # the void is in no count
        self.assertEqual(late[-4:-3], ["-100.0%"])
        self.assertEqual(gap[2:5], ["A", "change", f"{(-1 - (2 * 0.9091 - 1) / 3) * 100:+.1f}%"])  # the later return less the earlier
        self.assertEqual(season[0][3:8], ["A", "9", "1", "1-0", "100.0%"])  # rush attempts: an early half only
        self.assertEqual((season[1][3:6], season[2][3:]), (["A", "-", "0"], ["A", "change", "-", "-"]))  # no late leg, so no change to give
        self.assertEqual(season[8][2:], ["B", "change", "-", "-"])  # one game a half cannot be redrawn
        every = {tuple(cells[2:4]): cells for cells in season[9:15]}
        self.assertEqual(every[("A", "5")][2:8], ["A", "5", "to", "6,", "9", "4"])  # every under: receptions and rush attempts together
        whole = self.rows(text, "EVERY SEASON | 9 games with an under leg", 3)
        self.assertEqual(whole[0][:2], ["rush", "attempts"])
        both = next(cells for cells in self.rows(text, "EVERY SEASON | 9 games with an under leg", 12) if cells[:4] == ["receptions", "under", "A", "5"])
        self.assertEqual(both[3:8], ["5", "to", "6", "4", "3-1"])  # the two seasons' early A tier legs together
        self.assertEqual(sum("SEASON 2026 | 2 games with an under leg" in line for line in text), 1)

    def test_the_blind_yardstick_and_the_week_by_week_table_come_with_it(self):
        legs = self.legs()
        posted = pd.DataFrame([self.bet(2025, 5, "a", None, "win"), self.bet(2025, 5, "a", None, "loss", side="over"),
                               self.bet(2025, 6, "b", None, "loss"), self.bet(2025, 12, "c", None, "win"), self.bet(2025, 14, "d", None, "win")])
        text = bh.unders_by_half_report(legs, posted)
        blind = self.rows(text, "the yardstick, every under the two books posted, bet blind (2025):", 6)
        self.assertEqual(blind[0][:7], ["receptions", "under", "5", "to", "6", "2", "1-1"])  # the posted over is not an under
        self.assertEqual(blind[1][:6], ["receptions", "under", "12,", "14", "2", "2-0"])
        self.assertEqual(blind[2][:4], ["receptions", "under", "change", f"{(0.9091 - (0.9091 - 1) / 2) * 100:+.1f}%"])
        self.assertEqual(blind[3][:2], ["every", "under"])
        weeks = self.rows(text, "receptions unders week by week", 7)
        self.assertEqual(weeks[0], ["2025", "5", "1-0", "+90.9%", "-", "-", "1-0", "+90.9%"])  # A tier, B tier (none that week), bet blind
        self.assertEqual(weeks[1], ["2025", "6", "1-1", "-4.5%", "-", "-", "0-1", "-100.0%"])
        self.assertEqual([cells[:2] for cells in weeks], [["2025", "5"], ["2025", "6"], ["2025", "11"], ["2025", "12"], ["2025", "14"], ["2025", "18"],
                                                         ["2026", "5"]])
        self.assertEqual(weeks[2][2:6], ["-", "-", "0-1", "-100.0%"])  # week 11 had a B tier leg and no A tier one

    def test_nothing_to_split_says_so(self):
        empty = pd.DataFrame()
        self.assertIn("  No under was a leg in the bought games.", bh.unders_by_half_report(empty, empty))
        overs = pd.DataFrame([self.bet(2025, 5, "a", "A", "win", side="over")])
        self.assertIn("  No under was a leg in the bought games.", bh.unders_by_half_report(overs, overs))

    def test_the_change_between_two_sets_of_games_is_redrawn_the_same_way_every_time(self):
        rows = lambda *bets: pd.DataFrame([{"game_id": game, "result": result, "price": -110, "profit": grade.profit_of(result, -110)}  # noqa: E731
                                           for game, result in bets])
        winners, losers = rows(("a", "win"), ("b", "win"), ("b", "win")), rows(("c", "loss"), ("d", "loss"))
        fell = bh.change(winners, losers, resamples=300)
        self.assertAlmostEqual(fell["change"], -1.9091, places=4)  # from +90.9% to -100%
        self.assertAlmostEqual(fell["low"], -1.9091, places=4)  # sure things: every redraw gives the same change
        self.assertAlmostEqual(fell["high"], -1.9091, places=4)
        self.assertEqual(fell["at_or_above_zero"], 0.0)
        self.assertEqual(bh.change(losers, winners, resamples=300)["at_or_above_zero"], 1.0)
        mixed = rows(("e", "win"), ("f", "loss"), ("g", "win"), ("h", "loss"))
        even = bh.change(mixed, mixed, resamples=2000)
        self.assertEqual(even, bh.change(mixed, mixed, resamples=2000))  # the same seed, the same draws
        self.assertEqual(even["change"], 0.0)
        self.assertLess(even["low"], 0.0)
        self.assertGreater(even["high"], 0.0)  # the same games against themselves: the range holds zero
        self.assertAlmostEqual(even["at_or_above_zero"], 0.6, delta=0.1)  # the halves are drawn apart, so they often tie
        for early, late in ((winners.iloc[:1], losers), (winners, losers.iloc[0:0]), (rows(("a", "void"), ("b", "void")), losers)):
            self.assertIsNone(bh.change(early, late))  # a set with fewer than two games cannot be redrawn

    def test_the_interval_still_draws_as_it_did_before_the_change_was_added(self):
        rows = pd.DataFrame([{"game_id": f"g{n % 7}", "result": "win" if n % 3 else "loss", "price": -110,
                              "profit": grade.profit_of("win" if n % 3 else "loss", -110)} for n in range(40)])
        band = bh.interval(rows, resamples=1000)
        again = bh.redrawn(rows, 1000, bh.np.random.default_rng(bh.SEED))  # interval() is these draws and nothing else
        self.assertEqual((band["low"], band["high"]), (float(bh.np.quantile(again, 0.025)), float(bh.np.quantile(again, 0.975))))
        self.assertEqual(band["games"], 7)


class TallyTests(unittest.TestCase):
    def rows(self, *bets: tuple[str, str, int]) -> pd.DataFrame:
        return pd.DataFrame([{"game_id": game, "result": result, "price": price, "profit": grade.profit_of(result, price)}
                             for game, result, price in bets])

    def test_the_record_counts_as_the_history_tab_does_and_adds_what_the_prices_needed(self):
        rows = self.rows(("g1", "win", -110), ("g1", "loss", -110), ("g2", "win", 150), ("g2", "push", -120), ("g3", "void", -110))
        found = bh.record(rows)
        self.assertEqual((found["n"], found["w"], found["l"], found["p"], found["voids"]), (4, 2, 1, 1, 1))
        self.assertAlmostEqual(found["profit"], 0.9091 - 1 + 1.5, places=4)
        self.assertAlmostEqual(found["roi"], (0.9091 - 1 + 1.5) / 4, places=4)
        self.assertAlmostEqual(found["hit"], 2 / 3)  # the push is in the return and not in the hit rate
        self.assertAlmostEqual(found["need"], (110 / 210 * 2 + 100 / 250 + 120 / 220) / 4)  # the void's price is not counted
        self.assertEqual(bh.record_cells(rows), ["4", "2-1-1", "66.7%", "49.8%", "+1.41u", "+35.2%"])
        self.assertEqual(bh.record_cells(rows.iloc[0:0]), ["0", "-", "-", "-", "-", "-"])

    def test_the_interval_redraws_whole_games_and_is_the_same_every_time(self):
        rows = self.rows(("g1", "win", 100), ("g2", "loss", 100), ("g2", "loss", 100))
        band = bh.interval(rows, resamples=500)
        self.assertEqual(band, bh.interval(rows, resamples=500))
        self.assertEqual(band["games"], 2)
        # two games drawn twice: both g1 (+100%), both g2 (-100%), or one of each (-1 unit on 3 bets)
        self.assertEqual((band["low"], band["high"]), (-1.0, 1.0))
        self.assertAlmostEqual(band["at_or_below_zero"], 0.75, delta=0.06)
        self.assertIsNone(bh.interval(self.rows(("g1", "win", 100), ("g1", "loss", 100))))  # one game cannot be redrawn
        self.assertIsNone(bh.interval(rows.iloc[0:0]))
        self.assertIsNone(bh.interval(self.rows(("g1", "void", 100), ("g2", "void", 100))))

    def test_a_sure_winner_is_never_at_or_below_zero(self):
        rows = self.rows(*[(f"g{n}", "win", -110) for n in range(8)])
        band = bh.interval(rows, resamples=200)
        self.assertEqual(band["at_or_below_zero"], 0.0)
        self.assertAlmostEqual(band["low"], 0.9091, places=4)
        self.assertIn("at or below zero 0.0% of the time", bh.firm_text(rows))
        self.assertEqual(bh.firm_text(rows.iloc[0:0]), "too few games to say")

    def test_small_helpers(self):
        self.assertEqual(bh.weeks_text([5, 6, 7, 9, 12, 13]), "5 to 7, 9, 12 to 13")
        self.assertEqual(bh.weeks_text([9]), "9")
        self.assertEqual((bh.pct(0.5), bh.pct(-0.031, signed=True), bh.pct(None), bh.pct(float("nan"))), ("50.0%", "-3.1%", "-", "-"))
        self.assertEqual(bh.show(["a", "b"], []), ["  (none)"])
        self.assertEqual(bh.show(["name", "n"], [["x", "10"], ["longer", "2"]]), ["  name     n", "  ------  --", "  x       10", "  longer   2"])
        self.assertEqual((bh.gap_bucket("player_rush_attempts", 1.0), bh.gap_bucket("player_receptions", 2.0)), ("1", "1.5 or more"))
        self.assertEqual([bh.gap_bucket("player_rush_yds", gap) for gap in (1.0, 2.5, 3.0, 5.0)], ["1 to 2.5", "1 to 2.5", "3 to 4.5", "5 or more"])


class OutlierTests(Fixture):
    def found(self, rows: list[dict]) -> pd.DataFrame:
        return bh.outlier_rows(self.tables, self.boxes, table(rows))

    def test_one_book_a_point_from_the_others_is_bet_on_the_consensus_side_at_its_own_line_and_price(self):
        low = self.carries - 0.5  # the outlier's line, under what he ran; the other three are a point higher
        rows = (quote("draftkings", self.back, "player_rush_attempts", low, -140, 110)
                + [row for book in ("betmgm", "espnbet", "betonlineag") for row in quote(book, self.back, "player_rush_attempts", low + 1, -110, -110)])
        found = self.found(rows)
        self.assertEqual(len(found), 1)
        one = found.iloc[0]
        self.assertEqual((one["book"], one["line"], one["consensus"], one["gap"], one["books"]), ("draftkings", low, low + 1, 1.0, 4))
        self.assertEqual((one["side"], one["price"]), ("over", -140))  # the others say more carries: the over at the outlier's own price
        self.assertTrue(one["alone"])
        self.assertEqual((one["result"], one["actual"], one["player_id"]), ("win", self.carries, self.back_id))
        self.assertAlmostEqual(one["profit"], round(100 / 140, 4))

    def test_a_line_above_the_others_is_bet_under(self):
        high = self.carries + 1.5
        rows = (quote("fanatics", self.back, "player_rush_attempts", high, 105, -135)
                + [row for book in ("betmgm", "draftkings") for row in quote(book, self.back, "player_rush_attempts", high - 1.5, -110, -110)])
        one = self.found(rows).iloc[0]
        self.assertEqual((one["book"], one["side"], one["price"], one["gap"], one["result"]), ("fanatics", "under", -135, 1.5, "win"))

    def test_a_split_market_has_outliers_and_none_of_them_alone(self):
        rows = [row for book, line in (("draftkings", 15.5), ("betmgm", 15.5), ("espnbet", 16.5), ("betonlineag", 16.5))
                for row in quote(book, self.back, "player_rush_attempts", line, -110, -110)]
        found = self.found(rows)
        self.assertEqual((len(found), int(found["alone"].sum())), (4, 0))
        self.assertEqual(dict(zip(found["book"], found["side"])), {"draftkings": "over", "betmgm": "over", "espnbet": "under", "betonlineag": "under"})

    def test_half_a_point_is_not_an_outlier_and_two_books_are_no_consensus(self):
        close = [row for book, line in (("draftkings", 15.5), ("betmgm", 16.0), ("espnbet", 16.0))
                 for row in quote(book, self.back, "player_rush_attempts", line, -110, -110)]
        self.assertTrue(self.found(close).empty)
        pair = quote("draftkings", self.back, "player_rush_attempts", 12.5, -110, -110) + quote("betmgm", self.back, "player_rush_attempts", 16.5, -110, -110)
        self.assertTrue(self.found(pair).empty)

    def test_what_cannot_be_compared_is_left_out(self):
        others = [row for book in ("betmgm", "espnbet", "betonlineag") for row in quote(book, self.back, "player_rush_attempts", 16.5, -110, -110)]
        unknown = [{**row, "player": "Nobody Atall"} for row in quote("draftkings", self.back, "player_rush_attempts", 12.5, -110, -110) + others]
        self.assertTrue(self.found(unknown).empty)
        td = [row for book in ("draftkings", "betmgm", "espnbet") for row in quote(book, self.back, "player_anytime_td", None, 120)]
        self.assertTrue(self.found(td).empty)  # a touchdown has a price and no line
        one_sided = [row for row in quote("draftkings", self.back, "player_rush_attempts", 12.5, -110, -110) if row["side"] == "Over"]
        self.assertTrue(self.found(one_sided + others[:4]).empty)  # the low line has no under price: it is not a two-way line
        two_lines = quote("draftkings", self.back, "player_rush_attempts", 12.5, -110, -110) + quote("draftkings", self.back, "player_rush_attempts", 13.5, 120, -150)
        self.assertTrue(self.found(two_lines + others[:4]).empty)  # a book with two lines for him has no one line to compare

    def test_the_lone_outliers_are_split_by_season_and_side_and_a_split_market_is_in_neither(self):
        low, yards = self.carries - 0.5, grade.actual_of(self.box, self.back_id, "player_rush_yds")
        others = ("betmgm", "espnbet", "betonlineag")
        rows = (quote("draftkings", self.back, "player_rush_attempts", low, -140, 110)  # alone and low: the over, which won
                + [row for book in others for row in quote(book, self.back, "player_rush_attempts", low + 1, -110, -110)]
                + quote("fanatics", self.back, "player_rush_yds", yards + 5.5, 110, -140)  # alone and high: the under, which won
                + [row for book in others for row in quote(book, self.back, "player_rush_yds", yards + 2.5, -110, -110)]
                + [row for book, line in (("draftkings", 1.5), ("betmgm", 1.5), ("espnbet", 2.5), ("betonlineag", 2.5))  # split: nobody alone
                   for row in quote(book, self.back, "player_receptions", line, -110, -110)])
        bought = table(rows)
        found = bh.outlier_rows(self.tables, self.boxes, bought)
        self.assertEqual((len(found), int(found["alone"].sum())), (6, 2))
        lines = "\n".join(bh.outliers_report(found, bh.compared(self.tables, bought))).splitlines()
        start = next(n for n, line in enumerate(lines) if "by season and which way the consensus points" in line)
        self.assertEqual([line.split()[:4] for line in lines[start + 3:start + 7]],
                         [["2026", "under", "1", "1-0"], ["2026", "over", "1", "1-0"], ["every", "season", "under", "1"], ["every", "season", "over", "1"]])

    def test_a_name_two_players_share_is_matched_to_neither(self):
        kick, before = pd.Timestamp("2026-10-08T17:00:00Z"), pd.Timestamp("2026-10-01T17:00:00Z")
        games = pd.DataFrame([
            {"gsis_id": "a1", "name": "Same Name", "position": "RB", "team": "AAA", "game_id": "g1", "kick": before},
            {"gsis_id": "b1", "name": "Same Name", "position": "WR", "team": "BBB", "game_id": "g1b", "kick": before},
            {"gsis_id": "a2", "name": "Only One", "position": "RB", "team": "AAA", "game_id": "g1", "kick": before},
            {"gsis_id": "c1", "name": "Only One", "position": "RB", "team": "CCC", "game_id": "g1c", "kick": before},  # not in this game: no clash
        ])
        stub = SimpleNamespace(player_games=games, players=pd.DataFrame({"gsis_id": [], "display_name": []}), season=2026)
        game = pd.Series({"kick": kick, "game_id": "g2", "away_team": "AAA", "home_team": "BBB"})
        self.assertEqual(bh.name_ids(stub, game), {bh.norm_name("Only One"): "a2"})

    def test_the_report_counts_players_compared_and_splits_the_lone_outliers(self):
        low = self.carries - 0.5
        rows = (quote("draftkings", self.back, "player_rush_attempts", low, -140, 110)
                + [row for book in ("betmgm", "espnbet", "betonlineag") for row in quote(book, self.back, "player_rush_attempts", low + 1, -110, -110)])
        bought = table(rows)
        base = bh.compared(self.tables, bought)
        self.assertEqual(base.to_dict("records"), [{"season": 2026, "market": "player_rush_attempts", "players": 1}])
        text = "\n".join(bh.outliers_report(bh.outlier_rows(self.tables, self.boxes, bought), base))
        self.assertIn("ONE BOOK ALONE (exactly one book apart from the rest)", text)
        self.assertIn("DraftKings", text)
        lines = text.splitlines()
        start = next(n for n, line in enumerate(lines) if "by season and which way the consensus points" in line)
        self.assertEqual([line.split()[:4] for line in lines[start + 3:start + 5]], [["2026", "over", "1", "1-0"], ["every", "season", "over", "1"]])
        self.assertIn("No line was that far from the others.", "\n".join(bh.outliers_report(pd.DataFrame(), base)))


class ReportTests(Fixture):
    def test_the_books_report_counts_games_and_typical_players_for_each_of_the_ten(self):
        rows = (quote("draftkings", "A Back", "player_rush_attempts", 15.5, -110, -110) + quote("draftkings", "B Back", "player_rush_attempts", 9.5, -110, -110)
                + quote("betmgm", "A Back", "player_rush_attempts", 15.5, -110, -110)
                + quote("draftkings", "A Back", "player_rush_attempts", 14.5, -110, -110, event="evother"))
        text = "\n".join(bh.books_report(table(rows)))
        self.assertIn("2026 rush attempts: 2 games with a line at any book", text)
        lines = {line.split()[0]: line.split() for line in text.splitlines() if line.startswith("    ") and "%" in line}
        self.assertEqual(lines["DraftKings"][1:], ["2", "100.0%", "1.5"])
        self.assertEqual(lines["BetMGM"][1:], ["1", "50.0%", "1"])
        self.assertEqual(lines["FanDuel"][1:], ["0", "0.0%", "-"])
        self.assertEqual(sum(1 for line in text.splitlines() if "%" in line), 10)  # all ten books, whether or not they posted

    def test_a_game_bought_with_two_books_named_says_nothing_about_the_other_eight(self):
        ten = quote("draftkings", "A Back", "player_rush_attempts", 15.5, -110, -110) + quote("betmgm", "A Back", "player_rush_attempts", 15.5, -110, -110)
        two = [{**row, "named": 2} for row in quote("draftkings", "A Back", "player_rush_attempts", 14.5, -110, -110, event="evtwo")]
        text = "\n".join(bh.books_report(table(ten + two)))
        self.assertIn("2026 rush attempts: 1 games with a line at any book", text)  # the two-book game is not in the count
        lines = {line.split()[0]: line.split() for line in text.splitlines() if line.startswith("    ") and "%" in line}
        self.assertEqual((lines["DraftKings"][1:3], lines["BetMGM"][1:3]), (["1", "100.0%"], ["1", "100.0%"]))
        self.assertIn("No game has been bought with ten books named.", "\n".join(bh.books_report(table(two))))

    def test_the_run_starts_from_config_json_s_switches_and_its_approved_refit(self):
        config, empty = {"volume_fix": False, "recalibration": {"player_receptions": {"slope": 1.0}}}, pd.DataFrame(columns=bh.buy_history.PROPS_COLUMNS)
        with mock.patch.object(bh, "load_config", return_value=config), mock.patch.object(bh.model, "load_settings") as settings, \
                mock.patch.object(bh.model, "load_recalibration") as refit, mock.patch.object(bh.buy_history, "props", return_value=empty), \
                mock.patch.object(bh.nfl, "run_info", return_value={"current_season": 2026}):
            bh.run(parts=("books",))
        settings.assert_called_once_with(config)
        refit.assert_called_once_with(config)

    def test_nothing_bought_says_so(self):
        empty = pd.DataFrame(columns=bh.buy_history.PROPS_COLUMNS)
        with mock.patch.object(bh.buy_history, "props", return_value=empty), mock.patch.object(bh, "live_props", return_value=empty), \
                mock.patch.object(bh.nfl, "run_info", return_value={"current_season": 2026}), redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(bh.main([]), 0)
        self.assertIn("Nothing has been bought yet", shown.getvalue())
        self.assertIn("No pull has been kept yet", shown.getvalue())

    def pull(self, folder: Path, event: str, stamp: str, books: dict[str, list[str]], season: int | str = 2026) -> None:
        """One kept pull of one game: `books` is {book: the players it has a rush attempts line for}."""
        made = [{"key": book, "markets": [{"key": "player_rush_attempts", "last_update": "2026-12-20T16:00:00Z", "outcomes": [
            outcome for player in players for outcome in ({"name": "Over", "description": player, "point": 15.5, "price": -110},
                                                         {"name": "Under", "description": player, "point": 15.5, "price": -110})]}]}
                for book, players in books.items()]
        record = {"fetched_utc": f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[9:11]}:{stamp[11:13]}:{stamp[13:15]}+00:00", "endpoint": "x",
                  "params": {"bookmakers": ",".join(bh.buy_history.BOOKS), "markets": "player_rush_attempts"}, "credits": {},
                  "data": {"id": event, "commence_time": "2026-12-20T18:00:00Z", "home_team": "Washington Commanders",
                           "away_team": "Los Angeles Rams", "bookmakers": made}}
        fetch_odds.write_packed(folder / str(season) / event / f"{stamp}.json.gz", record)

    def test_the_live_record_is_read_at_each_game_s_last_pull(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(bh.odds, "BOOKS_LOG", Path(folder)):
            self.assertTrue(bh.live_props().empty)  # no folder yet, no pull kept
            self.pull(Path(folder), "ev1", "20261219T133805Z", {"draftkings": ["A Back"], "betmgm": ["A Back"], "fanatics": ["A Back"]})
            self.pull(Path(folder), "ev1", "20261220T164502Z", {"draftkings": ["A Back", "B Back"], "betmgm": ["A Back"]})  # the last look
            self.pull(Path(folder), "ev2", "20261220T164510Z", {"draftkings": ["C Back"]})
            (Path(folder) / "2026" / "ev3").mkdir()  # a game's folder with nothing in it yet
            self.pull(Path(folder), "old", "20261220T164510Z", {"draftkings": ["D Back"]}, season="notes")  # and a folder that is no season
            live = bh.live_props()
            self.assertEqual(list(live.columns), bh.buy_history.PROPS_COLUMNS)
            self.assertEqual(sorted(set(zip(live["event_id"], live["book"], live["player"]))),
                             [("ev1", "betmgm", "A Back"), ("ev1", "draftkings", "A Back"), ("ev1", "draftkings", "B Back"), ("ev2", "draftkings", "C Back")])
            self.assertEqual((set(live["snapshot_utc"][live["event_id"] == "ev1"]), set(live["season"]), set(live["named"]), set(live["away"])),
                             ({"2026-12-20T16:45:02+00:00"}, {2026}, {10}, {"LA"}))
            text = "\n".join(bh.books_report(live, live=True))
            self.assertIn("WHICH BOOKS POST EACH MARKET, LIVE", text)
            self.assertIn("2026 rush attempts: 2 games with a line at any book", text)
            lines = {line.split()[0]: line.split() for line in text.splitlines() if line.startswith("    ") and "%" in line}
            self.assertEqual((lines["DraftKings"][1:], lines["BetMGM"][1:], lines["Fanatics"][1:]),
                             (["2", "100.0%", "1.5"], ["1", "50.0%", "1"], ["0", "0.0%", "-"]))  # Fanatics had him a day out, not at the last look
            empty = pd.DataFrame(columns=bh.buy_history.PROPS_COLUMNS)
            with mock.patch.object(bh.buy_history, "props", return_value=empty), mock.patch.object(bh, "load_config", return_value={}), \
                    mock.patch.object(bh.nfl, "run_info", return_value={"current_season": 2026}), redirect_stdout(io.StringIO()) as shown:
                self.assertEqual(bh.main(["--only", "live"]), 0)
                self.assertEqual(bh.main(["--only", "live", "--season", "2025"]), 0)
            first, second = shown.getvalue().split("WHICH BOOKS POST EACH MARKET, LIVE")[1:]
            self.assertNotIn("Nothing has been bought", shown.getvalue())  # the live record needs no purchase
            self.assertIn("2026 rush attempts: 2 games", first)
            self.assertIn("No pull has been kept yet", second)  # none in the season asked for

    def test_the_whole_report_runs_from_the_store_to_the_page(self):
        empty = pd.DataFrame(columns=bh.buy_history.PROPS_COLUMNS)
        with mock.patch.object(bh.buy_history, "props", return_value=self.bought), mock.patch.object(bh, "live_props", return_value=empty), \
                mock.patch.object(bh, "season_data", return_value=(self.tables, self.boxes)), \
                mock.patch.object(bh.nfl, "run_info", return_value={"current_season": 2026}), \
                mock.patch.object(bh, "load_config", return_value={}), redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(bh.main([]), 0)
        text = shown.getvalue()
        for title in ("BOUGHT CLOSING LINES | 1 games, seasons 2026", "WHICH BOOKS POST EACH MARKET", "THE WALK-FORWARD BACK-TEST",
                      "RUSH ATTEMPTS UNDERS", "UNDERS BY HALF OF A SEASON", "LINES APART FROM THE OTHER BOOKS", "WHICH BOOKS POST EACH MARKET, LIVE"):
            self.assertIn(title, text)
        with mock.patch.object(bh.buy_history, "props", return_value=self.bought), \
                mock.patch.object(bh, "season_data", side_effect=AssertionError("the books part needs no tables")), \
                mock.patch.object(bh.nfl, "run_info", return_value={"current_season": 2026}), \
                mock.patch.object(bh, "load_config", return_value={}), redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(bh.main(["--only", "books"]), 0)
        self.assertNotIn("THE WALK-FORWARD BACK-TEST", shown.getvalue())

    def test_a_season_whose_files_are_not_here_is_said_with_the_command_that_fetches_them(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(bh, "PAST_DIR", Path(folder)):
            with self.assertRaises(FileNotFoundError) as caught:
                bh.season_frames(2019, 2026)
        self.assertIn("python src/backtest_weather.py --download", str(caught.exception))
        self.assertIn("play_by_play_2019.parquet", str(caught.exception))
        with mock.patch.object(bh.buy_history, "props", return_value=self.bought.assign(season=2019)), \
                mock.patch.object(bh, "live_props", return_value=pd.DataFrame(columns=bh.buy_history.PROPS_COLUMNS)), \
                mock.patch.object(bh, "season_data", side_effect=FileNotFoundError("season 2019's files are not here")), \
                mock.patch.object(bh.nfl, "run_info", return_value={"current_season": 2026}), mock.patch.object(bh, "load_config", return_value={}):
            found = bh.run()
        self.assertEqual(found["notes"], ["season 2019's files are not here"])
        self.assertTrue(found["legs"].empty)


if __name__ == "__main__":
    unittest.main()
