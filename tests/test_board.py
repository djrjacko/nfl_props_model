"""Unit tests for board.py: the under-lean summary, same-game tickets and their anchor rule, the boost rules,
the change log, the game cards' details and the weather that is shown and logged with them.

    python -m unittest discover -s tests -v

These use small made-up legs so every rule can be checked exactly.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import board  # noqa: E402
import grade  # noqa: E402
import model  # noqa: E402
import common  # noqa: E402

NOW = datetime(2026, 11, 29, 16, 0, tzinfo=timezone.utc)
KICK = (NOW + timedelta(hours=3)).isoformat(timespec="minutes")
RULES = [
    {"name": "50% boost", "boost": 0.5, "max_stake": 50, "legs": 2, "min_price": 150, "max_price": 250},
    {"name": "100% boost", "boost": 1.0, "max_stake": 25, "legs": 3, "min_price": 300, "max_price": 400},
]


MARKET_KEYS = {"rush attempts": "player_rush_attempts", "rush yards": "player_rush_yds", "receptions": "player_receptions",
               "receiving yards": "player_reception_yds", "anytime TD": "player_anytime_td"}


def leg(player: str, side: str = "over", price: int = -150, prob: float = 0.70, group: str = "AAA@BBB: BBB ahead",
        team: str = "BBB", line: float | None = 20.5, market: str = "rush yards", book: str = "DK", tier: str = "A",
        flags: list[str] | None = None, conflict: bool = False, status: str = "active", agrees: bool = True) -> dict:
    """A made-up leg. The default is a running back's rush yards over, which is an anchor."""
    implied = round(prob - 0.10, 4)
    if side == "yes":
        market = "anytime TD"
    return {
        "id": f"{player}|{market}|{side}", "game": "AAA@BBB", "game_id": "2026_13_AAA_BBB", "kickoff_utc": KICK,
        "player": player, "player_id": player, "position": "RB", "team": team, "opponent": "AAA" if team == "BBB" else "BBB",
        "market": market, "market_key": MARKET_KEYS[market], "side": side, "line": None if side == "yes" else line,
        "book": book, "price": price, "books": {}, "projection": 25.0, "model_prob": prob, "implied_prob": implied,
        "edge": round(prob - implied, 4), "literal_prob": prob, "literal_agrees": agrees, "tier": tier, "flags": flags or [],
        "tags": ["rooting conflict"] if conflict else [], "rooting_conflict": conflict, "status": status,
        "correlation_group": group, "correlation_role": "rb_volume", "reasoning": "made up",
        "offers": [{"book": book, "line": None if side == "yes" else line, "price": price, "model_prob": prob,
                    "implied_prob": implied, "edge": round(prob - implied, 4)}],
    }


def slate(lines: dict | None = None) -> list[dict]:
    """One game, AAA at BBB, with the moneylines given as {team: {book: (price, fair probability)}}."""
    lines = lines if lines is not None else {"BBB": {"DK": (-200, 0.64), "FD": (-210, 0.65)}, "AAA": {"DK": (170, 0.36), "FD": (176, 0.35)}}
    return [{"game": "AAA@BBB", "away": "AAA", "home": "BBB", "moneylines": {
        team: {book: {"price": price, "fair": fair} for book, (price, fair) in books.items()} for team, books in lines.items()}}]


def make_board(legs: list[dict], gated: list[dict] | None = None, skips: list[dict] | None = None, when: datetime = NOW) -> dict:
    return {"generated_utc": when.isoformat(timespec="seconds"), "generated_arizona": "test time", "legs": legs,
            "slate": [{"game": "AAA@BBB"}], "gated": gated or [], "skips": skips or []}


class OddsMathTests(unittest.TestCase):
    def test_american_and_decimal_odds(self):
        self.assertAlmostEqual(board.american_to_decimal(-150), 1 + 100 / 150)
        self.assertAlmostEqual(board.american_to_decimal(120), 2.2)
        self.assertEqual(board.decimal_to_american(3.0), 200)
        self.assertEqual(board.decimal_to_american(1.5), -200)


class SummaryTests(unittest.TestCase):
    def test_counts_overs_unders_and_touchdowns(self):
        legs = [leg("a", "over"), leg("b", "under"), leg("c", "under"), leg("d", "yes")]
        summary = board.summarise(legs)
        self.assertEqual((summary["legs"], summary["overs"], summary["unders"], summary["tds"]), (4, 1, 2, 1))
        self.assertEqual(summary["line"], "4 legs: 1 over, 2 unders, 1 TD")
        self.assertIsNone(summary["warning"])  # 50% unders

    def test_warning_only_above_three_quarters_unders(self):
        exactly = board.summarise([leg("a", "under"), leg("b", "under"), leg("c", "under"), leg("d", "over")])
        self.assertIsNone(exactly["warning"])  # 75% is not more than 75%
        over = board.summarise([leg(str(i), "under") for i in range(4)] + [leg("x", "over")])
        self.assertIn("80% of this board is unders", over["warning"])
        self.assertIn("calibration may be shrinking too hard", over["warning"])

    def test_empty_board(self):
        summary = board.summarise([])
        self.assertEqual(summary["line"], "0 legs: 0 overs, 0 unders, 0 TDs")
        self.assertIsNone(summary["warning"])


class TicketTests(unittest.TestCase):
    def test_a_ticket_needs_one_script_one_book_and_different_players(self):
        legs = [leg("a"), leg("b"), leg("c", group="AAA@BBB: AAA ahead"), leg("d", book="FD"),
                {**leg("a", market="rush attempts"), "player_id": "a"}]
        pairs = board.ticket_candidates(legs, 2)
        self.assertEqual({tuple(t["leg_ids"]) for t in pairs},
                         {("a|rush yards|over", "b|rush yards|over"), ("a|rush attempts|over", "b|rush yards|over")})
        for ticket in pairs:
            self.assertEqual(ticket["book"], "DK")
            self.assertEqual(len({l["player"] for l in ticket["legs"]}), 2)

    def test_ticket_price_and_probability_are_the_legs_multiplied(self):
        ticket = board.ticket_candidates([leg("a", price=-150, prob=0.7), leg("b", price=-120, prob=0.6)], 2)[0]
        decimal = (1 + 100 / 150) * (1 + 100 / 120)
        self.assertAlmostEqual(ticket["decimal"], decimal, places=3)
        self.assertEqual(ticket["price"], round((decimal - 1) * 100))
        self.assertAlmostEqual(ticket["model_prob"], 0.42, places=4)
        self.assertEqual(ticket["anchor"], "a|rush yards|over")  # the likeliest leg anchors the ticket

    def test_a_leg_is_only_used_at_a_book_where_it_keeps_a_five_percent_edge(self):
        thin = leg("b")
        thin["offers"][0]["edge"] = 0.03
        self.assertEqual(board.ticket_candidates([leg("a"), thin], 2), [])

    def test_rooting_conflict_carries_to_the_ticket(self):
        ticket = board.ticket_candidates([leg("a"), leg("b", conflict=True)], 2)[0]
        self.assertTrue(ticket["rooting_conflict"])

    def test_a_leg_the_two_models_disagree_on_is_never_in_a_ticket(self):
        legs = [leg("a"), leg("b"), leg("flip", agrees=False, flags=["calibration flips the literal lean"], tier="B")]
        for rule_on in (True, False):
            for size in (2, 3):
                tickets = board.ticket_candidates(legs, size, require_anchor=rule_on)
                self.assertFalse([t for t in tickets if "flip|rush yards|over" in t["leg_ids"]])
        self.assertEqual(len(board.ticket_candidates(legs, 2)), 1)
        self.assertEqual(board.ticket_candidates(legs, 3), [])

    def test_a_leg_whose_book_disagrees_on_his_volume_is_never_in_a_ticket_or_a_boost(self):
        # Quinshon Judkins' under 61.5 rush yards on 2026-11-29, after his under 16.5 rush attempts was benched
        judkins = leg("judkins", "under", price=-113, prob=0.69, group="LV@CLE: LV ahead", team="CLE", line=61.5,
                      tier="B", flags=["book disagrees on his volume"])
        mates = [leg("bech", "under", price=-120, prob=0.66, group="LV@CLE: LV ahead", team="CLE", line=2.5, market="receptions"),
                 leg("lv_back", "over", price=-110, prob=0.62, group="LV@CLE: LV ahead", team="LV", line=12.5, market="rush attempts")]
        for rule_on in (True, False):
            for size in (2, 3):
                tickets = board.ticket_candidates([judkins] + mates, size, require_anchor=rule_on)
                self.assertFalse([t for t in tickets if "judkins|rush yards|under" in t["leg_ids"]])
        unflagged = {**judkins, "flags": []}
        self.assertTrue([t for t in board.ticket_candidates([unflagged] + mates, 2) if "judkins|rush yards|under" in t["leg_ids"]])
        boosts = board.allocate_boosts({size: board.ticket_candidates([judkins] + mates, size) for size in (2, 3)}, RULES)
        self.assertFalse([b for b in boosts for t in (b["ticket"], b["alternative"]) if t and "judkins|rush yards|under" in t["leg_ids"]])


class LongshotTests(unittest.TestCase):
    """Gavin Bartholomew (MIN TE2) on the 9:45 AM board of 2026-11-29: anytime TD at FD +1300, priced at 15% off
    an 11% red-zone share with 4% of Minnesota's touches, anchored or joined four slate parlays of +2539 to +7246."""

    GROUP = "ATL@MIN: MIN ahead"

    def legs(self) -> list[dict]:
        jones = {**leg("jones", "yes", price=170, prob=0.42, group=self.GROUP, team="MIN", book="FD", tier="B"),
                 "touch_share": 0.25, "target_share": 0.09}
        hockenson = leg("hockenson", "under", price=-113, prob=0.60, group=self.GROUP, team="MIN", line=44.5,
                        market="receiving yards", book="FD", tier="B")
        bartholomew = {**leg("bartholomew", "yes", price=1300, prob=0.149, group=self.GROUP, team="MIN", book="FD", tier="B",
                             flags=[model.LONGSHOT_FLAG]), "touch_share": 0.0386, "target_share": 0.0656}
        return [jones, hockenson, bartholomew]

    def test_a_touchdown_longer_than_plus_500_cannot_anchor_at_that_price(self):
        jones, _, bartholomew = self.legs()
        self.assertFalse(board.is_anchor(bartholomew))
        self.assertFalse(board.is_anchor(jones, 550))  # judged at the ticket's book
        self.assertTrue(board.is_anchor(jones, 500))
        self.assertTrue(board.is_anchor(jones))

    def test_bartholomew_is_in_no_ticket_and_no_boost(self):
        legs = self.legs()
        self.assertFalse(board.ticket_worthy(legs[2]))  # 4% of the touches and 7% of the targets: under 8% of both
        for rule_on in (True, False):
            for size in (2, 3):
                tickets = board.ticket_candidates(legs, size, require_anchor=rule_on)
                self.assertFalse([t for t in tickets if "bartholomew|anytime TD|yes" in t["leg_ids"]], (rule_on, size))
        pairs = board.ticket_candidates(legs, 2)
        self.assertEqual([t["leg_ids"] for t in pairs], [["hockenson|receiving yards|under", "jones|anytime TD|yes"]])  # Jones still anchors
        boosts = board.allocate_boosts({size: board.ticket_candidates(legs, size) for size in (2, 3)}, RULES)
        self.assertFalse([b for b in boosts for t in (b["ticket"], b["alternative"]) if t and "bartholomew|anytime TD|yes" in t["leg_ids"]])

    def test_a_longshot_with_a_real_role_can_still_join_a_ticket_but_not_anchor_it(self):
        jones, hockenson, bartholomew = self.legs()
        starter = {**bartholomew, "id": "starter|anytime TD|yes", "player": "starter", "player_id": "starter", "touch_share": 0.12}
        tickets = board.ticket_candidates([jones, hockenson, starter], 3)
        self.assertEqual([t["anchor"] for t in tickets], ["jones|anytime TD|yes"])  # in the ticket, but Jones is its anchor
        self.assertEqual(board.ticket_candidates([hockenson, starter], 2), [])  # nothing else to anchor on

    def test_a_ticket_says_its_expected_profit_per_unit(self):
        jones, hockenson, _ = self.legs()
        ticket = board.ticket_candidates([jones, hockenson], 2)[0]
        decimal = board.american_to_decimal(170) * board.american_to_decimal(-113)
        self.assertAlmostEqual(ticket["value"], round(0.42 * 0.60 * decimal - 1, 4))  # chance both hit x decimal price - stake
        self.assertIn(f"expected {ticket['value']:+.0%} a unit staked", board.ticket_lines(ticket)[0])


class TouchdownRangeTests(unittest.TestCase):
    """An anytime TD priced where the model has not beaten the book (from +200 up, model.TD_OPEN) can be in a parlay
    but never in a boost."""

    def legs(self, td_price: int) -> list[dict]:
        scorer = {**leg("scorer", "yes", price=td_price, prob=0.40, tier="B"), "touch_share": 0.25, "target_share": 0.05}
        return [leg("back", price=-700, prob=0.92), leg("other", price=130, prob=0.50), scorer]

    def boost(self, legs: list[dict]) -> dict:
        tickets = {2: board.ticket_candidates(legs, 2), 3: []}
        return next(b for b in board.allocate_boosts(tickets, RULES) if b["name"] == "50% boost")

    def test_only_a_touchdown_in_an_unproven_price_range_is_kept_out(self):
        back, _, scorer = self.legs(200)
        self.assertTrue(board.boost_worthy(back, -700))
        self.assertFalse(board.boost_worthy(scorer, 200))
        self.assertFalse(board.boost_worthy(scorer, 900))
        self.assertTrue(board.boost_worthy(scorer, 199))  # judged at the ticket's book, like the anchor rule
        with mock.patch.object(model, "TD_OPEN", frozenset(model.TD_BUCKETS)):
            self.assertTrue(board.boost_worthy(scorer, 200))

    def test_the_parlay_is_still_listed_but_the_boost_goes_to_the_next_ticket(self):
        legs = self.legs(200)
        pairs = {tuple(t["leg_ids"]): t for t in board.ticket_candidates(legs, 2)}
        with_td, without = pairs[("back|rush yards|over", "scorer|anytime TD|yes")], pairs[("back|rush yards|over", "other|rush yards|over")]
        self.assertEqual((with_td["boostable"], without["boostable"]), (False, True))
        self.assertTrue(150 <= with_td["price"] <= 250 and 150 <= without["price"] <= 250)  # both are in the boost's range
        self.assertGreater(with_td["value"], without["value"])  # and the touchdown ticket is the one worth more
        self.assertIn(with_td, board.suggest(list(pairs.values())))  # still offered as a parlay
        self.assertEqual(self.boost(legs)["ticket"]["leg_ids"], without["leg_ids"])

    def test_a_touchdown_under_plus_200_can_take_the_boost(self):
        picked = self.boost(self.legs(199))["ticket"]
        self.assertEqual(picked["leg_ids"], ["back|rush yards|over", "scorer|anytime TD|yes"])
        self.assertTrue(picked["boostable"])

    def test_a_board_with_nothing_else_to_boost_says_why(self):
        back, _, scorer = self.legs(200)
        boost = self.boost([back, scorer])
        self.assertIsNone(boost["ticket"])
        self.assertEqual(boost["note"], "No 2-leg same-script ticket on this slate can take a boost. Tickets holding an anytime TD "
                                        "priced +200 to +500 or over +500 are not offered for a boost: the model has not beaten "
                                        "the book at those prices.")


class HoldTests(unittest.TestCase):
    """A leg on hold (model.HELD: receptions on both sides and every other over) stays on the board and is graded,
    but joins no ticket or boost."""

    FLAG = "on hold: receptions unders went 5-14 in A tier through week 13"

    def legs(self) -> list[dict]:
        held = leg("catcher", "under", price=-110, prob=0.66, market="receptions", line=4.5, tier="B", flags=[self.FLAG])
        return [leg("back", price=-160, prob=0.72), leg("other", price=120, prob=0.55), held]

    def test_a_held_leg_goes_into_no_ticket_and_no_boost(self):
        legs = self.legs()
        self.assertFalse(board.ticket_worthy(legs[2]))
        self.assertTrue(board.ticket_worthy({**legs[2], "flags": []}))  # the same leg once the hold is lifted
        over = leg("catcher", "over", price=-110, prob=0.66, market="receptions", line=2.5, tier="B",
                   flags=["on hold: receptions overs went 14-23 through week 13"])
        self.assertFalse(board.ticket_worthy(over))  # receptions overs are held the same way
        for rule_on in (True, False):
            for size in (2, 3):
                tickets = board.ticket_candidates(legs, size, board.moneyline_legs(slate()), rule_on)
                self.assertFalse([t for t in tickets if "catcher|receptions|under" in t["leg_ids"]], (rule_on, size))
        tickets = {size: board.ticket_candidates(legs, size) for size in (2, 3)}
        self.assertTrue(tickets[2])  # the other two legs still make a ticket
        boosts = board.allocate_boosts(tickets, RULES)
        self.assertFalse([b for b in boosts for t in (b["ticket"], b["alternative"]) if t and "catcher|receptions|under" in t["leg_ids"]])

    OVERS = (("rush attempts", "player_rush_attempts", 14.5), ("rush yards", "player_rush_yds", 60.5),
             ("receiving yards", "player_reception_yds", 48.5))

    def held_over(self, name: str, label: str, key: str, line: float, **more) -> dict:
        flag = model.hold_flag(key, "over")
        self.assertTrue(flag and flag.startswith("on hold: "), key)
        return leg(name, "over", price=-150, prob=0.9, market=label, line=line, tier="B", flags=[flag], **more)

    def test_every_over_on_hold_stays_out_of_tickets_and_boosts(self):
        for label, key, line in self.OVERS:
            with self.subTest(market=label):
                over = self.held_over("starter", label, key, line)
                self.assertFalse(board.ticket_worthy(over))
                self.assertTrue(board.ticket_worthy({**over, "flags": []}))  # the same leg once the hold is lifted
                legs = [over, leg("scorer", "yes", price=120, prob=0.55), leg("other", "under", market="rush yards", price=-110, prob=0.62)]
                for rule_on in (True, False):
                    tickets = {size: board.ticket_candidates(legs, size, board.moneyline_legs(slate()), rule_on) for size in (2, 3)}
                    self.assertTrue(tickets[2], (label, rule_on))  # the touchdown and the under still make tickets
                    used = {leg_id for size in tickets for ticket in tickets[size] for leg_id in ticket["leg_ids"]}
                    self.assertFalse([leg_id for leg_id in used if leg_id.startswith("starter|")], (label, rule_on))
                    boosts = board.allocate_boosts(tickets, RULES, rule_on)
                    self.assertFalse([b for b in boosts for t in (b["ticket"], b["alternative"]) if t
                                      and any(leg_id.startswith("starter|") for leg_id in t["leg_ids"])])
                free = [{**over, "flags": []}] + legs[1:]
                lifted = {leg_id for size in (2, 3) for ticket in board.ticket_candidates(free, size, board.moneyline_legs(slate()), True)
                          for leg_id in ticket["leg_ids"]}
                self.assertTrue([leg_id for leg_id in lifted if leg_id.startswith("starter|")])  # and it comes back with the hold lifted

    def test_with_the_rush_overs_on_hold_a_ticket_starts_from_a_touchdown_or_a_moneyline(self):
        backs = [self.held_over("back", label, key, line) for label, key, line in self.OVERS[:2]]
        for back in backs:
            self.assertTrue(board.is_anchor(back))  # an anchor by its market and side: it is the hold that keeps it out
        unders = [leg(name, "under", market="receiving yards", price=-110, prob=0.6) for name in ("a", "b", "c")]
        self.assertEqual(board.ticket_candidates(backs[:1] + unders, 2), [])  # the held over anchors nothing, and unders alone make no ticket
        self.assertTrue(board.ticket_candidates([{**backs[0], "flags": []}] + unders, 2))
        with_lines = board.ticket_candidates(backs[:1] + unders, 2, board.moneyline_legs(slate()), True)
        self.assertTrue(with_lines)
        self.assertEqual({ticket["anchor"] for ticket in with_lines}, {"AAA@BBB|moneyline|BBB"})
        scorer = leg("scorer", "yes", price=120, prob=0.55)
        with_td = board.ticket_candidates(backs[:1] + unders + [scorer], 2)
        self.assertTrue(with_td)
        self.assertEqual({ticket["anchor"] for ticket in with_td}, {scorer["id"]})

    def test_the_anchor_rule_is_worded_as_the_holds_stand(self):
        self.assertEqual(board.anchor_rule(), "an anytime TD or a team moneyline (RB rush attempts and rush yards overs are on hold)")
        with mock.patch.object(model, "HELD", {}):
            self.assertEqual(board.anchor_rule(), "an RB rush attempts or rush yards over, an anytime TD or a team moneyline")
        with mock.patch.object(model, "HELD", {("player_rush_attempts", "over"): "a reason"}):
            self.assertEqual(board.anchor_rule(), "an RB rush yards over, an anytime TD or a team moneyline (RB rush attempts overs are on hold)")

    def test_a_held_leg_is_still_listed_and_logged_so_it_is_graded(self):
        legs = self.legs()
        made = {**make_board(legs), "generated_utc": NOW.isoformat(timespec="seconds"), "generated_arizona": "test time"}
        self.assertEqual(board.summarise(legs)["unders"], 1)
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(board, "PICKS_LOG", Path(folder) / "picks_log.csv"):
                self.assertEqual(board.append_log({**made, "legs": [{**l, "opponent": "AAA", "position": "WR"} for l in legs]}), 3)
                logged = pd.read_csv(Path(folder) / "picks_log.csv")
        row = logged[logged["player"] == "catcher"].iloc[0]
        self.assertEqual((row["side"], row["tier"], row["flags"]), ("under", "B", self.FLAG))


class AnchorTests(unittest.TestCase):
    def test_what_counts_as_an_anchor(self):
        self.assertTrue(board.is_anchor(leg("a", "over", market="rush attempts")))
        self.assertTrue(board.is_anchor(leg("a", "over", market="rush yards")))
        self.assertTrue(board.is_anchor(leg("a", "yes")))
        self.assertTrue(all(board.is_anchor(line) for line in board.moneyline_legs(slate())))
        for side, market in (("under", "rush attempts"), ("under", "rush yards"), ("over", "receptions"),
                             ("under", "receptions"), ("over", "receiving yards"), ("under", "receiving yards")):
            self.assertFalse(board.is_anchor(leg("a", side, market=market)), f"{side} {market}")

    def test_unders_alone_never_make_a_ticket(self):
        unders = [leg(name, "under", market="receiving yards") for name in ("a", "b", "c", "d")]
        self.assertEqual(board.ticket_candidates(unders, 2), [])
        self.assertEqual(board.ticket_candidates(unders, 3), [])
        overs = [leg(name, "over", market="receptions") for name in ("a", "b", "c")]  # not anchors either
        self.assertEqual(board.ticket_candidates(overs, 2), [])

    def test_the_rule_can_be_switched_off(self):
        unders = [leg(name, "under", market="receiving yards") for name in ("a", "b", "c")]
        self.assertEqual(len(board.ticket_candidates(unders, 2, require_anchor=False)), 3)
        self.assertEqual(len(board.ticket_candidates(unders, 3, require_anchor=False)), 1)
        # and the moneylines are left alone when it is off
        with_lines = board.ticket_candidates(unders, 2, board.moneyline_legs(slate()), require_anchor=False)
        self.assertEqual(len(with_lines), 3)
        self.assertFalse([t for t in with_lines if any(l["moneyline"] for l in t["legs"])])

    def test_every_ticket_holds_an_anchor_and_stays_on_one_script(self):
        legs = [leg("back", "over", market="rush attempts", prob=0.60), leg("scorer", "yes", prob=0.45, price=150),
                leg("wr1", "under", market="receiving yards", prob=0.66), leg("wr2", "under", market="receptions", prob=0.64),
                leg("other", "over", market="rush yards", group="AAA@BBB: AAA ahead", team="AAA"),
                leg("other_wr", "under", market="receptions", group="AAA@BBB: AAA ahead", team="AAA")]
        for size in (2, 3):
            tickets = board.ticket_candidates(legs, size)
            self.assertTrue(tickets)
            for ticket in tickets:
                members = [l for l in legs if l["id"] in ticket["leg_ids"]]
                self.assertEqual(len({l["correlation_group"] for l in members}), 1)
                self.assertTrue(any(board.is_anchor(l) for l in members))
                self.assertFalse(all(l["side"] == "under" for l in members))
                anchor = next(l for l in members if l["id"] == ticket["anchor"])
                self.assertTrue(board.is_anchor(anchor))
                self.assertEqual([l["id"] for l in ticket["legs"] if l["anchor"]], [ticket["anchor"]])
        pairs = {tuple(t["leg_ids"]) for t in board.ticket_candidates(legs, 2)}
        self.assertNotIn(("wr1|receiving yards|under", "wr2|receptions|under"), pairs)
        self.assertIn(("back|rush attempts|over", "wr1|receiving yards|under"), pairs)
        self.assertIn(("other_wr|receptions|under", "other|rush yards|over"), pairs)

    def test_the_anchor_is_the_likeliest_anchor_leg_not_the_likeliest_leg(self):
        legs = [leg("back", "over", market="rush attempts", prob=0.58), leg("scorer", "yes", prob=0.45, price=150),
                leg("wr", "under", market="receiving yards", prob=0.80)]
        ticket = board.ticket_candidates(legs, 3)[0]
        self.assertEqual(ticket["anchor"], "back|rush attempts|over")
        self.assertEqual(ticket["anchor_player"], "back")
        loose = board.ticket_candidates(legs, 3, require_anchor=False)[0]
        self.assertEqual(loose["anchor"], "wr|receiving yards|under")  # with the rule off it is simply the likeliest leg

    def test_a_moneyline_can_anchor_legs_on_its_own_script(self):
        unders = [leg("wr1", "under", market="receiving yards", prob=0.66, price=-115),
                  leg("wr2", "under", market="receptions", prob=0.62, price=-110)]
        lines = board.moneyline_legs(slate())
        pairs = board.ticket_candidates(unders, 2, lines)
        self.assertEqual({tuple(t["leg_ids"]) for t in pairs},
                         {("AAA@BBB|moneyline|BBB", "wr1|receiving yards|under"), ("AAA@BBB|moneyline|BBB", "wr2|receptions|under")})
        ticket = next(t for t in pairs if "wr1|receiving yards|under" in t["leg_ids"])
        self.assertEqual(ticket["anchor"], "AAA@BBB|moneyline|BBB")
        line = next(l for l in ticket["legs"] if l["moneyline"])
        self.assertEqual((line["player"], line["bet"], line["price"], line["edge"]), ("BBB", "moneyline", -200, 0.0))
        self.assertAlmostEqual(line["model_prob"], 0.64)  # the book's own probability: no edge is claimed
        self.assertAlmostEqual(ticket["model_prob"], round(0.64 * 0.66, 4), places=4)
        self.assertAlmostEqual(ticket["decimal"], 1.5 * (1 + 100 / 115), places=3)
        triple = board.ticket_candidates(unders, 3, lines)
        self.assertEqual(len(triple), 1)
        self.assertEqual(len(triple[0]["legs"]), 3)
        # AAA's moneyline is on the other script, where there are no legs to go with it
        self.assertFalse([t for t in pairs + triple if "AAA@BBB|moneyline|AAA" in t["leg_ids"]])

    def test_a_moneyline_is_priced_at_the_ticket_book_only(self):
        unders = [leg("wr1", "under", market="receiving yards", book="FD"), leg("wr2", "under", market="receptions", book="FD")]
        only_dk = board.moneyline_legs(slate({"BBB": {"DK": (-200, 0.64)}, "AAA": {"DK": (170, 0.36)}}))
        self.assertEqual(board.ticket_candidates(unders, 2, only_dk), [])
        both = board.ticket_candidates(unders, 2, board.moneyline_legs(slate()))
        self.assertEqual({t["book"] for t in both}, {"FD"})
        self.assertEqual({l["price"] for t in both for l in t["legs"] if l["moneyline"]}, {-210})

    def test_a_moneyline_against_a_rooted_team_is_a_rooting_conflict(self):
        lines = {l["team"]: l for l in board.moneyline_legs(slate(), {"AAA"})}
        self.assertTrue(lines["BBB"]["rooting_conflict"])  # BBB winning means AAA losing
        self.assertEqual(lines["BBB"]["tags"], ["rooting conflict"])
        self.assertFalse(lines["AAA"]["rooting_conflict"])
        self.assertEqual(lines["BBB"]["correlation_group"], "AAA@BBB: BBB ahead")
        ticket = board.ticket_candidates([leg("wr1", "under", market="receiving yards")], 2, list(lines.values()))[0]
        self.assertTrue(ticket["rooting_conflict"])
        self.assertFalse(any(l["rooting_conflict"] for l in board.moneyline_legs(slate())))

    def test_a_slate_without_moneylines_still_builds_from_prop_anchors(self):
        self.assertEqual(board.moneyline_legs([{"game": "AAA@BBB", "away": "AAA", "home": "BBB"}]), [])
        legs = [leg("back", "over", market="rush attempts"), leg("wr", "under", market="receiving yards")]
        self.assertEqual(len(board.ticket_candidates(legs, 2, [])), 1)


class BoostTests(unittest.TestCase):
    def setUp(self):
        # five legs in one script at one book: prices chosen so pairs and triples land in and out of range
        self.legs = [leg("a", price=-160, prob=0.72), leg("b", price=-150, prob=0.70), leg("c", price=-140, prob=0.66),
                     leg("d", price=-130, prob=0.64), leg("e", price=110, prob=0.55)]
        self.tickets = {size: board.ticket_candidates(self.legs, size) for size in (2, 3)}

    def test_each_boost_gets_a_ticket_in_its_price_range(self):
        fifty, hundred = board.allocate_boosts(self.tickets, RULES)
        self.assertEqual((fifty["name"], hundred["name"]), ("50% boost", "100% boost"))
        self.assertEqual(len(fifty["ticket"]["legs"]), 2)
        self.assertEqual(len(hundred["ticket"]["legs"]), 3)
        self.assertTrue(150 <= fifty["ticket"]["price"] <= 250)
        self.assertTrue(300 <= hundred["ticket"]["price"] <= 400)

    def test_the_same_anchor_leg_is_never_on_both_tickets(self):
        fifty, hundred = board.allocate_boosts(self.tickets, RULES)
        self.assertNotIn(hundred["ticket"]["anchor"], fifty["ticket"]["leg_ids"])
        self.assertNotIn(fifty["ticket"]["anchor"], hundred["ticket"]["leg_ids"])

    def test_each_boost_takes_the_most_expected_profit_per_unit_not_the_likeliest_ticket(self):
        def ticket(name: str, price: int, prob: float) -> dict:
            return {"price": price, "decimal": board.american_to_decimal(price), "model_prob": prob, "anchor": f"{name}|anchor",
                    "leg_ids": [f"{name}|anchor", f"{name}|other"], "rooting_conflict": False, "legs": []}
        likeliest, richer = ticket("likeliest", 160, 0.40), ticket("richer", 240, 0.37)  # boosted by 50%: +36% and +70% a unit
        fifty = board.allocate_boosts({2: [likeliest, richer], 3: []}, RULES)[0]
        self.assertEqual(fifty["ticket"]["anchor"], "richer|anchor")
        self.assertAlmostEqual(fifty["ticket"]["boosted_value"], round(0.37 * (1 + 1.5 * 2.4) - 1, 4))
        self.assertEqual(fifty["pick"], "best expected value")

    def test_boosted_price_applies_the_boost_to_the_winnings(self):
        fifty, _ = board.allocate_boosts(self.tickets, RULES)
        ticket = fifty["ticket"]
        self.assertEqual(ticket["boosted_price"], board.decimal_to_american(1 + 1.5 * (ticket["decimal"] - 1)))

    def test_no_ticket_in_range_is_explained(self):
        long_shots = [leg("a", price=200, prob=0.45), leg("b", price=220, prob=0.42), leg("c", price=250, prob=0.40)]
        tickets = {size: board.ticket_candidates(long_shots, size) for size in (2, 3)}
        fifty, hundred = board.allocate_boosts(tickets, RULES)
        self.assertIsNone(fifty["ticket"])
        self.assertIn("No 2-leg same-script ticket is priced +150 to +250", fifty["note"])
        self.assertIn("The nearest is", fifty["note"])
        self.assertIsNone(hundred["ticket"])

    def test_with_the_anchor_rule_a_board_of_unders_gets_no_boost_and_says_why(self):
        unders = [leg(name, "under", market="receiving yards", price=-110, prob=0.6) for name in ("a", "b", "c")]
        tickets = {size: board.ticket_candidates(unders, size) for size in (2, 3)}
        self.assertEqual(tickets, {2: [], 3: []})
        fifty, hundred = board.allocate_boosts(tickets, RULES, require_anchor=True)
        self.assertIsNone(fifty["ticket"])
        self.assertIn("No 2-leg anchored same-script ticket can be built", fifty["note"])
        self.assertIn("A ticket has to start from an anytime TD or a team moneyline (RB rush attempts and rush yards overs are on hold).", fifty["note"])
        with mock.patch.object(model, "HELD", {}):  # as the note read before the overs were held
            fifty = board.allocate_boosts(tickets, RULES, require_anchor=True)[0]
        self.assertIn("A ticket has to start from an RB rush attempts or rush yards over, an anytime TD or a team moneyline.", fifty["note"])
        self.assertIsNone(hundred["ticket"])

    def test_one_moneyline_cannot_anchor_both_boosts(self):
        unders = [leg(name, "under", market="receiving yards", price=-110, prob=0.6) for name in ("a", "b", "c")]
        lines = board.moneyline_legs(slate())
        tickets = {size: board.ticket_candidates(unders, size, lines) for size in (2, 3)}
        self.assertTrue(tickets[2] and tickets[3])
        fifty, hundred = board.allocate_boosts(tickets, RULES, require_anchor=True)
        picked = [boost["ticket"] for boost in (fifty, hundred) if boost["ticket"]]
        self.assertEqual(len(picked), 1)  # every ticket here starts from BBB's moneyline, so only one boost is used
        self.assertTrue(any(l["moneyline"] and l["anchor"] for l in picked[0]["legs"]))

    def test_a_rooting_conflict_pick_comes_with_a_clean_alternative(self):
        legs = [leg("a", price=-160, prob=0.74, conflict=True), leg("b", price=-150, prob=0.72),
                leg("c", price=-140, prob=0.66), leg("d", price=-130, prob=0.64)]
        tickets = {2: board.ticket_candidates(legs, 2), 3: []}
        fifty = board.allocate_boosts(tickets, RULES)[0]
        self.assertTrue(fifty["ticket"]["rooting_conflict"])  # the pick is not removed
        self.assertIsNotNone(fifty["alternative"])
        self.assertFalse(fifty["alternative"]["rooting_conflict"])


class ChangeTests(unittest.TestCase):
    def test_first_run(self):
        changes = board.diff(None, make_board([leg("a")]), [], NOW)
        self.assertIn("First run", changes["headline"])

    def test_added_removed_and_moved(self):
        before = make_board([leg("stays"), leg("moves", line=44.5), leg("fades"), leg("gone")], when=NOW - timedelta(hours=3))
        after = make_board([leg("stays"), leg("moves", line=49.5), leg("new")])
        priced = [{"player_id": "fades", "market_key": "player_rush_yds", "line": 20.5, "edge": 0.021},
                  {"player_id": "moves", "market_key": "player_rush_yds", "line": 49.5, "edge": 0.10}]
        changes = board.diff(before, after, priced, NOW)
        self.assertEqual(len(changes["added"]), 1)
        self.assertIn("Added: new over 20.5 rush yards (DK -150)", changes["added"][0]["text"])
        self.assertEqual(len(changes["line_moved"]), 1)
        self.assertIn("44.5 to 49.5", changes["line_moved"][0]["text"])
        removed = {item["id"]: item["text"] for item in changes["removed"]}
        self.assertIn("the edge fell from 10.0% to 2.1%", removed["fades|rush yards|over"])
        self.assertIn("the books no longer offer it", removed["gone|rush yards|over"])
        self.assertIn("1 added, 2 removed, 1 line moved", changes["headline"])

    def test_a_line_move_that_kills_the_edge_says_so(self):
        before = make_board([leg("x", line=44.5)], when=NOW - timedelta(hours=3))
        changes = board.diff(before, make_board([]), [{"player_id": "x", "market_key": "player_rush_yds", "line": 49.5, "edge": 0.01}], NOW)
        self.assertIn("line moved 44.5 to 49.5", changes["removed"][0]["text"])

    def test_ruled_out_is_the_reason_when_the_injury_gate_drops_a_leg(self):
        before = make_board([leg("hurt")], when=NOW - timedelta(hours=3))
        after = make_board([], gated=[{"id": "hurt|rush yards|over", "player": "hurt", "team": "BBB", "market": "rush yards",
                                       "reason": "hurt is out"}])
        changes = board.diff(before, after, [], NOW)
        self.assertIn("ruled out: hurt is out", changes["removed"][0]["text"])
        self.assertTrue(any("Ruled out: hurt is out" in item["text"] for item in changes["status_changed"]))

    def test_each_change_also_comes_in_pieces_for_the_site(self):
        before = make_board([leg("stays"), leg("moves", line=44.5), leg("cheaper", price=-110), leg("gone"), leg("q")], when=NOW - timedelta(hours=3))
        after = make_board([leg("stays"), leg("moves", line=49.5), leg("cheaper", price=-140, book="FD"), leg("new"),
                            leg("q", status="questionable", tier="B", flags=["questionable (Ankle; practice: limited Fri)"])],
                           gated=[{"id": "hurt|rush yards|over", "player": "hurt", "team": "BBB", "market": "rush yards", "reason": "hurt is out"}])
        after["slate"] = [{"game": "AAA@BBB", "away": "AAA", "home": "BBB"}]
        changes = board.diff(before, after, [], NOW)
        pieces = lambda kind: {key: changes[kind][0][key] for key in ("game", "player", "bet", "old", "new")}  # noqa: E731
        self.assertEqual(pieces("line_moved"), {"game": "AAA@BBB", "player": "moves", "bet": "over 49.5 rush yards", "old": "44.5", "new": "49.5"})
        self.assertEqual(pieces("price_moved"), {"game": "AAA@BBB", "player": "cheaper", "bet": "over 20.5 rush yards", "old": "DK -110", "new": "FD -140"})
        self.assertEqual(pieces("added"), {"game": "AAA@BBB", "player": "new", "bet": "over 20.5 rush yards", "old": None, "new": "DK -150"})
        self.assertEqual(pieces("removed"), {"game": "AAA@BBB", "player": "gone", "bet": "over 20.5 rush yards", "old": "DK -150", "new": None})
        self.assertEqual(changes["removed"][0]["why"], "the books no longer offer it")
        self.assertEqual(pieces("tier_changed"), {"game": "AAA@BBB", "player": "q", "bet": "over 20.5 rush yards", "old": "A", "new": "B"})
        status = {item["id"]: item for item in changes["status_changed"]}
        self.assertEqual((status["q|rush yards|over"]["old"], status["q|rush yards|over"]["new"]), ("active", "questionable"))
        self.assertEqual({key: status[None][key] for key in ("game", "player", "why")}, {"game": "AAA@BBB", "player": "hurt", "why": "hurt is out"})
        for kind in ("added", "removed", "line_moved", "price_moved", "status_changed", "tier_changed"):
            for item in changes[kind]:  # every line has the same keys, and the sentence is still there
                self.assertEqual(sorted(item), ["bet", "game", "id", "new", "old", "player", "text", "why"])
                self.assertTrue(item["text"])
        json.dumps(changes)

    def test_a_dropped_quarterback_touchdown_says_why(self):
        old = {**leg("qb", "yes"), "position": "QB"}
        changes = board.diff(make_board([old], when=NOW - timedelta(hours=3)), make_board([]), [], NOW)
        self.assertIn("quarterback anytime TDs are no longer priced", changes["removed"][0]["text"])
        back = leg("rb", "yes")  # a running back's touchdown that the books took down is still described as that
        changes = board.diff(make_board([back], when=NOW - timedelta(hours=3)), make_board([]), [], NOW)
        self.assertIn("the books no longer offer it", changes["removed"][0]["text"])

    def inactive_boards(self, before_status: str | None = "questionable", listed_before: bool = False):
        """A board before the official inactives (jacobs questionable, two legs) and the board after them."""
        before = make_board([leg("jacobs", market="rush attempts"), leg("jacobs"), leg("other")], when=NOW - timedelta(hours=1))
        before["slate"] = [{"game": "AAA@BBB", "away": "AAA", "home": "BBB",
                            "injuries": [] if before_status is None else [{"player": "jacobs", "team": "BBB", "position": "RB", "status": before_status}]}]
        item = {"game": "AAA@BBB", "team": "BBB", "player": "jacobs", "player_id": "jacobs", "position": "RB", "was": "questionable"}
        if listed_before:
            before["inactives"] = [item]
        reason = "jacobs is on the official inactives list"
        after = make_board([leg("other")], gated=[{"id": f"jacobs|{market}|over", "player": "jacobs", "team": "BBB", "market": market,
                                                   "reason": reason} for market in ("rush attempts", "rush yards")])
        after["slate"] = [{"game": "AAA@BBB", "away": "AAA", "home": "BBB",
                           "injuries": [{"player": "jacobs", "team": "BBB", "position": "RB", "status": "out", "designation": "Inactive"}]}]
        after["inactives"] = [item]
        return before, after

    def test_a_player_on_the_official_inactives_gets_a_line_of_his_own(self):
        before, after = self.inactive_boards()
        changes = board.diff(before, after, [], NOW)
        self.assertEqual([item["text"] for item in changes["status_changed"]],
                         ["Inactive: jacobs (BBB RB) is on the official inactives list for AAA@BBB, so he is marked out and his 2 legs are off the board."])
        self.assertEqual({key: changes["status_changed"][0][key] for key in ("game", "player", "old", "new", "why")},
                         {"game": "AAA@BBB", "player": "jacobs", "old": "questionable", "new": "out", "why": "on the official inactives list"})
        removed = [item["text"] for item in changes["removed"]]
        self.assertEqual(len(removed), 2)
        self.assertTrue(all("ruled out: jacobs is on the official inactives list" in text for text in removed))
        self.assertIn("2 removed, 1 status changed", changes["headline"])  # no second "Ruled out" line for the same news
        made = {**after, "window_hours": 60.0, "calibration": "on", "summary": board.summarise(after["legs"]),
                "slate": [{**after["slate"][0], "kickoff_arizona": "Sun Nov 29 11:00 AM MST", "home_spread": -3.0, "total": 44.0, "blowout": False}],
                "sgps": {"two_leg": [], "three_leg": []}, "boosts": [], "anchor_rule": True,
                "credits": {"this_run": 7, "used": 7, "remaining": 19993}, "notes": []}
        text = board.render_text(made, changes)  # board.txt says it too
        self.assertIn("Inactive: jacobs (BBB RB) is on the official inactives list for AAA@BBB, so he is marked out",
                      " ".join(text.split()))

    def test_one_leg_or_none(self):
        before, after = self.inactive_boards()
        before["legs"] = [leg("jacobs"), leg("other")]
        self.assertTrue(board.diff(before, after, [], NOW)["status_changed"][0]["text"].endswith("so he is marked out and his 1 leg is off the board."))
        before["legs"] = [leg("other")]
        self.assertTrue(board.diff(before, after, [], NOW)["status_changed"][0]["text"].endswith("for AAA@BBB, so he is marked out."))

    def test_no_inactive_line_when_the_list_changes_nothing(self):
        for already in ("out", "inactive"):  # out on the previous board already
            with self.subTest(already=already):
                before, after = self.inactive_boards(before_status=already)
                self.assertFalse([item for item in board.diff(before, after, [], NOW)["status_changed"] if item["text"].startswith("Inactive:")])
        before, after = self.inactive_boards(listed_before=True)  # on the previous board's list: said once, not every run
        self.assertFalse([item for item in board.diff(before, after, [], NOW)["status_changed"] if item["text"].startswith("Inactive:")])
        before, after = self.inactive_boards(before_status=None)  # not listed at all before means he was active
        self.assertEqual(board.diff(before, after, [], NOW)["status_changed"][0]["old"], "active")

    def test_a_board_from_before_the_card_details_falls_back_to_this_runs_status(self):
        before, after = self.inactive_boards()
        del before["slate"][0]["injuries"]
        self.assertEqual(board.diff(before, after, [], NOW)["status_changed"][0]["old"], "questionable")  # from "was"
        after["inactives"][0]["was"] = "out"
        self.assertFalse([item for item in board.diff(before, after, [], NOW)["status_changed"] if item["text"].startswith("Inactive:")])

    def test_an_inactive_starting_qb_still_gets_the_ruled_out_line_for_his_offense(self):
        before, after = self.inactive_boards(before_status=None)
        reason = "starting QB qb is on the official inactives list"
        after["gated"] = [{"id": "other|rush yards|over", "player": "other", "team": "BBB", "market": "rush yards", "reason": reason}]
        after["inactives"] = [{"game": "AAA@BBB", "team": "BBB", "player": "qb", "player_id": "qb", "position": "QB", "was": "active"}]
        after["legs"] = []
        texts = [item["text"] for item in board.diff(before, after, [], NOW)["status_changed"]]
        self.assertEqual(texts, ["Inactive: qb (BBB QB) is on the official inactives list for AAA@BBB, so he is marked out.",
                                 f"Ruled out: {reason}. Legs that depend on it are off the board."])

    Q_FLAG = "questionable (Finger; practice: limited Wed)"

    def cleared_boards(self, gated_before: bool = False):
        """jacobs questionable on the board before the official list (two legs, B tier for the flag, or dropped by the
        no-practice gate) and cleared by it after."""
        before_legs = [] if gated_before else [leg("jacobs", market="rush attempts", tier="B", status="questionable", flags=[self.Q_FLAG]),
                                               leg("jacobs", tier="B", status="questionable", flags=[self.Q_FLAG])]
        gated = [{"id": f"jacobs|{market}|over", "player": "jacobs", "team": "BBB", "market": market,
                  "reason": "jacobs is questionable and has not practised this week"} for market in ("rush attempts", "rush yards")]
        before = make_board(before_legs + [leg("other")], gated=gated if gated_before else [], when=NOW - timedelta(hours=1))
        before["slate"] = [{"game": "AAA@BBB", "away": "AAA", "home": "BBB",
                            "injuries": [{"player": "jacobs", "team": "BBB", "position": "RB", "status": "questionable"}]}]
        after = make_board([{**leg("jacobs", market="rush attempts"), "tags": ["active, was questionable"]},
                            {**leg("jacobs"), "tags": ["active, was questionable"]}, leg("other")])
        after["slate"] = [{"game": "AAA@BBB", "away": "AAA", "home": "BBB",
                           "injuries": [{"player": "jacobs", "team": "BBB", "position": "RB", "status": "active"}]}]
        return before, after

    def test_a_cleared_player_gets_one_active_line_and_his_tier_changes_say_why(self):
        before, after = self.cleared_boards()
        changes = board.diff(before, after, [], NOW)
        self.assertEqual([item["text"] for item in changes["status_changed"]], [
            'Active: jacobs (BBB RB) is not on the official inactives list for AAA@BBB, so he plays: the questionable flag is '
            'replaced by the note "active, was questionable".'])  # one line, not "Status changed" once per leg
        self.assertEqual({key: changes["status_changed"][0][key] for key in ("game", "player", "old", "new", "why")},
                         {"game": "AAA@BBB", "player": "jacobs", "old": "questionable", "new": "active", "why": "not on the official inactives list"})
        tiers = [item["text"] for item in changes["tier_changed"]]
        self.assertEqual(len(tiers), 2)
        self.assertTrue(all(f"went from B to A (flag cleared: {self.Q_FLAG})" in text for text in tiers))

    def test_legs_back_after_the_no_practice_gate_say_why(self):
        before, after = self.cleared_boards(gated_before=True)
        changes = board.diff(before, after, [], NOW)
        self.assertEqual({item["id"]: item["why"] for item in changes["added"]},
                         {"jacobs|rush attempts|over": "he is not on the official inactives list, so he is active",
                          "jacobs|rush yards|over": "he is not on the official inactives list, so he is active"})
        self.assertTrue(changes["status_changed"][0]["text"].endswith('"active, was questionable", and 2 legs are back on the board.'))

    def test_no_active_line_when_he_was_cleared_already(self):
        before, after = self.cleared_boards()
        before["slate"][0]["injuries"][0]["status"] = "active"
        for old in before["legs"]:
            old.update(status="active", flags=[], tier="A", tags=["active, was questionable"])
        self.assertEqual(board.diff(before, after, [], NOW)["status_changed"], [])

    def test_a_status_change_is_said_once_per_player(self):
        before = make_board([leg("q", market="rush attempts"), leg("q")], when=NOW - timedelta(hours=3))
        flag = ["questionable (Ankle; practice: limited Fri)"]
        after = make_board([leg("q", market="rush attempts", status="questionable", tier="B", flags=flag),
                            leg("q", status="questionable", tier="B", flags=flag)])
        changes = board.diff(before, after, [], NOW)
        self.assertEqual([item["text"] for item in changes["status_changed"]], ["Status changed: q was active, now questionable."])
        self.assertTrue(all("(new flag: questionable (Ankle" in item["text"] for item in changes["tier_changed"]))

    def test_status_and_tier_changes_are_reported(self):
        before = make_board([leg("q")], when=NOW - timedelta(hours=3))
        after = make_board([leg("q", status="questionable", tier="B", flags=["questionable (Ankle; practice: limited Fri)"])])
        changes = board.diff(before, after, [], NOW)
        self.assertIn("was active, now questionable", changes["status_changed"][0]["text"])
        self.assertIn("went from A to B", changes["tier_changed"][0]["text"])

    def test_a_price_move_needs_fifteen_cents(self):
        before = make_board([leg("a", price=-110), leg("b", price=-110)], when=NOW - timedelta(hours=3))
        after = make_board([leg("a", price=-120), leg("b", price=-130)])
        changes = board.diff(before, after, [], NOW)
        self.assertEqual([item["id"] for item in changes["price_moved"]], ["b|rush yards|over"])

    def test_legs_from_games_that_kicked_off_are_not_called_removed(self):
        old = leg("played")
        old["kickoff_utc"] = (NOW - timedelta(hours=1)).isoformat(timespec="minutes")
        changes = board.diff(make_board([old], when=NOW - timedelta(hours=5)), make_board([]), [], NOW)
        self.assertEqual(changes["removed"], [])
        self.assertEqual(changes["kicked_off"], 1)


class NextRunsTests(unittest.TestCase):
    """The Re-run tab lists the runs to expect. The jobs are set here, so config.json can change freely."""

    JOBS = {"outside_schedule": {"board_runs": ["06:37", "15:37", "21:07"], "board_hours": 60, "check_minutes": [0, 15, 30, 45]}}
    EVENTS = {"data": [
        {"id": "a", "away_team": "Green Bay Packers", "home_team": "Los Angeles Rams", "commence_time": "2026-11-26T01:00:00Z"},
        {"id": "b", "away_team": "Chicago Bears", "home_team": "Detroit Lions", "commence_time": "2026-11-26T18:00:00Z"},
        {"id": "c", "away_team": "Philadelphia Eagles", "home_team": "Dallas Cowboys", "commence_time": "2026-11-26T21:30:00Z"},
        {"id": "d", "away_team": "Kansas City Chiefs", "home_team": "Buffalo Bills", "commence_time": "2026-11-27T01:20:00Z"}]}

    def next_runs(self, now: datetime, events: dict | None) -> list[tuple[str, str]]:
        folder = Path(tempfile.mkdtemp())
        if events is not None:
            (folder / "events.json").write_text(json.dumps(events), encoding="utf-8")
        with mock.patch.object(board.fetch_odds, "EVENTS_FILE", folder / "events.json"), \
                mock.patch.object(common, "load_config", return_value=self.JOBS):
            return [(run["arizona"], run["why"]) for run in board.next_runs(now)]

    def test_daily_runs_and_the_runs_after_inactives_come_in_time_order(self):
        four_pm = datetime(2026, 11, 25, 23, 0, tzinfo=timezone.utc)  # Wednesday 4:00 PM in Arizona
        self.assertEqual(self.next_runs(four_pm, self.EVENTS), [
            ("Wed Nov 25 4:45 PM MST", "after inactives for GB@LA"),
            ("Wed Nov 25 9:07 PM MST", "daily run"),
            ("Thu Nov 26 6:37 AM MST", "daily run"),
            ("Thu Nov 26 9:45 AM MST", "after inactives for CHI@DET"),
            ("Thu Nov 26 1:15 PM MST", "after inactives for PHI@DAL")])

    def test_without_cached_games_only_the_daily_runs_are_known(self):
        four_pm = datetime(2026, 11, 25, 23, 0, tzinfo=timezone.utc)
        runs = self.next_runs(four_pm, None)
        self.assertEqual(runs[:2], [("Wed Nov 25 9:07 PM MST", "daily run"), ("Thu Nov 26 6:37 AM MST", "daily run")])
        self.assertEqual({why for _, why in runs}, {"daily run"})

    def test_games_with_one_kickoff_time_share_a_line(self):
        twins = {"data": [dict(self.EVENTS["data"][1]), {**self.EVENTS["data"][2], "commence_time": "2026-11-26T18:00:00Z"}]}
        runs = self.next_runs(datetime(2026, 11, 26, 14, 0, tzinfo=timezone.utc), twins)  # Thursday 7:00 AM in Arizona
        self.assertEqual(runs[0], ("Thu Nov 26 9:45 AM MST", "after inactives for CHI@DET, PHI@DAL"))

    def test_the_site_is_told_what_the_jobs_are(self):
        with mock.patch.object(common, "load_config", return_value=self.JOBS):
            self.assertEqual(board.schedule_summary(), {"board_runs": ["6:37 AM", "3:37 PM", "9:07 PM"], "board_hours": "60",
                                                        "check_minutes": [0, 15, 30, 45]})


SCHEDULE = pd.DataFrame([
    # game_id, season, type, away, home, away score, home score, stadium, roof, temp, wind
    ("2026_01_AAA_BBB", 2026, "REG", "AAA", "BBB", 20.0, 27.0, "Bee Field", "outdoors", 61.0, 9.0),
    ("2026_02_BBB_CCC", 2026, "REG", "BBB", "CCC", 17.0, 17.0, "Sea Dome", "dome", None, None),
    ("2026_03_CCC_AAA", 2026, "REG", "CCC", "AAA", 10.0, 3.0, "Ay Park", "", None, None),
    ("2026_13_AAA_BBB", 2026, "REG", "AAA", "BBB", None, None, "Bee Field", "outdoors", None, None),  # not played yet
    ("2026_19_AAA_BBB", 2026, "WC", "AAA", "BBB", 30.0, 0.0, "Bee Field", "outdoors", None, None),  # a playoff game
    ("2025_01_AAA_BBB", 2025, "REG", "AAA", "BBB", 40.0, 0.0, "Bee Field", "outdoors", None, None),  # last season
], columns=["game_id", "season", "game_type", "away_team", "home_team", "away_score", "home_score", "stadium", "roof", "temp", "wind"])

STATUS = {"players": [
    {"name": "Hurt Back", "team": "BBB", "position": "RB", "status": "questionable", "designation": "Questionable", "injury": "Ankle"},
    {"name": "Gone Receiver", "team": "BBB", "position": "WR", "status": "out", "designation": "Injured Reserve", "injury": None},
    {"name": "Away End", "team": "AAA", "position": "TE", "status": "out", "designation": "Out", "injury": "Knee"},
    {"name": "Doubtful Passer", "team": "AAA", "position": "QB", "status": "doubtful", "designation": "Doubtful", "injury": "Thumb"},
    {"name": "Big Tackle", "team": "AAA", "position": "OT", "status": "out", "designation": "Out", "injury": "Back"},  # not a skill position
    {"name": "Other Game", "team": "CCC", "position": "WR", "status": "out", "designation": "Out", "injury": "Toe"},  # not in this game
    {"name": "Fine Now", "team": "AAA", "position": "WR", "status": "active", "designation": None, "injury": None},
]}


class CardDetailTests(unittest.TestCase):
    """The site's game cards show each team's record, the stadium and roof, and who is hurt. board.py adds
    those to the slate. They are decoration, so nothing here may ever stop a board."""

    def game(self) -> dict:
        return {"game": "AAA@BBB", "game_id": "2026_13_AAA_BBB", "away": "AAA", "home": "BBB"}

    def test_records_come_from_finished_regular_season_games(self):
        this_season = SCHEDULE[SCHEDULE["season"] == 2026]
        self.assertEqual(board.team_records(this_season), {"AAA": "0-2", "BBB": "1-0-1", "CCC": "1-0-1"})
        self.assertEqual(board.team_records(this_season.iloc[0:0]), {})

    def test_a_card_gets_records_venue_and_injuries(self):
        game = self.game()
        with mock.patch.object(board.nfl, "load", return_value=SCHEDULE):
            board.add_card_details([game], STATUS, 2026)
        self.assertEqual((game["away_record"], game["home_record"]), ("0-2", "1-0-1"))
        self.assertEqual((game["stadium"], game["roof"], game["temp"], game["wind"]), ("Bee Field", "outdoors", None, None))
        self.assertEqual([(entry["player"], entry["status"]) for entry in game["injuries"]],
                         [("Away End", "out"), ("Gone Receiver", "out"), ("Doubtful Passer", "doubtful"), ("Hurt Back", "questionable")])
        self.assertEqual(game["injuries"][1], {"player": "Gone Receiver", "team": "BBB", "position": "WR", "status": "out",
                                               "designation": "Injured Reserve", "injury": None})
        json.dumps(game)  # nothing from pandas is left in it

    def test_a_player_the_official_list_cleared_is_listed_last_as_active(self):
        cleared = {"name": "Cleared Back", "team": "BBB", "position": "RB", "status": "active", "cleared_by_inactives": True,
                   "designation": "Questionable", "injury": "Ankle"}
        found = board.game_injuries(self.game(), {"players": STATUS["players"] + [cleared]})
        self.assertEqual(found[-1], {"player": "Cleared Back", "team": "BBB", "position": "RB", "status": "active",
                                     "designation": "Questionable", "injury": "Ankle"})
        self.assertEqual([entry["player"] for entry in found if entry["status"] == "active"], ["Cleared Back"])  # plain actives stay out

    def test_weather_is_kept_when_the_schedule_has_it_and_a_blank_roof_is_nothing(self):
        played = {"game": "AAA@BBB", "game_id": "2026_01_AAA_BBB", "away": "AAA", "home": "BBB"}
        blank = {"game": "CCC@AAA", "game_id": "2026_03_CCC_AAA", "away": "CCC", "home": "AAA"}
        with mock.patch.object(board.nfl, "load", return_value=SCHEDULE):
            board.add_card_details([played, blank], None, 2026)
        self.assertEqual((played["temp"], played["wind"]), (61, 9))
        self.assertEqual((blank["stadium"], blank["roof"]), ("Ay Park", None))
        self.assertEqual(blank["injuries"], [])  # no status file: an empty strip

    def test_missing_data_leaves_blanks_and_never_raises(self):
        unknown = {"game": "XXX@YYY", "game_id": None, "away": "XXX", "home": "YYY"}
        with mock.patch.object(board.nfl, "load", return_value=SCHEDULE):
            board.add_card_details([unknown], STATUS, 2026)
        self.assertEqual({key: unknown[key] for key in ("away_record", "home_record", "stadium", "roof", "temp", "wind", "injuries")},
                         {"away_record": None, "home_record": None, "stadium": None, "roof": None, "temp": None, "wind": None, "injuries": []})
        bare = SCHEDULE[["game_id", "season", "away_team", "home_team", "away_score", "home_score"]]  # the venue columns are gone
        game = self.game()
        with mock.patch.object(board.nfl, "load", return_value=bare):
            board.add_card_details([game], STATUS, 2026)
        self.assertEqual((game["stadium"], game["roof"], game["temp"]), (None, None, None))
        self.assertEqual(game["home_record"], "1-1-1")  # with no game type column every finished game counts, the playoff loss too
        game = self.game()
        with mock.patch.object(board.nfl, "load", side_effect=FileNotFoundError("no nflverse data")):
            board.add_card_details([game], STATUS, 2026)
        self.assertEqual((game["away_record"], game["stadium"]), (None, None))
        self.assertEqual(len(game["injuries"]), 4)  # the status file is still used

    def test_each_game_gets_its_own_best_tickets(self):
        def ticket(game: str, value: float, name: str, group: str | None = None) -> dict:
            return {"game": game, "value": value, "group": group or f"{game}: script", "leg_ids": [name, name + "2"]}

        tickets = {2: [ticket("AAA@BBB", 0.30, "a"), ticket("AAA@BBB", 0.20, "b"), ticket("AAA@BBB", 0.10, "c"), ticket("CCC@DDD", 0.05, "d")],
                   3: [ticket("CCC@DDD", 0.40, "e")]}
        slate_games = [{"game": "AAA@BBB"}, {"game": "CCC@DDD"}, {"game": "EEE@FFF"}]
        mine = board.game_tickets(tickets, slate_games)
        self.assertEqual(sorted(mine), ["AAA@BBB", "CCC@DDD", "EEE@FFF"])
        self.assertEqual([t["value"] for t in mine["AAA@BBB"]["two_leg"]], [0.30, 0.20])  # the best two, best first
        self.assertEqual(mine["AAA@BBB"]["three_leg"], [])
        self.assertEqual([t["value"] for t in mine["CCC@DDD"]["three_leg"]], [0.40])
        self.assertEqual(mine["EEE@FFF"], {"two_leg": [], "three_leg": []})


class OfficialInactivesTests(unittest.TestCase):
    STATUS = {
        "players": [
            {"name": "Josh Jacobs", "team": "GB", "position": "RB", "status": "out", "official_inactive": True, "was": "questionable",
             "gsis_id": "00-0035700"},
            {"name": "Tyrod Taylor", "team": "GB", "position": "QB", "status": "out", "official_inactive": True, "gsis_id": None},
            {"name": "Mekhi Becton", "team": "GB", "position": "OT", "status": "out", "official_inactive": True, "was": "active"},
            {"name": "Elsewhere", "team": "KC", "position": "WR", "status": "out", "official_inactive": True, "was": "active"},
            {"name": "Hurt Back", "team": "LA", "position": "RB", "status": "out", "designation": "Out"},
        ],
        "games": [
            {"away": "GB", "home": "LA", "inactives": {"GB": {"stage": "due", "list": "game day", "trusted": False, "used": False},
                                                       "LA": {"stage": "due", "list": "not published", "trusted": False, "used": False}}},
            {"away": "KC", "home": "BUF", "inactives": {"KC": {"stage": "due", "list": "empty", "trusted": False}}},
            {"away": "NO", "home": "CIN", "inactives": {"NO": {"stage": "working", "list": "not published", "trusted": False}}},
        ],
    }
    SLATE = [{"game": "GB@LA", "away": "GB", "home": "LA"}, {"game": "NO@CIN", "away": "NO", "home": "CIN"}]

    def test_the_board_lists_the_skill_players_on_the_official_list_for_its_games(self):
        self.assertEqual(board.official_inactives(self.STATUS, self.SLATE), [
            {"game": "GB@LA", "team": "GB", "player": "Josh Jacobs", "player_id": "00-0035700", "position": "RB", "was": "questionable"},
            {"game": "GB@LA", "team": "GB", "player": "Tyrod Taylor", "player_id": None, "position": "QB", "was": "active"}])
        self.assertEqual(board.official_inactives(None, self.SLATE), [])

    def test_while_no_source_is_trusted_one_note_says_the_lists_are_not_used(self):
        self.assertEqual(board.inactives_notes(self.STATUS, self.SLATE), [
            "Inactives for GB@LA are not used: no source of the official list is trusted yet (ESPN's game-day roster named "
            "players who then played), so nobody is marked out from a list and questionable players keep their flag."])
        self.assertEqual(board.inactives_notes(None, self.SLATE), [])
        self.assertEqual(board.inactives_notes({"games": [{"away": "GB", "home": "LA"}]}, self.SLATE), [])  # older status files

    def test_a_trusted_list_that_could_not_be_read_or_failed_the_checks_gets_its_own_note(self):
        status = json.loads(json.dumps(self.STATUS))
        status["games"][0]["inactives"]["GB"].update(trusted=True, checks=["11 players (1 QB), more than 8 plus the emergency third QB"])
        status["games"][0]["inactives"]["LA"].update(trusted=True)
        self.assertEqual(board.inactives_notes(status, self.SLATE), [
            "GB@LA: GB's inactives list was not used because it failed the checks (11 players (1 QB), more than 8 plus the "
            "emergency third QB), so nobody on it is marked out on this board.",
            "GB@LA: LA's official inactives were due but could not be read (not published), so nobody on them is marked out on this board."])
        status["games"][0]["inactives"]["GB"].update(used=True, checks=[])
        status["games"][0]["inactives"]["LA"].update(list="game day", used=True)
        self.assertEqual(board.inactives_notes(status, self.SLATE), [])  # used lists need no note


class VolumeLogTests(unittest.TestCase):
    """The private volume log: every run's rush attempts and receptions lines, written when new or moved."""

    LINES = [
        {"game_id": "2026_12_LV_CLE", "game": "LV@CLE", "kickoff_utc": "2026-11-30T01:20+00:00", "player": "Quinshon Judkins",
         "player_id": "00-0040784", "team": "CLE", "position": "RB", "market_key": "player_rush_attempts", "book": "DK",
         "line": 16.5, "over": 102.0, "under": -131.0},
        {"game_id": "2026_12_LV_CLE", "game": "LV@CLE", "kickoff_utc": "2026-11-30T01:20+00:00", "player": "Quinshon Judkins",
         "player_id": "00-0040784", "team": "CLE", "position": "RB", "market_key": "player_receptions", "book": "DK",
         "line": 1.5, "over": 128.0, "under": -160.0},
        {"game_id": "2026_12_LV_CLE", "game": "LV@CLE", "kickoff_utc": "2026-11-30T01:20+00:00", "player": "Quinshon Judkins",
         "player_id": "00-0040784", "team": "CLE", "position": "RB", "market_key": "player_receptions", "book": "FD",
         "line": 1.5, "over": 120.0, "under": None},
    ]
    RUN = {"generated_utc": "2026-11-29T22:37:04+00:00", "generated_arizona": "Sun Nov 29 3:37 PM MST"}
    LATER = {"generated_utc": "2026-11-30T00:01:02+00:00", "generated_arizona": "Sun Nov 29 5:01 PM MST"}

    def test_each_run_writes_only_the_lines_that_are_new_or_have_moved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "volume_log.csv"
            self.assertEqual(board.append_volume_log(path, board.volume_rows(self.RUN, self.LINES)), 3)
            self.assertEqual(board.append_volume_log(path, board.volume_rows(self.LATER, self.LINES)), 0)  # nothing moved
            moved = [dict(line) for line in self.LINES]
            moved[0]["under"] = -140.0
            self.assertEqual(board.append_volume_log(path, board.volume_rows(self.LATER, moved)), 1)
            rows = pd.read_csv(path, dtype=str, keep_default_na=False)
            self.assertEqual(list(rows.columns), board.VOLUME_LOG_FIELDS)
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows.iloc[-1][["run_arizona", "market_key", "line", "over", "under"]].tolist(),
                             ["Sun Nov 29 5:01 PM MST", "player_rush_attempts", "16.5", "102", "-140"])
            self.assertEqual(rows.iloc[2]["under"], "")  # a side the book did not post stays empty
            self.assertEqual(board.append_volume_log(path, board.volume_rows(self.LATER, moved)), 0)  # read back, it compares equal


class TdLogTests(unittest.TestCase):
    """The private TD log: every run's anytime TD prices, written when a price is new or has moved, or the model's
    chance has moved a whole point."""

    BASE = {"game_id": "2026_12_GB_LA", "game": "GB@LA", "kickoff_utc": "2026-11-26T01:00+00:00", "player": "Blake Corum",
            "player_id": "00-0039738", "team": "LA", "position": "RB", "own_prob": 0.4159, "model_prob": 0.4003, "snap_share": 0.425}
    LINES = [{**BASE, "book": "DK", "price": 145, "fair_prob": 0.3383}, {**BASE, "book": "FD", "price": 130, "fair_prob": 0.3687}]
    RUN = {"generated_utc": "2026-11-25T13:37:04+00:00", "generated_arizona": "Wed Nov 25 6:37 AM MST"}
    LATER = {"generated_utc": "2026-11-25T22:37:02+00:00", "generated_arizona": "Wed Nov 25 3:37 PM MST"}

    def test_each_run_writes_only_what_is_new_or_has_moved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "td_log.csv"
            self.assertEqual(board.append_td_log(path, board.td_rows(self.RUN, self.LINES)), 2)
            self.assertEqual(board.append_td_log(path, board.td_rows(self.LATER, self.LINES)), 0)  # nothing moved
            drift = [{**line, "model_prob": 0.4040, "fair_prob": line["fair_prob"] + 0.002} for line in self.LINES]
            self.assertEqual(board.append_td_log(path, board.td_rows(self.LATER, drift)), 0)  # under a point: not worth a row
            moved = [dict(self.LINES[0]), {**self.LINES[1], "price": 120, "fair_prob": 0.3801}]
            self.assertEqual(board.append_td_log(path, board.td_rows(self.LATER, moved)), 1)  # FanDuel's price moved
            rethought = [{**line, "model_prob": 0.4212} for line in moved]
            self.assertEqual(board.append_td_log(path, board.td_rows(self.LATER, rethought)), 2)  # the model moved two points
            self.assertEqual(board.append_td_log(path, board.td_rows(self.LATER, rethought)), 0)  # read back, it compares equal
            rows = pd.read_csv(path, dtype=str, keep_default_na=False)
            self.assertEqual(list(rows.columns), board.TD_LOG_FIELDS)
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows.iloc[2][["run_arizona", "book", "price", "fair_prob", "own_prob", "model_prob", "snap_share"]].tolist(),
                             ["Wed Nov 25 3:37 PM MST", "FD", "120", "0.3801", "0.4159", "0.4003", "0.425"])

    def test_a_player_with_no_snap_counts_yet_is_still_logged(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "td_log.csv"
            self.assertEqual(board.append_td_log(path, board.td_rows(self.RUN, [{**self.LINES[0], "snap_share": None}])), 1)
            self.assertEqual(pd.read_csv(path, dtype=str, keep_default_na=False).iloc[0]["snap_share"], "")


class ShadowLogTests(unittest.TestCase):
    """The shadow run's receiving yards legs (model.shadow_legs()): logged for the grader, never shown on the board."""

    GAME = {"game": "AAA@BBB", "game_id": "2026_13_AAA_BBB", "away": "AAA", "home": "BBB", "kickoff_utc": KICK, "home_spread": -3.0,
            "total": 44.0, "favorite": "BBB", "blowout": False, "moneylines": {}, "implied_points": {"AAA": 20.5, "BBB": 23.5}}

    @staticmethod
    def shadow(legs: list[dict] | None, error: str | None = None) -> dict:
        return {"switch": "passing_fix", "legs": legs, "error": error}

    @staticmethod
    def legs() -> list[dict]:
        here = leg("Shadow Only", "under", price=-114, prob=0.61, market="receiving yards", line=47.5, tier="B",
                   flags=["no status data for BBB", "books differ: DK 45.5, FD 47.5"])
        elsewhere = {**leg("Far Away", "over", market="receiving yards", line=63.5), "game": "CCC@DDD", "game_id": "2026_13_CCC_DDD"}
        return [{**here, "opponent": "AAA", "position": "WR"}, elsewhere]

    def test_the_shadow_legs_for_the_boards_games_are_logged_under_the_boards_own_run(self):
        made = make_board([leg("back")])
        rows = board.shadow_rows(made, self.shadow(self.legs()))
        self.assertEqual([row["player"] for row in rows], ["Shadow Only"])  # a game outside this board's window waits for its own run
        row = rows[0]
        self.assertEqual(board.SHADOW_LOG_FIELDS, board.LOG_FIELDS + ["switch"])
        self.assertEqual(set(row), set(board.SHADOW_LOG_FIELDS))
        self.assertEqual((row["run_utc"], row["run_arizona"], row["switch"]), (made["generated_utc"], "test time", "passing_fix"))
        self.assertEqual((row["game_id"], row["market"], row["side"], row["line"], row["book"], row["price"], row["tier"], row["position"]),
                         ("2026_13_AAA_BBB", "receiving yards", "under", 47.5, "DK", -114, "B", "WR"))
        self.assertEqual(row["flags"], "no status data for BBB; books differ: DK 45.5, FD 47.5")
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "shadow_log.csv"
            self.assertEqual(board.append_rows(log, board.SHADOW_LOG_FIELDS, rows), 1)
            self.assertEqual(board.append_rows(log, board.SHADOW_LOG_FIELDS, rows), 1)  # a row every run, like the picks log
            logged = pd.read_csv(log, dtype={"player_id": str})
        self.assertEqual(list(logged.columns), board.SHADOW_LOG_FIELDS)
        self.assertEqual((len(logged), logged["switch"].tolist()), (2, ["passing_fix", "passing_fix"]))

    def test_no_shadow_run_or_one_that_failed_logs_nothing(self):
        made = make_board([leg("back")])
        self.assertEqual(board.shadow_rows(made, None), [])
        self.assertEqual(board.shadow_rows(made, self.shadow(None, "KeyError: 'x'")), [])
        self.assertEqual(board.shadow_rows(made, self.shadow([])), [])

    def test_the_slate_log_says_which_runs_priced_the_shadow(self):
        made = {**make_board([]), "slate": [dict(self.GAME)], "recalibration": ""}
        mark = lambda shadow: [row["shadow"] for row in board.slate_rows(made, shadow)]  # noqa: E731
        self.assertEqual(board.SLATE_LOG_FIELDS[-1], "shadow")
        self.assertEqual(set(board.slate_rows(made)[0]), set(board.SLATE_LOG_FIELDS))
        self.assertEqual(mark(self.shadow(self.legs())), ["passing_fix"])
        self.assertEqual(mark(self.shadow([])), ["passing_fix"])  # priced both ways, even though the shadow listed no leg
        self.assertEqual(mark(self.shadow(None, "KeyError: 'x'")), [""])  # it failed, so this run cannot be compared
        self.assertEqual(mark(None), [""])
        self.assertEqual([row["shadow"] for row in board.slate_rows(made)], [""])

    def test_an_older_log_gets_the_new_column_and_keeps_every_row(self):
        old_row = "2026-12-06T13:37:04+00:00,Sun Dec 6 6:37 AM MST,2026_13_AAA_BBB,AAA@BBB,AAA,BBB,2026-12-06T18:00+00:00,-3.0,44.0,BBB,"
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "slate_log.csv"
            log.write_text(",".join(board.SLATE_LOG_FIELDS[:-1]) + "\n" + old_row + "\n", encoding="utf-8", newline="\n")
            new = {**{field: "x" for field in board.SLATE_LOG_FIELDS}, "shadow": "passing_fix"}
            self.assertEqual(board.append_rows(log, board.SLATE_LOG_FIELDS, [new]), 1)
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], ",".join(board.SLATE_LOG_FIELDS))
            self.assertEqual(lines[1], old_row + ",")  # the old row as it was, with the new column empty
            self.assertEqual(pd.read_csv(log, dtype=str, keep_default_na=False)["shadow"].tolist(), ["", "passing_fix"])
            text = log.read_text(encoding="utf-8")
            self.assertFalse(board.widen_log(log, board.SLATE_LOG_FIELDS))  # already at full width
            self.assertFalse(board.widen_log(log, ["some", "other", "columns"]))  # not the start of these columns: left alone
            self.assertEqual(log.read_text(encoding="utf-8"), text)
            self.assertFalse(board.widen_log(Path(folder) / "missing.csv", board.SLATE_LOG_FIELDS))

    def test_a_shadow_leg_reaches_its_log_and_never_the_board_or_its_text(self):
        result = {"season": 2026, "games": [dict(self.GAME)], "legs": [leg("back"), leg("other", price=120, prob=0.55)], "skips": [], "gated": [],
                  "notes": [], "priced": [], "shadow": self.shadow(self.legs())}
        with mock.patch.object(board, "utc_now", return_value=NOW), mock.patch.object(board.model, "run", return_value=result), \
                mock.patch.object(board.nfl, "run_info", return_value={"fetched_utc": None, "last_completed_week": 13}), \
                mock.patch.object(board.fetch_odds, "LAST_PULL_FILE", Path("no such file")), \
                mock.patch.object(board.fetch_status, "load", side_effect=FileNotFoundError), mock.patch.object(board, "add_card_details"):
            made, _ = board.build(36.0)
        text = board.render_text(made, board.diff(None, made, [], NOW))
        written = json.dumps(made)
        self.assertEqual([item["player"] for item in made["legs"]], ["back", "other"])
        for shown in (written, text):
            self.assertNotIn("Shadow Only", shown)
            self.assertNotIn("shadow", shown.lower())
        self.assertEqual([row["player"] for row in board.shadow_rows(made, result["shadow"])], ["Shadow Only"])
        self.assertEqual([row["shadow"] for row in board.slate_rows(made, result["shadow"])], ["passing_fix"])

    def test_the_boards_calibration_line_says_when_the_passing_fix_is_on(self):
        result = {"season": 2026, "games": [dict(self.GAME)], "legs": [], "skips": [], "gated": [], "notes": [], "priced": [], "shadow": None}

        def calibration() -> str:
            with mock.patch.object(board, "utc_now", return_value=NOW), mock.patch.object(board.model, "run", return_value=result), \
                    mock.patch.object(board.nfl, "run_info", return_value={"fetched_utc": None, "last_completed_week": 13}), \
                    mock.patch.object(board.fetch_odds, "LAST_PULL_FILE", Path("no such file")), \
                    mock.patch.object(board.fetch_status, "load", side_effect=FileNotFoundError), mock.patch.object(board, "add_card_details"):
                return board.build(36.0)[0]["calibration"]

        self.assertNotIn("fix", calibration())
        with mock.patch.object(model, "PASSING_FIX", True):
            self.assertIn("passing fix on", calibration())
        with mock.patch.object(model, "VOLUME_FIX", True), mock.patch.object(model, "PASSING_FIX", True):
            self.assertIn("team volume fix on", calibration())  # the full fix already holds the narrow one
            self.assertNotIn("passing fix", calibration())


class TrackingLogTests(unittest.TestCase):
    """The tickets log and the closing log (board.track()): what the grader needs to settle each suggested ticket as
    one bet, and to say where every leg the board ever listed stood at the last pull before kickoff."""

    GAME = ShadowLogTests.GAME
    GAME_ID = "2026_13_AAA_BBB"

    @staticmethod
    def backs() -> list[dict]:
        """Five rush yards overs at 20.5, with ids spelled as model.py spells them (player|market key|side), which is
        what the grader reads a ticket leg's market from."""
        made_up = [leg("a", price=-160, prob=0.72), leg("b", price=-150, prob=0.70), leg("c", price=-140, prob=0.66),
                   leg("d", price=-130, prob=0.64), leg("e", price=110, prob=0.55)]
        return [{**one, "id": f"{one['player_id']}|{one['market_key']}|{one['side']}"} for one in made_up]

    def made(self, legs: list[dict] | None = None, when: datetime = NOW) -> dict:
        """A board with its suggested tickets and boosts, built the way board.build() builds them."""
        legs = self.backs() if legs is None else legs
        tickets = {size: board.ticket_candidates(legs, size, board.moneyline_legs(slate())) for size in (2, 3)}
        return {**make_board(legs, when=when), "slate": [dict(self.GAME)], "recalibration": "",
                "sgps": {"two_leg": board.suggest(tickets[2]), "three_leg": board.suggest(tickets[3])},
                "boosts": board.allocate_boosts(tickets, RULES)}

    @staticmethod
    def listed(made: dict) -> list[tuple[str, int, dict]]:
        return ([(name, place, ticket) for name in ("two_leg", "three_leg") for place, ticket in enumerate(made["sgps"][name], 1)]
                + [("boost", place, boost["ticket"]) for place, boost in enumerate(made["boosts"], 1) if boost["ticket"]])

    @staticmethod
    def quote(line: float | None, over: int, under: int, alts: dict | None = None) -> dict:
        fair = dict(zip(("over", "under"), model.devig_two_way(over, under)))
        return {"line": line, "prices": {"over": over, "under": under}, "implied": fair, "alts": alts or {}}

    # ---- the tickets log

    def test_every_suggested_ticket_is_logged_one_row_a_leg(self):
        made = self.made()
        rows, listed = board.ticket_rows(made), self.listed(made)
        self.assertEqual({name for name, _, _ in listed}, {"two_leg", "three_leg", "boost"})
        self.assertEqual(len(rows), sum(len(ticket["legs"]) for _, _, ticket in listed))
        self.assertTrue(all(set(row) == set(board.TICKETS_LOG_FIELDS) for row in rows))
        for name, place, ticket in listed:
            mine = [row for row in rows if (row["list"], row["place"]) == (name, place)]
            with self.subTest(ticket=(name, place)):
                self.assertEqual([row["leg"] for row in mine], list(range(1, ticket["size"] + 1)))
                self.assertEqual([(row["leg_id"], row["player"], row["team"], row["bet"], row["leg_price"]) for row in mine],
                                 [(one["id"], one["player"], one["team"], one["bet"], one["price"]) for one in ticket["legs"]])
                self.assertEqual({(row["run_utc"], row["run_arizona"], row["game_id"], row["game"], row["kickoff_utc"]) for row in mine},
                                 {(made["generated_utc"], "test time", self.GAME_ID, "AAA@BBB", KICK)})
                self.assertEqual({(row["book"], row["price"], row["model_prob"], row["value"], row["group"]) for row in mine},
                                 {(ticket["book"], ticket["price"], ticket["model_prob"], ticket["value"], ticket["group"])})

    def test_only_a_boost_ticket_carries_a_boost_and_a_boosted_price(self):
        made = self.made()
        rows = board.ticket_rows(made)
        plain = [row for row in rows if row["list"] != "boost"]
        self.assertTrue(plain and all((row["name"], row["boost"], row["boosted_price"]) == ("", None, None) for row in plain))
        for place, boost in enumerate(made["boosts"], 1):
            mine = [row for row in rows if (row["list"], row["place"]) == ("boost", place)]
            self.assertEqual({(row["name"], row["boost"], row["boosted_price"]) for row in mine},
                             {(boost["name"], boost["boost"], boost["ticket"]["boosted_price"])})
        self.assertEqual([boost["name"] for boost in made["boosts"]], ["50% boost", "100% boost"])  # place 1 and place 2

    def test_a_ticket_legs_side_and_line_are_read_back_from_what_the_ticket_says(self):
        terms = lambda leg_id, bet: board.ticket_terms({"id": leg_id, "bet": bet})  # noqa: E731
        self.assertEqual(terms("00-1|player_rush_attempts|under", "under 12.5 rush attempts"), ("under", 12.5))
        self.assertEqual(terms("00-1|player_receptions|over", "over 4 receptions"), ("over", 4.0))  # a whole-number line
        self.assertEqual(terms("00-1|player_rush_yds|over|alt", "over 39.5 rush yards (alt line)"), ("over", 39.5))
        self.assertEqual(terms("00-1|player_anytime_td|yes", "anytime TD"), ("yes", None))
        self.assertEqual(terms("AAA@BBB|moneyline|BBB", "moneyline"), ("win", None))
        with self.assertRaises(ValueError):  # the id and the words disagree: better no row than a ticket graded on the wrong side
            terms("00-1|player_receptions|under", "over 3.5 receptions")
        # a ticket is priced at its own book, whose line can differ from the leg's best book: the ticket's line is logged
        two_books = {**leg("f", price=-150, prob=0.70), "offers": [
            {"book": "DK", "line": 20.5, "price": -150, "model_prob": 0.70, "implied_prob": 0.60, "edge": 0.10},
            {"book": "FD", "line": 22.5, "price": -120, "model_prob": 0.64, "implied_prob": 0.54, "edge": 0.10}]}
        tickets = board.ticket_candidates([two_books, leg("g", price=-140, prob=0.66, book="FD")], 2)
        self.assertEqual([ticket["book"] for ticket in tickets], ["FD"])
        made = {**make_board([]), "slate": [dict(self.GAME)], "sgps": {"two_leg": tickets, "three_leg": []}, "boosts": []}
        self.assertEqual([(row["player"], row["side"], row["line"], row["leg_price"]) for row in board.ticket_rows(made)],
                         [("f", "over", 22.5, -120), ("g", "over", 20.5, -140)])

    def test_the_stand_in_beside_a_rooting_conflict_pick_is_not_logged(self):
        legs = [leg("a", price=-160, prob=0.74, conflict=True), leg("b", price=-150, prob=0.72),
                leg("c", price=-140, prob=0.66), leg("d", price=-130, prob=0.64)]
        boosts = board.allocate_boosts({2: board.ticket_candidates(legs, 2), 3: []}, RULES)
        fifty, hundred = boosts
        self.assertIsNotNone(fifty["alternative"])
        self.assertIsNone(hundred["ticket"])
        made = {**make_board(legs), "slate": [dict(self.GAME)], "sgps": {"two_leg": [], "three_leg": []}, "boosts": boosts}
        rows = board.ticket_rows(made)
        self.assertEqual([(row["list"], row["place"], row["leg_id"]) for row in rows],
                         [("boost", 1, one["id"]) for one in fifty["ticket"]["legs"]])  # the pick; a boost with no ticket logs nothing

    # ---- the closing log

    def picks(self, rows: list[tuple]) -> pd.DataFrame:
        """A picks log: (run, player id, market, side, book, line, price[, game id]) for each row."""
        out = []
        for run, player, market, side, book, line, price, *game in rows:
            out.append({"run_utc": run, "game_id": game[0] if game else self.GAME_ID, "game": "AAA@BBB", "kickoff_utc": KICK,
                        "player": player.title(), "player_id": player, "market": market, "side": side, "book": book, "line": line, "price": price})
        return pd.DataFrame(out)

    def test_every_leg_ever_listed_is_followed_at_the_book_that_first_listed_it(self):
        first, second = "2026-11-29T04:07:00+00:00", "2026-11-29T13:37:00+00:00"
        log = self.picks([
            (first, "back", "rush yards", "over", "DK", 20.5, -150),
            (second, "back", "rush yards", "over", "FD", 20.5, -140),  # he is at FanDuel by now: the first book still decides
            (first, "back", "rush yards", "under", "FD", 22.5, 110),  # the other side is a leg of its own
            (first, "back", "rush yards (alt line)", "over", "DK", 14.5, -200),
            (second, "back", "rush yards (alt line)", "over", "DK", 9.5, -400),  # another alt line later: the first one is followed
            (first, "scorer", "anytime TD", "yes", "DK", None, 180),
            (second, "catcher", "receptions", "under", "DK", 3.5, -110),
            (first, "elsewhere", "receptions", "under", "DK", 3.5, -110, "2026_13_CCC_DDD")])
        quotes = {
            (self.GAME_ID, "back", "player_rush_yds"): {"DK": self.quote(21.5, -135, 105, {14.5: {"price": -240, "implied": 0.6601}}),
                                                        "FD": self.quote(20.5, -150, 120)},
            (self.GAME_ID, "scorer", "player_anytime_td"): {"FD": {"line": None, "prices": {"yes": 170}, "implied": {"yes": 0.3312}, "alts": {}}},
            ("2026_13_CCC_DDD", "elsewhere", "player_receptions"): {"DK": self.quote(3.5, -120, 100)}}
        made = {**make_board([]), "slate": [dict(self.GAME)]}
        rows = board.closing_rows(made, quotes, log)
        self.assertTrue(all(set(row) == set(board.CLOSING_LOG_FIELDS) for row in rows))
        self.assertEqual({(row["run_utc"], row["run_arizona"], row["game_id"], row["game"], row["kickoff_utc"]) for row in rows},
                         {(made["generated_utc"], "test time", self.GAME_ID, "AAA@BBB", KICK)})  # the game outside this board waits for its own run
        found = {(row["player_id"], row["market"], row["side"]): (row["book"], row["line"], row["price"], row["implied_prob"]) for row in rows}
        fair = model.devig_two_way
        self.assertEqual(found, {
            ("back", "rush yards", "over"): ("DK", 21.5, -135, round(fair(-135, 105)[0], 4)),
            ("back", "rush yards", "under"): ("FD", 20.5, 120, round(fair(-150, 120)[1], 4)),
            ("back", "rush yards (alt line)", "over"): ("DK", 14.5, -240, 0.6601),
            ("scorer", "anytime TD", "yes"): ("DK", None, None, None),  # DraftKings has taken his price down
            ("catcher", "receptions", "under"): ("DK", None, None, None)})  # nobody posts him any more
        self.assertEqual(len(rows), 5)

    def test_an_alt_line_that_is_gone_and_an_empty_board_give_no_price_and_no_rows(self):
        log = self.picks([("2026-11-29T04:07:00+00:00", "back", "rush yards (alt line)", "over", "DK", 14.5, -200)])
        quotes = {(self.GAME_ID, "back", "player_rush_yds"): {"DK": self.quote(21.5, -135, 105, {12.5: {"price": -300, "implied": 0.71}})}}
        made = {**make_board([]), "slate": [dict(self.GAME)]}
        self.assertEqual([(row["line"], row["price"]) for row in board.closing_rows(made, quotes, log)], [(None, None)])
        self.assertEqual(board.closing_rows(made, quotes, log.iloc[0:0]), [])
        self.assertEqual(board.closing_rows({**made, "slate": []}, quotes, log), [])
        old = self.picks([("2026-11-29T04:07:00+00:00", "passer", "passing yards", "over", "DK", 220.5, -110)])  # a market no longer priced
        self.assertEqual([(row["market"], row["price"]) for row in board.closing_rows(made, quotes, old)], [("passing yards", None)])

    def test_a_leg_whose_prices_could_not_be_read_gets_no_row_and_the_run_says_so(self):
        run = "2026-11-29T04:07:00+00:00"
        log = self.picks([(run, "back", "rush yards", "over", "DK", 20.5, -150), (run, "catcher", "receptions", "under", "DK", 3.5, -110)])
        quotes = {(self.GAME_ID, "catcher", "player_receptions"): {"DK": self.quote(3.5, -120, 100)}}
        unread = {(self.GAME_ID, "back", "player_rush_yds"): "ValueError: cannot convert float NaN to integer"}
        bare = {**make_board([]), "slate": [dict(self.GAME)]}
        rows = board.closing_rows(bare, quotes, log, unread)
        self.assertEqual([(row["player_id"], row["price"]) for row in rows], [("catcher", 100)])  # no row is not "the book had no price"
        self.assertEqual(len(board.closing_rows(bare, quotes, log)), 2)
        made = self.made()
        with tempfile.TemporaryDirectory() as folder:
            logs, patches = self.files(folder)
            for patch in patches:
                patch.start()
            self.addCleanup(mock.patch.stopall)
            board.append_log(made)
            first = made["legs"][0]
            said = board.track(made, {"quotes": {}, "quotes_unread": {(self.GAME_ID, first["player_id"], first["market_key"]): "ValueError: bad price"}})
            self.assertEqual(len(pd.read_csv(logs["closing_log"])), len(made["legs"]) - 1)
            self.assertEqual(len(said), 3)
            self.assertEqual(said[2], "::warning::The prices of 1 player market could not be read for the closing log this run. "
                                      "The first: ValueError: bad price")
            self.assertEqual(len(board.track(made, {"quotes": {}, "quotes_unread": {}})), 2)

    # ---- both logs, written by a run

    def files(self, folder: str):
        root = Path(folder)
        (root / "logs").mkdir()
        logs = {name: root / "logs" / f"{name}.csv" for name in ("picks_log", "slate_log", "tickets_log")}
        logs["closing_log"] = root / "private_logs" / "closing_log.csv"  # with the other price logs, in a folder the run makes if it has to
        patches = [mock.patch.object(board, "ROOT", root), mock.patch.object(board, "PICKS_LOG", logs["picks_log"]),
                   mock.patch.object(board, "SLATE_LOG", logs["slate_log"]), mock.patch.object(board, "TICKETS_LOG", logs["tickets_log"]),
                   mock.patch.object(board, "CLOSING_LOG", logs["closing_log"])]
        return logs, patches

    def test_a_run_adds_its_rows_to_both_logs_and_says_so(self):
        made = self.made()
        with tempfile.TemporaryDirectory() as folder:
            logs, patches = self.files(folder)
            for patch in patches:
                patch.start()
            self.addCleanup(mock.patch.stopall)
            board.append_log(made)
            quotes = {(self.GAME_ID, one["player_id"], one["market_key"]): {"DK": self.quote(one["line"], one["price"], 100)} for one in made["legs"]}
            said = board.track(made, {"quotes": quotes})
            tickets, closing = pd.read_csv(logs["tickets_log"]), pd.read_csv(logs["closing_log"])
            self.assertEqual(said, [f"{len(tickets)} rows added to {Path('logs') / 'tickets_log.csv'}",
                                    f"{len(closing)} rows added to {Path('private_logs') / 'closing_log.csv'}"])
            self.assertEqual((list(tickets.columns), list(closing.columns)), (board.TICKETS_LOG_FIELDS, board.CLOSING_LOG_FIELDS))
            self.assertEqual(len(tickets), len(board.ticket_rows(made)))
            self.assertEqual(sorted(zip(closing["player_id"], closing["line"], closing["price"])),
                             sorted((one["player_id"], one["line"], one["price"]) for one in made["legs"]))
            board.track(made, {"quotes": quotes})  # a row every run, like the picks log
            self.assertEqual(len(pd.read_csv(logs["closing_log"])), 2 * len(closing))
            self.assertNotIn(b"\r", logs["tickets_log"].read_bytes() + logs["closing_log"].read_bytes())

    def test_a_problem_with_either_log_is_a_warning_and_never_stops_the_run(self):
        made = self.made()
        with tempfile.TemporaryDirectory() as folder:
            logs, patches = self.files(folder)
            for patch in patches:
                patch.start()
            self.addCleanup(mock.patch.stopall)
            said = board.track(made, {})  # no picks log on disk at all, and a model result from before the quotes
            self.assertIn("rows added to", said[0])
            self.assertTrue(said[1].startswith("::warning::The closing price log could not be written for this run: FileNotFoundError"), said[1])
            board.append_log(made)
            with mock.patch.object(board, "ticket_rows", side_effect=KeyError("sgps")):
                said = board.track(made, {})
            self.assertTrue(said[0].startswith("::warning::The tickets log could not be written for this run: KeyError"), said[0])
            self.assertEqual(said[1], f"{len(made['legs'])} rows added to {Path('private_logs') / 'closing_log.csv'}")
            self.assertTrue(pd.read_csv(logs["closing_log"])["price"].isna().all())  # no quotes: every leg is logged with no price

    def test_the_grader_reads_back_what_two_runs_logged(self):
        """The whole way round: two board runs write the picks, slate, tickets and closing logs, and the grader gives
        each leg its closing price and settles the last board's tickets."""
        early, late = NOW - timedelta(hours=12), NOW
        quotes = {(self.GAME_ID, "a", "player_rush_yds"): {"DK": self.quote(22.5, -115, -105)},  # the line went up: toward his over
                  (self.GAME_ID, "b", "player_rush_yds"): {"DK": self.quote(20.5, -135, 110)},  # the same line at a longer price: against
                  (self.GAME_ID, "c", "player_rush_yds"): {"DK": self.quote(20.5, -140, 115)},  # as it was
                  (self.GAME_ID, "d", "player_rush_yds"): {"DK": self.quote(19.5, -130, 105)}}  # the line went down: against. "e" has no price left
        with tempfile.TemporaryDirectory() as folder:
            logs, patches = self.files(folder)
            for patch in patches:
                patch.start()
            self.addCleanup(mock.patch.stopall)
            for when, legs, offered in ((early, self.backs(), {}), (late, self.backs()[1:], quotes)):  # "a" has left the board by the last run
                made = self.made(legs, when)
                board.append_log(made)
                board.append_rows(board.SLATE_LOG, board.SLATE_LOG_FIELDS, board.slate_rows(made))
                board.track(made, {"quotes": offered})
            read = lambda name: grade.read_log(logs[name], [])  # noqa: E731
            yards = {"a": 30, "b": 30, "c": 30, "d": 30, "e": 10}  # everyone clears 20.5 but "e"
            boxes = {self.GAME_ID: {"ready": True, "why": "", "away_score": 17, "home_score": 24, "season": 2026, "week": 13, "away": "AAA",
                                    "home": "BBB", "spread_line": 3.0, "total_line": 44.0, "played": set(yards),
                                    "stats": {player: {"carries": 9, "rushing_yards": gained, "receptions": 0, "receiving_yards": 0, "tds": 0}
                                              for player, gained in yards.items()}}}
            no_skips = pd.DataFrame(columns=["run_utc", "kickoff_utc", "game_id"])
            graded, _ = grade.grade(read("picks_log"), no_skips, read("slate_log"), boxes, read("closing_log"))
            settled = grade.grade_tickets(read("tickets_log"), read("picks_log"), no_skips, read("slate_log"), boxes)
        by_player = graded.set_index("player")
        self.assertEqual(by_player["move"].to_dict(), {"a": "toward", "b": "against", "c": "same", "d": "against", "e": "off"})
        self.assertEqual(by_player["on_final_board"].to_dict(), {"a": False, "b": True, "c": True, "d": True, "e": True})
        self.assertEqual((by_player.loc["a", "close_book"], by_player.loc["a", "close_line"], by_player.loc["a", "close_price"]), ("DK", 22.5, -115))
        self.assertAlmostEqual(by_player.loc["a", "close_implied"], round(model.devig_two_way(-115, -105)[0], 4))
        self.assertEqual(by_player["first_tier"].to_dict(), dict.fromkeys("abcde", "A"))

        listed = self.listed(made)  # the last board's tickets, and only those
        self.assertEqual(sorted(zip(settled["list"], settled["place"])), sorted((name, place) for name, place, _ in listed))
        self.assertEqual(set(settled["run_utc"]), {late.isoformat(timespec="seconds")})
        for name, place, ticket in listed:
            row = settled[(settled["list"] == name) & (settled["place"] == place)].iloc[0]
            lost = any(one["player"] == "e" for one in ticket["legs"])
            boost = made["boosts"][place - 1]["boost"] if name == "boost" else 0.0
            with self.subTest(ticket=(name, place)):
                self.assertEqual(row["result"], "loss" if lost else "win")
                self.assertAlmostEqual(row["profit"], -1.0 if lost else (1 + boost) * (ticket["decimal"] - 1), places=2)
                self.assertEqual(row["results"], " ".join("L" if one["player"] == "e" else "W" for one in ticket["legs"]))
                self.assertEqual((row["size"], row["book"], row["price"]), (ticket["size"], ticket["book"], ticket["price"]))
        self.assertTrue((settled["result"] == "win").any() and (settled["result"] == "loss").any())
        self.assertTrue(any("BBB moneyline" in text for text in settled["legs"]))  # the home side won 24-17, so its moneyline leg wins

    def test_the_tickets_log_sits_beside_the_picks_log_and_the_closing_log_with_the_price_logs(self):
        self.assertEqual(board.TICKETS_LOG.parent, board.PICKS_LOG.parent)  # the model's own tickets: public, committed by the run
        self.assertEqual(board.CLOSING_LOG, common.PRIVATE_LOGS / "closing_log.csv")  # book prices for legs the board no longer shows: private
        self.assertEqual(board.CLOSING_LOG.parent, board.TD_LOG.parent)
        self.assertEqual((grade.TICKETS_LOG, grade.CLOSING_LOG), (board.TICKETS_LOG, board.CLOSING_LOG))
        self.assertEqual(grade.TICKETS_GRADED_FILE.parent, grade.GRADED_FILE.parent)
        self.assertEqual(grade.CLOSING_GRADED_FILE.parent, common.PRIVATE_LOGS)  # each graded leg's closing price is a book price too
        self.assertEqual(grade.MONEYLINE, board.MONEYLINE)
        text = (ROOT / ".github" / "workflows" / "run.yml").read_text(encoding="utf-8")
        self.assertIn("git add docs logs", text)
        source = (ROOT / "src" / "board.py").read_text(encoding="utf-8")
        self.assertLess(source.index("logged = append_log(board)"), source.index("tracked = track(board, result)"))  # the closing log reads this run's picks


class MissedRunNoteTests(unittest.TestCase):
    """The pregame check writes a notice when a run after inactives was given up on. Boards built after that
    game has kicked off repeat it in their notes for twelve hours."""

    NOTICE = {"kickoff_utc": "2026-11-26T01:00+00:00", "games": ["GB@LA"], "posted_utc": "2026-11-26T00:30:20+00:00",
              "posted_arizona": "Wed Nov 25 5:30 PM MST", "text": "The board was not rebuilt after inactives for GB@LA (made-up notice)."}

    def notes(self, now: datetime, content: str | None) -> list[str]:
        folder = Path(tempfile.mkdtemp())
        if content is not None:
            (folder / "notices.json").write_text(content, encoding="utf-8")
        with mock.patch.object(board.pregame, "NOTICES_FILE", folder / "notices.json"):
            return board.missed_run_notes(now)

    def test_a_notice_is_repeated_once_its_game_has_kicked_off(self):
        content = json.dumps({"notices": [self.NOTICE]})
        kick = datetime(2026, 11, 26, 1, 0, tzinfo=timezone.utc)
        # before kickoff a board being built is the rebuild itself, so it must not say there was none
        self.assertEqual(self.notes(kick - timedelta(minutes=20), content), [])
        self.assertEqual(self.notes(kick + timedelta(hours=3, minutes=7), content), [self.NOTICE["text"]])  # the 9:07 PM daily run
        self.assertEqual(self.notes(kick + timedelta(hours=12, minutes=1), content), [])

    def test_no_file_or_a_broken_one_adds_nothing(self):
        now = datetime(2026, 11, 26, 4, 7, tzinfo=timezone.utc)
        self.assertEqual(self.notes(now, None), [])
        self.assertEqual(self.notes(now, "not json"), [])
        self.assertEqual(self.notes(now, json.dumps({"notices": [{"kickoff_utc": "not a time", "text": "x"}, {"text": "no kickoff"}]})), [])
        self.assertEqual(self.notes(now, json.dumps({"notices": []})), [])


class WeatherTests(unittest.TestCase):
    """The forecast for each game's kickoff (fetch_weather.py) on the board: on the game's card, in the text board
    and in the weather log. It is shown and logged only, so nothing here may change a leg, a ticket or a boost, and
    like the other card details nothing here may ever stop a board."""

    VENUES = pd.DataFrame([
        # game_id, away, home, stadium, the schedule's roof, where, stadium_id
        ("2026_13_AAA_BBB", "AAA", "BBB", "Bee Field", "outdoors", "Home", "BOS00"),
        ("2026_13_CCC_DDD", "CCC", "DDD", "Dee Dome", "dome", "Home", "DET00"),
        ("2026_13_EEE_FFF", "EEE", "FFF", "Eff Stadium", "", "Home", "PHO00"),
        ("2026_13_GGG_HHH", "GGG", "HHH", "Wembley", "outdoors", "Neutral", "LON00"),
    ], columns=["game_id", "away_team", "home_team", "stadium", "roof", "location", "stadium_id"]).assign(
        season=2026, game_type="REG", away_score=None, home_score=None, temp=None, wind=None)
    FORECAST = {"temp_f": 28, "wind_mph": 18, "gust_mph": 31, "wind_avg_mph": 17, "precip_chance": 70, "precip_in": 0.1,
                "snow_in": 1.2, "precip": "snow"}

    def pulled(self, **changes) -> dict:
        game = {"game_id": "2026_13_AAA_BBB", "game": "AAA@BBB", "kickoff_utc": KICK, "stadium": "Bee Field", "stadium_id": "BOS00",
                "roof": "outdoors", "note": None, "forecast": dict(self.FORECAST)}
        return {"pulled_utc": (NOW - timedelta(minutes=4)).isoformat(timespec="seconds"), "source": "Open-Meteo", "window_hours": 60,
                "problem": None, "games": [game], **changes}

    def games(self) -> list[dict]:
        return [{"game": f"{row.away_team}@{row.home_team}", "game_id": row.game_id, "away": row.away_team, "home": row.home_team,
                 "kickoff_utc": KICK} for row in self.VENUES.itertuples()]

    def carded(self, forecast: dict | None) -> list[dict]:
        games = self.games()
        with mock.patch.object(board.nfl, "load", return_value=self.VENUES):
            board.add_card_details(games, None, 2026, forecast, NOW)
        return games

    def test_an_open_air_game_gets_the_forecast_and_a_roofed_one_gets_none(self):
        outside, dome, retractable, abroad = (game["weather"] for game in self.carded(self.pulled()))
        self.assertEqual({key: outside[key] for key in self.FORECAST}, self.FORECAST)
        self.assertEqual((outside["roof"], outside["line"], outside["flag"]),
                         ("outdoors", "28°F · wind 18 mph (gusts 31) · snow 70%, 1.2 in", "wind above 15 mph, snow likely"))
        self.assertEqual((dome["roof"], dome["line"], dome["flag"], dome["temp_f"]), ("dome", None, None, None))
        self.assertEqual((retractable["roof"], retractable["line"], retractable["flag"]), ("retractable roof", "retractable roof", None))
        self.assertEqual((abroad["roof"], abroad["line"], abroad["note"]), ("not known", None, "neutral site"))
        self.assertTrue(all(set(game["weather"]) == set(outside) and set(board.WEATHER_FIELDS) <= set(outside) for game in self.carded(None)))
        json.dumps(self.carded(self.pulled()))  # nothing from pandas is left in it

    def test_a_run_whose_forecast_could_not_be_pulled_says_so_once_and_shows_no_weather(self):
        for forecast, why in ((None, "no forecast was pulled for this game"),
                              (self.pulled(problem="HTTP 429: Daily API request limit exceeded"), "no forecast: HTTP 429: Daily API request limit exceeded"),
                              ({**self.pulled(), "pulled_utc": (NOW - timedelta(hours=7)).isoformat()}, "the forecast on file was pulled 7 hours ago")):
            with self.subTest(why=why):
                games = self.carded(forecast)
                self.assertEqual((games[0]["weather"]["roof"], games[0]["weather"]["line"], games[0]["weather"]["flag"]), ("outdoors", None, None))
                self.assertEqual(board.weather_notes(games), [f"No weather forecast for 1 open-air game on this board: {why}."])
        self.assertEqual(board.weather_notes(self.carded(self.pulled())), [])
        self.assertEqual(board.weather_notes(self.carded(None)[1:]), [])  # a dome, a retractable roof and a neutral site need none
        self.assertEqual(board.weather_notes([{"game": "AAA@BBB"}]), [])  # a game with no weather on it at all

    def test_the_weather_never_stops_a_board(self):
        game = self.games()[0]
        with mock.patch.object(board.nfl, "load", side_effect=FileNotFoundError("no nflverse data")):
            board.add_card_details([game], None, 2026, self.pulled(), NOW)
        self.assertEqual((game["weather"]["roof"], game["weather"]["line"], game["weather"]["note"]), ("not known", None, "the game is not in the schedule"))
        game = self.games()[0]
        with mock.patch.object(board.nfl, "load", return_value=SCHEDULE):  # a schedule without the columns that say where a game is
            board.add_card_details([game], None, 2026, self.pulled(), NOW)
        self.assertEqual((game["weather"]["roof"], game["weather"]["line"]), ("not known", None))
        for broken in ("not a forecast", {"games": "nor is this"}, {"pulled_utc": "when", "games": [{"game_id": "2026_13_AAA_BBB"}]}, []):
            with self.subTest(forecast=broken):
                self.assertEqual(self.carded(broken)[0]["weather"]["line"], None)
        no_kickoff = [{"game": "AAA@BBB", "game_id": "2026_13_AAA_BBB", "away": "AAA", "home": "BBB"}]
        with mock.patch.object(board.nfl, "load", return_value=self.VENUES):
            board.add_card_details(no_kickoff, None, 2026, self.pulled())  # no kickoff on the game and no clock passed in
        self.assertEqual(no_kickoff[0]["weather"]["temp_f"], None)

    def board_with(self, games: list[dict]) -> dict:
        slate_games = [{**game, "kickoff_arizona": "Sun Nov 29 11:00 AM MST", "home_spread": -3.0, "total": 44.0, "blowout": False} for game in games]
        return {**make_board([]), "window_hours": 60.0, "calibration": "on", "summary": board.summarise([]), "slate": slate_games,
                "sgps": {"two_leg": [], "three_leg": []}, "boosts": [], "anchor_rule": True,
                "credits": {"this_run": 7, "used": 7, "remaining": 19993}, "notes": []}

    def test_the_text_board_gives_each_games_weather_in_plain_ascii_with_the_credit(self):
        made = self.board_with(self.carded(self.pulled()))
        text = board.render_text(made, board.diff(None, made, [], NOW))
        text.encode("ascii")  # raises if anything would not paste cleanly into Notepad
        lines = text.splitlines()
        game = next(place for place, line in enumerate(lines) if line.startswith("  AAA@BBB"))
        self.assertEqual(lines[game + 1], "           weather: 28F, wind 18 mph (gusts 31), snow 70%, 1.2 in  WEATHER FLAG: wind above 15 mph, snow likely")
        self.assertTrue(lines[game + 2].startswith("  CCC@DDD"))  # the dome has no weather line
        self.assertEqual(lines[game + 4], "           weather: retractable roof")
        self.assertEqual(sum("weather:" in line for line in lines), 2)
        self.assertEqual(sum("Weather data by Open-Meteo.com (https://open-meteo.com/)" in line for line in lines), 1)
        bare = self.board_with(self.carded(None))
        text = board.render_text(bare, board.diff(None, bare, [], NOW))
        self.assertNotIn("Open-Meteo", text)  # no forecast shown, so no credit
        self.assertNotIn("WEATHER FLAG", text)

    def test_every_run_logs_one_weather_row_for_each_game(self):
        made = self.board_with(self.carded(self.pulled()))
        rows = board.weather_rows(made)
        self.assertEqual([row["game"] for row in rows], ["AAA@BBB", "CCC@DDD", "EEE@FFF", "GGG@HHH"])
        self.assertTrue(all(list(row) == board.WEATHER_LOG_FIELDS for row in rows))
        self.assertEqual(rows[0], {"run_utc": made["generated_utc"], "run_arizona": "test time", "game_id": "2026_13_AAA_BBB", "game": "AAA@BBB",
                                   "kickoff_utc": KICK, "stadium": "Bee Field", "roof": "outdoors",
                                   "pulled_utc": (NOW - timedelta(minutes=4)).isoformat(timespec="seconds"), **self.FORECAST,
                                   "flag": "wind above 15 mph, snow likely", "note": None})
        self.assertEqual([(row["roof"], row["temp_f"], row["note"]) for row in rows[1:]],
                         [("dome", None, None), ("retractable roof", None, None), ("not known", None, "neutral site")])
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "logs" / "weather_log.csv"
            with mock.patch.object(board, "WEATHER_LOG", log), mock.patch.object(board, "ROOT", Path(folder)):
                self.assertEqual(board.log_weather(made), f"4 rows added to {Path('logs') / 'weather_log.csv'}")
                self.assertEqual(board.log_weather(made), f"4 rows added to {Path('logs') / 'weather_log.csv'}")  # a row every run
                written = pd.read_csv(log)
                self.assertEqual(list(written.columns), board.WEATHER_LOG_FIELDS)
                self.assertEqual(len(written), 8)
                self.assertEqual((written.loc[0, "temp_f"], written.loc[0, "wind_mph"], written.loc[0, "precip"], written.loc[0, "flag"]),
                                 (28, 18, "snow", "wind above 15 mph, snow likely"))
                self.assertTrue(pd.isna(written.loc[1, "temp_f"]) and pd.isna(written.loc[1, "flag"]))
                with mock.patch.object(board, "append_rows", side_effect=PermissionError("locked")):
                    self.assertEqual(board.log_weather(made), "::warning::The weather log could not be written for this run: PermissionError: locked")
        self.assertEqual(board.weather_rows(make_board([])), [])  # a board built before the weather was added

    def test_the_log_keeps_each_runs_numbers_and_how_far_ahead_they_were_pulled_whatever_the_flag_says(self):
        """What a later look at the forecasts needs: the same game logged by a run two and a half days out and by the
        run just before kickoff, each with the forecast's own numbers and the time it was pulled, flag or no flag."""
        calm = {"temp_f": 38, "wind_mph": 4, "gust_mph": 10, "wind_avg_mph": 5, "precip_chance": 4, "precip_in": 0.0, "snow_in": 0.0,
                "precip": "rain"}
        close = {**calm, "wind_mph": 12, "gust_mph": 24, "precip_chance": 45, "precip_in": 0.03}  # it changed, and still raises no flag
        kick, rows = datetime.fromisoformat(KICK), []
        for ahead, forecast in ((timedelta(hours=59), calm), (timedelta(minutes=40), close)):
            when, games = kick - ahead, self.games()[:1]
            pull = self.pulled(pulled_utc=(when - timedelta(minutes=1)).isoformat(timespec="seconds"))
            pull["games"][0]["forecast"] = dict(forecast)
            with mock.patch.object(board.nfl, "load", return_value=self.VENUES):
                board.add_card_details(games, None, 2026, pull, when)
            rows += board.weather_rows({**self.board_with(games), "generated_utc": when.isoformat(timespec="seconds")})
        self.assertEqual([(row["game_id"], row["kickoff_utc"], row["flag"]) for row in rows], [("2026_13_AAA_BBB", KICK, None)] * 2)
        self.assertEqual([{field: row[field] for field in calm} for row in rows], [calm, close])  # each run's own numbers, not the first run's
        ahead = [kick - datetime.fromisoformat(row["pulled_utc"]) for row in rows]
        self.assertEqual(ahead, [timedelta(hours=59, minutes=1), timedelta(minutes=41)])  # how far ahead each was pulled can be read off the row
        self.assertTrue({"run_utc", "kickoff_utc", "pulled_utc", "temp_f", "wind_mph", "gust_mph", "wind_avg_mph", "precip_chance", "precip_in",
                         "snow_in"} <= set(board.WEATHER_LOG_FIELDS))
        source = (ROOT / "src" / "board.py").read_text(encoding="utf-8")
        self.assertEqual(source.count("log_weather(board)"), 1)
        self.assertIn("    tracked = track(board, result) + [log_weather(board)]\n", source)  # in main(), under no condition
        workflow = (ROOT / ".github" / "workflows" / "run.yml").read_text(encoding="utf-8")
        self.assertLess(workflow.index('python src/fetch_weather.py --hours "$HOURS"'), workflow.index('python src/board.py --hours "$HOURS"'))
        self.assertIn("git add docs logs", workflow)  # and every run commits the log with the board

    def test_the_weather_log_is_public_and_written_after_the_board_itself(self):
        self.assertEqual(board.WEATHER_LOG.parent, board.PICKS_LOG.parent)  # a forecast is not a book's price
        source = (ROOT / "src" / "board.py").read_text(encoding="utf-8")
        self.assertLess(source.index("write_json(PICKS_FILE, board)"), source.index("log_weather(board)"))
        self.assertIn("data/weather/", (ROOT / ".gitignore").read_text(encoding="utf-8"))  # the pulled file itself is not committed

    def test_a_flagged_forecast_changes_no_leg_ticket_or_boost(self):
        """The same slate built with no forecast and with a storm: everything but the game's weather is the same."""
        game = {"game": "AAA@BBB", "game_id": "2026_13_AAA_BBB", "away": "AAA", "home": "BBB", "kickoff_utc": KICK, "home_spread": -3.0,
                "total": 44.0, "favorite": "BBB", "blowout": False, "implied_points": {"AAA": 20.5, "BBB": 23.5},
                "moneylines": {"BBB": {"DK": {"price": -200, "fair": 0.64}}, "AAA": {"DK": {"price": 170, "fair": 0.36}}}}
        legs = [leg("back"), leg("other", price=120, prob=0.55), leg("catcher", "under", market="receiving yards", line=47.5), leg("scorer", "yes")]

        def built(forecast: dict | None) -> dict:
            result = {"season": 2026, "games": [json.loads(json.dumps(game))], "legs": json.loads(json.dumps(legs)), "skips": [], "gated": [],
                      "notes": [], "priced": [], "shadow": None}
            with mock.patch.object(board, "utc_now", return_value=NOW), mock.patch.object(board.model, "run", return_value=result), \
                    mock.patch.object(board.nfl, "run_info", return_value={"fetched_utc": None, "last_completed_week": 13}), \
                    mock.patch.object(board.nfl, "load", return_value=self.VENUES), \
                    mock.patch.object(board.fetch_odds, "LAST_PULL_FILE", Path("no such file")), \
                    mock.patch.object(board.fetch_status, "load", side_effect=FileNotFoundError), \
                    mock.patch.object(board.fetch_weather, "load", return_value=forecast):
                return board.build(36.0)[0]

        gusts = self.pulled()
        gusts["games"][0]["forecast"].update(wind_mph=9, gust_mph=41)  # a steady wind under the line and gusts over theirs
        calm, storm, gusty = built(None), built(self.pulled()), built(gusts)
        self.assertEqual(storm["slate"][0]["weather"]["flag"], "wind above 15 mph, snow likely")
        self.assertEqual(gusty["slate"][0]["weather"]["flag"], "gusts of 35 mph or more, snow likely")
        self.assertIsNone(calm["slate"][0]["weather"]["flag"])
        self.assertTrue(storm["legs"] and storm["sgps"]["two_leg"])  # there is something for the weather to have changed
        for flagged in (storm, gusty):
            for part in ("legs", "skips", "gated", "sgps", "game_sgps", "boosts", "summary"):
                with self.subTest(part=part, flag=flagged["slate"][0]["weather"]["flag"]):
                    self.assertEqual(flagged[part], calm[part])
            self.assertEqual([{k: v for k, v in g.items() if k != "weather"} for g in flagged["slate"]],
                             [{k: v for k, v in g.items() if k != "weather"} for g in calm["slate"]])
        self.assertEqual([note for note in calm["notes"] if note not in storm["notes"]],
                         ["No weather forecast for 1 open-air game on this board: no forecast was pulled for this game."])

    def test_nothing_that_prices_or_grades_mentions_the_weather(self):
        for name in ("model.py", "fetch_odds.py", "grade.py", "recalibrate.py", "pregame.py"):
            with self.subTest(file=name):
                self.assertNotIn("weather", (ROOT / "src" / name).read_text(encoding="utf-8").lower())


class TextTests(unittest.TestCase):
    def board_text(self, legs: list[dict], rule_on: bool) -> str:
        lines = board.moneyline_legs(slate()) if rule_on else []
        tickets = {size: board.ticket_candidates(legs, size, lines, rule_on) for size in (2, 3)}
        made = {**make_board(legs), "window_hours": 36.0, "calibration": "on", "summary": board.summarise(legs),
                "slate": [{"game": "AAA@BBB", "kickoff_arizona": "Sun Nov 29 11:00 AM MST", "home": "BBB", "home_spread": -3.0,
                           "total": 44.0, "blowout": False}],
                "sgps": {"two_leg": board.suggest(tickets[2]), "three_leg": board.suggest(tickets[3])},
                "boosts": board.allocate_boosts(tickets, RULES, rule_on), "anchor_rule": rule_on,
                "credits": {"this_run": 7, "used": 7, "remaining": 19993}, "notes": []}
        text = board.render_text(made, board.diff(None, made, [], NOW))
        text.encode("ascii")  # raises if anything would not paste cleanly into Notepad
        return text

    def test_board_text_is_plain_ascii_with_the_summary_on_top(self):
        legs = [leg(str(i), "under", market="receiving yards", conflict=(i == 0)) for i in range(5)]
        text = self.board_text(legs, rule_on=True)
        self.assertEqual(text.splitlines()[0], "NFL PROP BOARD")
        self.assertIn("5 legs: 0 overs, 5 unders, 0 TDs", text)
        self.assertIn("WARNING: 100% of this board is unders", text)
        self.assertIn("[rooting conflict]", text)

    def test_the_facts_added_for_the_site_do_not_change_the_text_board(self):
        legs = [leg("a"), leg("b", "under", market="receiving yards"), leg("c", "yes")]
        lines = board.moneyline_legs(slate())
        tickets = {size: board.ticket_candidates(legs, size, lines, True) for size in (2, 3)}
        game = {"game": "AAA@BBB", "kickoff_arizona": "Sun Nov 29 11:00 AM MST", "home": "BBB", "away": "AAA", "home_spread": -3.0,
                "total": 44.0, "blowout": False}
        plain = {**make_board(legs), "window_hours": 60.0, "calibration": "on", "summary": board.summarise(legs), "slate": [dict(game)],
                 "sgps": {"two_leg": board.suggest(tickets[2]), "three_leg": board.suggest(tickets[3])},
                 "boosts": board.allocate_boosts(tickets, RULES, True), "anchor_rule": True,
                 "credits": {"this_run": 7, "used": 7, "remaining": 19993}, "notes": ["a note"]}
        before = make_board([leg("a", line=18.5), leg("gone")], when=NOW - timedelta(hours=3))
        changes = board.diff(before, plain, [], NOW)
        text_before = board.render_text(plain, {key: ([{"id": item["id"], "text": item["text"]} for item in value] if isinstance(value, list) else value)
                                                for key, value in changes.items()})  # the change log as it was: id and text only
        rich = {**plain, "slate": [{**game, "away_record": "8-3", "home_record": "6-5-1", "stadium": "Bee Field", "roof": "dome", "temp": 40,
                                    "wind": 12, "injuries": [{"player": "Hurt Back", "team": "BBB", "position": "RB", "status": "out",
                                                              "designation": "Out", "injury": "Ankle"}]}],
                "game_sgps": board.game_tickets(tickets, [game])}
        self.assertEqual(board.render_text(rich, changes), text_before)

    def test_board_text_marks_the_anchor_and_says_which_rule_is_on(self):
        legs = [leg(str(i), "under", market="receiving yards") for i in range(4)]
        on = self.board_text(legs, rule_on=True)
        self.assertIn("Anchor rule on: every ticket starts from an anytime TD or a team moneyline (RB rush attempts\n"
                      "  and rush yards overs are on hold), then adds legs on the same game script.", on)
        with mock.patch.object(model, "HELD", {}):  # as it read before the overs were held
            self.assertIn("Anchor rule on: every ticket starts from an RB rush attempts or rush yards over, an anytime TD\n"
                          "  or a team moneyline, then adds legs on the same game script.", self.board_text(legs, rule_on=True))
        self.assertIn("- BBB moneyline (-200)  [anchor: the book's own odds, no model edge]", on)
        off = self.board_text(legs, rule_on=False)
        self.assertIn("Anchor rule off", off)
        self.assertNotIn("moneyline", off)
        with_back = self.board_text(legs + [leg("back", "over", market="rush attempts", prob=0.9)], rule_on=True)
        self.assertIn("- back over 20.5 rush attempts (-150)  [anchor]", with_back)

    def test_board_text_says_which_touchdowns_stay_out_of_boosts(self):
        legs = [leg(str(i), "under", market="receiving yards") for i in range(4)]
        text = " ".join(self.board_text(legs, rule_on=True).split())
        self.assertIn("No boost uses an anytime TD priced +200 to +500 or over +500: the model has not beaten the book at those prices",
                      text)
        with mock.patch.object(model, "TD_OPEN", frozenset(model.TD_BUCKETS)):
            self.assertNotIn("No boost uses an anytime TD", " ".join(self.board_text(legs, rule_on=True).split()))


if __name__ == "__main__":
    unittest.main()
