"""Unit test for the model on one cached game: Green Bay at Los Angeles Rams, week 12 of 2026.

    python -m unittest discover -s tests -v

Everything runs from tests/fixtures/gb_la (see tests/make_fixture.py): no network, no dependence on
later data. The hand calculations in the comments use the Rams' last five games before this one:

    week  team carries  team plays  favoured by   Kyren Williams carries
      6       20           56          12.5                10
      7       38           68           3.5                16
      8       27           53           6.5                16
      9       29           73           4.5                15
     10       46           74          10.0                12
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import common  # noqa: E402
import model  # noqa: E402
from common import norm_name  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "gb_la"


class MathTests(unittest.TestCase):
    def test_american_odds_to_probability(self):
        self.assertAlmostEqual(model.american_to_prob(-110), 110 / 210)
        self.assertAlmostEqual(model.american_to_prob(150), 0.4)

    def test_vig_removed_from_a_two_way_price(self):
        over, under = model.devig_two_way(-110, -110)
        self.assertAlmostEqual(over, 0.5)
        self.assertAlmostEqual(under, 0.5)
        # DraftKings, Kyren Williams rush attempts: over -132, under +104
        over, under = model.devig_two_way(-132, 104)
        self.assertAlmostEqual(over + under, 1.0)
        self.assertAlmostEqual(under, (100 / 204) / (132 / 232 + 100 / 204))

    def test_poisson_when_dispersion_is_one(self):
        self.assertAlmostEqual(model.count_cdf(2, 2.0), 5 * 2.718281828459045 ** -2, places=9)  # e^-2 (1 + 2 + 2)
        over, under = model.count_over_under(2.5, 2.0)
        self.assertAlmostEqual(over + under, 1.0)
        self.assertAlmostEqual(under, model.count_cdf(2, 2.0))

    def test_negative_binomial_has_the_asked_for_mean_and_variance(self):
        mean, dispersion = 12.0, 2.5
        pmf = [model.count_cdf(k, mean, dispersion) - model.count_cdf(k - 1, mean, dispersion) for k in range(0, 200)]
        got_mean = sum(k * p for k, p in enumerate(pmf))
        got_var = sum((k - got_mean) ** 2 * p for k, p in enumerate(pmf))
        self.assertAlmostEqual(sum(pmf), 1.0, places=6)
        self.assertAlmostEqual(got_mean, mean, places=3)
        self.assertAlmostEqual(got_var, dispersion * mean, places=2)

    def test_wider_counts_are_less_sure(self):
        poisson_over, _ = model.count_over_under(8.5, 12.0, 1.0)
        wide_over, _ = model.count_over_under(8.5, 12.0, 2.5)
        self.assertGreater(poisson_over, wide_over)
        self.assertGreater(wide_over, 0.5)

    def test_push_is_taken_out_on_a_whole_number_line(self):
        over, under = model.count_over_under(3, 3.0)
        at_three = model.count_cdf(3, 3.0) - model.count_cdf(2, 3.0)
        self.assertAlmostEqual(over + under, 1.0)
        self.assertAlmostEqual(over, (1 - model.count_cdf(3, 3.0)) / (1 - at_three))

    def test_yards_are_a_coin_flip_at_the_typical_game(self):
        mean = 60.0
        typical = model.typical_yards("rush_yds", mean)
        over, under = model.model_probability("rush_yds", typical, mean)
        self.assertAlmostEqual(over, 0.5, places=6)
        self.assertAlmostEqual(over + under, 1.0)
        self.assertLess(typical, mean)  # the curve leans right, so the typical game is below the average one
        self.assertLess(model.model_probability("rush_yds", mean, mean)[0], 0.5)

    def test_gamma_curve_matches_the_closed_forms(self):
        e = 2.718281828459045
        # shape 1 is the exponential curve: P(X <= x) = 1 - e^(-x / scale). 3 uses the series, 30 the continued fraction
        self.assertAlmostEqual(model.gamma_cdf(3.0, 1.0, 10.0), 1 - e ** -0.3, places=9)
        self.assertAlmostEqual(model.gamma_cdf(30.0, 1.0, 10.0), 1 - e ** -3.0, places=9)
        # shape 2: P(X <= x) = 1 - e^(-z) (1 + z) with z = x / scale
        self.assertAlmostEqual(model.gamma_cdf(10.0, 2.0, 10.0), 1 - e ** -1.0 * 2.0, places=9)
        self.assertAlmostEqual(model.gamma_cdf(50.0, 2.0, 10.0), 1 - e ** -5.0 * 6.0, places=9)
        self.assertEqual(model.gamma_cdf(0.0, 2.0, 10.0), 0.0)
        self.assertEqual(model.gamma_cdf(-5.0, 2.0, 10.0), 0.0)

    def test_gamma_yards_have_the_asked_for_average_and_spread(self):
        mean, cv2 = 60.0, 0.4
        step = 0.05
        grid = [step * i for i in range(1, 40001)]  # out to 2,000 yards
        mass = [model.gamma_over_under(x - step, mean, cv2)[0] - model.gamma_over_under(x, mean, cv2)[0] for x in grid]
        got_mean = sum((x - step / 2) * m for x, m in zip(grid, mass))
        got_var = sum((x - step / 2 - got_mean) ** 2 * m for x, m in zip(grid, mass))
        self.assertAlmostEqual(sum(mass), 1.0, places=6)
        self.assertAlmostEqual(got_mean, mean, places=2)
        self.assertAlmostEqual(got_var / mean ** 2, cv2, places=3)

    def test_gamma_yards_lean_right(self):
        mean, cv2 = 60.0, 0.4
        sigma = mean * cv2 ** 0.5
        far_over = model.gamma_over_under(mean + 2.5 * sigma, mean, cv2)[0]
        same_normal = model.normal_over_under(mean + 2.5 * sigma, mean, sigma)[0]
        self.assertGreater(far_over, same_normal)  # big games are likelier than a normal with the same spread allows
        self.assertLess(model.gamma_median(mean, cv2), mean)
        overs = [model.gamma_over_under(line, mean, cv2)[0] for line in (20.5, 40.5, 60.5, 80.5, 120.5)]
        self.assertEqual(overs, sorted(overs, reverse=True))

    def test_yards_spread_moves_toward_the_players_own_game_log(self):
        mean = 60.0
        league = model.league_cv2("rush_yds", mean)
        base, slope = model.SIGMA["rush_yds"]
        self.assertAlmostEqual(league, ((base + slope * mean) / mean) ** 2)
        self.assertAlmostEqual(model.yards_cv2("rush_yds", mean, [70, 50]), league)  # under three games: league spread only
        self.assertAlmostEqual(model.yards_cv2("rush_yds", mean, [0, 2, 1, 3]), league)  # too few yards to say anything
        steady, wild = [58, 62, 60, 61, 59, 60], [5, 150, 20, 110, 8, 67]
        self.assertLess(model.yards_cv2("rush_yds", mean, steady), league)
        self.assertGreater(model.yards_cv2("rush_yds", mean, wild), league)
        # the log counts as its number of games against YARDS_PRIOR_GAMES games of the league spread
        log = pd.Series(wild, dtype=float)
        own = log.var(ddof=1) / log.mean() ** 2
        expected = (len(log) * own + model.YARDS_PRIOR_GAMES * league) / (len(log) + model.YARDS_PRIOR_GAMES)
        self.assertAlmostEqual(model.yards_cv2("rush_yds", mean, wild), expected)
        low, high = model.CV2_LIMITS
        self.assertGreaterEqual(model.yards_cv2("rush_yds", mean, [60] * 40), low)
        self.assertLessEqual(model.yards_cv2("rec_yds", 6.0, [0, 0, 0, 0, 0, 0, 0, 90]), high)

    def test_each_kind_of_yards_uses_its_own_curve(self):
        # decided 2026-11-25 from the back-test: the gamma for rushing yards, the normal for receiving yards
        self.assertEqual(model.YARDS_CURVE, {"rush_yds": "gamma", "rec_yds": "normal"})
        mean, line = 60.0, 70.5
        self.assertEqual(model.model_probability("rush_yds", line, mean),
                         model.gamma_over_under(line, mean, model.league_cv2("rush_yds", mean)))
        self.assertEqual(model.model_probability("rush_yds", line, mean, 0.3), model.gamma_over_under(line, mean, 0.3))
        self.assertEqual(model.model_probability("rec_yds", line, mean), model.normal_yards_over_under("rec_yds", line, mean))
        # the normal takes no notice of a fitted spread: it uses the league spread
        self.assertEqual(model.model_probability("rec_yds", line, mean, 0.3), model.model_probability("rec_yds", line, mean))
        # each curve is a coin flip at its own typical game, and that game is below the average
        for stat in ("rush_yds", "rec_yds"):
            typical = model.typical_yards(stat, mean)
            self.assertLess(typical, mean)
            self.assertAlmostEqual(model.model_probability(stat, typical, mean)[0], 0.5, places=6)
        self.assertAlmostEqual(model.typical_yards("rec_yds", mean), model.YARDS_CENTRE["rec_yds"] * mean)

    def test_calibrated_and_literal_agree_only_on_the_same_side(self):
        # over or under: the same side of 50%, whatever the book says
        self.assertTrue(model.literal_agrees("rec", 0.60, 0.55, 0.45))
        self.assertTrue(model.literal_agrees("rec", 0.45, 0.40, 0.38))
        self.assertFalse(model.literal_agrees("rec", 0.60, 0.45, 0.45))
        self.assertFalse(model.literal_agrees("rush_yds", 0.48, 0.52, 0.40))
        # touchdown: both above the book's probability
        self.assertTrue(model.literal_agrees("td", 0.41, 0.50, 0.34))
        self.assertTrue(model.literal_agrees("td", 0.41, 0.36, 0.34))
        self.assertFalse(model.literal_agrees("td", 0.41, 0.30, 0.34))
        self.assertFalse(model.literal_agrees("td", 0.30, 0.41, 0.34))

    def test_touchdown_probability(self):
        yes, no = model.model_probability("td", None, 0.5)
        self.assertAlmostEqual(yes, 1 - 2.718281828459045 ** -0.5)
        self.assertAlmostEqual(yes + no, 1.0)

    def test_the_vig_comes_off_a_touchdown_list_three_ways(self):
        listed = [0.60, 0.45, 0.30, 0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02] * 2  # adds up to 4.9
        target = model.expected_scorers(45.0)  # 4.28 different scorers in a game with a total of 45
        scale = sum(listed) / target
        for method in ("proportional", "power", "odds"):
            fair = model.td_devig(listed, 45.0, method)
            self.assertAlmostEqual(sum(fair(chance) for chance in listed), target, places=6)
            self.assertLess(fair(0.60), 0.60)
        self.assertEqual(model.TD_DEVIG, "proportional")
        self.assertAlmostEqual(model.td_devig(listed, 45.0)(0.30), 0.30 / scale)  # the one in use: every price divided alike
        for method in ("power", "odds"):  # the other two take less off a favourite and more off a longshot
            fair = model.td_devig(listed, 45.0, method)
            self.assertGreater(fair(0.60), 0.60 / scale)
            self.assertLess(fair(0.02), 0.02 / scale)
        self.assertEqual(model.td_devig([0.5, 0.4, 0.3], 45.0)(0.4), 0.4)  # a list under the target is left alone
        self.assertEqual(model.td_devig([], 45.0)(0.4), 0.4)
        with self.assertRaises(ValueError):
            model.td_devig(listed, 45.0, "a guess")

    def test_touchdown_price_ranges_and_the_move_toward_the_books(self):
        self.assertEqual([model.td_bucket(price) for price in (-150, 199, 200, 500, 501, 1300)],
                         ["under +200", "under +200", "+200 to +500", "+200 to +500", "over +500", "over +500"])
        self.assertEqual(model.TD_OPEN, frozenset({"under +200"}))  # the owner's call on 2026-11-30: closed from +200 up
        self.assertTrue(model.td_range_open(150))
        self.assertFalse(model.td_range_open(200) or model.td_range_open(900))
        self.assertEqual(model.td_closed_text(), "+200 to +500 or over +500")
        self.assertEqual(model.td_range_flag(250), "unproven TD price range (+200 to +500): the model has not beaten the book there")
        self.assertEqual(model.TD_ANCHOR, 0.5)  # the owner's rule on 2026-12-18; 0.25 until then
        self.assertAlmostEqual(model.td_blend(0.40, 0.30), 0.35)  # halfway from the formula to the books
        self.assertEqual(model.td_blend(0.40, None), 0.40)  # no book price to move toward
        with mock.patch.object(model, "TD_ANCHOR", 0.25):  # a quarter of the way, as it was priced until 2026-12-18
            self.assertAlmostEqual(model.td_blend(0.40, 0.30), 0.375)
        with mock.patch.object(model, "TD_ANCHOR", 0.0):
            self.assertEqual(model.td_blend(0.40, 0.30), 0.40)
        with mock.patch.object(model, "TD_OPEN", frozenset(model.TD_BUCKETS)):
            self.assertEqual(model.td_closed_text(), "")

    def test_the_rules_as_written_switch_the_touchdown_blend_off(self):
        code = ("import model; model.VOLUME_FIX = model.PASSING_FIX = True; model.use_literal_rules(); "
                "model.load_settings({'volume_fix': True, 'passing_fix': True}); "
                "print(model.TD_ANCHOR, model.VOLUME_ANCHOR, model.TD_SHARE, model.RED_ZONE_PRIOR, model.VOLUME_FIX, model.PASSING_FIX, "
                "model.shadow_legs(None, None, None, None))")
        out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT / "src"), capture_output=True, text=True, timeout=120)
        # nor the team volume fix or the passing fix, whatever config.json says, and there is no shadow run
        self.assertEqual(out.stdout.strip(), "0.0 0.0 (0.0, 1.0, 0.0) False False False None", out.stderr)

    def test_names_match_across_sources(self):
        self.assertEqual(norm_name("Kenneth Walker III"), "kenneth walker")
        self.assertEqual(norm_name("D.J. Moore"), norm_name("DJ Moore"))
        self.assertEqual(norm_name("Amon-Ra St. Brown"), "amon ra st brown")
        self.assertEqual(norm_name("Marvin Harrison Jr."), "marvin harrison")


class AltPriceTests(unittest.TestCase):
    def test_an_alt_price_loses_the_main_markets_margin_at_the_same_book(self):
        main = {"line": 55.5, "over": -110.0, "under": -110.0}
        hold = 2 * (110 / 210) - 1
        self.assertAlmostEqual(model.alt_fair(-150, main), 0.6 / (1 + hold))
        self.assertAlmostEqual(model.alt_fair(120, main), (100 / 220) / (1 + hold))

    def test_without_a_two_sided_main_price_the_usual_margin_is_assumed(self):
        self.assertAlmostEqual(model.alt_fair(-150, {}), 0.6 / (1 + model.DEFAULT_HOLD))
        self.assertAlmostEqual(model.alt_fair(-150, {"line": 55.5, "over": -110.0}), 0.6 / (1 + model.DEFAULT_HOLD))


class CachedGameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read = lambda name: pd.read_parquet(FIXTURE / f"{name}.parquet")  # noqa: E731
        cls.tables = model.build_tables(pbp=read("pbp"), player_week=read("player_week"), snaps=read("snaps"),
                                        games=read("games"), players=read("players"),
                                        season=int((FIXTURE / "season.txt").read_text().strip()))
        cls.props = pd.read_csv(FIXTURE / "props.csv")
        cls.lines = pd.read_csv(FIXTURE / "game_lines.csv")
        cls.status = json.loads((FIXTURE / "status.json").read_text(encoding="utf-8"))
        cls.result = model.price_slate(cls.tables, cls.props, cls.lines, cls.status)
        cls.kick = pd.Timestamp(cls.lines["commence_time"].iloc[0])
        cls.ids = {row.display_name: row.gsis_id for row in cls.tables.players.itertuples()}

    def price(self, status=None, lines=None, props=None) -> dict:
        return model.price_slate(self.tables, self.props if props is None else props,
                                 self.lines if lines is None else lines, self.status if status is None else status)

    # ---- projections against hand calculations

    def test_team_projection_matches_the_hand_calculation(self):
        team = model.project_team(self.tables, "LA", self.kick, 2.5)
        carries = (20 * 1 + 38 * 2 + 27 * 3 + 29 * 4 + 46 * 5) / 15
        plays = (56 * 1 + 68 * 2 + 53 * 3 + 73 * 4 + 74 * 5) / 15
        usual_fav = (12.5 * 1 + 3.5 * 2 + 6.5 * 3 + 4.5 * 4 + 10.0 * 5) / 15
        self.assertAlmostEqual(team["plays"], plays, places=6)
        self.assertAlmostEqual(team["base_run_rate"], carries / plays, places=6)
        self.assertAlmostEqual(team["usual_fav"], usual_fav, places=6)
        # favoured by 2.5 instead of the usual 7.1 -> a slightly lower run rate
        self.assertAlmostEqual(team["run_rate"], carries / plays + model.SCRIPT_SLOPE * (2.5 - usual_fav), places=6)
        self.assertAlmostEqual(team["runs"], plays * team["run_rate"], places=6)

    def test_carry_share_and_carries_match_the_hand_calculation(self):
        kyren = model.project_player(self.tables, self.ids["Kyren Williams"], "LA", "GB", self.kick, 2.5, 44.0)
        share = (0.5 * 12 + 0.3 * 15 + 0.2 * 16) / (0.5 * 46 + 0.3 * 29 + 0.2 * 27)
        self.assertAlmostEqual(kyren["carry_share"], share, places=6)
        raw = kyren["team_proj"]["runs"] * share
        self.assertAlmostEqual(kyren["raw"]["rush_att"], raw, places=6)
        base, slope = model.CALIBRATION["rush_att"]
        self.assertAlmostEqual(kyren["rush_att"], base + slope * raw, places=6)
        self.assertEqual(kyren["games_used"], 3)
        self.assertEqual(kyren["games_missed"], 0)

    def test_target_share_blends_recent_and_season(self):
        golden = model.project_player(self.tables, self.ids["Matthew Golden"], "GB", "LA", self.kick, -2.5, 44.0)
        recent_weight = model.SHARE_RECENT["target"]
        blended = recent_weight * golden["recent_target_share"] + (1 - recent_weight) * golden["season_target_share"]
        self.assertAlmostEqual(golden["target_share"], blended, places=9)
        self.assertGreater(golden["target_share"], 0.2)  # Green Bay's lead receiver

    # ---- the slate

    def test_one_game_with_the_cached_lines(self):
        self.assertEqual(len(self.result["games"]), 1)
        game = self.result["games"][0]
        self.assertEqual(game["game"], "GB@LA")
        self.assertEqual(game["game_id"], "2026_12_GB_LA")
        self.assertEqual(game["home_spread"], -2.5)
        self.assertEqual(game["total"], 44.0)  # DraftKings 43.5, FanDuel 44.5
        self.assertAlmostEqual(game["implied_points"]["LA"], 23.25)
        self.assertFalse(game["blowout"])

    def test_every_leg_follows_the_rules(self):
        self.assertTrue(self.result["legs"])
        allowed = {spec["label"]: spec["positions"] for spec in model.MARKETS.values()}
        for leg in self.result["legs"]:
            with self.subTest(leg=leg["id"]):
                self.assertGreaterEqual(leg["edge"], model.MIN_EDGE)
                self.assertLess(leg["edge"], model.BIG_EDGE)
                self.assertAlmostEqual(leg["edge"], leg["model_prob"] - leg["implied_prob"], places=3)
                self.assertIn(leg["position"], allowed[leg["market"]])  # rule 1: only these positions for each prop
                self.assertIn(leg["book"], ("DK", "FD"))
                self.assertIn(leg["tier"], ("A", "B"))
                if leg["tier"] == "A":
                    self.assertGreaterEqual(leg["edge"], model.A_TIER_EDGE)
                    self.assertEqual(leg["flags"], [])
                else:
                    self.assertTrue(leg["flags"] or leg["edge"] < model.A_TIER_EDGE)
                self.assertTrue(leg["reasoning"])

    def test_a_known_leg(self):
        leg = next(l for l in self.result["legs"] if l["player"] == "Kyren Williams" and l["market"] == "rush attempts")
        self.assertEqual((leg["side"], leg["line"], leg["book"], leg["price"]), ("under", 12.5, "DK", 104))
        fair_under = model.devig_two_way(-132, 104)[1]
        self.assertAlmostEqual(leg["implied_prob"], fair_under, places=3)
        model_under = model.count_over_under(12.5, leg["average"], model.DISPERSION["rush_att"])[1]
        self.assertAlmostEqual(leg["model_prob"], model_under, places=2)
        self.assertEqual(leg["tier"], "A")

    def test_touchdown_prices_have_the_vig_scaled_out(self):
        priced = [l for l in self.result["legs"] + self.result["skips"] if l["market"] == "anytime TD"]
        self.assertTrue(priced)
        for leg in priced:
            self.assertLess(leg["implied_prob"], model.american_to_prob(leg["price"]))

    def test_small_roles_are_not_priced(self):
        self.assertTrue(any("role is too small" in note for note in self.result["notes"]))
        self.assertFalse([l for l in self.result["legs"] if l["player"] in ("CJ Daniels", "Max Klare", "Mark Redman")])

    def test_a_teammate_out_inside_the_window_is_flagged(self):
        # Puka Nacua is out but played in two of the Rams' last three games, so target shares there describe a
        # different line-up: every Rams leg that rests on a target share says so and cannot be A tier
        flagged = [l for l in self.result["legs"] if any("Puka Nacua" in flag for flag in l["flags"])]
        self.assertTrue(flagged)
        for leg in flagged:
            self.assertEqual(leg["team"], "LA")
            self.assertIn(leg["market"], ("receptions", "receiving yards", "anytime TD"))
            self.assertEqual(leg["tier"], "B")
        rams_catches = [l for l in self.result["legs"] if l["team"] == "LA" and l["market"] in ("receptions", "receiving yards")]
        self.assertEqual({l["id"] for l in rams_catches}, {l["id"] for l in flagged if l["market"] != "anytime TD"})

    def test_quarterback_touchdowns_are_not_priced(self):
        quarterbacks = {p["name"] for p in self.result["projections"] if p["position"] == "QB"}
        posted = set(self.props[self.props["market"] == "player_anytime_td"]["player"])
        self.assertTrue(quarterbacks & posted)  # the books do post them, so this checks something
        everything = self.result["legs"] + self.result["skips"] + self.result["priced"]
        self.assertFalse([row for row in everything if row["player"] in quarterbacks])
        self.assertNotIn("QB", model.MARKETS["player_anytime_td"]["positions"])
        self.assertTrue(any(f"{len(quarterbacks & posted)} quarterback anytime TD props were not priced" in note
                            for note in self.result["notes"]))

    def test_a_leg_the_two_models_disagree_on_is_flagged_and_kept_out_of_the_a_tier(self):
        flipped = [l for l in self.result["legs"] if not l["literal_agrees"]]
        self.assertTrue(flipped)
        for leg in self.result["legs"]:
            with self.subTest(leg=leg["id"]):
                if leg["side"] == "yes":
                    expected = leg["literal_prob"] > leg["implied_prob"]
                else:
                    expected = (leg["model_prob"] > 0.5) == (leg["literal_prob"] > 0.5)
                self.assertEqual(leg["literal_agrees"], expected)
                self.assertEqual(model.FLIP_FLAG in leg["flags"], not expected)
                if not expected:
                    self.assertEqual(leg["tier"], "B")
        # the known case: the rules as written lean over on Matthew Golden's catches, the calibrated model under
        golden = next(l for l in self.result["legs"] if l["player"] == "Matthew Golden" and l["market"] == "receptions")
        self.assertEqual(golden["side"], "under")
        self.assertFalse(golden["literal_agrees"])
        self.assertIn("calibration flips the literal lean", golden["flags"])
        self.assertEqual(golden["tier"], "B")
        self.assertGreaterEqual(golden["edge"], model.A_TIER_EDGE)  # the edge alone would have made it A tier

    def test_the_result_can_be_written_as_json(self):
        # board.py writes legs, skips, gated players and the slate to docs/picks.json; a numpy value in any of
        # them stops the whole run
        lines = self.lines.copy()
        lines["home_ml"], lines["away_ml"] = [-143, -146], [121, 124]
        for result in (self.result, self.price(lines=lines)):
            text = json.dumps({key: result[key] for key in ("games", "legs", "skips", "gated", "notes", "priced")})
            self.assertEqual(len(json.loads(text)["legs"]), len(result["legs"]))
        for leg in self.result["legs"]:
            self.assertIs(type(leg["literal_agrees"]), bool)

    def test_moneylines_are_carried_for_ticket_anchors(self):
        self.assertEqual(self.result["games"][0]["moneylines"], {})  # the cached lines were pulled before moneylines were
        lines = self.lines.copy()
        lines["home_ml"] = [-143, -146]
        lines["away_ml"] = [121, 124]
        money = self.price(lines=lines)["games"][0]["moneylines"]
        self.assertEqual(set(money), {"GB", "LA"})
        self.assertEqual(money["LA"]["DK"]["price"], -143)
        self.assertEqual(money["GB"]["FD"]["price"], 124)
        for book in ("DK", "FD"):
            self.assertAlmostEqual(money["LA"][book]["fair"] + money["GB"][book]["fair"], 1.0, places=3)
        self.assertAlmostEqual(money["LA"]["DK"]["fair"], model.devig_two_way(-143, 121)[0], places=4)
        # a book with only one side posted gives no moneyline for either team
        lines.loc[lines["book"] == "fanduel", "away_ml"] = None
        self.assertEqual(set(self.price(lines=lines)["games"][0]["moneylines"]["LA"]), {"DK"})

    def test_an_empty_window_gives_an_empty_board(self):
        result = self.price(props=self.props.iloc[0:0], lines=self.lines.iloc[0:0])
        self.assertEqual((result["games"], result["legs"], result["skips"], result["gated"]), ([], [], [], []))

    def test_every_leg_carries_the_literal_probability(self):
        for leg in self.result["legs"]:
            self.assertTrue(0.0 < leg["literal_prob"] < 1.0)
        golden = next(l for l in self.result["legs"] if l["player"] == "Matthew Golden" and l["market"] == "receptions")
        literal_mean = model.project_player(self.tables, self.ids["Matthew Golden"], "GB", "LA", self.kick, -2.5, 44.0)["literal"]["rec"]
        self.assertAlmostEqual(golden["literal_prob"], model.count_over_under(golden["line"], literal_mean, 1.0)[1], places=3)
        self.assertLess(golden["literal_prob"], 0.5)  # the rules as written lean over here; the calibrated model leans under
        self.assertGreater(golden["model_prob"], 0.5)

    def test_rooting_conflict_marks_unders_on_a_rooted_team_and_nothing_else(self):
        plain = self.result  # priced with no rooting teams
        self.assertFalse(any(l["rooting_conflict"] for l in plain["legs"]))
        rooted = model.price_slate(self.tables, self.props, self.lines, self.status, rooting=frozenset({"GB", "MIL"}))
        self.assertEqual(len(rooted["legs"]), len(plain["legs"]))  # tagged, never removed
        for before, after in zip(plain["legs"], rooted["legs"]):
            self.assertEqual((before["id"], before["tier"], before["edge"]), (after["id"], after["tier"], after["edge"]))
        for leg in rooted["legs"]:
            expected = leg["team"] == "GB" and leg["side"] == "under"
            self.assertEqual(leg["rooting_conflict"], expected)
            self.assertEqual(leg["tags"], ["rooting conflict"] if expected else [])
        self.assertTrue(any(l["rooting_conflict"] for l in rooted["legs"]))

    def test_legs_are_grouped_by_the_game_script_that_helps_them(self):
        for leg in self.result["legs"]:
            ahead = leg["correlation_group"].split(": ")[1].replace(" ahead", "")
            if leg["market"] in ("rush attempts", "rush yards"):
                self.assertEqual(ahead, leg["team"] if leg["side"] == "over" else leg["opponent"])
            elif leg["market"] in ("receptions", "receiving yards"):
                self.assertEqual(ahead, leg["opponent"] if leg["side"] == "over" else leg["team"])
            else:
                self.assertEqual(ahead, leg["team"])

    # ---- the injury gate

    def with_player_status(self, name: str, team: str, state: str, practice: dict | None = None) -> dict:
        status = copy.deepcopy(self.status)
        status["players"] = [p for p in status["players"] if p["name"] != name]
        status["players"].append({
            "player_key": self.ids[name], "gsis_id": self.ids[name], "espn_id": None, "name": name, "team": team,
            "position": "RB", "status": state, "designation": state.title(), "injury": "Ankle", "note_utc": None,
            "source": "test", "practice": practice or {"seen": [], "latest": None, "none_this_week": None}})
        return status

    def test_a_player_who_is_out_is_dropped(self):
        result = self.price(status=self.with_player_status("Kyren Williams", "LA", "out"))
        self.assertFalse([l for l in result["legs"] if l["player"] == "Kyren Williams"])
        self.assertTrue(any(g["reason"] == "Kyren Williams is out" for g in result["gated"]))

    def test_questionable_without_practice_is_dropped(self):
        none = {"seen": [{"date": "2026-11-24", "level": "dnp", "source": "espn_note"}], "latest": "dnp", "none_this_week": True}
        result = self.price(status=self.with_player_status("Kyren Williams", "LA", "questionable", none))
        self.assertFalse([l for l in result["legs"] if l["player"] == "Kyren Williams"])
        self.assertTrue(any("has not practised" in g["reason"] for g in result["gated"]))

    def officially_inactive(self, name: str, **changes) -> dict:
        """The fixture's status with one player put on the official inactives, as fetch_status marks him."""
        status = copy.deepcopy(self.status)
        found = [p for p in status["players"] if p["name"] == name]
        if found:
            found[0].update(status="out", designation="Inactive", source="official inactives", official_inactive=True,
                            was=found[0]["status"], **changes)
        else:
            status["players"].append({"player_key": self.ids[name], "gsis_id": self.ids[name], "espn_id": None, "name": name,
                                      "team": "LA", "position": "RB", "status": "out", "designation": "Inactive", "injury": None,
                                      "note_utc": None, "source": "official inactives", "official_inactive": True, "was": "active",
                                      "practice": {"seen": [], "latest": None, "none_this_week": None}, **changes})
        return status

    def test_the_official_inactives_turn_may_return_into_out(self):
        # Wednesday 2026-11-25: Josh Jacobs was on the official list at 4:30 PM and the 4:45 PM board still said "may return"
        def jacobs(result):
            return sorted({flag for leg in result["legs"] for flag in leg["flags"] if "Josh Jacobs" in flag})

        self.assertEqual(jacobs(self.result), ["role change: Josh Jacobs missed the last 1 and may return"])
        inactive = self.price(status=self.officially_inactive("Josh Jacobs"))
        self.assertEqual(jacobs(inactive), ["role change: Josh Jacobs is out but played in 2 of the last 3 games"])
        # the same when the status file could only match him by name (no nflverse id)
        by_name = self.price(status=self.officially_inactive("Josh Jacobs", gsis_id=None, player_key="espn:4047365"))
        self.assertEqual(jacobs(by_name), ["role change: Josh Jacobs is out but played in 2 of the last 3 games"])

    def test_a_player_on_the_official_inactives_has_his_legs_dropped_and_the_reason_says_so(self):
        self.assertTrue([l for l in self.result["legs"] if l["player"] == "Kyren Williams"])
        result = self.price(status=self.officially_inactive("Kyren Williams"))
        self.assertFalse([l for l in result["legs"] if l["player"] == "Kyren Williams"])
        reasons = {g["reason"] for g in result["gated"] if g["player"] == "Kyren Williams"}
        self.assertEqual(reasons, {"Kyren Williams is on the official inactives list"})
        self.assertEqual(model._availability({"status": "out", "official_inactive": True}), ("is on the official inactives list", None))
        self.assertEqual(model._availability({"status": "out"}), ("is out", None))  # any other "out" reads as before

    LIMITED = {"seen": [{"date": "2026-11-24", "level": "limited", "source": "espn_note"}], "latest": "limited", "none_this_week": False}
    NO_PRACTICE = {"seen": [{"date": "2026-11-24", "level": "dnp", "source": "espn_note"}], "latest": "dnp", "none_this_week": True}

    def cleared(self, name: str, practice: dict) -> dict:
        """The fixture's status with a questionable player the official inactives cleared, as fetch_status leaves it."""
        status = self.with_player_status(name, "LA", "questionable", practice)
        status["players"][-1].update(status="active", was="questionable", cleared_by_inactives=True)
        return status

    def test_a_cleared_questionable_player_keeps_a_note_not_a_flag(self):
        def kyren(result):
            return {leg["market"]: leg for leg in result["legs"] if leg["player"] == "Kyren Williams"}

        flagged = kyren(self.price(status=self.with_player_status("Kyren Williams", "LA", "questionable", self.LIMITED)))
        self.assertTrue(flagged)
        for leg in flagged.values():  # before the list is read: questionable, flagged, marked down
            self.assertEqual((leg["status"], leg["tier"]), ("questionable", "B"))
            self.assertTrue(any(flag.startswith("questionable (") for flag in leg["flags"]))
            self.assertNotIn("active, was questionable", leg["tags"])
        cleared = kyren(self.price(status=self.cleared("Kyren Williams", self.LIMITED)))
        self.assertEqual(set(cleared), set(flagged))  # the same legs
        for leg in cleared.values():
            self.assertEqual(leg["status"], "active")
            self.assertIn("active, was questionable", leg["tags"])
            self.assertFalse(any(flag.startswith("questionable") for flag in leg["flags"]))
            self.assertEqual(leg["tier"], "A" if leg["edge"] >= model.A_TIER_EDGE and not leg["flags"] else "B")
        self.assertEqual(cleared["rush attempts"]["tier"], "A")  # the flag was the only thing marking it down
        self.assertEqual(model._status_note({"status": "active", "cleared_by_inactives": True}), "active, was questionable")
        for entry in ({"status": "questionable"}, {"status": "active"}, None):
            self.assertIsNone(model._status_note(entry))

    def test_a_cleared_player_who_did_not_practise_is_back_on_the_board(self):
        dropped = self.price(status=self.with_player_status("Kyren Williams", "LA", "questionable", self.NO_PRACTICE))
        self.assertFalse([leg for leg in dropped["legs"] if leg["player"] == "Kyren Williams"])
        back = self.price(status=self.cleared("Kyren Williams", self.NO_PRACTICE))
        legs = [leg for leg in back["legs"] if leg["player"] == "Kyren Williams"]
        self.assertTrue(legs)
        self.assertTrue(all("active, was questionable" in leg["tags"] for leg in legs))
        self.assertFalse([gate for gate in back["gated"] if gate["player"] == "Kyren Williams"])

    def test_a_cleared_starting_qb_leaves_a_note_on_his_teammates_legs(self):
        status = copy.deepcopy(self.status)
        status["players"].append({"player_key": self.ids["Matthew Stafford"], "gsis_id": self.ids["Matthew Stafford"], "espn_id": None,
                                  "name": "Matthew Stafford", "team": "LA", "position": "QB", "status": "questionable",
                                  "designation": "Questionable", "injury": "Back", "note_utc": None, "source": "test",
                                  "practice": self.LIMITED})
        status["teams"]["LA"]["starting_qb"].update(status="questionable", gsis_id=self.ids["Matthew Stafford"])
        rams = lambda result: [leg for leg in result["legs"] if leg["team"] == "LA"]  # noqa: E731
        flagged = rams(self.price(status=status))
        self.assertTrue(flagged)
        self.assertTrue(all(any(flag.startswith("QB Matthew Stafford questionable") for flag in leg["flags"]) for leg in flagged))
        status["players"][-1].update(status="active", was="questionable", cleared_by_inactives=True)
        status["teams"]["LA"]["starting_qb"].update(status="active", cleared_by_inactives=True)
        result = self.price(status=status)
        for leg in rams(result):
            self.assertFalse(any(flag.startswith("QB ") for flag in leg["flags"]))
            self.assertIn("QB Matthew Stafford active, was questionable", leg["tags"])
        self.assertFalse([leg for leg in result["legs"] if leg["team"] == "GB" and any(tag.startswith("QB ") for tag in leg["tags"])])

    def test_a_cleared_teammate_returns_instead_of_may_return(self):
        status = copy.deepcopy(self.status)
        next(p for p in status["players"] if p["name"] == "Josh Jacobs").update(status="active", was="questionable", cleared_by_inactives=True)
        flags = {flag for leg in self.price(status=status)["legs"] for flag in leg["flags"] if "Josh Jacobs" in flag}
        self.assertEqual(flags, {"role change: Josh Jacobs missed the last 1 and returns: he is not on the official inactives"})

    def test_questionable_with_practice_is_kept_but_marked(self):
        limited = {"seen": [{"date": "2026-11-24", "level": "limited", "source": "espn_note"}], "latest": "limited",
                   "none_this_week": False}
        result = self.price(status=self.with_player_status("Kyren Williams", "LA", "questionable", limited))
        legs = [l for l in result["legs"] if l["player"] == "Kyren Williams"]
        self.assertTrue(legs)
        for leg in legs:
            self.assertEqual(leg["status"], "questionable")
            self.assertEqual(leg["tier"], "B")
            self.assertTrue(any(flag.startswith("questionable") for flag in leg["flags"]))

    def test_starting_qb_out_drops_his_whole_offense(self):
        status = copy.deepcopy(self.status)
        status["teams"]["LA"]["starting_qb"]["status"] = "out"
        result = self.price(status=status)
        self.assertFalse([l for l in result["legs"] if l["team"] == "LA"])
        self.assertTrue([l for l in result["legs"] if l["team"] == "GB"])
        self.assertTrue(any("starting QB Matthew Stafford is out" in g["reason"] for g in result["gated"]))

    def test_no_status_data_keeps_legs_out_of_the_a_tier(self):
        result = self.price(status={"players": [], "teams": {}})
        self.assertTrue(result["legs"])
        for leg in result["legs"]:
            self.assertEqual(leg["tier"], "B")
            self.assertTrue(any(flag.startswith("no status data") for flag in leg["flags"]))

    # ---- the blowout rule

    def test_blowout_swaps_the_main_yardage_line_for_a_lower_alt(self):
        lines = self.lines.copy()
        lines["home_spread"] = -10.5  # Rams as 10.5-point favourites
        template = self.props[(self.props["player"] == "Kyren Williams") & (self.props["market"] == "player_rush_yds")
                              & (self.props["side"] == "Over")].iloc[0]
        alts = [{**template.to_dict(), "market": "player_rush_yds_alternate", "book": "draftkings", "line": line, "price": price}
                for line, price in ((44.5, -110), (34.5, -150), (24.5, -260))]
        # the alt prices were chosen against the model's own volume; the volume anchor has tests of its own
        with mock.patch.object(model, "VOLUME_ANCHOR", 0.0):
            result = self.price(lines=lines, props=pd.concat([self.props, pd.DataFrame(alts)], ignore_index=True))
        self.assertTrue(result["games"][0]["blowout"])
        self.assertEqual(result["games"][0]["favorite"], "LA")

        kyren = [l for l in result["legs"] if l["player"] == "Kyren Williams"]
        self.assertFalse([l for l in kyren if l["market"] == "rush yards"])  # the main line is not used
        alt = [l for l in kyren if l["market"] == "rush yards (alt line)"]
        self.assertEqual(len(alt), 1)
        self.assertEqual(alt[0]["side"], "over")
        self.assertLess(alt[0]["line"], 55.5)
        self.assertGreaterEqual(alt[0]["edge"], model.MIN_EDGE)
        self.assertEqual(alt[0]["tier"], "B")
        self.assertTrue(any(flag.startswith("blowout") for flag in alt[0]["flags"]))
        # the main line the model leaned under on is swapped for an alt over, and an over is on hold
        self.assertEqual([flag for flag in alt[0]["flags"] if flag.startswith(model.HOLD_FLAG)],
                         [model.hold_flag("player_rush_yds", "over")])
        self.assertIn("Blowout rule", alt[0]["reasoning"])
        self.assertEqual(alt[0]["correlation_group"], "GB@LA: LA ahead")  # an alt over is a rush yards over
        # no Rams starter keeps a main yardage line
        starters = [l for l in result["legs"] if l["team"] == "LA" and l["starter"]
                    and l["market"] in ("rush yards", "receiving yards")]
        self.assertFalse(starters)
        # touchdown legs and the underdog's legs are untouched by the rule
        self.assertTrue([l for l in result["legs"] if l["team"] == "GB" and l["market"] == "receiving yards"])
        self.assertTrue([l for l in result["legs"] + result["skips"] if l["team"] == "LA" and l["market"] == "anytime TD"])

    # ---- quotes: what every book offers each player now, which board.py's closing log reads

    def test_quotes_say_what_each_leg_says_at_its_own_book(self):
        quotes = self.result["quotes"]
        self.assertTrue(self.result["legs"])
        for leg in self.result["legs"]:
            with self.subTest(leg=leg["id"]):
                quote = quotes[(leg["game_id"], leg["player_id"], leg["market_key"])][leg["book"]]
                self.assertEqual((quote["line"], quote["prices"][leg["side"]]), (leg["line"], leg["price"]))
                self.assertAlmostEqual(quote["implied"][leg["side"]], leg["implied_prob"], places=4)

    def test_quotes_cover_every_priced_player_at_both_books_whether_or_not_he_is_a_leg(self):
        quotes = self.result["quotes"]
        legs = {(leg["game_id"], leg["player_id"], leg["market_key"]) for leg in self.result["legs"]}
        self.assertTrue(set(quotes) - legs)  # priced with no edge today: still quoted, so a leg that stops being one can be followed
        self.assertEqual({book for books in quotes.values() for book in books}, {"DK", "FD"})
        self.assertEqual({market for _, _, market in quotes}, set(model.MARKETS))
        for (_, _, market), books in quotes.items():
            for quote in books.values():
                self.assertEqual(set(quote), {"line", "prices", "implied", "alts"})
                self.assertTrue(all(isinstance(price, int) for price in quote["prices"].values()))
                if market == "player_anytime_td":
                    self.assertEqual((set(quote["prices"]), quote["line"]), ({"yes"}, None))
                    self.assertLess(quote["implied"]["yes"], model.american_to_prob(quote["prices"]["yes"]))  # the vig is off
                elif {"over", "under"} <= set(quote["prices"]):
                    self.assertAlmostEqual(quote["implied"]["over"] + quote["implied"]["under"], 1.0)

    def test_the_quotes_change_nothing_that_is_priced(self):
        again = self.price()
        for key in ("legs", "skips", "priced", "td_lines", "volume_lines"):
            self.assertEqual(json.dumps(again[key], sort_keys=True, default=str), json.dumps(self.result[key], sort_keys=True, default=str))
        self.assertEqual(again["quotes"], self.result["quotes"])

    def test_prices_the_quotes_cannot_take_in_never_stop_the_pricing(self):
        self.assertEqual(self.result["quotes_unread"], {})
        with mock.patch.object(model, "_quotes", side_effect=ValueError("cannot convert float NaN to integer")):
            result = self.price()
        for key in ("legs", "skips", "priced", "td_lines", "volume_lines"):
            self.assertEqual(json.dumps(result[key], sort_keys=True, default=str), json.dumps(self.result[key], sort_keys=True, default=str))
        self.assertEqual(result["quotes"], {})
        self.assertEqual(set(result["quotes_unread"]), set(self.result["quotes"]))  # every player market, each with its reason
        self.assertEqual(set(result["quotes_unread"].values()), {"ValueError: cannot convert float NaN to integer"})

    def test_quotes_follow_an_alt_leg_at_its_own_alt_line(self):
        lines = self.lines.copy()
        lines["home_spread"] = -10.5
        template = self.props[(self.props["player"] == "Kyren Williams") & (self.props["market"] == "player_rush_yds")
                              & (self.props["side"] == "Over")].iloc[0]
        alts = [{**template.to_dict(), "market": "player_rush_yds_alternate", "book": "draftkings", "line": line, "price": price}
                for line, price in ((44.5, -110), (34.5, -150), (24.5, -260))]
        with mock.patch.object(model, "VOLUME_ANCHOR", 0.0):
            result = self.price(lines=lines, props=pd.concat([self.props, pd.DataFrame(alts)], ignore_index=True))
        alt = next(l for l in result["legs"] if l["player"] == "Kyren Williams" and l["market"] == "rush yards (alt line)")
        quote = result["quotes"][(alt["game_id"], alt["player_id"], "player_rush_yds")]
        self.assertEqual(sorted(quote["DK"]["alts"]), [24.5, 34.5, 44.5])
        self.assertEqual(quote.get("FD", {}).get("alts", {}), {})  # only DraftKings posted alt lines here
        rung = quote["DK"]["alts"][alt["line"]]
        self.assertEqual(rung["price"], alt["price"])
        self.assertAlmostEqual(rung["implied"], alt["implied_prob"], places=4)  # the main market's margin taken off, as the leg has it
        self.assertEqual(quote["DK"]["line"], 55.5)  # the main line is still there beside the alt lines

    def test_blowout_with_no_alt_line_skips_the_main_line_and_says_why(self):
        lines = self.lines.copy()
        lines["home_spread"] = -10.5
        result = self.price(lines=lines)  # the cached props hold no alt lines
        self.assertFalse([l for l in result["legs"] if l["player"] == "Kyren Williams" and "rush yards" in l["market"]])
        skipped = [s for s in result["skips"] if s["player"] == "Kyren Williams" and s["market"] == "rush yards"]
        self.assertEqual(len(skipped), 1)
        self.assertEqual(skipped[0]["kind"], "blowout")
        self.assertIn("Blowout rule: LA are favoured by 10.5", skipped[0]["reason"])
        self.assertIn("No alt line with a 5% edge was priced", skipped[0]["reason"])

    # ---- volume: the books' attempts and receptions lines

    def kyren(self, market: dict | None) -> dict:
        return model.project_player(self.tables, self.ids["Kyren Williams"], "LA", "GB", self.kick, 2.5, 44.0, market=market)

    def test_the_books_attempts_and_receptions_lines_become_an_average(self):
        rows = self.props[self.props["player"] == "Kyren Williams"]
        found = model.market_volume(rows)
        # DraftKings alone posts rush attempts: over 12.5 at -132, under at +104
        fair_over = model.devig_two_way(-132, 104)[0]
        self.assertAlmostEqual(found["rush_att"], model.market_mean("rush_att", 12.5, fair_over))
        over, under = model.count_over_under(12.5, found["rush_att"], model.DISPERSION["rush_att"])
        self.assertAlmostEqual(over / (over + under), fair_over, places=6)
        # both books post receptions: the two averages are averaged
        each = [model.market_mean("rec", offer["line"], model.devig_two_way(offer["over"], offer["under"])[0])
                for offer in model._offers(rows[rows["market"] == "player_receptions"]).values()]
        self.assertEqual(len(each), 2)
        self.assertAlmostEqual(found["rec"], sum(each) / 2)
        self.assertEqual(model.market_volume(rows[rows["market"] == "player_rush_yds"]), {})

    def test_yards_and_touchdowns_are_priced_on_volume_moved_toward_the_book(self):
        market = {"rush_att": 15.0, "rec": 2.0}
        own = self.kyren(None)
        with mock.patch.object(model, "VOLUME_ANCHOR", 0.25):
            moved = self.kyren(market)
            why = model._reasoning("rush_yds", "under", 55.5, moved, {"fav": {"LA": 2.5}})
        carries = moved["volume"]["rush_att"]
        self.assertAlmostEqual(carries["model"], own["rush_att"])
        self.assertAlmostEqual(carries["used"], own["rush_att"] + 0.25 * (15.0 - own["rush_att"]))
        self.assertAlmostEqual(moved["rush_att"], own["rush_att"])  # the attempts market keeps the model's own number
        self.assertAlmostEqual(moved["rec"], own["rec"])
        self.assertAlmostEqual(moved["rush_yds"], model._calibrate("rush_yds", model._uncalibrate("rush_att", carries["used"]) * own["ypc"]))
        catches = moved["volume"]["rec"]
        self.assertAlmostEqual(moved["rec_yds"], model._calibrate(
            "rec_yds", model._uncalibrate("rec", catches["used"]) / own["catch_rate"] * own["ypt"]))
        self.assertEqual(moved["literal"], own["literal"])  # the rules as written never see the book
        self.assertNotAlmostEqual(moved["td"], own["td"])
        with mock.patch.object(model, "VOLUME_ANCHOR", 0.0):
            self.assertAlmostEqual(self.kyren(market)["rush_yds"], own["rush_yds"])
        self.assertIn(f"{carries['used']:.1f} carries at", why)  # the yards reasoning names the carries it was priced on
        self.assertIn(f"Volume moved 25% of the way to the market: {carries['model']:.1f} carries to {carries['used']:.1f} "
                      "(the book's line says 15.0).", why)

    # ---- touchdowns: the red-zone prior and longshots

    def test_roles_rank_teammates_by_carries_or_targets(self):
        roles = model.team_roles(self.tables, "LA", self.kick)
        self.assertEqual({name: roles[self.ids[name]] for name in ("Kyren Williams", "Blake Corum", "Puka Nacua", "Davante Adams", "Colby Parkinson")},
                         {"Kyren Williams": "RB1", "Blake Corum": "RB2", "Puka Nacua": "WR1", "Davante Adams": "WR2", "Colby Parkinson": "TE1"})
        self.assertLessEqual(set(roles.values()), {"RB1", "RB2", "WR1", "WR2", "WR3", "TE1", "TE2"})
        self.assertEqual(model.role_of(self.tables, "00-0000000", "LA", "TE", self.kick), "TE2")  # no games for LA yet
        self.assertIsNone(model.role_of(self.tables, self.ids["Kyren Williams"], "LA", "QB", self.kick))

    def test_role_priors_come_from_earlier_games_within_the_limits(self):
        priors = model.role_priors(self.tables, self.kick)
        self.assertTrue(priors)
        for role, (typical, strength) in priors.items():
            self.assertTrue(0 < typical < 1, role)
            self.assertTrue(model.KAPPA_LIMITS[0] <= strength <= model.KAPPA_LIMITS[1], role)
        self.assertEqual(model.role_priors(self.tables, pd.Timestamp("2026-09-01T00:00:00Z")), {})  # nothing before the season

    def test_red_zone_share_is_pulled_toward_his_roles_prior(self):
        kyren = self.kyren(None)
        self.assertEqual((kyren["role"], kyren["rz_prior"]), ("RB1", model.role_priors(self.tables, self.kick)["RB1"]))
        self.assertAlmostEqual(kyren["rz_share"], model.shrink_share(kyren["rz_raw"], kyren["rz_plays"], kyren["rz_prior"]))
        self.assertAlmostEqual(kyren["literal"]["td"], kyren["rz_raw"] * kyren["team_tds"])  # the rules as written keep his own
        with mock.patch.object(model, "RED_ZONE_PRIOR", False):
            plain = self.kyren(None)
        self.assertAlmostEqual(plain["rz_share"], plain["rz_raw"])
        self.assertNotAlmostEqual(plain["td"], kyren["td"])

    def test_a_touchdown_longer_than_plus_500_is_never_a_tier(self):
        props = self.props.copy()
        props.loc[(props["player"] == "Tucker Kraft") & (props["market"] == "player_anytime_td"), "price"] = 650
        with mock.patch.object(model, "TD_ANCHOR", 0.0):  # the formula's own number, where his edge is A-tier size
            result = self.price(props=props)
        kraft = next(l for l in result["legs"] if l["player"] == "Tucker Kraft" and l["market"] == "anytime TD")
        self.assertEqual((kraft["price"], kraft["tier"], kraft["flags"]), (650, "B", [model.LONGSHOT_FLAG]))  # one flag, not two
        self.assertGreaterEqual(kraft["edge"], model.A_TIER_EDGE)  # A tier on its edge alone, with no other flag
        self.assertTrue(0 < kraft["touch_share"] < 1 and 0 <= kraft["target_share"] < 1)
        props.loc[(props["player"] == "Tucker Kraft") & (props["market"] == "player_anytime_td"), "price"] = 500
        with mock.patch.object(model, "TD_ANCHOR", 0.0):
            at_500 = [l for l in self.price(props=props)["legs"] if l["player"] == "Tucker Kraft" and l["market"] == "anytime TD"]
        self.assertTrue(at_500)
        self.assertFalse([l for l in at_500 if model.LONGSHOT_FLAG in l["flags"]])  # +500 itself is not a longshot
        self.assertEqual(at_500[0]["flags"], [model.td_range_flag(500)])  # but it is in a range the model has not proven

    # ---- touchdowns against the books: the blend, the unproven price ranges, the price log

    def corum_td(self, price: int | None = None) -> dict:
        """Blake Corum's anytime TD leg on the cached game (DK +145, FD +130), or with both books moved to `price`."""
        props = self.props.copy()
        if price is not None:
            props.loc[(props["player"] == "Blake Corum") & (props["market"] == "player_anytime_td"), "price"] = price
        return next(l for l in self.price(props=props)["legs"] if l["player"] == "Blake Corum" and l["market"] == "anytime TD")

    def test_a_touchdown_is_priced_halfway_to_the_books(self):
        # +195 at both books: at the cached game's own prices the halfway chance is not 5% over the book (the next test)
        with mock.patch.object(model, "TD_ANCHOR", 0.0):
            own = self.corum_td(195)
        corum = self.corum_td(195)
        self.assertEqual(len(corum["offers"]), 2)
        books = sum(offer["implied_prob"] for offer in corum["offers"]) / 2  # DraftKings and FanDuel with the vig removed
        self.assertAlmostEqual(corum["model_prob"], own["model_prob"] + 0.5 * (books - own["model_prob"]), places=3)
        self.assertLess(corum["model_prob"], own["model_prob"])
        self.assertAlmostEqual(corum["edge"], corum["model_prob"] - corum["implied_prob"], places=3)
        self.assertEqual(corum["implied_prob"], own["implied_prob"])  # the book's side of the edge is not touched
        self.assertEqual(corum["literal_prob"], own["literal_prob"])  # and the rules as written never see the book
        self.assertIn(f"The formula gives {own['model_prob']:.0%} to score", corum["reasoning"])
        self.assertIn(f"Moved 50% of the way to the books' {books:.0%}: {corum['model_prob']:.0%}.", corum["reasoning"])
        self.assertNotIn("of the way to the books'", own["reasoning"])

    def test_the_move_from_a_quarter_to_halfway_costs_a_touchdown_its_tier_or_its_place(self):
        """The blend went from 25% to 50% on 2026-12-18. The formula's chance is above the books' on every TD leg, so
        the larger move takes edge off each one: an A tier leg can become B tier, and a B tier leg can leave the board."""
        with mock.patch.object(model, "TD_ANCHOR", 0.25):
            was, listed = self.corum_td(195), self.corum_td()  # +195 at both books, and the game's own DK +145 and FD +130
        now = self.corum_td(195)
        self.assertEqual((was["tier"], was["flags"], now["tier"], now["flags"]), ("A", [], "B", []))
        self.assertTrue(now["edge"] < model.A_TIER_EDGE <= was["edge"])
        for key in ("id", "book", "price", "implied_prob", "literal_prob", "projection"):
            self.assertEqual(was[key], now[key], key)  # the same bet at the same book: only the chance it is priced at moved
        self.assertAlmostEqual(was["edge"] - now["edge"], was["model_prob"] - now["model_prob"], places=3)
        self.assertEqual((listed["book"], listed["price"], listed["tier"], listed["flags"]), ("DK", 145, "B", []))
        self.assertTrue(model.MIN_EDGE <= listed["edge"] < model.A_TIER_EDGE)
        self.assertFalse([l for l in self.result["legs"] if l["market"] == "anytime TD"])  # at 50% his leg is gone, and no other came
        line = next(l for l in self.result["td_lines"] if l["player"] == "Blake Corum" and l["book"] == "DK")
        self.assertTrue(0 < line["model_prob"] - line["fair_prob"] < model.MIN_EDGE)  # still ahead of the book, by less than a leg needs
        self.assertLess(line["model_prob"], listed["model_prob"])
        self.assertEqual(line["fair_prob"], listed["implied_prob"])
        self.assertFalse([s for s in self.result["skips"] if s["player"] == "Blake Corum" and s["market"] == "anytime TD"])  # nor a skip

    def test_a_touchdown_from_plus_200_up_is_not_a_tier_until_the_model_beats_the_book_there(self):
        with mock.patch.object(model, "TD_ANCHOR", 0.0):  # the formula's own number, where both edges are A-tier size
            longer, shorter = self.corum_td(250), self.corum_td(195)
            with mock.patch.object(model, "TD_OPEN", frozenset(model.TD_BUCKETS)):  # once the back-test opens the range
                opened = self.corum_td(250)
        for leg in (longer, shorter):
            self.assertGreaterEqual(leg["edge"], model.A_TIER_EDGE)  # both are A tier on the edge alone
        self.assertEqual((longer["tier"], longer["flags"]),
                         ("B", ["unproven TD price range (+200 to +500): the model has not beaten the book there"]))
        self.assertEqual((shorter["tier"], shorter["flags"]), ("A", []))
        self.assertEqual((opened["tier"], opened["flags"]), ("A", []))
        blended = self.corum_td(250)  # and at the blend in force the flag is the same, whatever the edge
        self.assertEqual((blended["tier"], blended["flags"]), (longer["tier"], longer["flags"]))

    # ---- legs on hold

    def test_receptions_are_on_hold_on_both_sides_whatever_the_edge(self):
        flags = {"under": "on hold: receptions unders went 5-14 in A tier through week 13",
                 "over": "on hold: receptions overs went 14-23 through week 13"}
        receptions = [l for l in self.result["legs"] if l["market"] == "receptions"]
        self.assertTrue([l for l in receptions if l["side"] == "under"])
        for leg in receptions:
            with self.subTest(leg=leg["id"]):
                self.assertEqual(leg["tier"], "B")
                self.assertIn(flags[leg["side"]], leg["flags"])
        self.assertTrue(any(leg["edge"] >= model.A_TIER_EDGE for leg in receptions))  # at least one would have been A tier on its edge
        others = [l for l in self.result["legs"] if l["market"] != "receptions"]
        self.assertTrue(others)
        self.assertEqual({l["side"] for l in others}, {"under"})  # this board's other legs are unders (no TD is 5% over the book at the 50% blend)
        self.assertFalse([l for l in others if any(f.startswith(model.HOLD_FLAG) for f in l["flags"])])  # and none of those is touched
        for side, flag in flags.items():
            self.assertEqual(model.hold_flag("player_receptions", side), flag)
        self.assertIsNone(model.hold_flag("player_reception_yds", "under"))
        self.assertIsNone(model.hold_flag("player_rush_attempts", "under"))

    # Every over went on hold on 2026-12-18. The fixture's lines make the model lean under, so each test moves one
    # player's line down until the over is an A tier leg on its edge.
    OVERS = {"player_rush_attempts": ("Kyren Williams", 8.5, "on hold: rush attempts overs went 37-64 in the two-season back-test (8-22 in A tier)"),
             "player_rush_yds": ("Kyren Williams", 38.5, "on hold: rush yards overs went 55-65 in the two-season back-test (7-14 in A tier)"),
             "player_reception_yds": ("Matthew Golden", 45.5, "on hold: receiving yards overs went 138-181 in the two-season back-test (30-33 in A tier)")}
    BEFORE_THE_OVERS = {("player_receptions", "under"): "receptions unders went 5-14 in A tier through week 13",
                        ("player_receptions", "over"): "receptions overs went 14-23 through week 13"}

    def with_line(self, player: str, market: str, line: float) -> dict:
        props = self.props.copy()
        props.loc[(props["player"] == player) & (props["market"] == market), "line"] = line
        legs = [l for l in self.price(props=props)["legs"] if l["player"] == player and l["market_key"] == market]
        self.assertEqual(len(legs), 1, (player, market, line))
        return legs[0]

    def test_every_over_is_on_hold_and_its_flag_carries_the_back_test_record(self):
        for market, (player, line, flag) in self.OVERS.items():
            with self.subTest(market=market):
                held = self.with_line(player, market, line)
                self.assertEqual((held["side"], held["line"]), ("over", line))
                self.assertGreaterEqual(held["edge"], model.A_TIER_EDGE)  # A tier on its edge
                self.assertEqual((held["tier"], held["flags"]), ("B", [flag]))  # and B tier for the hold alone
                self.assertEqual(model.hold_flag(market, "over"), flag)
                with mock.patch.object(model, "HELD", self.BEFORE_THE_OVERS):  # the board as it was until 2026-12-18
                    free = self.with_line(player, market, line)
                self.assertEqual((free["tier"], free["flags"]), ("A", []))
                for key in ("id", "side", "line", "book", "price", "model_prob", "implied_prob", "edge", "projection", "reasoning"):
                    self.assertEqual(free[key], held[key], key)  # the same leg at the same numbers: nothing is priced differently

    def test_a_held_over_with_a_smaller_edge_is_still_listed(self):
        leg = self.with_line("Blake Corum", "player_rush_yds", 47.5)
        self.assertEqual(leg["side"], "over")
        self.assertTrue(model.MIN_EDGE <= leg["edge"] < model.A_TIER_EDGE)  # B tier before the hold as well
        self.assertEqual((leg["tier"], leg["flags"]), ("B", [self.OVERS["player_rush_yds"][2]]))

    def test_what_is_on_hold_and_what_is_not(self):
        self.assertEqual(set(model.HELD), {("player_receptions", "under"), ("player_receptions", "over"),
                                           ("player_rush_attempts", "over"), ("player_rush_yds", "over"),
                                           ("player_reception_yds", "over")})
        line_markets = [market for market, spec in model.MARKETS.items() if spec["kind"] != "td"]
        self.assertEqual(len(line_markets), 4)
        for market in line_markets:
            self.assertTrue(model.hold_flag(market, "over").startswith(model.HOLD_FLAG + ": "), market)  # every over
            self.assertEqual(model.hold_flag(market, "under") is not None, market == "player_receptions", market)  # one under
        self.assertIsNone(model.hold_flag("player_anytime_td", "yes"))  # an anytime TD is not an over
        for side in ("over", "under"):
            self.assertIsNone(model.hold_flag("player_anytime_td", side))

    def test_the_holds_leave_every_number_as_it_was(self):
        with mock.patch.object(model, "HELD", {}):
            free = self.price()
        for key in ("priced", "td_lines", "volume_lines", "projections", "gated"):
            self.assertEqual(json.dumps(free[key], sort_keys=True, default=str), json.dumps(self.result[key], sort_keys=True, default=str), key)
        self.assertEqual(free["quotes"], self.result["quotes"])
        bare = lambda rows, words: sorted(json.dumps({k: v for k, v in row.items() if k not in words}, sort_keys=True, default=str)  # noqa: E731
                                          for row in rows)
        self.assertEqual(bare(free["legs"], ("tier", "flags")), bare(self.result["legs"], ("tier", "flags")))  # only a tier and a flag differ
        # a prop skipped as too large to trust names its flags in its reason: the same props are skipped at the same numbers
        self.assertEqual(bare(free["skips"], ("reason",)), bare(self.result["skips"], ("reason",)))
        self.assertTrue(any(model.HOLD_FLAG in skip["reason"] for skip in self.result["skips"]))
        self.assertFalse(any(model.HOLD_FLAG in skip["reason"] for skip in free["skips"]))

    def test_lifting_the_hold_gives_the_tier_back(self):
        held = {l["id"]: l for l in self.result["legs"] if l["market"] == "receptions"}
        with mock.patch.object(model, "HELD", {}):
            free = {l["id"]: l for l in self.price()["legs"] if l["id"] in held}
        self.assertEqual(set(free), set(held))  # the same legs are listed either way: a hold never takes a leg off the board
        for leg_id, leg in free.items():
            with self.subTest(leg=leg_id):
                self.assertEqual(leg["flags"], [f for f in held[leg_id]["flags"] if not f.startswith(model.HOLD_FLAG)])
                self.assertEqual((leg["edge"], leg["model_prob"]), (held[leg_id]["edge"], held[leg_id]["model_prob"]))  # pricing is not touched
                self.assertEqual(leg["tier"], "A" if leg["edge"] >= model.A_TIER_EDGE and not leg["flags"] else "B")

    # ---- the team volume fix, behind its switch

    def test_the_fix_is_off_until_config_json_turns_it_on(self):
        self.assertFalse(model.VOLUME_FIX)
        self.assertIs(common.DEFAULT_CONFIG["volume_fix"], False)
        try:
            for value, expected in ((True, True), (False, False), ("true", False), (1, False), (None, False)):
                model.load_settings({"volume_fix": value})
                self.assertIs(model.VOLUME_FIX, expected, value)  # only a plain true turns it on
            model.load_settings({})
            self.assertFalse(model.VOLUME_FIX)
        finally:
            model.VOLUME_FIX = False

    def test_while_it_is_off_a_player_is_built_on_his_teams_own_last_five_games(self):
        kyren = self.kyren(None)
        self.assertIs(kyren["team_used"], kyren["team_proj"])
        self.assertAlmostEqual(kyren["raw"]["rush_att"], kyren["team_proj"]["runs"] * kyren["carry_share"])
        self.assertAlmostEqual(kyren["rush_att"], model.CALIBRATION["rush_att"][0] + model.CALIBRATION["rush_att"][1] * kyren["raw"]["rush_att"])
        self.assertNotIn("Team volume is the league's average", model._reasoning("rush_att", "under", 12.5, kyren, {"fav": {"LA": 2.5}}))

    def test_with_the_fix_team_volume_is_the_leagues_average_plus_the_spread(self):
        own = self.kyren(None)
        before = self.tables.team_games[self.tables.team_games["kick"] < self.kick]
        league = model.league_volume(self.tables, self.kick)
        self.assertAlmostEqual(league["plays"], before["plays"].mean())
        self.assertAlmostEqual(league["run_rate"], before["rush_att"].sum() / before["plays"].sum())
        self.assertAlmostEqual(league["targets_per_dropback"], before["targets"].sum() / before["dropbacks"].sum())
        self.assertIsNone(model.league_volume(self.tables, pd.Timestamp("2026-09-01T00:00:00Z")))  # nothing before the season
        with mock.patch.object(model, "VOLUME_FIX", True):
            kyren = self.kyren(None)
            why = model._reasoning("rush_att", "under", 12.5, kyren, {"fav": {"LA": 2.5}})
        team = kyren["team_used"]
        self.assertIs(team, kyren["team_proj"]["league"])
        self.assertAlmostEqual(team["run_rate"], league["run_rate"] + model.SCRIPT_SLOPE * 2.5)  # the Rams are 2.5-point favourites
        self.assertAlmostEqual(team["runs"], league["plays"] * team["run_rate"])
        self.assertAlmostEqual(team["targets"], (league["plays"] - team["runs"]) * league["targets_per_dropback"])
        self.assertAlmostEqual(kyren["raw"]["rush_att"], team["runs"] * own["carry_share"])  # his share of the carries is still his own
        self.assertAlmostEqual(kyren["raw"]["targets"], team["targets"] * own["target_share"])
        self.assertAlmostEqual(kyren["rush_att"], model.CALIBRATION_FIX["rush_att"][0] + model.CALIBRATION_FIX["rush_att"][1] * kyren["raw"]["rush_att"])
        self.assertEqual(kyren["literal"], own["literal"])  # the rules as written keep the team's own last five games
        self.assertEqual(kyren["team_proj"]["runs"], own["team_proj"]["runs"])
        self.assertIn("Team volume is the league's average for 2.5-point favourites, not LA's own last five games", why)
        self.assertIn(f"about {team['runs']:.0f} team runs, and he has taken {own['carry_share']:.0%} of LA's", why)

    def test_the_spread_moves_the_leagues_run_rate_and_stops_at_two_touchdowns(self):
        league = model.league_volume(self.tables, self.kick)
        rate = lambda fav: model.project_team(self.tables, "LA", self.kick, fav)["league"]["run_rate"]  # noqa: E731
        self.assertAlmostEqual(rate(0.0), league["run_rate"])
        self.assertAlmostEqual(rate(-7.0), league["run_rate"] - 7 * model.SCRIPT_SLOPE)
        self.assertAlmostEqual(rate(20.0), rate(14.0))

    def test_with_the_fix_receptions_are_anchored_on_the_books_line_and_rush_attempts_are_not(self):
        market = {"rush_att": 15.0, "rec": 2.0}
        with mock.patch.object(model, "VOLUME_FIX", True):
            alone, moved = self.kyren(None), self.kyren(market)
            why = model._reasoning("rec", "under", 2.5, moved, {"fav": {"LA": 2.5}})
        catches = moved["volume"]["rec"]
        self.assertAlmostEqual(catches["model"], alone["rec"])
        self.assertAlmostEqual(moved["rec"], alone["rec"] + model.VOLUME_ANCHOR * (2.0 - alone["rec"]))  # half way to the book, like yards
        self.assertAlmostEqual(moved["rec"], catches["used"])
        self.assertAlmostEqual(moved["rush_att"], alone["rush_att"])  # the attempts market keeps the model's own carries
        self.assertEqual(moved["literal"], alone["literal"])
        self.assertTrue(why.startswith(f"Priced on {moved['rec']:.1f} catches against 2.5"))
        self.assertIn(f"Volume moved 50% of the way to the market: {catches['model']:.1f} catches to {catches['used']:.1f} (the book's line says 2.0).", why)
        off = self.kyren(market)  # with the switch off the receptions market still keeps the model's own number
        self.assertAlmostEqual(off["rec"], off["volume"]["rec"]["model"])

    def test_with_the_fix_the_board_still_follows_its_rules(self):
        with mock.patch.object(model, "VOLUME_FIX", True):
            result = self.price()
        self.assertTrue(result["legs"])
        for leg in result["legs"]:
            with self.subTest(leg=leg["id"]):
                self.assertTrue(model.MIN_EDGE <= leg["edge"] < model.BIG_EDGE)
                self.assertAlmostEqual(leg["edge"], leg["model_prob"] - leg["implied_prob"], places=3)
                if leg["market"] == "receptions":
                    self.assertEqual(leg["tier"], "B")  # the hold does not depend on the switch
        self.assertNotEqual({l["id"]: l["model_prob"] for l in result["legs"]}, {l["id"]: l["model_prob"] for l in self.result["legs"]})
        self.assertEqual({l["id"]: l["literal_prob"] for l in result["legs"] if l["market"] == "rush attempts"},
                         {l["id"]: l["literal_prob"] for l in self.result["legs"] if l["id"] in {x["id"] for x in result["legs"]} and l["market"] == "rush attempts"})

    # ---- the passing fix (receiving yards alone on the league's pass volume) and the shadow run that prices with it

    YARDS = "player_reception_yds"

    def watson(self, market: dict | None) -> dict:
        return model.project_player(self.tables, self.ids["Christian Watson"], "GB", "LA", self.kick, -2.5, 44.0, market=market)

    def test_the_passing_fix_is_off_until_config_json_turns_it_on(self):
        self.assertFalse(model.PASSING_FIX)
        self.assertIs(common.DEFAULT_CONFIG["passing_fix"], False)
        try:
            for value, expected in ((True, True), (False, False), ("true", False), (1, False), (None, False)):
                model.load_settings({"passing_fix": value})
                self.assertIs(model.PASSING_FIX, expected, value)  # only a plain true turns it on
                self.assertFalse(model.VOLUME_FIX)  # and it is its own switch: the full fix stays off
            model.load_settings({"volume_fix": True})
            self.assertFalse(model.PASSING_FIX)
        finally:
            model.PASSING_FIX = model.VOLUME_FIX = False

    def test_the_passing_fix_changes_a_players_receiving_yards_and_nothing_else(self):
        market = {"rec": 5.1}
        off = self.watson(market)
        with mock.patch.object(model, "PASSING_FIX", True):
            narrow = self.watson(market)
        with mock.patch.object(model, "VOLUME_FIX", True):
            full = self.watson(market)
        self.assertEqual((off["passing_on"], narrow["passing_on"], full["passing_on"]), (False, True, False))
        # his receiving yards are the full fix's
        self.assertAlmostEqual(narrow["rec_yds"], full["rec_yds"], places=9)
        self.assertAlmostEqual(narrow["cv2"]["rec_yds"], full["cv2"]["rec_yds"], places=9)
        self.assertAlmostEqual(narrow["typical"]["rec_yds"], full["typical"]["rec_yds"], places=9)
        self.assertGreater(abs(narrow["rec_yds"] - off["rec_yds"]), 0.1)
        # by hand: his share of the league's team targets, catches centred and moved half way to the book, back to targets, then yards
        league = off["team_proj"]["league"]
        targets = league["targets"] * off["target_share"]
        base, slope = model.CALIBRATION_FIX["rec"]
        own = base + slope * targets * off["catch_rate"]
        used = own + model.VOLUME_ANCHOR * (5.1 - own)
        yards = (used - base) / slope / off["catch_rate"] * off["ypt"]
        self.assertAlmostEqual(narrow["passing"]["targets"], targets)
        self.assertAlmostEqual(narrow["passing"]["catches"]["model"], own)
        self.assertAlmostEqual(narrow["passing"]["catches"]["used"], used)
        self.assertAlmostEqual(narrow["rec_yds"], model.CALIBRATION_FIX["rec_yds"][0] + model.CALIBRATION_FIX["rec_yds"][1] * yards)
        self.assertEqual(off["passing"], narrow["passing"])  # worked out either way, used only while the switch is on
        # and everything else is priced exactly as with it off: rushing, receptions, the touchdown, the rules as written
        for key in ("rush_att", "rush_yds", "rec", "td", "touch_share", "td_share", "raw", "literal", "volume", "carry_share", "target_share"):
            self.assertEqual(narrow[key], off[key], key)
        self.assertEqual((narrow["cv2"]["rush_yds"], narrow["typical"]["rush_yds"]), (off["cv2"]["rush_yds"], off["typical"]["rush_yds"]))
        self.assertIs(narrow["team_used"], narrow["team_proj"])  # the team's own last five games, as with it off
        without = self.watson(None)  # no receptions line posted: the league's targets alone
        self.assertAlmostEqual(without["passing"]["rec_yds"], model.CALIBRATION_FIX["rec_yds"][0] + model.CALIBRATION_FIX["rec_yds"][1] * targets * off["ypt"])

    def test_with_the_passing_fix_the_board_changes_only_its_receiving_yards(self):
        with mock.patch.object(model, "PASSING_FIX", True):
            narrow = self.price()
        with mock.patch.object(model, "VOLUME_FIX", True):
            full = self.price()
        others = lambda result, key: [item for item in result[key] if item["market_key"] != self.YARDS]  # noqa: E731
        self.assertTrue(others(self.result, "legs"))
        self.assertEqual(others(narrow, "legs"), others(self.result, "legs"))  # every other leg, to its wording, flags and tier
        self.assertEqual(others(narrow, "priced"), others(self.result, "priced"))
        self.assertEqual((narrow["td_lines"], narrow["volume_lines"]), (self.result["td_lines"], self.result["volume_lines"]))
        self.assertEqual([skip for skip in narrow["skips"] if not skip["market"].startswith("receiving yards")],
                         [skip for skip in self.result["skips"] if not skip["market"].startswith("receiving yards")])
        chances = lambda result: {leg["id"]: (leg["line"], leg["book"], leg["model_prob"]) for leg in result["legs"] if leg["market_key"] == self.YARDS}  # noqa: E731
        self.assertTrue(chances(narrow))
        self.assertEqual(chances(narrow), chances(full))  # receiving yards are priced as the full fix prices them
        self.assertNotEqual(chances(narrow), chances(self.result))
        for leg in narrow["legs"]:
            self.assertTrue(model.MIN_EDGE <= leg["edge"] < model.BIG_EDGE)
            if leg["market"] == "receptions":
                self.assertEqual(leg["tier"], "B")  # receptions stay on hold

    def test_with_the_passing_fix_receiving_yards_are_gated_on_his_share_of_the_leagues_targets(self):
        watson = self.watson(None)
        own, league = watson["raw"]["targets"], watson["passing"]["targets"]
        self.assertGreater(abs(own - league), 0.05)
        priced = lambda result, market: any(p["player_id"] == watson["gsis_id"] and p["market_key"] == market for p in result["priced"])  # noqa: E731
        self.assertTrue(priced(self.result, self.YARDS) and priced(self.result, "player_receptions"))
        with mock.patch.dict(model.MIN_ROLE, {"targets": (own + league) / 2}):  # a role big enough on one count and not the other
            off = self.price()
            with mock.patch.object(model, "PASSING_FIX", True):
                on = self.price()
        self.assertEqual(priced(off, self.YARDS), own > league)  # off: his share of GB's own targets decides
        self.assertEqual(priced(on, self.YARDS), league > own)  # on: his share of the league's does
        self.assertEqual(priced(on, "player_receptions"), own > league)  # receptions go by GB's own either way
        self.assertEqual(priced(off, "player_receptions"), own > league)

    def test_a_receiving_yards_leg_on_the_passing_fix_says_whose_targets_it_is_priced_on(self):
        market, game = {"rec": 5.1}, {"fav": {"GB": -2.5}}
        with mock.patch.object(model, "PASSING_FIX", True):
            watson = self.watson(market)
        why = model._reasoning("rec_yds", "under", 76.5, watson, game)
        catches, team = watson["passing"]["catches"], watson["passing"]["team"]
        self.assertIn("Team targets are the league's average for 2.5-point underdogs, not GB's own last five games", why)
        self.assertIn(f"{watson['target_share']:.0%} of about {team['targets']:.0f} team targets", why)
        self.assertIn(f"Volume moved 50% of the way to the market: {catches['model']:.1f} catches to {catches['used']:.1f} (the book's line says 5.1).", why)
        self.assertTrue(why.startswith(f"A typical game is about {watson['passing']['typical']:.0f} yards against 76.5"))
        self.assertIn("for a pick'em, not GB's", model._reasoning("rec_yds", "under", 76.5, watson, {"fav": {"GB": 0.0}}))
        # his receptions are explained as before, on GB's own targets, and so are his receiving yards with the switch off
        self.assertNotIn("league", model._reasoning("rec", "under", 5.5, watson, game))
        self.assertNotIn("league", model._reasoning("rec_yds", "under", 76.5, self.watson(market), game))

    def test_the_shadow_run_hands_back_the_receiving_yards_legs_the_passing_fix_would_list(self):
        shadow = model.shadow_legs(self.tables, self.props, self.lines, self.status)
        self.assertFalse(model.PASSING_FIX)  # the switch is back off
        with mock.patch.object(model, "PASSING_FIX", True):
            narrow = self.price()
        self.assertEqual((shadow["switch"], shadow["error"]), ("passing_fix", None))
        self.assertTrue(shadow["legs"])
        self.assertEqual({leg["market_key"] for leg in shadow["legs"]}, {self.YARDS})  # only the market the switch changes
        self.assertEqual([(leg["id"], leg["line"], leg["book"], leg["price"], leg["model_prob"], leg["tier"], leg["flags"]) for leg in shadow["legs"]],
                         [(leg["id"], leg["line"], leg["book"], leg["price"], leg["model_prob"], leg["tier"], leg["flags"]) for leg in narrow["legs"]
                          if leg["market_key"] == self.YARDS])
        self.assertEqual(self.price()["legs"], self.result["legs"])  # and the board prices as it did before the shadow ran

    def test_there_is_nothing_to_shadow_when_the_fix_is_on_or_the_rules_as_written_are_in_use(self):
        for switch in ("PASSING_FIX", "VOLUME_FIX", "LITERAL_RULES"):
            with self.subTest(switch=switch), mock.patch.object(model, switch, True):
                self.assertIsNone(model.shadow_legs(self.tables, self.props, self.lines, self.status))
        self.assertFalse(model.PASSING_FIX)

    def test_a_shadow_run_that_fails_is_reported_and_leaves_the_switch_off(self):
        with mock.patch.object(model, "price_slate", side_effect=KeyError("a column went missing")):
            shadow = model.shadow_legs(self.tables, self.props, self.lines, self.status)
        self.assertEqual((shadow["switch"], shadow["legs"]), ("passing_fix", None))
        self.assertIn("KeyError", shadow["error"])
        self.assertIn("a column went missing", shadow["error"])
        self.assertFalse(model.PASSING_FIX)

    def test_run_prices_the_board_and_then_the_shadow(self):
        config = {**common.DEFAULT_CONFIG, "rooting_teams": []}

        def run(settings: dict) -> dict:
            with mock.patch.object(model, "load_tables", return_value=self.tables), mock.patch.object(model.fetch_odds, "props", return_value=self.props), \
                    mock.patch.object(model.fetch_odds, "game_lines", return_value=self.lines), \
                    mock.patch.object(model.fetch_status, "load", return_value=self.status), \
                    mock.patch.object(model, "load_config", return_value={**config, **settings}):
                return model.run()

        try:
            result = run({})
            self.assertEqual(result["legs"], self.result["legs"])  # the board is the switch-off board: the shadow leaks nothing into it
            self.assertEqual(result["shadow"]["switch"], "passing_fix")
            self.assertEqual({leg["market_key"] for leg in result["shadow"]["legs"]}, {self.YARDS})
            self.assertFalse(model.PASSING_FIX)
            live = run({"passing_fix": True})  # once the owner turns it on it is the board, and there is nothing left to shadow
            self.assertIsNone(live["shadow"])
            self.assertEqual([(leg["id"], leg["model_prob"]) for leg in live["legs"] if leg["market_key"] == self.YARDS],
                             [(leg["id"], leg["model_prob"]) for leg in result["shadow"]["legs"]])
        finally:
            model.PASSING_FIX = model.VOLUME_FIX = False
            model.RECALIBRATION.clear()

    def test_every_touchdown_price_the_model_can_project_is_kept_for_the_log(self):
        lines = self.result["td_lines"]
        corum = sorted((line for line in lines if line["player"] == "Blake Corum"), key=lambda line: line["book"])
        self.assertEqual([(line["book"], line["price"]) for line in corum], [("DK", 145), ("FD", 130)])
        self.assertEqual({k: corum[0][k] for k in ("player_id", "team", "position", "game", "game_id")},
                         {"player_id": self.ids["Blake Corum"], "team": "LA", "position": "RB", "game": "GB@LA", "game_id": "2026_12_GB_LA"})
        books = (corum[0]["fair_prob"] + corum[1]["fair_prob"]) / 2
        for line in corum:  # one chance for the player, whichever book the row is for
            self.assertAlmostEqual(line["model_prob"], model.td_blend(line["own_prob"], books), places=3)
        self.assertGreater(corum[0]["own_prob"], corum[0]["model_prob"])  # the formula's own, before the move toward the books
        self.assertLess(corum[0]["model_prob"] - corum[0]["fair_prob"], model.MIN_EDGE)  # not a leg at these prices, and logged all the same
        with mock.patch.object(model, "TD_ANCHOR", 0.25):  # where he is a leg, at DraftKings, the row carries the leg's own numbers
            priced = self.price()
        leg = next(l for l in priced["legs"] if l["player"] == "Blake Corum" and l["market"] == "anytime TD")
        row = next(l for l in priced["td_lines"] if l["player"] == "Blake Corum" and l["book"] == leg["book"])
        self.assertEqual((leg["book"], row["fair_prob"], row["model_prob"]), ("DK", leg["implied_prob"], leg["model_prob"]))
        self.assertEqual((row["fair_prob"], row["own_prob"]), (corum[0]["fair_prob"], corum[0]["own_prob"]))  # the blend moves neither
        self.assertLess(corum[0]["fair_prob"], model.american_to_prob(145))
        self.assertEqual(set(corum[0]), {"game_id", "game", "kickoff_utc", "player", "player_id", "team", "position", "book", "price",
                                         "fair_prob", "own_prob", "model_prob", "snap_share"})
        names = {line["player"] for line in lines}
        self.assertLessEqual({"CJ Daniels", "Max Klare", "Mark Redman"}, names)  # too small a role for a leg, still logged
        self.assertEqual({line["position"] for line in lines} - {"RB", "WR", "TE"}, set())  # no quarterbacks, no defenses

    def test_every_priced_players_attempts_and_receptions_lines_are_kept_for_the_log(self):
        kyren = [line for line in self.result["volume_lines"] if line["player"] == "Kyren Williams"]
        self.assertEqual(sorted((line["market_key"], line["book"]) for line in kyren),
                         [("player_receptions", "DK"), ("player_receptions", "FD"), ("player_rush_attempts", "DK")])
        attempts = next(line for line in kyren if line["market_key"] == "player_rush_attempts")
        self.assertEqual({k: attempts[k] for k in ("player_id", "team", "position", "line", "over", "under", "game")},
                         {"player_id": self.ids["Kyren Williams"], "team": "LA", "position": "RB", "line": 12.5,
                          "over": -132.0, "under": 104.0, "game": "GB@LA"})
        self.assertEqual({line["market_key"] for line in self.result["volume_lines"]}, set(model.VOLUME_MARKETS.values()))

    def test_a_judkins_like_back_end_to_end(self):
        """The Judkins case on the cached game: Kyren Williams' rush attempts line far above his projection, so the
        under is benched as too large to trust, and a rush yards under the model would rate A tier."""
        props = self.props.copy()
        kyren = props["player"] == "Kyren Williams"
        props.loc[kyren & (props["market"] == "player_rush_attempts"), ["line", "price"]] = [18.5, -110]
        props.loc[kyren & (props["market"] == "player_rush_yds"), ["line", "price"]] = [72.5, -110]
        props.loc[kyren & (props["market"] == "player_anytime_td"), "price"] = 150  # long enough to be a leg at the 50% TD blend
        with mock.patch.object(model, "VOLUME_ANCHOR", 0.5):  # the line was chosen for this weight
            result = self.price(props=props)
        benched = [s for s in result["skips"] if s["player"] == "Kyren Williams" and s["market"] == "rush attempts"]
        self.assertEqual([(s["side"], s["kind"]) for s in benched], [("under", "not trusted")])
        yards = next(l for l in result["legs"] if l["player"] == "Kyren Williams" and l["market"] == "rush yards")
        self.assertEqual((yards["side"], yards["tier"], yards["flags"]), ("under", "B", ["book disagrees on his volume"]))
        self.assertGreaterEqual(yards["edge"], model.A_TIER_EDGE)  # A tier but for the doubt
        td = next(l for l in result["legs"] if l["player"] == "Kyren Williams" and l["market"] == "anytime TD")
        self.assertNotIn("book disagrees on his volume", td["flags"])  # less volume than the book: no doubt against a TD


# Quinshon Judkins on the 5:01 PM board of Sunday 2026-11-29 (LV@CLE). The model had him at 12.4 carries. His under
# 16.5 rush attempts (DK -131, 53.5% without the vig) and his over 1.5 receptions were benched as too large to trust,
# yet his under 61.5 rush yards, built on the same 12.4 carries, was A tier.
JUDKINS = "00-0040784"
JUDKINS_YARDS = {"id": f"{JUDKINS}|player_rush_yds|under", "game": "LV@CLE", "player": "Quinshon Judkins", "player_id": JUDKINS,
                 "team": "CLE", "market": "rush yards", "market_key": "player_rush_yds", "side": "under", "line": 61.5, "book": "FD",
                 "price": -113, "model_prob": 0.6907, "implied_prob": 0.5, "edge": 0.1907, "tier": "A", "flags": []}


class RedZonePriorTests(unittest.TestCase):
    def test_bartholomew_is_no_longer_an_11_percent_red_zone_option(self):
        # Gavin Bartholomew, MIN TE2, before 2026-11-29: 10.8% of Minnesota's red-zone value over the 30 red-zone plays
        # of his last five games (19.0 effective plays), against TE2s' typical 3.5%, worth 15.1 effective plays
        shrunk = model.shrink_share(0.1076, 30 * 0.635, (0.0349, 15.1))
        self.assertAlmostEqual(shrunk, (19.05 * 0.1076 + 15.1 * 0.0349) / (19.05 + 15.1), places=6)
        self.assertLess(shrunk, 0.08)
        self.assertEqual(model.shrink_share(0.1076, 19.05, None), 0.1076)  # no prior for the role: his own share

    def test_more_red_zone_plays_mean_less_pull(self):
        few, many = model.shrink_share(0.20, 5, (0.05, 15)), model.shrink_share(0.20, 50, (0.05, 15))
        self.assertTrue(0.05 < few < many < 0.20)


class VolumeTests(unittest.TestCase):
    def legs(self) -> tuple[dict, dict, dict]:
        yards = copy.deepcopy(JUDKINS_YARDS)
        td = {**copy.deepcopy(JUDKINS_YARDS), "id": f"{JUDKINS}|player_anytime_td|yes", "market": "anytime TD",
              "market_key": "player_anytime_td", "side": "yes", "line": None, "tier": "B"}
        catches = {**copy.deepcopy(JUDKINS_YARDS), "id": f"{JUDKINS}|player_reception_yds|over", "market": "receiving yards",
                   "market_key": "player_reception_yds", "side": "over", "line": 9.5}
        return yards, td, catches

    def test_judkins_rush_yards_under_loses_a_tier_when_his_attempts_under_is_benched(self):
        yards, td, catches = self.legs()
        model.doubt_volume([yards, td, catches], {("LV@CLE", JUDKINS): {"under"}})
        self.assertEqual((yards["tier"], yards["flags"]), ("B", ["book disagrees on his volume"]))
        self.assertEqual((td["tier"], td["flags"]), ("B", []))  # the model had less volume than the book: no doubt against a TD
        self.assertEqual((catches["tier"], catches["flags"]), ("A", []))  # a yards leg on the other side is left alone
        model.doubt_volume([yards], {("LV@CLE", JUDKINS): {"under"}})
        self.assertEqual(yards["flags"], ["book disagrees on his volume"])  # flagged once

    def test_his_benched_receptions_over_flags_his_touchdown_and_every_yards_over(self):
        yards, td, catches = self.legs()
        model.doubt_volume([yards, td, catches], {("LV@CLE", JUDKINS): {"under", "over"}})
        self.assertEqual(td["flags"], ["book disagrees on his volume"])  # the model had more catches than the book
        self.assertEqual((catches["tier"], catches["flags"]), ("B", ["book disagrees on his volume"]))
        someone_else = {**copy.deepcopy(JUDKINS_YARDS), "player_id": "00-0000001"}
        model.doubt_volume([someone_else], {("LV@CLE", JUDKINS): {"under", "over"}})
        self.assertEqual((someone_else["tier"], someone_else["flags"]), ("A", []))

    def test_his_attempts_line_stands_for_more_carries_than_the_model_had(self):
        market = model.market_mean("rush_att", 16.5, 1 - 0.5351)
        over, under = model.count_over_under(16.5, market, model.DISPERSION["rush_att"])
        self.assertAlmostEqual(over / (over + under), 1 - 0.5351, places=6)
        self.assertTrue(16.0 < market < 17.5)  # a right-skewed count: its average sits above the line
        used = 12.42 + model.VOLUME_ANCHOR * (market - 12.42)
        self.assertTrue(12.42 < used < market)


class EarlierGamesOnlyTests(unittest.TestCase):
    """A player's own rates are pulled toward his position's league average. Since 2026-12-08 that average comes from
    the games before the one being priced, so a back-test of an old game cannot see the games after it."""

    @classmethod
    def setUpClass(cls):
        cls.frames = {name: pd.read_parquet(FIXTURE / f"{name}.parquet") for name in ("pbp", "player_week", "snaps", "games", "players")}
        cls.season = int((FIXTURE / "season.txt").read_text().strip())
        cls.tables = cls.build()
        cls.kick = pd.Timestamp(pd.read_csv(FIXTURE / "game_lines.csv")["commence_time"].iloc[0])
        cls.kyren = next(row.gsis_id for row in cls.tables.players.itertuples() if row.display_name == "Kyren Williams")
        rams = cls.tables.team_before("LA", cls.kick)
        cls.old = rams.iloc[len(rams) // 2]  # a Rams game from the middle of their season: games before it and after it

    @classmethod
    def build(cls, before=None) -> model.Tables:
        """The fixture's tables, or the same with only the games that kicked off before `before` on file."""
        frames = dict(cls.frames)
        if before is not None:
            games = frames["games"][frames["games"]["season"] == cls.season]
            early = set(games.loc[model.nfl.kickoff_arizona(games).dt.tz_convert("UTC") < before, "game_id"])
            for name in ("pbp", "player_week", "snaps"):
                frames[name] = frames[name][frames[name]["game_id"].isin(early)]
        return model.build_tables(pbp=frames["pbp"], player_week=frames["player_week"], snaps=frames["snaps"], games=frames["games"],
                                  players=frames["players"], season=cls.season)

    def test_a_game_still_to_be_played_is_priced_on_every_game_on_file(self):
        self.assertGreater(self.kick, self.tables.team_games["kick"].max())
        self.assertIs(self.tables.league_before(self.kick), self.tables.league)  # the numbers the board has always used

    def test_a_game_already_played_leaves_out_itself_and_everything_after(self):
        t, kick = self.tables, self.old["kick"]
        before = t.player_games[t.player_games["kick"] < kick]
        self.assertTrue(0 < len(before) < len(t.player_games))
        got = t.league_before(kick)
        backs, wide = before[before["position"] == "RB"], before[before["position"] == "WR"]
        self.assertAlmostEqual(got["ypc"]["RB"], backs["rushing_yards"].sum() / backs["carries"].sum())
        self.assertAlmostEqual(got["catch"]["WR"], wide["receptions"].sum() / wide["targets"].sum())
        self.assertAlmostEqual(got["ypt"]["WR"], wide["receiving_yards"].sum() / wide["targets"].sum())
        plays = t.rz_plays.loc[t.rz_plays["kick"] < kick, "rz_x"]
        self.assertAlmostEqual(got["rz_effective"], plays.mean() ** 2 / (plays ** 2).mean())
        self.assertEqual(set(got), set(t.league))
        self.assertNotAlmostEqual(got["ypt"]["WR"], t.league["ypt"]["WR"], places=4)  # the later games really are left out
        self.assertIs(t.league_before(kick), got)  # worked out once for each kickoff

    def test_games_played_later_cannot_move_an_old_projection(self):
        kick, opponent = self.old["kick"], self.old["opponent"]
        then = self.build(before=kick)  # what was on file when that game kicked off
        self.assertLess(then.team_games["kick"].max(), kick)
        today = model.project_player(self.tables, self.kyren, "LA", opponent, kick, 2.5, 44.0)
        at_the_time = model.project_player(then, self.kyren, "LA", opponent, kick, 2.5, 44.0)
        for key in ("own_ypc", "own_ypt", "catch_rate", "ypc", "ypt", "rz_effective", "rz_share", "rush_att", "rush_yds", "rec", "rec_yds", "td"):
            with self.subTest(key=key):
                self.assertAlmostEqual(today[key], at_the_time[key], places=9)
        # before the change it could: the average over every game on file, which he was pulled toward, is another number
        self.assertNotAlmostEqual(self.tables.league["ypc"]["RB"], self.tables.league_before(kick)["ypc"]["RB"], places=4)

    def test_the_red_zone_prior_weighs_plays_by_the_games_before_too(self):
        kick = self.old["kick"]
        then = self.build(before=kick)
        self.assertEqual(set(model.role_priors(self.tables, kick)), set(model.role_priors(then, kick)))
        for role, (typical, strength) in model.role_priors(then, kick).items():
            with self.subTest(role=role):
                self.assertAlmostEqual(model.role_priors(self.tables, kick)[role][0], typical, places=9)
                self.assertAlmostEqual(model.role_priors(self.tables, kick)[role][1], strength, places=6)


if __name__ == "__main__":
    unittest.main()
