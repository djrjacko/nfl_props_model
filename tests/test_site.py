"""Tests for the website, docs/index.html.

    python -m unittest discover -s tests -v

1. Every key the page reads from picks.json or changes.json exists in the published files.
2. The page stays under 100 KB.
3. A smoke test in a real browser (Playwright): every slate game gets a card, the filters hide and show
   rows, a game can be linked by its address, stars fill "My ticket", and nothing scrolls sideways on a phone.

All of this is skipped inside GitHub Actions. run.yml runs the tests before every board run, and a problem
with the page must never stop a board. The browser test also needs the playwright package
(pip install -r requirements-dev.txt) and Edge or Chrome on the machine; without them it is skipped.

How the key check works. index.html keeps one rule: a variable that holds a piece of the published files
always has the same short name (p for picks.json, g for a slate game, leg, tk for a ticket, and so on; NAMES
below is the full list). This test reads every "name.key" in the page's script and looks the key up in the
real files. So a typo, or a field that board.py renames or stops writing, fails here.
"""
from __future__ import annotations

import json
import os
import re
import threading
import unittest
from datetime import datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGE = DOCS / "index.html"
SIZE_LIMIT = 100_000
IN_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"


def published() -> tuple[dict, dict, dict | None]:
    picks = json.loads((DOCS / "picks.json").read_text(encoding="utf-8"))
    changes = json.loads((DOCS / "changes.json").read_text(encoding="utf-8"))
    record = DOCS / "record.json"
    return picks, changes, json.loads(record.read_text(encoding="utf-8")) if record.exists() else None


def held_by(picks: dict, changes: dict, record: dict | None = None) -> dict[str, list[dict]]:
    """For each variable name the page uses, the objects in the published files that it stands for. wx is a slate
    game's weather (the forecast for its kickoff, from src/fetch_weather.py). record.json
    (the History tab) has rc for the file, rg for a graded game, rl for a graded leg or skip, rw for a game waiting
    for its stats, tf for the "TD favourites" block and tp for one of its periods, sw for the "live against shadow"
    block and sv for one of its rows, cl for the closing line block and cv for one of its legs, gt for the suggested
    tickets block, gl for one of its lists and gr for one graded ticket, oh for a dated change's block ("every over on
    hold", "TD blend") and ov for one of its rows; until the grader has written the file there is nothing to check
    them against."""
    tickets = picks["sgps"]["two_leg"] + picks["sgps"]["three_leg"]
    for game in picks.get("game_sgps", {}).values():
        tickets = tickets + game["two_leg"] + game["three_leg"]
    for boost in picks["boosts"]:
        tickets = tickets + [ticket for ticket in (boost["ticket"], boost["alternative"]) if ticket]
    lists = ("added", "removed", "line_moved", "price_moved", "status_changed", "tier_changed")
    held = {
        "p": [picks], "sm": [picks["summary"]], "cr": [picks["credits"]], "so": [picks["sources"]], "sc": [picks["schedule"]],
        "nr": picks["next_runs"], "g": picks["slate"], "inj": [entry for game in picks["slate"] for entry in game.get("injuries", [])],
        "wx": [game["weather"] for game in picks["slate"] if game.get("weather")],
        "leg": picks["legs"], "bk": [offer for leg in picks["legs"] for offer in leg["books"].values()], "sk": picks["skips"],
        "tk": tickets, "tl": [leg for ticket in tickets for leg in ticket["legs"]], "bo": picks["boosts"],
        "sg": [picks["sgps"]], "gs": list(picks.get("game_sgps", {}).values()),
        "c": [changes], "ci": [item for name in lists for item in changes.get(name, [])],
    }
    if record is not None:
        held.update(rc=[record], rg=record["games"], rl=record["legs"] + record["skips"], rw=record["waiting"])
        watched = record.get("td_favourites") or {}
        held.update(tf=[watched] if watched else [], tp=watched.get("periods", []))
        shadow = record.get("shadow") or {}
        held.update(sw=[shadow] if shadow else [], sv=shadow.get("rows", []))
        closing = record.get("closing") or {}
        held.update(cl=[closing] if closing else [], cv=closing.get("legs", []))
        graded_tickets = record.get("tickets") or {}
        held.update(gt=[graded_tickets] if graded_tickets else [], gl=graded_tickets.get("lists", []), gr=graded_tickets.get("rows", []))
        dated = [record[key] for key in ("overs_hold", "td_blend") if record.get(key)]  # one card each, drawn by the same code
        held.update(oh=dated, ov=[row for block in dated for row in block["rows"]])
    return held


def function_body(name: str) -> str:
    """One top-level function of the page's script, from its first line to the "}" that closes it."""
    found = re.search(r"\nfunction " + name + r"\(.*?\n\}", script_text(), flags=re.DOTALL)
    assert found, f"function {name} not found in index.html"
    return found.group(0)


def script_text() -> str:
    """The page's main script with its comments taken out."""
    script = re.findall(r"<script>(.*?)</script>", PAGE.read_text(encoding="utf-8"), flags=re.DOTALL)[-1]
    script = re.sub(r"/\*.*?\*/", "", script, flags=re.DOTALL)
    return re.sub(r"(^|\s)//[^\n]*", r"\1", script)  # "//" after a space or at a line start; the one in https:// stays


def references(names) -> set[tuple[str, str]]:
    pattern = r"(?<![\w.$])(" + "|".join(sorted(names, key=len, reverse=True)) + r")\.([A-Za-z_]\w*)"
    return set(re.findall(pattern, script_text()))


@unittest.skipIf(IN_ACTIONS, "a problem with the page must never stop a board run")
class PageTests(unittest.TestCase):
    def test_the_page_reads_only_keys_that_the_published_files_have(self):
        held = held_by(*published())
        found = references(held)
        self.assertGreater(len(found), 100, "the page's data references were not found; has the naming rule changed?")
        missing, unjudged = [], set()
        for name, key in sorted(found):
            if not held[name]:
                unjudged.add(name)  # nothing of this kind is on the current board (no tickets, say), so it cannot be judged
                continue
            if not any(key in thing for thing in held[name]):
                missing.append(f"{name}.{key}")
        self.assertEqual(missing, [], "index.html reads keys that are not in the published files")
        self.assertLess(len(unjudged), len(held) // 2, f"too little on the current board to judge the page: {sorted(unjudged)}")

    def test_every_kind_of_data_the_page_is_meant_to_use_is_used(self):
        used = {name for name, _ in references(held_by(*published()))}
        self.assertEqual(used, set(held_by(*published())), "a name in NAMES is not used by the page, or the page uses another")

    def test_the_code_history_shares_with_games_reads_only_keys_that_graded_rows_have(self):
        """History reuses the Games tab's filter (passes), sort (sorted) and card frame (cardFrame). Those read a
        leg or a game under the Games tab's names, so the key check above only judges them against picks.json."""
        record = published()[2]
        if record is None or not record["legs"]:
            self.skipTest("the grader has not written docs/record.json with graded legs yet")
        rows = record["legs"] + record["skips"]
        for function, name, things in (("passes", "leg", rows), ("sorted", "[xy]", rows), ("cardFrame", "g", record["games"])):
            keys = set(re.findall(r"(?<![\w.$])" + name + r"\.([A-Za-z_]\w*)", function_body(function)))
            keys -= {"slice", "sort"}  # array methods, not data
            with self.subTest(function=function):
                self.assertTrue(keys, f"{function} reads no keys; has the naming rule changed?")
                self.assertEqual(sorted(key for key in keys if not all(key in thing for thing in things)), [])

    def test_the_page_is_under_100_kb(self):
        self.assertLess(PAGE.stat().st_size, SIZE_LIMIT)

    def test_the_page_is_one_file_with_no_outside_scripts_or_styles(self):
        html = PAGE.read_text(encoding="utf-8")
        self.assertNotRegex(html, r"<script[^>]+src=")
        self.assertNotRegex(html, r"<link[^>]+stylesheet")
        self.assertNotIn("innerHTML", html)  # everything from the JSON goes in as text, never as markup


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:  # the server's request log is noise in a test run
        pass


@unittest.skipIf(IN_ACTIONS, "a problem with the page must never stop a board run")
class BrowserTests(unittest.TestCase):
    """The page in a real browser at a phone's size, with the board that is published right now."""

    @classmethod
    def setUpClass(cls):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            raise unittest.SkipTest("playwright is not installed: pip install -r requirements-dev.txt") from None
        cls.picks, cls.changes, _ = published()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(DOCS)))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.address = f"http://127.0.0.1:{cls.server.server_address[1]}/"
        cls.playwright = sync_playwright().start()
        cls.browser = None
        for channel in ("msedge", "chrome", None):  # a browser already on the machine, else Playwright's own if it was installed
            try:
                cls.browser = cls.playwright.chromium.launch(channel=channel) if channel else cls.playwright.chromium.launch()
                break
            except Exception:  # noqa: BLE001 - any failure to start just means "try the next one"
                continue
        if cls.browser is None:
            cls.tearDownClass()
            raise unittest.SkipTest("no browser could be started (Edge, Chrome or Playwright's Chromium)")

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "browser", None):
            cls.browser.close()
        cls.playwright.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.context = self.browser.new_context(viewport={"width": 390, "height": 844}, color_scheme="light")
        self.page = self.context.new_page()
        self.errors: list[str] = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))
        self.open()

    def tearDown(self):
        self.context.close()
        self.assertEqual(self.errors, [], "the page raised an error")

    def open(self, tail: str = "") -> None:
        """Load the page afresh. Going through about:blank matters: going from the page to the page#KC-BUF is only a
        hash change, which does not reload the page or fetch the board again."""
        self.page.goto("about:blank")
        self.page.goto(self.address + tail)
        self.page.wait_for_selector("#g-list", state="attached")  # on another tab the game list is there but hidden
        self.page.wait_for_function("() => state.picks !== null && document.querySelector('#g-list').childElementCount > 0")

    def games(self) -> list[dict]:
        return self.picks["slate"]

    def legs_of(self, game: dict) -> list[dict]:
        return [leg for leg in self.picks["legs"] if leg["game"] == game["game"]]

    def rows(self, game: dict):
        return self.page.locator(f"#{game['away']}-{game['home']} .leg")

    def show_picks(self, game: dict) -> None:
        card = f"#{game['away']}-{game['home']}"
        if "open" not in (self.page.locator(card).get_attribute("class") or "").split():
            self.page.click(f"{card} [data-sec='picks']")

    def tap_filter(self, key: str, value: str | None = None) -> None:
        if not self.page.locator(".fbar.open").count():
            self.page.click("#f-more")
        self.page.click(f"[data-f='{key}'][data-v='{value}']" if value else f"[data-f='{key}']:not([data-v])")

    # ---- the cards

    def test_every_slate_game_renders_a_card(self):
        cards = self.page.locator("#games .game")
        self.assertEqual(cards.count(), len(self.games()))
        self.assertEqual(set(cards.evaluate_all("nodes => nodes.map(n => n.dataset.game)")), {game["game"] for game in self.games()})
        for game in self.games():
            with self.subTest(game=game["game"]):
                card = self.page.locator(f"#{game['away']}-{game['home']}")
                text = card.inner_text()
                a_tier = sum(1 for leg in self.legs_of(game) if leg["tier"] == "A")
                self.assertIn(f"A {a_tier} · B {len(self.legs_of(game)) - a_tier}", text)
                self.assertIn(f"o{game['total']:g}", text)
                self.assertEqual(card.locator(".pill").all_inner_texts(), [game["away"], game["home"]])
                self.assertEqual(card.locator(".g-acts button").count(), 4)
                if game.get("stadium"):
                    self.assertIn(game["stadium"], text)
                for record in (game.get("away_record"), game.get("home_record")):
                    if record:
                        self.assertIn(record, text)

    def kickoffs(self, games: list[dict] | None = None) -> dict[str, datetime]:
        """Kickoff of each game, skipping the test when one is so close to now that the page and this test could
        disagree about whether it has started."""
        kicks = {g["game"]: datetime.fromisoformat(g["kickoff_utc"]) for g in (games or self.games())}
        now = datetime.now(timezone.utc)
        if any(abs((kick - now).total_seconds()) < 120 for kick in kicks.values()):
            self.skipTest("a game is kicking off right now")
        return kicks

    def in_page_order(self, kicks: dict[str, datetime]) -> list[str]:
        """Kickoff order, games that have started at the bottom, games with one kickoff time in the file's order."""
        now = datetime.now(timezone.utc)
        return sorted(kicks, key=lambda game: (kicks[game] <= now, kicks[game]))

    def test_cards_come_in_kickoff_order_even_when_the_file_does_not(self):
        if len({g["kickoff_utc"] for g in self.games()}) < 2:
            self.skipTest("needs two kickoff times on the current board")
        order = "nodes => nodes.map(n => n.dataset.game)"
        self.assertEqual(self.page.locator("#games .game").evaluate_all(order), self.in_page_order(self.kickoffs()))
        shuffled = dict(self.picks, slate=list(reversed(self.picks["slate"])))
        self.page.route("**/picks.json*", lambda route: route.fulfill(status=200, content_type="application/json",
                                                                      body=json.dumps(shuffled)))
        self.open()
        self.assertEqual(self.page.locator("#games .game").evaluate_all(order), self.in_page_order(self.kickoffs(shuffled["slate"])))

    def test_only_the_next_kickoff_starts_open_and_the_choice_is_remembered(self):
        # the first game still to kick off: a board built in the morning can hold games that have started by now
        kicks = self.kickoffs()
        now = datetime.now(timezone.utc)
        ahead = [g for g in self.games() if kicks[g["game"]] > now]
        if not ahead:
            self.skipTest("every game on the current board has kicked off")
        first = min(ahead, key=lambda g: kicks[g["game"]])  # min keeps the file's order among games with one kickoff time
        opened = self.page.locator("#games .game.open")
        self.assertEqual(opened.evaluate_all("nodes => nodes.map(n => n.dataset.game)"), [first["game"]])
        self.assertTrue(self.page.locator("#games .game.next").count() >= 1)
        self.page.click(f"#{first['away']}-{first['home']} .g-head")  # close it
        self.assertEqual(self.page.locator("#games .game.open").count(), 0)
        if len(self.games()) > 1:
            other = self.games()[-1]
            self.page.click(f"#{other['away']}-{other['home']} [data-sec='skips']")
            self.open()  # a fresh load of the page in the same browser
            self.assertEqual(self.page.locator("#games .game.open").evaluate_all("nodes => nodes.map(n => n.dataset.game)"), [other["game"]])
            self.assertEqual(self.page.locator(f"#{other['away']}-{other['home']} [aria-selected='true']").inner_text().split()[0], "Skips")

    def test_a_game_can_be_linked_by_its_address(self):
        if len(self.games()) < 2:
            self.skipTest("needs two games on the current board")
        game = self.games()[-1]
        self.open(f"#{game['away']}-{game['home']}")
        card = self.page.locator(f"#{game['away']}-{game['home']}")
        self.page.wait_for_function("id => document.getElementById(id).classList.contains('open')", arg=f"{game['away']}-{game['home']}")
        self.assertTrue(card.is_visible())
        self.assertEqual(self.rows(game).count(), len(self.legs_of(game)))
        other = self.games()[-2]  # a link followed while the page is already open: only the address's hash changes
        key = f"{other['away']}-{other['home']}"
        self.page.evaluate("key => { location.hash = '#' + key; }", key)
        self.page.wait_for_function("id => document.getElementById(id).classList.contains('open')", arg=key)

    def test_each_section_of_a_card_opens_in_place(self):
        if not self.games():
            self.skipTest("no games on the current board")
        game = max(self.games(), key=lambda g: len(self.legs_of(g)))
        card = f"#{game['away']}-{game['home']}"
        for section in ("parlays", "skips", "changes", "picks"):
            self.page.click(f"{card} [data-sec='{section}']")
            self.assertEqual(self.page.locator(f"{card} [data-sec='{section}']").get_attribute("aria-selected"), "true")
            self.assertTrue(self.page.locator(f"{card} .g-body").is_visible())
            self.assertTrue(self.page.locator(f"{card} .g-top").is_visible())  # the kickoff line stays
        skips = [skip for skip in self.picks["skips"] if skip["game"] == game["game"]]
        self.page.click(f"{card} [data-sec='skips']")
        self.assertEqual(self.page.locator(f"{card} .skip").count(), len(skips))

    # ---- the filters

    def test_the_filters_hide_and_show_rows(self):
        both = [g for g in self.games() if {leg["tier"] for leg in self.legs_of(g)} == {"A", "B"}]
        if not both:
            self.skipTest("no game on the current board has legs in both tiers")
        game = max(both, key=lambda g: len(self.legs_of(g)))
        legs = self.legs_of(game)
        self.show_picks(game)
        self.assertEqual(self.rows(game).count(), len(legs))

        self.tap_filter("tier", "A")
        a_tier = [leg for leg in legs if leg["tier"] == "A"]
        self.assertEqual(self.rows(game).count(), len(a_tier))
        self.assertEqual(set(self.rows(game).evaluate_all("nodes => nodes.map(n => n.dataset.tier)")), {"A"})
        hidden = [g for g in self.games() if not any(leg["tier"] == "A" for leg in self.legs_of(g))]
        self.assertEqual(self.page.locator("#games .game").count(), len(self.games()) - len(hidden))  # cards with nothing left are hidden
        self.tap_filter("tier", "both")
        self.assertEqual(self.rows(game).count(), len(legs))
        self.assertEqual(self.page.locator("#games .game").count(), len(self.games()))

        unders = [leg for leg in legs if leg["side"] == "under"]
        self.tap_filter("sides", "under")
        self.assertEqual(self.rows(game).count(), len(unders))
        self.tap_filter("sides", "under")

        agreed = [leg for leg in legs if leg["literal_agrees"] is not False]
        self.tap_filter("agree")
        self.assertEqual(self.rows(game).count(), len(agreed))
        self.assertIn(f"{sum(1 for leg in self.picks['legs'] if leg['literal_agrees'] is not False)} of {len(self.picks['legs'])} legs", self.page.inner_text("#g-info"))
        self.tap_filter("agree")
        self.assertEqual(self.rows(game).count(), len(legs))

    def test_search_finds_a_player_and_an_empty_search_brings_everything_back(self):
        if not self.picks["legs"]:
            self.skipTest("no legs on the current board")
        name = self.picks["legs"][0]["player"]
        expected = [leg for leg in self.picks["legs"] if name.lower() in f"{leg['player']} {leg['team']}".lower()]
        self.page.fill("#q", name)
        self.assertEqual(self.page.locator("#games .leg").count(), len(expected))  # the cards a search finds open by themselves
        self.assertEqual(self.page.locator("#games .game").count(), len({leg["game"] for leg in expected}))
        self.page.fill("#q", "zzzz no such player")
        self.assertEqual(self.page.locator("#games .game").count(), 0)
        self.assertIn("No legs match the filters.", self.page.inner_text("#g-list"))
        self.page.fill("#q", "")
        self.assertEqual(self.page.locator("#games .game").count(), len(self.games()))

    def test_filters_are_remembered(self):
        self.tap_filter("sort", "edge")
        self.tap_filter("noQ")
        self.open()
        self.assertEqual(self.page.locator("[data-f='sort'][data-v='edge']").get_attribute("aria-pressed"), "true")
        self.assertEqual(self.page.locator("[data-f='noQ']").get_attribute("aria-pressed"), "true")
        self.page.click("#f-reset")
        self.assertEqual(self.page.locator("[data-f='sort'][data-v='kickoff']").get_attribute("aria-pressed"), "true")
        self.assertEqual(self.page.locator("[data-f='noQ']").get_attribute("aria-pressed"), "false")

    # ---- the rest of the page

    def test_a_star_puts_a_leg_in_my_ticket_and_copy_writes_it_out(self):
        if not self.picks["legs"]:
            self.skipTest("no legs on the current board")
        game = next(g for g in self.games() if self.legs_of(g))
        self.show_picks(game)
        row = self.rows(game).first
        leg = next(item for item in self.picks["legs"] if item["id"] == row.get_attribute("data-id"))
        row.locator(".star").click()
        self.assertEqual(row.locator(".star").get_attribute("aria-pressed"), "true")
        self.assertIn("1", self.page.inner_text("#tray-n"))
        self.open("#tickets")  # the tray is kept in the browser, so it is still there after a reload
        self.assertIn(leg["player"], self.page.inner_text("#tray"))
        line = ", ".join(part for part in (leg["player"], leg["market"], None if leg["line"] is None else f"{leg['side']} {leg['line']:g}",
                                           f"{leg['price']:+d}", leg["book"]) if part)
        self.assertEqual(self.page.evaluate("() => state.tray.map(trayLine)"), [line])
        self.page.click("#tray-copy")
        self.page.wait_for_function("() => document.getElementById('tray-said').textContent.includes('Copied 1 leg')")
        self.page.click("#tray .x")
        self.assertEqual(self.page.evaluate("() => state.tray.length"), 0)

    def test_the_other_tabs_show_what_they_should(self):
        self.page.click("#t-tickets")
        tickets = self.page.inner_text("#tickets")
        for boost in self.picks["boosts"]:
            self.assertIn(boost["name"], tickets)
        self.assertIn("Anchor rule", tickets)
        self.assertIn("My ticket", tickets.title().replace("My Ticket", "My ticket"))
        self.page.click("#t-changes")
        self.assertIn(self.changes["headline"], self.page.inner_text("#changes"))
        moved = [item for item in self.changes["line_moved"] if item.get("old") and item.get("new")]
        if moved:
            self.assertIn(f"{moved[0]['old']} → {moved[0]['new']}", self.page.inner_text("#changes"))
        self.page.click("#t-history")
        self.page.wait_for_function("() => document.getElementById('history').textContent.length > 20")
        history = self.page.inner_text("#history").upper()
        if (DOCS / "record.json").exists():
            for part in ("What's hitting lately", "Skips", "Splits", "Calibration", "Every graded leg"):
                self.assertIn(part.upper(), history)
        else:
            self.assertIn("NO GRADED GAMES YET", history)
        self.page.click("#go-rerun")
        rerun = self.page.inner_text("#rerun")
        self.assertIn("Run the board now", rerun)
        self.assertIn("NEXT RUNS", rerun.upper())
        self.assertEqual(self.page.locator("#rerun").get_attribute("hidden"), None)

    HOLD_SENTENCE = "Every over on this board is on hold, so tickets start from a TD or a moneyline."

    def test_the_tickets_tab_says_when_every_over_on_the_board_is_on_hold(self):
        overs = [leg for leg in self.picks["legs"] if leg["side"] == "over"]
        if not overs:
            self.skipTest("no over on the current board")
        held = json.loads(json.dumps(self.picks))  # the published board with every over on hold, as boards are from Dec 19
        for leg in held["legs"]:
            if leg["side"] == "over" and not any(flag.startswith("on hold") for flag in leg["flags"]):
                leg["flags"].append("on hold: a made-up reason")
        free = json.loads(json.dumps(held))  # and with the hold lifted from one of them
        lifted = next(leg for leg in free["legs"] if leg["side"] == "over")
        lifted["flags"] = [flag for flag in lifted["flags"] if not flag.startswith("on hold")]
        for board, said in ((held, True), (free, False)):
            with self.subTest(every_over_held=said):
                self.page.unroute("**/picks.json*")
                self.page.goto("about:blank")  # no request of the last board is left in flight when its body changes
                body = json.dumps(board)  # made here: a handler that takes a second argument is handed the request in it
                self.page.route("**/picks.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=body))
                self.open("#tickets")
                rule = self.page.locator("#tickets .meta").first.inner_text()
                self.assertTrue(rule.startswith("Anchor rule: every ticket starts from an RB rush over, an anytime TD or a moneyline"), rule)
                self.assertEqual(self.HOLD_SENTENCE in rule, said, rule)
        off = {**held, "anchor_rule": False}  # with the anchor rule off the sentence has nothing to explain
        self.page.unroute("**/picks.json*")
        self.page.route("**/picks.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(off)))
        self.open("#tickets")
        self.assertEqual(self.page.locator("#tickets .meta").first.inner_text(), "Anchor rule off: a ticket can be any legs that share a game script.")

    def test_a_cleared_player_shows_his_note_and_no_questionable_badge(self):
        if not self.picks["legs"]:
            self.skipTest("no legs on the current board")
        doctored = json.loads(json.dumps(self.picks))  # the published board with one player cleared by the official list
        target = doctored["legs"][0]
        target.update(status="active", tags=target["tags"] + ["active, was questionable"],
                      flags=[flag for flag in target["flags"] if not flag.startswith("questionable")])
        game = next(g for g in doctored["slate"] if g["game"] == target["game"])
        game["injuries"] = [entry for entry in game.get("injuries", []) if entry["player"] != target["player"]] + [
            {"player": target["player"], "team": target["team"], "position": target["position"], "status": "active",
             "designation": "Questionable", "injury": "Ankle"}]
        self.page.route("**/picks.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(doctored)))
        key = f"{game['away']}-{game['home']}"
        self.open(f"#{key}")
        self.page.wait_for_function("id => document.getElementById(id).classList.contains('open')", arg=key)
        row = self.page.locator(f"#{key} .leg[data-id='{target['id']}']")
        badges = row.locator(".l3 .bd").all_inner_texts()
        self.assertIn("was Q", badges)
        self.assertNotIn("Q", badges)
        self.assertIn(f"Active, was questionable: {target['player']}", self.page.inner_text(f"#{key} .inj"))
        self.assertNotIn(target["player"], self.page.inner_text(f"#{key} .inj").split("Active, was questionable:")[0])  # not counted as out or Q
        row.locator(".leg-main").click()
        self.assertIn("Active, was questionable: not on the official inactives, so he plays.",
                      self.page.inner_text(f"#{key} .leg[data-id='{target['id']}'] .leg-more"))
        self.tap_filter("noQ")  # "hide questionable" leaves him alone: he is active now
        self.assertEqual(self.page.locator(f"#{key} .leg[data-id='{target['id']}']").count(), 1)

    def test_the_theme_follows_the_system_until_it_is_switched(self):
        dark = self.browser.new_context(viewport={"width": 390, "height": 844}, color_scheme="dark")
        try:
            page = dark.new_page()
            page.goto(self.address)
            page.wait_for_selector("#g-list", state="attached")
            background = "() => getComputedStyle(document.body).backgroundColor"
            self.assertEqual(page.evaluate(background), "rgb(13, 16, 20)")  # dark, because the system is
            page.click("#theme")
            self.assertEqual(page.evaluate(background), "rgb(243, 244, 246)")
            page.reload()
            page.wait_for_selector("#g-list", state="attached")
            self.assertEqual(page.evaluate(background), "rgb(243, 244, 246)")  # the switch is remembered
        finally:
            dark.close()
        self.assertEqual(self.page.evaluate("() => getComputedStyle(document.body).backgroundColor"), "rgb(243, 244, 246)")

    def test_nothing_scrolls_sideways_on_a_phone_and_buttons_are_big_enough(self):
        wide = "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
        for game in self.games():
            self.show_picks(game)
        self.assertLessEqual(self.page.evaluate(wide), 0)
        self.page.click("#f-more")
        small = self.page.evaluate("""() => [...document.querySelectorAll('header button, .fbar button, .g-acts button, .star')]
            .filter(n => n.offsetParent !== null && (n.offsetHeight < 44 || n.offsetWidth < 44)).map(n => n.textContent + ' ' + n.offsetWidth + 'x' + n.offsetHeight)""")
        self.assertEqual(small, [])
        for tab in ("tickets", "changes", "history", "rerun"):
            self.page.click(f"#t-{tab}")
            self.assertLessEqual(self.page.evaluate(wide), 0, tab)
        if published()[2]:
            self.page.click("#t-history")
            self.page.wait_for_selector("#h-list .game")
            self.page.click("#h-f-more")
            self.page.locator("#h-list .game:not(.open) .g-head").first.click() if self.page.locator("#h-list .game:not(.open)").count() else None
            self.assertLessEqual(self.page.evaluate(wide), 0, "history with the filters and two games open")
            small = self.page.evaluate("""() => [...document.querySelectorAll('#history .wins button, #history .fbar button, #history .g-acts button')]
                .filter(n => n.offsetParent !== null && (n.offsetHeight < 44 || n.offsetWidth < 44)).map(n => n.textContent + ' ' + n.offsetWidth + 'x' + n.offsetHeight)""")
            self.assertEqual(small, [])

    # ---- the weather on a game card (src/fetch_weather.py; shown, never priced with)

    WEATHER_KEYS = ("roof", "line", "flag", "pulled_utc", "temp_f", "wind_mph", "gust_mph", "wind_avg_mph", "precip_chance", "precip_in",
                    "snow_in", "precip", "note")

    def weather(self, roof: str, line: str | None = None, flag: str | None = None, **numbers) -> dict:
        """One game's "weather" with the keys fetch_weather.for_game() writes."""
        return {**dict.fromkeys(self.WEATHER_KEYS), "roof": roof, "line": line, "flag": flag, **numbers}

    def weather_board(self) -> dict:
        """The published board with its games swapped for five made-up ones: a storm, a calm day, a dome, a
        retractable roof, and a game from a board built before the weather was added."""
        kickoff = (datetime.now(timezone.utc) + timedelta(days=2)).replace(minute=0, second=0, microsecond=0)

        def game(away: str, home: str, stadium: str, roof: str | None, hours: int, **more) -> dict:
            return {"game": f"{away}@{home}", "game_id": f"2026_15_{away}_{home}", "away": away, "home": home,
                    "kickoff_utc": (kickoff + timedelta(hours=hours)).isoformat(timespec="minutes"), "home_spread": -3.0, "total": 41.5,
                    "blowout": False, "away_record": "8-5", "home_record": "9-4", "stadium": stadium, "roof": roof, "temp": None, "wind": None,
                    "injuries": [], "moneylines": {}, **more}

        storm = self.weather("outdoors", "28°F · wind 18 mph (gusts 31) · snow 70%, 1.2 in", "wind above 15 mph, snow likely", temp_f=28,
                             wind_mph=18, gust_mph=31, wind_avg_mph=17, precip_chance=70, precip_in=0.1, snow_in=1.2, precip="snow")
        calm = self.weather("outdoors", "37°F · wind 4 mph · rain 4%", temp_f=37, wind_mph=4, gust_mph=8, wind_avg_mph=4, precip_chance=4,
                            precip_in=0.0, snow_in=0.0, precip="rain")
        slate = [game("KC", "BUF", "Highmark Stadium", "outdoors", 0, weather=storm, temp=30, wind=9),  # the schedule's own numbers too
                 game("MIN", "NE", "Gillette Stadium", "outdoors", 1, weather=calm),
                 game("TEN", "DET", "Ford Field", "dome", 2, weather=self.weather("dome")),
                 game("PHI", "ARI", "State Farm Stadium", None, 3, weather=self.weather("retractable roof", "retractable roof")),
                 game("DAL", "SEA", "Lumen Field", "outdoors", 4, temp=49, wind=13)]  # no "weather" at all
        return {**self.picks, "slate": slate, "legs": [], "skips": [], "gated": [], "sgps": {"two_leg": [], "three_leg": []}, "game_sgps": {},
                "boosts": [], "inactives": []}

    def show_weather_board(self) -> dict:
        doctored = self.weather_board()
        self.page.route("**/picks.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(doctored)))
        self.open()
        return doctored

    def venue_lines(self, away: str, home: str) -> list[str]:
        return self.page.locator(f"#{away}-{home} .g-venue").all_inner_texts()

    def test_a_game_card_shows_the_forecast_for_kickoff_and_flags_wind_rain_or_snow(self):
        self.show_weather_board()
        self.assertEqual(self.venue_lines("KC", "BUF"), ["Highmark Stadium · outdoors · 28°F · wind 18 mph (gusts 31) · snow 70%, 1.2 in",
                                                         "Weather: wind above 15 mph, snow likely"])  # the forecast, not the schedule's 30°F
        self.assertEqual(self.page.locator("#KC-BUF .g-head .bd.w").all_inner_texts(), ["Weather: wind above 15 mph, snow likely"])
        self.assertEqual(self.venue_lines("MIN", "NE"), ["Gillette Stadium · outdoors · 37°F · wind 4 mph · rain 4%"])
        self.assertEqual(self.venue_lines("TEN", "DET"), ["Ford Field · dome"])
        self.assertEqual(self.venue_lines("PHI", "ARI"), ["State Farm Stadium · retractable roof"])
        self.assertEqual(self.venue_lines("DAL", "SEA"), ["Lumen Field · outdoors · 49°F · wind 13 mph"])  # an older board still reads
        self.assertEqual(self.page.locator("#games .g-head .bd.w").count(), 1)  # one flagged game of the five

    def test_the_flag_is_seen_without_opening_the_card_and_nothing_scrolls_sideways(self):
        doctored = self.weather_board()
        doctored["slate"][0]["weather"].update(line="-3°F · wind 15 mph (gusts 47) · rain or snow 100%, 0.35 in", wind_mph=15, gust_mph=47,
                                               flag="gusts of 35 mph or more, rain or snow likely")  # the longest a card can get
        doctored["slate"][0]["blowout"] = True
        self.page.route("**/picks.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(doctored)))
        self.open()
        self.page.locator("#KC-BUF .g-head").click()  # shut the card: the first kickoff starts open
        self.assertNotIn("open", (self.page.locator("#KC-BUF").get_attribute("class") or "").split())
        self.assertTrue(self.page.locator("#KC-BUF .bd.w").is_visible())
        self.assertEqual(self.page.locator("#KC-BUF .bd.w").all_inner_texts(), ["Weather: gusts of 35 mph or more, rain or snow likely"])
        self.assertIn("blowout rule on", self.venue_lines("KC", "BUF")[0])
        self.assertLessEqual(self.page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth"), 0)
        box = self.page.locator("#KC-BUF .bd.w").bounding_box()
        self.assertLessEqual(box["x"] + box["width"], 390)

    def test_the_games_tab_credits_open_meteo_with_a_link_beside_the_forecasts(self):
        self.show_weather_board()
        link = self.page.locator("#g-foot footer a")
        self.assertEqual(link.all_inner_texts(), ["Weather data by Open-Meteo.com"])
        self.assertEqual((link.get_attribute("href"), link.get_attribute("target"), link.get_attribute("rel")),
                         ("https://open-meteo.com/", "_blank", "noopener"))
        self.assertIn("changes no price", self.page.inner_text("#g-foot footer"))

    def test_the_forecast_is_only_read_for_the_games_tab_where_the_credit_is(self):
        self.assertIn("(onGames && g.weather) || {}", function_body("gameCard"))
        self.assertEqual(re.findall(r"\bwx\.(\w+)", script_text()), ["line", "line", "line", "flag"])
        self.assertNotIn("weather", function_body("cardFrame").replace("Weather: ${spec.flag}", ""))  # History's cards share this frame

    # ---- the History tab (docs/record.json, written by src/grade.py)

    def record(self) -> dict:
        record = published()[2]
        if record is None or not record["legs"]:
            self.skipTest("the grader has not written docs/record.json with graded legs yet")
        return record

    def open_history(self) -> None:
        self.open("#history")
        self.page.wait_for_function("() => document.getElementById('h-list') && document.getElementById('h-list').childElementCount > 0")

    def period(self, record: dict, days: int | None) -> set[str]:
        """The games a period of the History toggle covers: kickoffs in the last `days` days, or the record's season."""
        if days is None:
            return {game["game_id"] for game in record["games"] if game["season"] == record["season"]}
        now = datetime.now(timezone.utc)
        ages = {game["game_id"]: (now - datetime.fromisoformat(game["kickoff_utc"])).total_seconds() for game in record["games"]}
        if any(abs(age - days * 86400) < 120 for age in ages.values()):
            self.skipTest("a game is on the edge of the period right now")
        return {game_id for game_id, age in ages.items() if age <= days * 86400}

    @staticmethod
    def fixed(x: float, digits: int) -> str:
        """JavaScript's toFixed, which rounds an exact half up where Python's format rounds it to even."""
        return str(Decimal(x).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))

    def tally(self, rows: list[dict]) -> dict:
        counted = [row for row in rows if row["result"] != "void"]
        w, l = sum(row["result"] == "win" for row in counted), sum(row["result"] == "loss" for row in counted)
        profit = 0.0
        for row in counted:  # the page's order of adding, so the float sums match to the last digit
            profit += row["profit"]
        decimal = [1 + (row["price"] / 100 if row["price"] > 0 else 100 / -row["price"]) for row in counted]
        average = sum(decimal) / len(decimal) if decimal else None
        return {"n": len(counted), "record": f"{w}-{l}" + (f"-{len(counted) - w - l}" if len(counted) - w - l else ""),
                "hit": w / (w + l) if w + l else None, "roi": profit / len(counted) if counted else None, "profit": profit,
                "breakeven": 1 / average if average else None}

    def table(self, selector: str, columns: int, index: int = 0) -> list[list[tuple[str, str]]]:
        """The rows of one of the History tab's tables as (text, class) cells, without its header row."""
        tables = self.page.locator(selector)
        if index >= tables.count():
            return []
        cells = tables.nth(index).evaluate("t => [...t.children].map(n => [n.textContent, n.className])")
        return [cells[i:i + columns] for i in range(columns, len(cells), columns)]

    def test_history_shows_the_record_hit_rate_and_roi_for_each_period_and_remembers_the_choice(self):
        record = self.record()
        self.open_history()
        self.assertEqual(self.page.get_attribute("#history [data-win='season']", "aria-pressed"), "true")
        for value, days in (("season", None), ("30", 30), ("7", 7)):
            with self.subTest(period=value):
                self.page.click(f"#history [data-win='{value}']")
                self.assertEqual(self.page.get_attribute(f"#history [data-win='{value}']", "aria-pressed"), "true")
                games = self.period(record, days)
                t = self.tally([leg for leg in record["legs"] if leg["game_id"] in games])
                summary = self.page.inner_text("#history .hsum")
                if not t["n"]:
                    self.assertIn("No graded legs", summary)
                    continue
                self.assertEqual(self.page.inner_text("#history .hsum .big"), t["record"])
                roi = ("+" if t["roi"] >= 0 else "") + self.fixed(t["roi"] * 100, 1) + "%"
                units = ("+" if t["profit"] >= 0 else "−") + self.fixed(abs(t["profit"]), 2) + "u"
                for part in (self.fixed(t["hit"] * 100, 0) + "%", roi, units, f"{t['n']} graded legs"):
                    self.assertIn(part, summary)
                self.assertEqual(self.page.locator("#h-list .game").count(), len(games))
        self.open_history()
        self.assertEqual(self.page.get_attribute("#history [data-win='7']", "aria-pressed"), "true")

    def test_history_splits_give_sample_sizes_and_color_the_hit_rate_against_breakeven(self):
        record = self.record()
        self.open_history()
        legs = [leg for leg in record["legs"] if leg["game_id"] in self.period(record, None)]
        self.assertEqual(self.page.locator("#history .split").evaluate_all("nodes => nodes.map(n => n.dataset.split)"),
                         ["Tier", "Market", "Over, under or TD", "Calibrated and literal", "Book", "Favorite or underdog", "Game total"])
        bucket_of = {"Tier": lambda leg: leg["tier"] and f"{leg['tier']} tier", "Book": lambda leg: f"Bet at {leg['book']}",
                     "Game total": lambda leg: leg["total_bucket"] and f"Total {leg['total_bucket']}"}
        for split, bucket in bucket_of.items():
            with self.subTest(split=split):
                buckets: dict[str, list[dict]] = {}
                for leg in legs:
                    if bucket(leg):
                        buckets.setdefault(bucket(leg), []).append(leg)
                rows = self.table(f"#history .split[data-split='{split}'] .tbl", 5)
                self.assertEqual(sorted(row[0][0] for row in rows), sorted(buckets))
                for (label, _), (n, _), (record_text, _), (hit, hit_class), _ in rows:
                    t = self.tally(buckets[label])
                    self.assertEqual((int(n), record_text), (t["n"], t["record"]), label)
                    self.assertEqual(hit, "–" if t["hit"] is None else self.fixed(t["hit"] * 100, 0) + "%")
                    if t["hit"] is not None:
                        self.assertIn("good" if t["hit"] >= t["breakeven"] else "bad", hit_class.split(), label)
        sizes = self.table("#history .split[data-split='Market'] .tbl", 5)
        self.assertEqual(sum(int(row[1][0]) for row in sizes), self.tally(legs)["n"])  # every counted leg is in one market

    def test_history_calibration_compares_the_model_probability_with_the_hit_rate(self):
        record = self.record()
        self.open_history()
        decided = [leg for leg in record["legs"] if leg["game_id"] in self.period(record, None) and leg["result"] in ("win", "loss")]
        bins: dict[int, list[dict]] = {}
        for leg in decided:
            bins.setdefault(min(19, int(leg["model_prob"] * 20)), []).append(leg)
        rows = self.table("#h-calibration .tbl", 5)
        self.assertEqual([row[0][0] for row in rows], [f"{k * 5} to {k * 5 + 5}%" for k in sorted(bins)])
        for row, k in zip(rows, sorted(bins)):
            wins = sum(leg["result"] == "win" for leg in bins[k])
            self.assertEqual(int(row[1][0]), len(bins[k]))
            self.assertEqual(row[4][0], self.fixed(wins / len(bins[k]) * 100, 0) + "%")

    def test_history_shows_every_market_and_side_in_each_tier(self):
        record = self.record()
        self.open_history()
        legs = [leg for leg in record["legs"] if leg["game_id"] in self.period(record, None)]
        names = {"player_rush_attempts": "Attempts", "player_rush_yds": "Rush yards", "player_receptions": "Receptions",
                 "player_reception_yds": "Receiving yards", "player_anytime_td": "TD"}
        words = {"over": " overs", "under": " unders", "yes": ""}
        expected = {}
        for key, name in names.items():
            for side, word in words.items():
                mine = [leg for leg in legs if leg["market_key"] == key and leg["side"] == side]
                if mine:
                    expected[name + word] = {tier: self.tally([leg for leg in mine if leg["tier"] == tier]) for tier in ("A", "B")}
        self.assertEqual(self.page.inner_text("#h-tiers .who"), "By market and side, in each tier")
        rows = self.table("#h-tiers .tbl", 5)
        self.assertEqual([row[0][0] for row in rows], list(expected))  # markets in the board's order, overs before unders
        for (label, _), (a_record, _), (a_hit, a_class), (b_record, _), (b_hit, b_class) in rows:
            with self.subTest(row=label):
                for tier, shown, hit, hit_class in (("A", a_record, a_hit, a_class), ("B", b_record, b_hit, b_class)):
                    t = expected[label][tier]
                    self.assertEqual(shown, t["record"] if t["n"] else "–")
                    self.assertEqual(hit, "–" if t["hit"] is None else self.fixed(t["hit"] * 100, 0) + "%")
                    if t["hit"] is not None:
                        self.assertIn("good" if t["hit"] >= t["breakeven"] else "bad", hit_class.split())
        total = sum(expected[label][tier]["n"] for label in expected for tier in ("A", "B"))
        self.assertEqual(total, self.tally(legs)["n"])  # every counted leg is in exactly one cell
        self.page.click("#history [data-win='7']")
        self.assertEqual(self.page.locator("#h-tiers").count(), 1)  # the table follows the period toggle

    def test_history_watches_td_favourites_against_the_books_number(self):
        watched = self.record().get("td_favourites")
        if not watched:
            self.skipTest("docs/record.json has no TD favourites block yet")
        self.open_history()
        self.assertEqual(self.page.inner_text("#h-watch .who"), "Watching: TD favourites under +200")
        rows = self.table("#h-watch .tbl", 5)
        self.assertEqual([row[0][0] for row in rows], [period["label"] for period in watched["periods"]])
        self.assertEqual([period["key"] for period in watched["periods"]], ["since", "before"])  # the games since come first
        for row, period in zip(rows, watched["periods"]):
            with self.subTest(period=period["key"]):
                self.assertEqual(int(row[1][0]), period["n"])
                if not period["n"]:
                    self.assertEqual([cell[0] for cell in row[2:]], ["–", "–", "–"])
                    continue
                rate = period["scored"] / period["n"]
                self.assertEqual(row[2][0], self.fixed(rate * 100, 1) + "%")
                self.assertEqual(row[3][0], self.fixed(period["book"] * 100, 1) + "%")
                gap = rate - period["book"]
                self.assertTrue(row[4][0].startswith(("+" if gap >= 0 else "−") + self.fixed(abs(gap) * 100, 1)), row[4][0])
                self.assertIn("good" if gap > 0 else "bad", row[4][1].split())
                if period["margin"]:
                    self.assertTrue(row[4][0].endswith(" ±" + self.fixed(period["margin"] * 100, 0)), row[4][0])

    def test_history_sets_the_board_beside_the_shadow_for_receiving_yards(self):
        shadow = self.record().get("shadow")
        if not shadow:
            self.skipTest("docs/record.json has no live-against-shadow block yet")
        self.open_history()
        self.assertEqual(self.page.inner_text("#h-shadow .who"), "Watching: receiving yards, live against shadow")
        rows = self.table("#h-shadow .tbl", 5)
        self.assertEqual([row[0][0] for row in rows], ["Live", "Shadow", "Only live lists", "Only shadow lists"])
        for row, version in zip(rows, shadow["rows"]):
            with self.subTest(row=version["key"]):
                self.assertEqual(int(row[1][0]), version["n"])
                if not version["n"]:
                    self.assertEqual([cell[0] for cell in row[2:]], ["–", "–", "–"])
                    continue
                self.assertEqual(row[2][0], f"{version['w']}-{version['l']}" + (f"-{version['p']}" if version["p"] else ""))
                self.assertEqual(row[3][0], ("+" if version["profit"] >= 0 else "−") + self.fixed(abs(version["profit"]), 2) + "u")
                self.assertEqual(row[4][0], ("+" if version["roi"] >= 0 else "") + self.fixed(version["roi"] * 100, 1) + "%")
        meta = self.page.inner_text("#h-shadow .meta")
        self.assertIn("never shown on the board", meta)
        self.assertIn(f"Counted on the {shadow['games']} graded game" if shadow["since_utc"] else "No board has been priced both ways yet.", meta)

    def test_the_shadow_table_gives_legs_record_and_return_whatever_the_period(self):
        made_up = {"switch": "passing_fix", "market": "receiving yards", "note": "A made-up note.", "since_utc": "2026-12-08T13:37:04+00:00", "games": 14,
                   "rows": [{"key": "live", "label": "Live", "n": 23, "w": 11, "l": 11, "p": 1, "voids": 0, "profit": -1.3364, "roi": -0.0581},
                            {"key": "shadow", "label": "Shadow", "n": 19, "w": 12, "l": 7, "p": 0, "voids": 1, "profit": 3.9, "roi": 0.2053},
                            {"key": "live_only", "label": "Only live lists", "n": 6, "w": 1, "l": 5, "p": 0, "voids": 0, "profit": -4.1, "roi": -0.6833},
                            {"key": "shadow_only", "label": "Only shadow lists", "n": 0, "w": 0, "l": 0, "p": 0, "voids": 0, "profit": 0.0, "roi": None}]}
        doctored = {**self.record(), "shadow": made_up}
        self.page.route("**/record.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(doctored)))
        self.open_history()
        expected = [["Live", "23", "11-11-1", "−1.34u", "-5.8%"], ["Shadow", "19", "12-7", "+3.90u", "+20.5%"],
                    ["Only live lists", "6", "1-5", "−4.10u", "-68.3%"], ["Only shadow lists", "0", "–", "–", "–"]]
        rows = self.table("#h-shadow .tbl", 5)
        self.assertEqual([[cell[0] for cell in row] for row in rows], expected)
        for row, units, roi in zip(rows, ("bad", "good", "bad", None), ("bad", "good", "bad", None)):
            for cell, colour in ((row[3], units), (row[4], roi)):
                self.assertEqual({"good", "bad"} & set(cell[1].split()), {colour} if colour else set())
        self.assertEqual(self.page.inner_text("#h-shadow .meta"), "A made-up note. Counted on the 14 graded games priced both ways since Tue Dec 8.")
        self.page.click("#history [data-win='7']")  # it is counted since the shadow began, so the period toggle leaves it alone
        self.assertEqual([[cell[0] for cell in row] for row in self.table("#h-shadow .tbl", 5)], expected)

    # ---- every over on hold: the A tier before and since

    HOLD_ROWS = ["A tier before", "Its overs, on hold now", "Its unders and TDs", "A tier since", "Overs since, on hold"]

    def test_history_dates_the_overs_hold_and_counts_the_a_tier_before_and_since(self):
        block = self.record().get("overs_hold")
        if not block:
            self.skipTest("docs/record.json has no overs hold block yet")
        self.open_history()
        self.assertEqual(self.page.inner_text("#h-hold .who"), "Every over on hold from Sat Dec 19")
        self.assertIn("went on hold with the boards of Sat Dec 19, 2026", self.page.inner_text("#h-hold .meta"))
        rows = self.table("#h-hold .tbl", 5)
        self.assertEqual([row[0][0] for row in rows], self.HOLD_ROWS)
        for row, counted in zip(rows, block["rows"]):
            with self.subTest(row=counted["key"]):
                self.assertEqual(int(row[1][0]), counted["n"])
                if not counted["n"]:
                    self.assertEqual([cell[0] for cell in row[2:]], ["–", "–", "–"])
                    continue
                self.assertEqual(row[2][0], f"{counted['w']}-{counted['l']}" + (f"-{counted['p']}" if counted["p"] else ""))
                self.assertEqual(row[3][0], ("+" if counted["profit"] >= 0 else "−") + self.fixed(abs(counted["profit"]), 2) + "u")
                self.assertEqual(row[4][0], ("+" if counted["roi"] >= 0 else "") + self.fixed(counted["roi"] * 100, 1) + "%")
        # the card sits right under the table of every market and side in each tier, which is where the A tier is read
        order = self.page.evaluate("() => [...document.querySelectorAll('#history > .card[id]')].map(card => card.id)")
        self.assertEqual(order[order.index("h-tiers") + 1], "h-hold")

    def test_the_overs_hold_table_counts_a_made_up_record_exactly_whatever_the_period(self):
        made_up = {"from_utc": "2026-12-19T05:00:00+00:00", "title": "A made-up title", "note": "A made-up note.",
                   "rows": [{"key": "a_before", "label": "A tier before", "n": 92, "w": 46, "l": 45, "p": 1, "voids": 2, "profit": -3.1449, "roi": -0.0342},
                            {"key": "a_before_overs", "label": "Its overs, on hold now", "n": 31, "w": 15, "l": 16, "p": 0, "voids": 0, "profit": -2.5, "roi": -0.0806},
                            {"key": "a_before_rest", "label": "Its unders and TDs", "n": 61, "w": 31, "l": 29, "p": 1, "voids": 2, "profit": -0.6449, "roi": -0.0106},
                            {"key": "a_since", "label": "A tier since", "n": 9, "w": 6, "l": 3, "p": 0, "voids": 0, "profit": 2.45, "roi": 0.2722},
                            {"key": "overs_since", "label": "Overs since, on hold", "n": 0, "w": 0, "l": 0, "p": 0, "voids": 0, "profit": 0.0, "roi": None}]}
        doctored = {**self.record(), "overs_hold": made_up}
        self.page.route("**/record.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(doctored)))
        self.open_history()
        expected = [["A tier before", "92", "46-45-1", "−3.14u", "-3.4%"], ["Its overs, on hold now", "31", "15-16", "−2.50u", "-8.1%"],
                    ["Its unders and TDs", "61", "31-29-1", "−0.64u", "-1.1%"], ["A tier since", "9", "6-3", "+2.45u", "+27.2%"],
                    ["Overs since, on hold", "0", "–", "–", "–"]]
        rows = self.table("#h-hold .tbl", 5)
        self.assertEqual([[cell[0] for cell in row] for row in rows], expected)
        for row, colour in zip(rows, ("bad", "bad", "bad", "good", None)):
            for cell in (row[3], row[4]):
                self.assertEqual({"good", "bad"} & set(cell[1].split()), {colour} if colour else set())
        self.assertEqual((self.page.inner_text("#h-hold .who"), self.page.inner_text("#h-hold .meta")), ("A made-up title", "A made-up note."))
        self.page.click("#history [data-win='7']")  # it is counted by the board each leg was graded on, so the period toggle leaves it alone
        self.assertEqual([[cell[0] for cell in row] for row in self.table("#h-hold .tbl", 5)], expected)

    def test_a_record_from_before_the_hold_was_dated_shows_no_card_and_breaks_nothing(self):
        older = {key: value for key, value in self.record().items() if key not in ("overs_hold", "td_blend")}  # a record the grader wrote before 2026-12-19
        self.page.route("**/record.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(older)))
        self.open_history()
        self.assertEqual(self.page.locator("#h-hold").count() + self.page.locator("#h-blend").count(), 0)
        self.assertEqual(self.page.locator("#h-tiers").count(), 1)  # the rest of the tab is drawn as before

    # ---- the TD blend at 50%: the TD legs on the boards priced at each weight

    BLEND_ROWS = ["TD legs at 25%, Dec 1 to Dec 18", "Of those, A tier", "TD legs at 50%, since", "Of those, A tier", "TD legs before any blend"]

    def test_history_dates_the_td_blend_and_counts_the_td_legs_at_each_weight(self):
        block = self.record().get("td_blend")
        if not block:
            self.skipTest("docs/record.json has no TD blend block yet")
        self.open_history()
        self.assertEqual(self.page.inner_text("#h-blend .who"), "TD blend at 50% from Sat Dec 19")
        self.assertIn("25% of the way from Dec 1, 2026 and 50% from the boards of Sat Dec 19, 2026", self.page.inner_text("#h-blend .meta"))
        rows = self.table("#h-blend .tbl", 5)
        self.assertEqual([row[0][0] for row in rows], self.BLEND_ROWS)
        for row, counted in zip(rows, block["rows"]):
            with self.subTest(row=counted["key"]):
                self.assertEqual(int(row[1][0]), counted["n"])
                if not counted["n"]:
                    self.assertEqual([cell[0] for cell in row[2:]], ["–", "–", "–"])
                    continue
                self.assertEqual(row[2][0], f"{counted['w']}-{counted['l']}" + (f"-{counted['p']}" if counted["p"] else ""))
                self.assertEqual(row[3][0], ("+" if counted["profit"] >= 0 else "−") + self.fixed(abs(counted["profit"]), 2) + "u")
                self.assertEqual(row[4][0], ("+" if counted["roi"] >= 0 else "") + self.fixed(counted["roi"] * 100, 1) + "%")
        # the two dated changes sit together, under the table of every market and side in each tier
        order = self.page.evaluate("() => [...document.querySelectorAll('#history > .card[id]')].map(card => card.id)")
        self.assertEqual(order[order.index("h-tiers") + 1:order.index("h-tiers") + 3], ["h-hold", "h-blend"])

    def test_the_td_blend_table_counts_a_made_up_record_exactly_and_leaves_the_overs_hold_card_alone(self):
        made_up = {"from_utc": "2026-12-19T05:00:00+00:00", "title": "A made-up blend", "note": "A made-up blend note.",
                   "rows": [{"key": "td_25", "label": "TD legs at 25%, Dec 1 to Dec 18", "n": 28, "w": 10, "l": 17, "p": 1, "voids": 1, "profit": -4.7979, "roi": -0.1714},
                            {"key": "td_25_a", "label": "Of those, A tier", "n": 0, "w": 0, "l": 0, "p": 0, "voids": 0, "profit": 0.0, "roi": None},
                            {"key": "td_50", "label": "TD legs at 50%, since", "n": 11, "w": 6, "l": 5, "p": 0, "voids": 0, "profit": 2.305, "roi": 0.2095},
                            {"key": "td_50_a", "label": "Of those, A tier", "n": 3, "w": 1, "l": 2, "p": 0, "voids": 0, "profit": -0.75, "roi": -0.25},
                            {"key": "td_none", "label": "TD legs before any blend", "n": 24, "w": 12, "l": 12, "p": 0, "voids": 0, "profit": 3.6379, "roi": 0.1516}]}
        doctored = {**self.record(), "td_blend": made_up}
        self.page.route("**/record.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(doctored)))
        self.open_history()
        expected = [["TD legs at 25%, Dec 1 to Dec 18", "28", "10-17-1", "−4.80u", "-17.1%"], ["Of those, A tier", "0", "–", "–", "–"],
                    ["TD legs at 50%, since", "11", "6-5", "+2.31u", "+20.9%"], ["Of those, A tier", "3", "1-2", "−0.75u", "-25.0%"],
                    ["TD legs before any blend", "24", "12-12", "+3.64u", "+15.2%"]]
        rows = self.table("#h-blend .tbl", 5)
        self.assertEqual([[cell[0] for cell in row] for row in rows], expected)
        for row, colour in zip(rows, ("bad", None, "good", "bad", "good")):
            for cell in (row[3], row[4]):
                self.assertEqual({"good", "bad"} & set(cell[1].split()), {colour} if colour else set())
        self.assertEqual((self.page.inner_text("#h-blend .who"), self.page.inner_text("#h-blend .meta")), ("A made-up blend", "A made-up blend note."))
        if self.record().get("overs_hold"):  # the other dated card is drawn from its own block, as it was
            self.assertEqual(self.page.inner_text("#h-hold .who"), "Every over on hold from Sat Dec 19")
            self.assertEqual([row[0][0] for row in self.table("#h-hold .tbl", 5)], self.HOLD_ROWS)
        self.page.click("#history [data-win='7']")  # counted by the board each leg was graded on, so the period toggle leaves it alone
        self.assertEqual([[cell[0] for cell in row] for row in self.table("#h-blend .tbl", 5)], expected)

    def test_a_record_from_before_the_blend_was_dated_shows_no_blend_card_and_breaks_nothing(self):
        older = {key: value for key, value in self.record().items() if key != "td_blend"}  # a record the grader wrote on 2026-12-18
        self.page.route("**/record.json*", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(older)))
        self.open_history()
        self.assertEqual(self.page.locator("#h-blend").count(), 0)
        self.assertEqual(self.page.locator("#h-tiers").count(), 1)
        self.assertEqual(self.page.locator("#h-hold").count(), 1 if older.get("overs_hold") else 0)  # the overs hold card does not depend on it

    # ---- the closing line and the suggested tickets

    CLOSE_ROWS = ["Every leg listed", "Listed as A tier", "Listed as B tier", "Attempts", "Rush yards", "Receptions", "Receiving yards", "TD",
                  "Still on the last board", "Off the board by then"]

    @staticmethod
    def close_groups(legs: list[dict]) -> list[list[dict]]:
        """The closing line card's rows, in its order: everything, each tier as first listed, each market, on or off the last board."""
        markets = ["player_rush_attempts", "player_rush_yds", "player_receptions", "player_reception_yds", "player_anytime_td"]
        return ([legs] + [[leg for leg in legs if leg["tier"] == tier] for tier in ("A", "B")]
                + [[leg for leg in legs if leg["market_key"] == market] for market in markets]
                + [[leg for leg in legs if leg["final"]], [leg for leg in legs if not leg["final"]]])

    def close_cells(self, legs: list[dict]) -> list[str]:
        toward, against, same = (sum(leg["move"] == move for leg in legs) for move in ("toward", "against", "same"))
        return [str(toward), str(against), str(same), self.fixed(toward / (toward + against) * 100, 0) + "%" if toward + against else "–"]

    def test_history_says_how_often_the_line_moved_toward_the_model_by_tier_and_by_market(self):
        closing = self.record().get("closing")
        if not closing:
            self.skipTest("docs/record.json has no closing line block yet")
        record = self.record()
        self.open_history()
        self.assertEqual(self.page.inner_text("#h-close .who"), "Closing line")
        for value, days in (("season", None), ("30", 30), ("7", 7)):
            with self.subTest(period=value):
                self.page.click(f"#history [data-win='{value}']")
                games = self.period(record, days)
                legs = [leg for leg in closing["legs"] if leg["game_id"] in games]
                rows = self.table("#h-close .tbl", 5)
                if not legs:
                    self.assertEqual(rows, [])
                    self.assertIn("Nothing graded in this period.", self.page.inner_text("#h-close"))
                    continue
                self.assertEqual([row[0][0] for row in rows], self.CLOSE_ROWS)
                for row, group in zip(rows, self.close_groups(legs)):
                    self.assertEqual([cell[0] for cell in row[1:]], self.close_cells(group), row[0][0])
                left = [sum(leg["move"] == move for leg in legs) for move in ("new", "off", None)]
                self.assertIn(f"Not counted: {left[0]} first listed on the last board, {left[1]} whose book had taken the price down, "
                              f"{left[2]} with no closing price kept.", self.page.inner_text("#h-close"))
                early = any(game["game_id"] in games and game["kickoff_utc"] < closing["every_leg_from_utc"] for game in record["games"])
                meta = self.page.locator("#h-close .meta").first.inner_text()
                self.assertTrue(meta.startswith(closing["note"]))
                self.assertEqual(closing["gap"] in meta, early)  # the gap is only said while the period reaches back into it

    def test_the_closing_line_table_counts_a_made_up_record_exactly(self):
        record = self.record()
        game = record["games"][0]["game_id"]
        leg = lambda tier, market, final, move: {"game_id": game, "tier": tier, "market_key": market, "final": final, "move": move}  # noqa: E731
        made_up = {"note": "A made-up note.", "gap": "A made-up gap.", "every_leg_from_utc": "2020-01-01T00:00:00+00:00", "legs": (
            [leg("A", "player_rush_attempts", True, "toward")] * 3 + [leg("A", "player_rush_attempts", False, "against")]
            + [leg("B", "player_receptions", True, "against")] * 2 + [leg("B", "player_receptions", False, "same")]
            + [leg("B", "player_anytime_td", True, "new"), leg("B", "player_anytime_td", True, "off"), leg("A", "player_rush_yds", False, None)])}
        self.page.route("**/record.json*", lambda route: route.fulfill(status=200, content_type="application/json",
                                                                       body=json.dumps({**record, "closing": made_up})))
        self.open_history()
        rows = self.table("#h-close .tbl", 5)
        self.assertEqual([[cell[0] for cell in row] for row in rows], [
            ["Every leg listed", "3", "3", "1", "50%"], ["Listed as A tier", "3", "1", "0", "75%"], ["Listed as B tier", "0", "2", "1", "0%"],
            ["Attempts", "3", "1", "0", "75%"], ["Rush yards", "0", "0", "0", "–"], ["Receptions", "0", "2", "1", "0%"],
            ["Receiving yards", "0", "0", "0", "–"], ["TD", "0", "0", "0", "–"],
            ["Still on the last board", "3", "2", "0", "60%"], ["Off the board by then", "0", "1", "1", "0%"]])
        colours = [({"good", "bad"} & set(row[4][1].split())) for row in rows]
        self.assertEqual(colours, [set(), {"good"}, {"bad"}, {"good"}, set(), {"bad"}, set(), set(), {"good"}, {"bad"}])  # even is neither
        text = self.page.inner_text("#h-close")
        self.assertIn("Not counted: 1 first listed on the last board, 1 whose book had taken the price down, 1 with no closing price kept.", text)
        self.assertEqual(self.page.locator("#h-close .meta").first.inner_text(), "A made-up note.")  # every leg was followed: no gap to mention

    def test_history_grades_the_suggested_tickets_as_whole_tickets(self):
        tickets = self.record().get("tickets")
        if not tickets:
            self.skipTest("docs/record.json has no suggested tickets block yet")
        record = self.record()
        self.open_history()
        self.assertEqual(self.page.inner_text("#h-tickets .who"), "Suggested tickets")
        self.assertEqual(self.page.inner_text("#h-tickets .meta"), tickets["note"])
        for value, days in (("season", None), ("7", 7)):
            with self.subTest(period=value):
                self.page.click(f"#history [data-win='{value}']")
                games = self.period(record, days)
                mine = [row for row in tickets["rows"] if row["game_id"] in games]
                rows = self.table("#h-tickets .tbl", 5)
                self.assertEqual([row[0][0] for row in rows], [one["label"] for one in tickets["lists"]] + ["All tickets"])
                parts = [[row for row in mine if row["list"] == one["key"]] for one in tickets["lists"]] + [mine]
                for row, part in zip(rows, parts):
                    t = self.tally(part)
                    self.assertEqual(int(row[1][0]), t["n"], row[0][0])
                    if not t["n"]:
                        self.assertEqual([cell[0] for cell in row[2:]], ["–", "–", "–"])
                        continue
                    self.assertEqual(row[2][0], t["record"])
                    self.assertEqual(row[3][0], ("+" if t["profit"] >= 0 else "−") + self.fixed(abs(t["profit"]), 2) + "u")
                    self.assertEqual(row[4][0], ("+" if t["roi"] >= 0 else "") + self.fixed(t["roi"] * 100, 1) + "%")
                    self.assertIn("good" if t["profit"] >= 0 else "bad", row[3][1].split())

    def test_the_tickets_table_counts_a_made_up_record_exactly(self):
        record = self.record()
        game = record["games"][0]["game_id"]
        row = lambda name, price, result, profit: {"game_id": game, "list": name, "price": price, "result": result, "profit": profit}  # noqa: E731
        made_up = {"note": "A made-up note.", "lists": [{"key": "two_leg", "label": "Two leg"}, {"key": "three_leg", "label": "Three leg"},
                                                        {"key": "boost", "label": "Boost"}],
                   "rows": [row("two_leg", 250, "win", 2.5), row("two_leg", 300, "loss", -1.0), row("two_leg", 280, "push", 0.0), row("two_leg", 260, "void", 0.0),
                            row("three_leg", 600, "loss", -1.0), row("three_leg", 650, "loss", -1.0)]}
        self.page.route("**/record.json*", lambda route: route.fulfill(status=200, content_type="application/json",
                                                                       body=json.dumps({**record, "tickets": made_up})))
        self.open_history()
        rows = self.table("#h-tickets .tbl", 5)
        self.assertEqual([[cell[0] for cell in row] for row in rows], [
            ["Two leg", "3", "1-1-1", "+1.50u", "+50.0%"], ["Three leg", "2", "0-2", "−2.00u", "-100.0%"], ["Boost", "0", "–", "–", "–"],
            ["All tickets", "5", "1-3-1", "−0.50u", "-10.0%"]])  # the void ticket is no bet; the push is a bet that returned its stake

    def test_a_graded_leg_says_which_way_its_first_book_went_and_not_at_what_price(self):
        record = self.record()
        self.assertEqual([key for leg in record["legs"] + record["skips"] for key in leg if key.startswith("close_")], [])  # not published
        legs = [leg for leg in record["legs"] if leg["game_id"] == record["games"][0]["game_id"]]
        words = {"toward": "had moved toward this side", "against": "had moved against this side", "same": "had not moved"}
        moved = next((leg for leg in legs if leg.get("move") in words), None)
        if moved is None:
            self.skipTest("the newest graded game has no leg with a closing price")
        self.open_history()
        row = self.page.locator(f"#h-{moved['game_id']} .leg.graded[data-id='{moved['id']}']").first
        row.locator(".leg-main").click()
        said = self.page.locator(f"#h-{moved['game_id']} .leg.graded[data-id='{moved['id']}'] .leg-more").first.inner_text()
        self.assertIn(f"By the last board {moved['first_book']} {words[moved['move']]}.", said)
        self.assertNotIn(" closed ", said)
        notes = self.page.evaluate("""() => ['toward', 'against', 'same', 'new', 'off', null].map((move) => closeNote({ move, first_book: 'DK' }))""")
        self.assertEqual(notes, [" By the last board DK had moved toward this side.", " By the last board DK had moved against this side.",
                                 " By the last board DK had not moved.", " First listed on the last board.",
                                 " DK had taken its price down by the last board.", ""])

    # ---- the Tickets tab's records (the same file, fetched when the tab is opened)

    TICKET_HEADINGS = (("boost", "Boosts"), ("two_leg", "Same-game parlays, 2 legs"), ("three_leg", "Same-game parlays, 3 legs"))

    def ticket_slots(self) -> dict[str, str]:
        return self.page.evaluate("() => Object.fromEntries([...document.querySelectorAll('#tickets [data-rec]')].map((s) => [s.dataset.rec, s.textContent]))")

    def test_each_ticket_type_shows_its_graded_record_beside_its_heading(self):
        tickets = self.record().get("tickets")
        if not tickets:
            self.skipTest("docs/record.json has no suggested tickets block yet")
        self.page.evaluate("() => localStorage.setItem('historyWindow', '7')")  # History's period is History's: these are the whole record
        self.open("#tickets")
        self.page.wait_for_function("() => state.record !== undefined")
        slots = self.ticket_slots()
        self.assertEqual(list(slots), [key for key, _ in self.TICKET_HEADINGS])  # boosts first, as the tab lists them
        for key, title in self.TICKET_HEADINGS:
            with self.subTest(list=key):
                t = self.tally([row for row in tickets["rows"] if row["list"] == key])
                slot = self.page.locator(f"#tickets [data-rec='{key}']")
                self.assertTrue(slot.evaluate("s => s.parentElement.tagName === 'H2' && s.parentElement.firstChild.textContent") == title)
                if not t["n"]:
                    self.assertEqual(slots[key], "")
                    continue
                units = ("+" if t["profit"] >= 0 else "−") + self.fixed(abs(t["profit"]), 2) + "u"
                self.assertEqual(slots[key], f" · record {t['record']}, {units}")
                self.assertEqual(slot.locator("span").get_attribute("class"), "good" if t["profit"] >= 0 else "bad")
        self.assertLessEqual(self.page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth"), 0)
        self.page.click("#refresh")  # a refresh draws the tab again and asks for the record again
        self.page.wait_for_function("() => !document.getElementById('refresh').disabled")
        self.page.wait_for_function("() => [...document.querySelectorAll('#tickets [data-rec]')].length === 3 && state.record")
        self.assertEqual(self.ticket_slots(), slots)

    def test_the_ticket_records_count_a_made_up_record_exactly(self):
        record = self.record()
        game = record["games"][0]["game_id"]
        row = lambda name, price, result, profit: {"game_id": game, "list": name, "price": price, "result": result, "profit": profit}  # noqa: E731
        made_up = {"note": "A made-up note.", "lists": [{"key": "two_leg", "label": "Two leg"}, {"key": "three_leg", "label": "Three leg"},
                                                        {"key": "boost", "label": "Boost"}],
                   "rows": [row("two_leg", 250, "win", 2.5), row("two_leg", 300, "loss", -1.0), row("two_leg", 280, "push", 0.0), row("two_leg", 260, "void", 0.0),
                            row("three_leg", 600, "loss", -1.0), row("three_leg", 650, "loss", -1.0)]}
        self.page.route("**/record.json*", lambda route: route.fulfill(status=200, content_type="application/json",
                                                                       body=json.dumps({**record, "tickets": made_up})))
        self.open("#tickets")
        self.page.wait_for_function("() => state.record !== undefined")
        self.assertEqual(self.ticket_slots(), {"boost": "", "two_leg": " · record 1-1-1, +1.50u", "three_leg": " · record 0-2, −2.00u"})
        self.assertEqual(self.page.locator("#tickets [data-rec='two_leg'] span").get_attribute("class"), "good")
        self.assertEqual(self.page.locator("#tickets [data-rec='three_leg'] span").get_attribute("class"), "bad")
        self.assertEqual(self.page.locator("#tickets [data-rec='boost'] span").count(), 0)  # no graded boost ticket: the heading stands alone

    def test_the_record_is_fetched_only_when_a_tab_that_shows_it_is_opened_and_the_tickets_tab_stands_without_it(self):
        asked: list[str] = []
        self.page.on("request", lambda request: asked.append(request.url) if "record.json" in request.url else None)
        self.open()
        self.assertEqual(asked, [])  # the Games tab does not need the big file
        self.assertTrue(self.page.evaluate("() => state.record === undefined"))
        self.page.click("#t-tickets")
        self.page.wait_for_function("() => state.record !== undefined")
        self.assertEqual(len(asked), 1)
        self.page.click("#t-history")  # History uses the copy the Tickets tab fetched
        self.page.wait_for_function("() => document.getElementById('history').textContent.length > 20")
        self.assertEqual(len(asked), 1)
        self.page.route("**/record.json*", lambda route: route.fulfill(status=404, body="not found"))
        self.open("#tickets")  # before the first game has been graded there is no record file at all
        self.page.wait_for_function("() => state.record === null")
        self.assertEqual(self.ticket_slots(), {"boost": "", "two_leg": "", "three_leg": ""})
        headings = [" ".join(text.split()).upper() for text in self.page.locator("#tickets h2").all_inner_texts()]
        self.assertEqual(headings[0], "BOOSTS")
        self.assertTrue(headings[1].startswith("SAME-GAME PARLAYS, 2 LEGS"))

    def test_whats_hitting_lately_lists_the_best_and_worst_buckets_of_15_or_more(self):
        record = self.record()
        self.open_history()
        best, worst = self.table("#h-lately .tbl", 5, 0), self.table("#h-lately .tbl", 5, 1)
        if not best:
            self.assertIn("No bucket has 15 graded legs", self.page.inner_text("#h-lately"))
            return
        labels = [row[0][0] for row in best + worst]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertLessEqual((len(best), len(worst)), (3, 3))
        self.assertTrue(all(int(row[1][0]) >= 15 for row in best + worst))
        roi = lambda rows: [float(row[4][0].rstrip("%")) for row in rows]  # noqa: E731
        self.assertEqual(roi(best), sorted(roi(best), reverse=True))
        self.assertEqual(roi(worst), sorted(roi(worst)))  # the worst first
        if worst:
            self.assertGreaterEqual(min(roi(best)), max(roi(worst)))

    def test_history_lists_every_graded_leg_by_game_with_the_games_tab_filters(self):
        record = self.record()
        self.open_history()
        games = [game for game in record["games"] if game["game_id"] in self.period(record, None)]
        self.assertEqual(self.page.locator("#h-list .game").evaluate_all("nodes => nodes.map(n => n.id)"),
                         [f"h-{game['game_id']}" for game in games])  # newest first
        newest = games[0]
        card = f"#h-{newest['game_id']}"
        self.assertEqual(self.page.locator("#h-list .game.open").evaluate_all("nodes => nodes.map(n => n.id)"), [card[1:]])
        head = self.page.inner_text(f"{card} .g-head")
        self.assertIn(str(newest["away_score"]), head)
        self.assertIn(str(newest["home_score"]), head)
        legs = [leg for leg in record["legs"] if leg["game_id"] == newest["game_id"]]
        self.assertEqual(self.page.locator(f"{card} .leg").count(), len(legs))
        for leg in legs[:5]:
            text = self.page.locator(f"{card} .leg[data-id='{leg['id']}']").first.inner_text()
            self.assertIn(f"{leg['book']} {leg['price']:+d}", text)
            self.assertIn("Did not play" if leg["result"] == "void" else leg["margin_text"], text)
            if leg["tier"]:
                self.assertIn(leg["tier"], text.split())

        self.page.click("#h-f-more")
        self.page.click("#history [data-f='tier'][data-v='A']")
        self.assertEqual(self.page.get_attribute("#games [data-f='tier'][data-v='A']", "aria-pressed"), "true")  # one set of filters
        a_tier = [game for game in games if any(leg["tier"] == "A" for leg in record["legs"] if leg["game_id"] == game["game_id"])]
        self.assertEqual(self.page.locator("#h-list .game").count(), len(a_tier))
        if any(leg["tier"] == "A" for leg in legs):
            self.assertEqual(set(self.page.locator(f"{card} .leg").evaluate_all("nodes => nodes.map(n => n.dataset.tier)")), {"A"})
        self.page.click("#h-f-reset")
        self.assertEqual(self.page.locator("#h-list .game").count(), len(games))

        player = legs[0]["player"]
        self.page.fill("#h-q", player)
        found = [row for row in record["legs"] + record["skips"] if player.lower() in f"{row['player']} {row['team']}".lower()
                 and row["game_id"] in {game["game_id"] for game in games}]
        self.assertEqual(self.page.locator("#h-list .game").count(), len({row["game_id"] for row in found}))
        self.page.fill("#h-q", "")

        skips = [skip for skip in record["skips"] if skip["game_id"] == newest["game_id"]]
        self.page.click(f"{card} [data-sec='skips']")
        rows = self.page.locator(f"{card} .leg")
        self.assertEqual(rows.count(), len(skips))
        for i, skip in enumerate(skips[:5]):
            text = rows.nth(i).inner_text()
            said = ("no action" if skip["result"] == "void" else "skip cost" if skip["profit"] > 0 else "skip saved" if skip["profit"] < 0 else "push")
            self.assertIn(said, text)
        self.open_history()  # the open section is remembered
        self.assertEqual(self.page.locator(f"{card} [aria-selected='true']").inner_text().split()[0], "Skips")


if __name__ == "__main__":
    unittest.main()
