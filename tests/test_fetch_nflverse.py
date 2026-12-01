"""Unit tests for the schedule helpers and the download check in fetch_nflverse.py. No network.

    python -m unittest discover -s tests -v

nflverse stored the schedule's game date as text until 2026-11-25 and as a date from then on. The first
board run after that change stopped at the download step, so both forms are tested here. And on 2026-11-30 a
download finished without being a parquet file, which stopped the 9:07 PM board; a download is now opened
before it is kept, and fetched again when it cannot be read.
"""
from __future__ import annotations

import io
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fetch_nflverse as nfl  # noqa: E402

ROWS = [  # season, week, game date, kickoff (Eastern), home score
    (2025, 18, "2026-01-04", "13:00", 24.0),
    (2026, 11, "2026-11-22", "13:00", 27.0),
    (2026, 12, "2026-11-25", "20:00", None),
    (2026, 12, "2026-11-26", "16:30", None),
    (2026, 18, "2027-01-10", "13:00", None),
]


def schedule(as_dates: bool) -> pd.DataFrame:
    frame = pd.DataFrame(ROWS, columns=["season", "week", "gameday", "gametime", "home_score"])
    if as_dates:
        frame["gameday"] = [date.fromisoformat(day) for day in frame["gameday"]]
    return frame


class GamedayTests(unittest.TestCase):
    def test_the_game_date_reads_the_same_as_text_or_as_a_date(self):
        text, dates = schedule(False), schedule(True)
        self.assertIsInstance(dates["gameday"].iloc[0], date)
        self.assertEqual(list(nfl.gameday_text(text)), [row[2] for row in ROWS])
        self.assertEqual(list(nfl.gameday_text(dates)), [row[2] for row in ROWS])

    def test_kickoff_is_the_same_either_way_and_in_arizona_time(self):
        from_text, from_dates = nfl.kickoff_arizona(schedule(False)), nfl.kickoff_arizona(schedule(True))
        self.assertTrue((from_text == from_dates).all())
        wednesday = from_dates.iloc[2]  # 8:00 PM Eastern standard time is 6:00 PM in Arizona
        self.assertEqual((wednesday.year, wednesday.month, wednesday.day, wednesday.hour, wednesday.minute), (2026, 11, 25, 18, 0))
        self.assertEqual(wednesday.utcoffset().total_seconds(), -7 * 3600)

    def test_a_missing_date_or_time_gives_no_kickoff_instead_of_an_error(self):
        frame = schedule(True)
        frame.loc[1, "gameday"] = None
        frame.loc[3, "gametime"] = None
        kicks = nfl.kickoff_arizona(frame)
        self.assertTrue(pd.isna(kicks.iloc[1]) and pd.isna(kicks.iloc[3]))
        self.assertFalse(pd.isna(kicks.iloc[2]))

    def test_the_current_season_is_found_either_way(self):
        for as_dates in (False, True):
            with self.subTest(as_dates=as_dates):
                current, history, last_week = nfl.resolve_seasons(schedule(as_dates), None, date(2026, 11, 25))
                self.assertEqual((current, history, last_week), (2026, [2026], 11))


class FakeResponse:
    """Stands in for requests.get(...): a 200 with these bytes as the body."""

    def __init__(self, body: bytes, etag: str = "abc"):
        self.status_code, self.body, self.headers = 200, body, {"ETag": etag, "Last-Modified": "Mon, 30 Nov 2026 12:02:57 GMT"}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self) -> None:
        pass

    def iter_content(self, chunk_size: int):
        yield self.body


def parquet_bytes() -> bytes:
    out = io.BytesIO()
    pd.DataFrame({"game_id": ["2026_12_GB_DET"], "offense_snaps": [61]}).to_parquet(out)
    return out.getvalue()


class DownloadCheckTests(unittest.TestCase):
    """A download that is not a parquet file never replaces the copy on disk."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        for patch in (mock.patch.object(nfl, "DATA_DIR", Path(self.folder.name)), mock.patch.object(nfl.time, "sleep")):
            patch.start()
            self.addCleanup(patch.stop)
        self.dest = Path(self.folder.name) / "snap_counts_2026.parquet"

    def fetch(self, bodies: list[bytes], manifest: dict | None = None):
        replies = iter(FakeResponse(body) for body in bodies)
        asked = []

        def get(url, headers=None, **kwargs):
            asked.append(dict(headers or {}))
            return next(replies)

        with mock.patch.object(nfl.requests, "get", get):
            return nfl.fetch_file("snap_counts", "snap_counts_2026.parquet", {} if manifest is None else manifest), asked

    def test_a_download_that_is_not_parquet_is_fetched_again(self):
        good = parquet_bytes()
        status, asked = self.fetch([b"<html>Bad Gateway</html>", good[: len(good) // 2], good])
        self.assertEqual((status, len(asked)), ("downloaded", 3))
        self.assertEqual(self.dest.read_bytes(), good)
        self.assertEqual(pd.read_parquet(self.dest)["offense_snaps"].tolist(), [61])
        self.assertFalse(self.dest.with_name(self.dest.name + ".part").exists())

    def test_when_every_try_is_bad_the_copy_on_disk_is_kept_and_the_fetch_stops(self):
        good = parquet_bytes()
        self.dest.write_bytes(good)
        manifest = {"snap_counts_2026.parquet": {"etag": "old", "bytes": len(good)}}
        with self.assertRaises(RuntimeError) as stopped:
            self.fetch([b"not a parquet file"] * 4, manifest)
        self.assertIn("not a readable parquet file", str(stopped.exception))
        self.assertEqual(self.dest.read_bytes(), good)  # yesterday's file is still there, untouched
        self.assertEqual(manifest["snap_counts_2026.parquet"]["etag"], "old")
        self.assertFalse(self.dest.with_name(self.dest.name + ".part").exists())

    def test_the_second_try_asks_for_the_whole_file_not_only_if_it_changed(self):
        good = parquet_bytes()
        self.dest.write_bytes(good)
        manifest = {"snap_counts_2026.parquet": {"etag": "old", "bytes": len(good)}}
        status, asked = self.fetch([b"junk", good], manifest)
        self.assertEqual(status, "downloaded")
        self.assertEqual(asked, [{"If-None-Match": "old"}, {}])


if __name__ == "__main__":
    unittest.main()
