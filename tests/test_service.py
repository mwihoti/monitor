"""Tests for retention and status files. Run: python -m unittest discover tests"""
import os
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import retention  # noqa: E402
import status  # noqa: E402


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = pathlib.Path(self.tmp.name)
        self.now = 1_000_000_000.0

    def tearDown(self):
        self.tmp.cleanup()

    def _make(self, name, age_days):
        p = self.dir / name
        p.write_bytes(b"x")
        t = self.now - age_days * 86400
        os.utime(p, (t, t))
        return p

    def test_removes_only_old_segments(self):
        old = self._make("room_20250101_000000.mp4", 10)
        new = self._make("room_20250110_000000.mp4", 1)
        removed = retention.prune(self.dir, days=7, now=self.now)
        self.assertEqual(removed, [old])
        self.assertFalse(old.exists())
        self.assertTrue(new.exists())

    def test_ignores_files_that_are_not_segments(self):
        keep = self._make("events.jsonl", 100)
        retention.prune(self.dir, days=7, now=self.now)
        self.assertTrue(keep.exists())

    def test_zero_days_disables_pruning(self):
        old = self._make("room_old.mp4", 365)
        self.assertEqual(retention.prune(self.dir, days=0, now=self.now), [])
        self.assertTrue(old.exists())


class StatusTests(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = pathlib.Path(d) / "status.json"
            status.write_status(path, {"room": "office", "people": 2}, now=123.0)
            data = status.read_status(path)
            self.assertEqual(data["room"], "office")
            self.assertEqual(data["people"], 2)
            self.assertEqual(data["updated"], 123.0)
            self.assertFalse((pathlib.Path(d) / "status.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
