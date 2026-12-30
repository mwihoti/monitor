"""Tests for the heat map. Run: python -m unittest discover tests"""
import os
import pathlib
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import heat  # noqa: E402
import retention  # noqa: E402

SIZE = (1280, 720)
LEFT = (100, 200, 400, 600)
NOON = time.mktime((2026, 5, 4, 12, 0, 0, 0, 0, -1))
DAY = 86400


class CoverTests(unittest.TestCase):
    def test_most_in_the_middle_of_the_body(self):
        part = heat.cover(LEFT, SIZE)
        row, col = np.unravel_index(part.argmax(), part.shape)
        self.assertEqual(col, 12)
        self.assertIn(row, (19, 20))        # the middle lies between these two
        self.assertAlmostEqual(float(part.max()), 1.0, delta=0.05)

    def test_nothing_on_the_other_side(self):
        self.assertEqual(heat.cover(LEFT, SIZE)[:, 40:].max(), 0)

    def test_tiny_box_still_counts(self):
        self.assertGreater(heat.cover((640, 360, 642, 362), SIZE).max(), 0.5)


class HeatMapTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = pathlib.Path(folder.name)
        self.map = heat.HeatMap(self.dir)

    def stay(self, seconds, start=NOON, room="office", map=None):
        for i in range(int(seconds * 4) + 1):
            (map or self.map).add([LEFT], SIZE, room, start + i / 4)

    def test_seconds_are_added_up(self):
        self.stay(30)
        self.assertAlmostEqual(self.map.total(1, NOON)["most"], 30, delta=2)

    def test_long_pause_does_not_count(self):
        self.map.add([LEFT], SIZE, "office", NOON)
        self.map.add([LEFT], SIZE, "office", NOON + 3600)
        self.assertLessEqual(self.map.total(1, NOON)["most"], heat.LONGEST)

    def test_empty_room_adds_nothing(self):
        for i in range(20):
            self.map.add([], SIZE, "office", NOON + i)
        self.assertEqual(self.map.total(1, NOON)["most"], 0)

    def test_survives_a_restart(self):
        self.stay(20)
        self.map.save(NOON + 20)
        again = heat.HeatMap(self.dir)
        self.stay(10, NOON + 60, map=again)
        self.assertAlmostEqual(again.total(1, NOON)["most"], 30, delta=2)

    def test_new_day_starts_empty_and_the_week_adds_up(self):
        self.stay(20)
        self.stay(10, NOON + DAY)
        self.assertAlmostEqual(self.map.total(1, NOON + DAY)["most"], 10, delta=2)
        self.assertAlmostEqual(self.map.total(7, NOON + DAY)["most"], 30, delta=3)

    def test_rooms_are_kept_apart(self):
        self.stay(20)
        self.stay(5, NOON + 100, room="kitchen")
        self.assertAlmostEqual(self.map.total(1, NOON)["most"], 5, delta=2)
        self.assertEqual(len(list((self.dir / heat.FOLDER).glob(heat.GLOB))), 1)

    def test_broken_file_starts_again(self):
        (self.dir / heat.FOLDER).mkdir()
        (self.dir / heat.FOLDER / heat.file_name("20260504", "office")).write_bytes(b"oops")
        with self.assertLogs("heat", "WARNING"):
            self.stay(5)
        self.assertAlmostEqual(self.map.total(1, NOON)["most"], 5, delta=1)

    def test_name_of_the_room_cannot_leave_the_folder(self):
        self.assertEqual(heat.file_name("20260504", "../../Living Room"), "heat_20260504_living-room.npy")

    def test_old_maps_are_deleted(self):
        self.stay(5)
        self.map.save(NOON + 5)
        path = next(self.map.folder.glob(heat.GLOB))
        os.utime(path, (NOON, NOON))
        self.assertEqual(retention.prune(self.map.folder, 7, NOON + 8 * DAY, heat.GLOB), [path])


if __name__ == "__main__":
    unittest.main()
