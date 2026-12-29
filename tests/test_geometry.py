"""Tests for the measurements in the maths view. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import geometry  # noqa: E402
import memory  # noqa: E402
from detector import Detection  # noqa: E402

SIZE = (1000, 500)
FLAT = [[100, 100], [300, 100], [300, 150], [100, 150]]
UPRIGHT = [[100, 100], [150, 100], [150, 300], [100, 300]]


def circle(count=200, radius=80):
    turn = np.linspace(0, 2 * np.pi, count, endpoint=False)
    return np.stack([300 + radius * np.cos(turn), 200 + radius * np.sin(turn)], axis=1)


class LargestPartTests(unittest.TestCase):
    def test_small_pieces_are_left_out(self):
        mask = np.zeros((100, 100))
        mask[10:60, 10:60] = 1
        mask[80:85, 80:85] = 1
        self.assertEqual(geometry.largest_part(mask).max(), 59)

    def test_empty_mask(self):
        self.assertEqual(len(geometry.largest_part(np.zeros((10, 10)))), 0)


class SimplifyTests(unittest.TestCase):
    def test_straight_edges_need_only_their_corners(self):
        edge = [[x, 100] for x in range(100, 300)] + [[300, y] for y in range(100, 200)] \
            + [[x, 200] for x in range(300, 100, -1)] + [[100, y] for y in range(200, 100, -1)]
        self.assertEqual(len(geometry.simplify(np.array(edge))), 4)

    def test_jagged_outline_stays_short(self):
        turn = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
        reach = 100 + 60 * (np.arange(2000) % 2)
        star = np.stack([300 + reach * np.cos(turn), 300 + reach * np.sin(turn)], axis=1)
        self.assertLessEqual(len(geometry.simplify(star)), geometry.MOST_CORNERS)

    def test_nothing_from_nothing(self):
        self.assertEqual(geometry.simplify([]), [])
        self.assertEqual(geometry.simplify([[1, 1], [2, 2]]), [])


class MeasureTests(unittest.TestCase):
    def test_centre_and_area(self):
        m = geometry.measure(FLAT, SIZE)
        self.assertEqual(m["centre"], [200, 125])
        self.assertEqual(m["area"], 0.02)

    def test_edge_length(self):
        self.assertEqual(geometry.measure(FLAT, SIZE)["edge"], 500)

    def test_circle_is_round(self):
        self.assertGreater(geometry.measure(circle(), SIZE)["round"], 0.98)

    def test_long_thing_is_not_round(self):
        self.assertLess(geometry.measure(FLAT, SIZE)["round"], 0.6)

    def test_direction_of_drawing_does_not_matter(self):
        self.assertEqual(geometry.measure(FLAT, SIZE), geometry.measure(FLAT[::-1], SIZE))

    def test_no_outline_no_numbers(self):
        self.assertIsNone(geometry.measure([], SIZE))
        self.assertIsNone(geometry.measure([[1, 1], [2, 2], [3, 3]], SIZE))


class TiltTests(unittest.TestCase):
    def test_flat_and_upright(self):
        self.assertEqual(geometry.tilt(FLAT), 0)
        self.assertEqual(geometry.tilt(UPRIGHT), 90)

    def test_rising_to_the_right(self):
        self.assertEqual(geometry.tilt([[0, 100], [100, 0], [110, 10], [10, 110]]), 45)

    def test_circle_has_no_direction(self):
        self.assertIsNone(geometry.tilt(circle()))


class AngleTests(unittest.TestCase):
    def test_straight_and_square(self):
        self.assertEqual(geometry.angle((0, 0), (1, 0), (2, 0)), 180)
        self.assertEqual(geometry.angle((0, 1), (0, 0), (1, 0)), 90)

    def test_points_on_top_of_each_other(self):
        self.assertIsNone(geometry.angle((1, 1), (1, 1), (2, 2)))


class JointTests(unittest.TestCase):
    def setUp(self):
        self.k = np.zeros((17, 3))

    def test_bent_elbow(self):
        self.k[5], self.k[7], self.k[9] = (100, 100, 0.9), (100, 200, 0.9), (200, 200, 0.9)
        self.assertEqual(geometry.joints(self.k),
                         [{"name": "left elbow", "points": [5, 7, 9], "degrees": 90}])

    def test_hidden_wrist_gives_no_angle(self):
        self.k[5], self.k[7], self.k[9] = (100, 100, 0.9), (100, 200, 0.9), (200, 200, 0.1)
        self.assertEqual(geometry.joints(self.k), [])


class OutlineMemoryTests(unittest.TestCase):
    def test_newest_outline_is_kept(self):
        m = memory.ObjectMemory()
        m.update([Detection("cup", 0.8, (100, 100, 300, 150), outline=FLAT)], 0.0)
        self.assertEqual(m.items[0].outline, FLAT)
        m.update([Detection("cup", 0.8, (100, 100, 300, 150), outline=FLAT[::-1])], 1.0)
        self.assertEqual(m.items[0].outline, FLAT[::-1])


if __name__ == "__main__":
    unittest.main()
