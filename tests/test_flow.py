"""Tests for the movement arrows. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import flow  # noqa: E402

SIZE = (180, 320)


def textured(seed, shape=SIZE):
    """Something with enough structure to follow, like cloth or a wall with stains."""
    noise = np.random.default_rng(seed).integers(0, 255, shape).astype(np.uint8)
    return cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.5), None, 40, 215, cv2.NORM_MINMAX)


def scene(x, y=60):
    """A patterned square of 60 pixels in front of a still wall."""
    picture = textured(1)
    picture[y:y + 60, x:x + 60] = textured(2, (60, 60))
    return picture


def arrows_between(before, after, gap=0.25, **more):
    return flow.MovementArrows().update([(10.0, before), (10.0 + gap, after)], 4, **more)


def typical(arrows, x, y=60):
    """Typical speed of the arrows on the square, away from its edges, where they are less exact."""
    on_it = [a for a in arrows if x + 6 < a[0] / 4 < x + 54 and y + 6 < a[1] / 4 < y + 54]
    return np.median([a[2:] for a in on_it], axis=0)


class ArrowTests(unittest.TestCase):
    def test_thing_moving_right(self):
        across, down = typical(arrows_between(scene(100), scene(106)), 106)
        self.assertAlmostEqual(across, 6 * 4 / 0.25, delta=8)
        self.assertAlmostEqual(down, 0, delta=5)

    def test_thing_moving_up(self):
        self.assertAlmostEqual(typical(arrows_between(scene(100, 60), scene(100, 55)), 100, 55)[1], -80, delta=8)

    def test_arrows_are_only_where_it_moves(self):
        for x, y, _, _ in arrows_between(scene(100), scene(106)):
            self.assertTrue(80 * 4 <= x <= 185 * 4 and 40 * 4 <= y <= 140 * 4, (x, y))

    def test_quick_hand_between_two_looks(self):
        """1000 pixels a second, seen through pictures that are 50 ms apart."""
        greys = [(i / 20, scene(60 + int(12.5 * i))) for i in range(6)]
        arrows = flow.MovementArrows().update(greys, 4)
        self.assertAlmostEqual(typical(arrows, 122)[0], 1000, delta=80)

    def test_one_picture_at_a_time(self):
        m = flow.MovementArrows()
        self.assertEqual(m.update([(0.0, scene(100))], 4), [])
        self.assertAlmostEqual(typical(m.update([(0.25, scene(106))], 4), 106)[0], 96, delta=8)

    def test_television_is_ignored(self):
        self.assertEqual(arrows_between(scene(100), scene(106), ignore=np.ones(SIZE, bool)), [])

    def test_noise_is_not_movement(self):
        noise = np.random.default_rng(5).normal(0, 3, (2, *SIZE))
        a, b = (np.clip(scene(100) + n, 0, 255).astype(np.uint8) for n in noise)
        self.assertEqual(arrows_between(a, b), [])

    def test_still_room_has_none(self):
        self.assertEqual(arrows_between(scene(100), scene(100)), [])

    def test_light_switched_on_is_not_movement(self):
        self.assertEqual(arrows_between(scene(100), cv2.add(scene(100), 40)), [])

    def test_no_arrows_after_a_long_gap(self):
        self.assertEqual(arrows_between(scene(100), scene(106), gap=5.0), [])

    def test_no_picture(self):
        self.assertEqual(flow.MovementArrows().update([], 4), [])

    def test_other_size_starts_again(self):
        self.assertEqual(arrows_between(scene(100), textured(3, (90, 160))), [])


class CellTests(unittest.TestCase):
    def setUp(self):
        self.shift = np.zeros((*SIZE, 2), np.float32)
        self.shift[:, :, 0] = 3
        self.moved = np.zeros(SIZE, bool)

    def test_a_speck_gets_no_arrow(self):
        self.moved[10:13, 10:13] = True
        self.assertEqual(flow.per_cell(self.shift, self.moved), [])

    def test_arrow_starts_in_what_moved(self):
        self.moved[2:8, 10:20] = True
        self.assertEqual(flow.per_cell(self.shift, self.moved), [(14.5, 4.5, 3.0, 0.0)])

    def test_stray_patch_does_not_bend_it(self):
        self.moved[0:20, 0:20] = True
        self.shift[0:4, 0:20] = (-50, 80)
        self.assertEqual(flow.per_cell(self.shift, self.moved)[0][2:], (3.0, 0.0))


if __name__ == "__main__":
    unittest.main()
