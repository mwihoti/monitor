"""Tests for the sharper photos. Run: python -m unittest discover tests"""
import os
import sys
import unittest
from concurrent.futures import Future

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import annotate  # noqa: E402
import clearer  # noqa: E402
import pipeline  # noqa: E402

SHAPE = (180, 320, 3)


def room():
    """A grey wall with a white board and dark writing on it."""
    picture = np.full(SHAPE, 120, np.uint8)
    cv2.rectangle(picture, (40, 30), (200, 120), (220, 220, 220), -1)
    cv2.putText(picture, "PLAN", (60, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (60, 60, 60), 2)
    return picture


def noisy(picture, seed, strength=4):
    noise = np.random.default_rng(seed).normal(0, strength, picture.shape)
    return np.clip(picture + noise, 0, 255).round().astype(np.uint8)


def error(picture, truth):
    return float(np.abs(picture.astype(np.float32) - truth).mean())


class AverageTests(unittest.TestCase):
    def setUp(self):
        self.truth = room()
        self.frames = [noisy(self.truth, i) for i in range(clearer.KEPT)]

    def test_noise_is_halved(self):
        self.assertLess(error(clearer.average(self.frames), self.truth), 0.55 * error(self.frames[-1], self.truth))

    def test_one_picture_stays_as_it_is(self):
        np.testing.assert_array_equal(clearer.average(self.frames[:1]), self.frames[0])

    def test_moving_thing_leaves_no_ghost(self):
        for i, frame in enumerate(self.frames):
            cv2.circle(frame, (230 + 14 * i, 150), 12, (30, 30, 200), -1)
        done = clearer.average(self.frames)
        first, last = done[150, 230], done[150, 230 + 14 * (clearer.KEPT - 1)]
        self.assertLess(np.abs(first - 120).max(), 14)
        self.assertLess(np.abs(last - (30, 30, 200)).max(), 14)

    def test_light_switched_on_uses_only_the_newest(self):
        dark = [(f * 0.3).astype(np.uint8) for f in self.frames[:-1]]
        np.testing.assert_array_equal(clearer.average([*dark, self.frames[-1]]), self.frames[-1])


class StillTests(unittest.TestCase):
    def test_same_picture_counts_fully(self):
        self.assertEqual(clearer.still(room(), room()).min(), 1.0)

    def test_noise_is_not_movement(self):
        self.assertGreater(clearer.still(noisy(room(), 1), noisy(room(), 2)).min(), 0.9)

    def test_changed_place_does_not_count(self):
        moved = room()
        moved[60:120, 220:280] = 250
        weight = clearer.still(moved, room())
        self.assertEqual((weight[90, 250], weight[20, 20]), (0.0, 1.0))


class SharpenTests(unittest.TestCase):
    def setUp(self):
        self.soft = cv2.GaussianBlur(room(), (0, 0), 1.5).astype(np.float32)

    def test_edges_get_steeper(self):
        steepest = lambda p: np.abs(np.diff(p[60, 30:50, 0])).max()     # noqa: E731
        self.assertGreater(steepest(clearer.sharpen(self.soft)), 1.2 * steepest(self.soft))

    def test_flat_wall_is_left_alone(self):
        np.testing.assert_allclose(clearer.sharpen(self.soft)[150:, 230:], 120, atol=0.5)

    def test_no_bright_halo(self):
        self.assertLessEqual(clearer.sharpen(self.soft).max(), self.soft.max() + clearer.HALO)


class LiftTests(unittest.TestCase):
    def test_shadows_get_brighter(self):
        self.assertGreater(clearer.lift(np.full(SHAPE, 20, np.float32)).mean(), 23)

    def test_bright_parts_stay(self):
        np.testing.assert_allclose(clearer.lift(np.full(SHAPE, 200, np.float32)), 200)


class SizeTests(unittest.TestCase):
    def test_photo_is_enlarged(self):
        self.assertEqual(clearer.clearer([room()]).shape, (270, 480, 3))

    def test_never_wider_than_a_screen(self):
        wide = np.zeros((100, 1800, 3), np.float32)
        self.assertEqual(clearer.enlarge(wide).shape[1], clearer.WIDEST)
        large = np.zeros((100, 2560, 3), np.float32)
        self.assertEqual(clearer.enlarge(large).shape[1], 2560)

    def test_person_is_drawn_in_the_right_place(self):
        points = np.array([[10, 20, 0.9]])
        box, larger = annotate.enlarge_person((10, 20, 30, 40), points, 1.5)
        self.assertEqual(box, (15, 30, 45, 60))
        np.testing.assert_allclose(larger, [[15, 30, 0.9]], rtol=1e-6)
        self.assertEqual(points[0, 0], 10)


class RecentFramesTests(unittest.TestCase):
    def test_only_the_last_ones_are_kept(self):
        recent = clearer.RecentFrames()
        for i in range(20):
            recent.add(noisy(room(), i))
        self.assertEqual(len(recent.frames), clearer.KEPT)

    def test_a_moment_does_not_change_afterwards(self):
        recent = clearer.RecentFrames()
        recent.add(room())
        moment = recent.moment()
        recent.add(room())
        self.assertEqual(len(moment), 1)

    def test_other_size_starts_again(self):
        recent = clearer.RecentFrames()
        recent.add(room())
        recent.add(np.zeros((90, 160, 3), np.uint8))
        self.assertEqual(len(recent.frames), 1)


class PhotoJobTests(unittest.TestCase):
    """The photo is made beside the analysis and logged afterwards."""

    def setUp(self):
        self.logged = []
        self.p = pipeline.Pipeline.__new__(pipeline.Pipeline)
        self.p._log_event = lambda t, kind, text, **data: self.logged.append((t, kind, data["file"]))

    def job(self, result=None, error=None):
        future = Future()
        if error:
            future.set_exception(error)
        elif result:
            future.set_result(result)
        self.p.developing = [(future, 5.0, 1, "resting")]
        self.p._log_photos()

    def test_finished_photo_is_logged_with_its_own_time(self):
        self.job(result="a.jpg")
        self.assertEqual((self.logged, self.p.developing), ([(5.0, "photo", "a.jpg")], []))

    def test_unfinished_photo_waits(self):
        self.job()
        self.assertEqual((self.logged, len(self.p.developing)), ([], 1))

    def test_failed_photo_does_not_stop_the_monitor(self):
        with self.assertLogs("pipeline", "WARNING"):
            self.job(error=ValueError("broken"))
        self.assertEqual((self.logged, self.p.developing), ([], []))


if __name__ == "__main__":
    unittest.main()
