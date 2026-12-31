"""Tests for looking ahead. Run: python -m unittest discover tests"""
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ingest  # noqa: E402
import predict  # noqa: E402
from tests.test_flow import scene  # noqa: E402

BOX = (100, 100, 300, 500)


def body(x, y, sure=0.9):
    k = np.zeros((17, 3), np.float32)
    k[9] = (x, y, sure)
    return k


class TraceTests(unittest.TestCase):
    """A square moves 2 small pixels per picture, at 20 pictures a second: 160 pixels per second."""

    def setUp(self):
        self.greys = [(i / 20, scene(100 + 2 * i)) for i in range(8)]
        self.at = ((114 + 30) * 4, 90 * 4)

    def test_hand_is_followed_back(self):
        trail = predict.trace(self.greys, self.at, 4)
        self.assertEqual(len(trail), 8)
        self.assertAlmostEqual(trail[-1][1], self.at[0] - 7 * 8, delta=5)
        self.assertAlmostEqual(trail[-1][2], self.at[1], delta=4)

    def test_speed_from_the_trail(self):
        vx, vy = predict.speed_of(predict.trace(self.greys, self.at, 4))
        self.assertAlmostEqual(vx, 160, delta=12)
        self.assertAlmostEqual(vy, 0, delta=10)

    def test_still_wall_has_no_speed(self):
        self.assertLess(np.hypot(*predict.speed_of(predict.trace(self.greys, (200, 600), 4))), 8)

    def test_does_not_look_back_too_far(self):
        greys = [(i / 4, scene(100)) for i in range(8)]
        self.assertLessEqual(len(predict.trace(greys, self.at, 4)), 2)

    def test_nothing_to_trace(self):
        self.assertEqual(predict.trace([], self.at, 4), [])
        self.assertIsNone(predict.speed_of([(0.0, 1, 1), (0.1, 2, 2)]))

    def test_impossible_speed_is_a_mistake(self):
        self.assertIsNone(predict.speed_of([(0.0, 0, 0), (0.05, 400, 0), (0.1, 800, 0)]))


class ExperienceTests(unittest.TestCase):
    def learn(self, outcome, times=300):
        e, random = predict.Experience(), np.random.default_rng(3)
        for _ in range(times):
            expected = random.normal(0, 80, 2)
            e.add(outcome(expected, random), expected)
        return e

    def test_starts_with_doubt(self):
        self.assertEqual(predict.Experience().believed(), 0)

    def test_speed_that_proves_right_is_believed(self):
        self.assertGreater(self.learn(lambda x, r: x + r.normal(0, 5, 2)).believed(), 0.85)

    def test_half_right_is_half_believed(self):
        self.assertAlmostEqual(self.learn(lambda x, r: 0.5 * x + r.normal(0, 5, 2)).believed(), 0.5, delta=0.1)

    def test_useless_speed_is_ignored(self):
        self.assertLess(self.learn(lambda x, r: r.normal(0, 40, 2)).believed(), 0.12)

    def test_hands_that_turn_back_are_not_followed(self):
        self.assertEqual(self.learn(lambda x, r: -0.3 * x).believed(), 0)

    def test_circle_holds_four_out_of_five(self):
        e, random = self.learn(lambda x, r: r.normal(0, 40, 2)), np.random.default_rng(9)
        held = []
        for _ in range(500):
            expected = random.normal(0, 80, 2)
            miss = random.normal(0, 40, 2) - e.believed() * expected
            held.append(np.hypot(*miss) <= e.width(np.hypot(*expected)))
        self.assertAlmostEqual(np.mean(held), predict.HELD, delta=0.08)


class PredictorTests(unittest.TestCase):
    def setUp(self):
        self.p = predict.Predictor()

    def walk(self, looks=80, speed=200):
        """A hand that goes steadily to the right, starting again now and then."""
        for i in range(looks):
            self.p.see(1, body(100 + speed * (i % 20) * 0.25, 300), BOX, i * 0.25 + (i // 20) * 5)
        return (looks - 1) * 0.25 + ((looks - 1) // 20) * 5

    def test_steady_movement_is_learned(self):
        self.walk()
        score = self.p.score()
        self.assertGreater(score["believed"], 0.5)
        self.assertLess(score["miss"], score["stay"])

    def test_path_goes_the_way_the_hand_goes(self):
        path = self.p.paths(1, self.walk())[0]
        xs = [path["from"][0]] + [step[0] for step in path["path"]]
        self.assertEqual(path["name"], "left hand")
        self.assertGreater(len(xs), 2)
        self.assertEqual(xs, sorted(set(xs)))

    def test_circle_that_is_too_wide_ends_the_path(self):
        with mock.patch.object(predict, "WIDEST", 20.0):
            self.assertEqual(self.p.paths(1, self.walk()), [])

    def test_no_circle_is_wider_than_allowed(self):
        for way in self.p.paths(1, self.walk(speed=900)):
            self.assertLessEqual(max(step[2] for step in way["path"]), predict.WIDEST)

    def test_still_hand_has_no_path(self):
        for i in range(10):
            self.p.see(1, body(300, 300), BOX, i * 0.25)
        self.assertEqual(self.p.paths(1, 2.25), [])

    def test_hidden_hand_is_not_predicted(self):
        self.p.see(1, body(100, 300), BOX, 0.0)
        self.p.see(1, body(200, 300, sure=0.1), BOX, 0.25)
        self.assertNotIn("left hand", [w["name"] for w in self.p.paths(1, 2.0)])

    def test_no_claims_without_evidence(self):
        self.walk(looks=6)
        self.assertIsNone(self.p.score())

    def test_people_who_left_are_forgotten(self):
        self.walk(looks=6)
        self.p.forget([2])
        self.assertEqual((self.p.last, self.p.waiting), ({}, {}))

    def test_pause_is_not_compared(self):
        self.p.see(1, body(100, 300), BOX, 0.0)
        self.p.see(1, body(200, 300), BOX, 0.25)
        self.p.see(1, body(900, 300), BOX, 9.0)
        self.assertEqual(sum(len(e.miss) for e in self.p.known.values()), 0)


class KeptTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = pathlib.Path(folder.name) / "predictions.json"

    def test_experience_survives_a_restart(self):
        p = predict.Predictor(self.path)
        for _ in range(40):
            p.known["hand", 0.5].add(np.array([30.0, 0]), np.array([40.0, 0]))
        p.save()
        self.assertEqual(predict.Predictor(self.path).score(), p.score())

    def test_broken_file_is_ignored(self):
        self.path.write_text("{oops")
        with self.assertLogs("predict", "WARNING"):
            self.assertIsNone(predict.Predictor(self.path).score())


class CameraTraceTests(unittest.TestCase):
    """The camera hands out the pictures between two looks."""

    def setUp(self):
        self.camera = ingest.Camera.__new__(ingest.Camera)
        self.camera._cond = ingest.threading.Condition()
        self.frames = [np.full((72, 128, 3), 20 * i, np.uint8) for i in range(5)]
        self.camera._small = ingest.deque((i / 20, ingest.small_grey(f)) for i, f in enumerate(self.frames))

    def test_ends_at_the_picture_that_is_analysed(self):
        self.assertEqual([t for t, _ in self.camera.traces(self.frames[3])], [0.0, 0.05, 0.1, 0.15])

    def test_picture_that_is_gone(self):
        self.assertEqual(self.camera.traces(np.full((72, 128, 3), 255, np.uint8)), [])

    def test_copies_are_small(self):
        self.assertEqual(self.camera.traces()[0][1].shape, (18, 32))


if __name__ == "__main__":
    unittest.main()
