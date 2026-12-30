"""Tests for describing hand movements, activities and the room."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import motion as m  # noqa: E402
import scene  # noqa: E402
import scenery  # noqa: E402
from behaviour import State  # noqa: E402


def move(*stops, seconds=2.5, fps=4, wobble=0.04):
    """A hand going through `stops` at a steady pace, seen at `fps` with some wobble."""
    stops = np.array(stops, float)
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(stops, axis=0), axis=1))]
    times = np.arange(0, seconds + 1e-6, 1 / fps)
    at = times / seconds * lengths[-1]
    points = np.column_stack([np.interp(at, lengths, stops[:, i]) for i in (0, 1)])
    points += np.random.default_rng(1).normal(0, wobble, points.shape)
    return m.describe(times, points)


def round_path(degrees, radius=0.8, n=24):
    a = np.radians(np.linspace(0, degrees, n))
    return np.column_stack([np.cos(a), np.sin(a)]) * radius


class ShapeTests(unittest.TestCase):
    def test_still_hand(self):
        self.assertIsNone(move((0, 0), (0.1, 0.1)))

    def test_straight_line(self):
        got = move((0, 0), (0, -1.6))
        self.assertEqual((got.shape, got.direction), (m.STRAIGHT, "up"))
        self.assertEqual(got.text(), "in a straight line up, slowly")

    def test_long_straight_line(self):
        self.assertIn("long straight line to the right", move((0, 0), (2.6, 0)).text())

    def test_diagonal_line(self):
        self.assertEqual(move((0, 0), (-1, 1)).direction, "down and to the left")

    def test_zigzag(self):
        got = move((0, 0), (0.6, -1), (1.2, 0), (1.8, -1), (2.4, 0))
        self.assertEqual((got.shape, got.direction), (m.ZIGZAG, "to the right"))
        self.assertIn("in a wide zigzag to the right", got.text())

    def test_side_to_side(self):
        self.assertEqual(move((0, 0), (1.2, 0), (0, 0), (1.2, 0)).shape, m.SIDEWAYS)

    def test_up_and_down(self):
        self.assertEqual(move((0, 0), (0, 1.2), (0, 0), (0, 1.2)).shape, m.UP_DOWN)

    def test_there_and_back(self):
        self.assertEqual(move((0, 0), (1.4, 0), (0.1, 0)).shape, m.BACK)

    def test_circle_both_ways(self):
        self.assertEqual(move(*round_path(360)).shape, m.CIRCLE)
        self.assertEqual(move(*round_path(-360)).shape, m.CIRCLE)

    def test_curve(self):
        self.assertEqual(move(*round_path(130, radius=1.2)).shape, m.CURVE)

    def test_speed(self):
        self.assertTrue(move((0, 0), (0, 3), (0, 0), (0, 3)).text().endswith("quickly"))

    def test_waiting_first_is_not_slow(self):
        times = np.arange(0, 3, 0.25)
        points = np.array([(0, 0)] * 8 + [(0.6, 0), (1.2, 0), (1.8, 0), (2.4, 0)], float)
        self.assertGreater(m.describe(times, points).speed, m.SLOW)


class BothHandsTests(unittest.TestCase):
    LINE = m.Movement(m.STRAIGHT, "to the left", 1.5, 2.0)
    OTHER = m.Movement(m.STRAIGHT, "to the right", 1.5, 2.0)

    def test_moving_apart_and_together(self):
        self.assertEqual(m.together(self.LINE, self.OTHER, 2.0), ["hands moving apart"])
        self.assertEqual(m.together(self.LINE, self.OTHER, -2.0), ["hands coming together"])

    def test_same_movement_is_said_once(self):
        self.assertEqual(m.together(self.LINE, self.LINE, 0.0),
                         ["both hands moving in a straight line to the left"])

    def test_one_hand(self):
        self.assertEqual(m.together(None, self.LINE, 0.0),
                         ["right hand moving in a straight line to the left"])

    def test_hidden_hand_starts_again(self):
        path = m.HandPath()
        path.add(0.0, np.zeros(2))
        path.add(2.0, np.ones(2))
        self.assertEqual(len(path.points), 1)


class SwappedHandsTests(unittest.TestCase):
    def follow(self, swap):
        both, near, far = m.Hands(), np.array([0.5, 1.0]), np.array([1.6, 1.0])
        for i in range(12):
            pair = (far, near) if swap(i) else (near, far)
            both.add(i / 4, *pair, (True, True))
        return both

    def test_mixed_up_hands_are_not_a_movement(self):
        self.assertEqual(self.follow(lambda i: i % 3 == 0 and i > 0).words(), [])

    def test_still_hand_with_jumping_keypoint(self):
        both = m.Hands()
        for i in range(12):
            both.add(i / 4, np.array([float(i % 2), 0.0]), None, (False, False))
        self.assertEqual(both.words(), [])


class ActivityTests(unittest.TestCase):
    def test_names(self):
        for state, signs, look, expected in (
                (State("sitting", attention="focused on the screen"), [], None, doing.COMPUTER),
                (State("standing", moving="walking"), [], None, doing.WALKING),
                (State("sitting", motions=["left hand moving"]), [], "talking", doing.TALKING_HANDS),
                (State("sitting", attention="focused on the screen"), ["fist"], None, doing.SIGNING),
                (State("standing", attention="looking to the left"), [], None, "standing, looking around")):
            self.assertEqual(doing.name(state, signs, look), expected)

    def test_a_glance_does_not_change_the_activity(self):
        d = doing.Doing()
        for i in range(40):
            d.update(doing.HOLDING if 20 <= i < 26 else doing.COMPUTER, i / 4)
        self.assertEqual(d.name, doing.COMPUTER)
        self.assertEqual(d.since, 0.0)

    def test_duration(self):
        d = doing.Doing()
        d.update(doing.COMPUTER, 0.0)
        self.assertEqual(d.text(30), "using the computer")
        self.assertEqual(d.text(250), "using the computer for 4 min")
        self.assertEqual(d.text(3900), "using the computer for 1 h 5 min")


class RoomTests(unittest.TestCase):
    def test_objects_settle_an_unclear_room(self):
        labels = ["a kitchen", "a laundry room", "an office"]
        scores = np.array([0.35, 0.6, 0.05])
        self.assertEqual(int(scene.weigh(labels, scores, None).argmax()), 1)
        self.assertEqual(int(scene.weigh(labels, scores, "kitchen").argmax()), 0)

    def test_objects_that_give_a_room_away(self):
        self.assertEqual(scene.room_from_objects({"microwave": 1, "bottle": 2}), "kitchen")
        self.assertEqual(scene.room_from_objects({"screen": 1, "whiteboard": 1}), "office")

    def test_busy_at_something(self):
        state = State("standing", motions=["right hand moving"])
        self.assertEqual(doing.name(state, [], None, "handling the dishes"), "handling the dishes")
        self.assertEqual(doing.name(state, [], None), doing.GESTURING)


class SceneryTests(unittest.TestCase):
    def test_new_room_forgets_the_old_one(self):
        view, frame = scenery.RoomView(), np.full((80, 80, 3), (90, 120, 160), np.uint8)
        for t in (0.0, 15.0):
            view.update({"whiteboard": 1, "chair": 1}, frame, t)
        view.forget({"chair": 1})
        self.assertEqual(view.text("kitchen"), "A well lit kitchen")

    def test_description(self):
        view = scenery.RoomView()
        for t in (0.0, 15.0):
            view.update({"screen": 1, "whiteboard": 1}, np.full((80, 80, 3), (90, 120, 160), np.uint8), t)
        self.assertEqual(view.text("office"),
                         "A well lit office with a computer desk and a whiteboard for planning")

    def test_hidden_things_are_remembered_for_a_while(self):
        view, dark = scenery.RoomView(), np.zeros((80, 80, 3), np.uint8)
        view.update({"bed": 1}, dark, 0.0)
        self.assertEqual(view.text(None), "A dark room")        # seen once: may be a mistake
        view.update({"bed": 1}, dark, 15.0)
        view.update({}, dark, 100.0)
        self.assertEqual(view.text(None), "A dark room with a bed")
        view.update({}, dark, 1000.0)
        self.assertEqual(view.text(None), "A dark room")

    def test_one_odd_reading_does_not_change_the_room(self):
        readings = [np.array([0.9, 0.1])] * 3 + [np.array([0.2, 0.8])]
        self.assertEqual(scene.strongest(["office", "garage"], readings)[0], "office")


if __name__ == "__main__":
    unittest.main()
