"""Tests for lifted legs and hands on legs."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import later  # noqa: E402
import legs  # noqa: E402
import memory  # noqa: E402
import pipeline  # noqa: E402
from behaviour import Behaviour, State  # noqa: E402

STANDING, SITTING, LYING = "standing", "sitting", "lying"


def body(thigh=0.0, shin=0.0, hand=None, side=1, size=0.5, sure=0.9):
    """Somebody at 0.5 pixels per millimetre. The leg on `side` is turned by these angles from straight
    down; `hand` is where the hand of the same side is."""
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = sure
    k[:5, :2] = (600, 80)
    k[5, :2], k[6, :2] = (680, 150), (520, 150)
    k[11, :2], k[12, :2] = (640, 390), (560, 390)
    for i in (0, 1):
        k[7 + i, :2] = k[5 + i, :2] + (0, 140)
        k[9 + i, :2] = k[5 + i, :2] + (0, 260)
        a, b = (np.radians(thigh), np.radians(shin)) if i == side else (0.0, 0.0)
        k[13 + i, :2] = k[11 + i, :2] + size * legs.THIGH * np.array([-np.sin(a), np.cos(a)])
        k[15 + i, :2] = k[13 + i, :2] + size * legs.SHIN * np.array([-np.sin(b), np.cos(b)])
    if hand is not None:
        k[7 + side, :2] = (np.array(hand) + k[5 + side, :2]) / 2
        k[9 + side, :2] = hand
    return k


def middle_of_thigh(k, side=1):
    return (k[11 + side, :2] + k[13 + side, :2]) / 2


class AngleTests(unittest.TestCase):
    def test_straight_down(self):
        self.assertAlmostEqual(legs.from_down(np.array([0.0, 0]), np.array([0.0, 9])), 0)

    def test_level(self):
        self.assertAlmostEqual(legs.from_down(np.array([0.0, 0]), np.array([9.0, 0])), 90)

    def test_both_sides_count_alike(self):
        a = np.array([0.0, 0.0])
        self.assertAlmostEqual(legs.from_down(a, np.array([5.0, 5])), legs.from_down(a, np.array([-5.0, 5])))

    def test_above(self):
        self.assertGreater(legs.from_down(np.array([0.0, 0]), np.array([1.0, -9])), 150)


class ScaleTests(unittest.TestCase):
    def test_size_is_found_again(self):
        self.assertAlmostEqual(legs.scale(body()), 0.5, delta=0.05)

    def test_nothing_seen(self):
        self.assertIsNone(legs.scale(body(sure=0.1)))

    def test_a_leg_alone_is_enough(self):
        k = body(80)
        k[:11, 2] = 0
        self.assertAlmostEqual(legs.scale(k), 0.5, delta=0.05)


class LiftedTests(unittest.TestCase):
    def test_standing(self):
        self.assertIsNone(legs.lifted(body(), STANDING))

    def test_a_step_is_not_a_lifted_leg(self):
        self.assertIsNone(legs.lifted(body(35), STANDING))

    def test_knee_up(self):
        self.assertEqual(legs.lifted(body(80), STANDING), "lifting a leg")

    def test_either_leg(self):
        for side in (0, 1):
            self.assertEqual(legs.lifted(body(80, side=side), STANDING), "lifting a leg")

    def test_kick(self):
        self.assertEqual(legs.lifted(body(75, 80), STANDING), "stretching a leg out")

    def test_sitting_lifts_the_thighs_as_well(self):
        self.assertIsNone(legs.lifted(body(85), SITTING))

    def test_sitting_with_a_knee_pulled_up(self):
        self.assertEqual(legs.lifted(body(140), SITTING), "lifting a leg")

    def test_sitting_with_a_leg_stretched_out(self):
        self.assertEqual(legs.lifted(body(80, 75), SITTING), "stretching a leg out")

    def test_lying(self):
        self.assertIsNone(legs.lifted(body(90, 90), LYING))

    def test_without_the_ankle(self):
        k = body(80, 80)
        k[15:, 2] = 0
        self.assertEqual(legs.lifted(k, STANDING), "lifting a leg")

    def test_without_the_knee(self):
        k = body(80)
        k[13:15, 2] = 0.1
        self.assertIsNone(legs.lifted(k, STANDING))

    def test_thigh_that_points_at_the_camera(self):
        k = body()
        k[14, :2] = k[12, :2] + (-40, 0)
        self.assertIsNone(legs.lifted(k, STANDING))

    def test_head_out_of_the_picture(self):
        k = body(80)
        k[:7, 2] = 0
        self.assertEqual(legs.lifted(k, STANDING), "lifting a leg")


class TouchTests(unittest.TestCase):
    def test_hanging_arms_touch_nothing(self):
        self.assertIsNone(legs.touched(body()))

    def test_hand_on_a_lifted_thigh(self):
        k = body(80, hand=(0, 0))
        k[10, :2] = middle_of_thigh(k)
        k[8, :2] = k[10, :2] - (0, 20)
        self.assertEqual(legs.touched(k), "leg")

    def test_hand_on_the_knee(self):
        k = body(80, hand=(0, 0))
        k[10, :2] = k[14, :2]
        k[8, :2] = k[10, :2] - (0, 20)
        self.assertEqual(legs.touched(k), "knee")

    def test_hand_on_the_foot(self):
        k = body(80, 80, hand=(0, 0))
        k[10, :2] = k[16, :2]
        k[8, :2] = k[10, :2] - (0, 20)
        self.assertEqual(legs.touched(k), "foot")

    def test_hand_in_the_air(self):
        self.assertIsNone(legs.touched(body(80, hand=(300, 100))))

    def test_bending_down_to_the_shin(self):
        k = body(hand=(0, 0))
        k[10, :2] = (k[14, :2] + k[16, :2]) / 2
        k[8, :2] = k[10, :2] - (0, 20)
        self.assertEqual(legs.touched(k), "leg")

    def test_nobody(self):
        self.assertIsNone(legs.touched(body(sure=0.0)))

    def test_arm_that_hangs_beside_the_leg_somebody_stands_on(self):
        self.assertIsNone(legs.touched(body(80, hand=(300, 100), side=1)))

    def test_hidden_hands(self):
        k = body(80)
        k[9:11, 2] = 0
        self.assertIsNone(legs.touched(k))


class MemoryTests(unittest.TestCase):
    def follow(self, looks, every=1.5):
        kept = legs.LegMemory()
        for i, k in enumerate(looks):
            kept.add(k, STANDING, i * every)
        return kept, (len(looks) - 1) * every

    def test_one_look_is_not_enough(self):
        kept, t = self.follow([body(), body(80), body()])
        self.assertIsNone(kept.doing(t))

    def test_two_looks_are(self):
        kept, t = self.follow([body(80), body(80)])
        self.assertEqual(kept.doing(t), "lifting a leg")

    def test_a_missed_look_in_between(self):
        kept, t = self.follow([body(80), None, body(80)])
        self.assertEqual(kept.doing(t), "lifting a leg")

    def test_looks_far_apart_do_not_count_together(self):
        kept, t = self.follow([body(80), None, None, None, body(80)])
        self.assertIsNone(kept.doing(t))

    def test_it_ends(self):
        kept, t = self.follow([body(80)] * 3)
        self.assertIsNone(kept.doing(t + legs.KEEP + 0.1))

    def test_same_moment_counts_once(self):
        kept, t = self.follow([body(80)] * 3, every=0.1)
        self.assertIsNone(kept.doing(t))

    def test_one_look_is_a_reason_to_look_again(self):
        kept, t = self.follow([body(), body(80)])
        self.assertTrue(kept.maybe(t))
        self.assertFalse(kept.maybe(t + legs.LASTS + 1))

    def test_both_models_agree(self):
        kept = legs.LegMemory()
        kept.add(body(80), STANDING, 0.0, "small")
        kept.add(body(80), STANDING, 0.0, "large")
        self.assertEqual(kept.doing(0.5), "lifting a leg")

    def test_an_answer_that_comes_late(self):
        kept = legs.LegMemory()
        kept.add(body(80), STANDING, 2.0, "small")
        kept.add(body(80), STANDING, 1.0, "large")
        self.assertEqual(kept.doing(2.0), "lifting a leg")


class PersonTests(unittest.TestCase):
    def test_right_person(self):
        near = types.SimpleNamespace(box=(0, 0, 100, 200), keypoints="near")
        far = types.SimpleNamespace(box=(500, 0, 600, 200), keypoints="far")
        self.assertEqual(legs.of((10, 0, 110, 200), [far, near]), "near")
        self.assertIsNone(legs.of((250, 0, 350, 200), [far, near]))
        self.assertIsNone(legs.of((0, 0, 1, 1), []))

    def test_legs_in_view(self):
        self.assertTrue(legs.in_view(body()))
        k = body()
        k[13:, 2] = 0.02
        self.assertFalse(legs.in_view(k))
        self.assertFalse(legs.in_view(None))


class ActivityTests(unittest.TestCase):
    def test_before_walking(self):
        state = State(posture=STANDING, moving="walking")
        self.assertEqual(doing.name(state, [], None), doing.WALKING)
        self.assertEqual(doing.name(state, [], None, leg="lifting a leg"), "lifting a leg")

    def test_it_is_a_clear_action(self):
        self.assertIn("lifting a leg", doing.CLEAR)
        self.assertIn("stretching a leg out", doing.CLEAR)

    def walk(self, leg_up):
        b = Behaviour()
        b.leg_up = leg_up
        for i in range(12):
            k = body()
            k[:, 0] += i * 40
            state = b.update(k, (400 + i * 40, 0, 800 + i * 40, 700), [], i * 0.3, STANDING)
        return state.moving

    def test_nobody_walks_on_one_leg(self):
        self.assertEqual(self.walk(False), "walking")
        self.assertNotEqual(self.walk(True), "walking")


class PipelineTests(unittest.TestCase):
    def setUp(self):
        p, s = pipeline.Pipeline.__new__(pipeline.Pipeline), memory.Subject(1, (300, 0, 700, 700), 0.0, 0.0)
        p.later, p.due, p.people, p.legs = later.Later(wait=True), {}, {1: s}, None
        p._confirmed = lambda now: [s]
        s.state.posture = STANDING
        self.p, self.s = p, s

    def see(self, k, times=3):
        for t in (i * 1.1 for i in range(times)):
            self.s.last_seen, self.s.keypoints = t, k
            self.p._check_legs(None, t)
        return t

    def test_small_model_alone(self):
        t = self.see(body(80))
        self.s.update_activity(t)
        self.assertEqual(self.s.activity.name, "lifting a leg")
        self.assertTrue(self.s.behaviour.leg_up)

    def test_large_model_sees_what_the_small_one_misses(self):
        k = body(80)
        self.p.legs = types.SimpleNamespace(look=lambda frame: [types.SimpleNamespace(box=self.s.box, keypoints=k)])
        t = self.see(body(80, sure=0.2), times=8)
        self.assertEqual(self.s.legs.doing(t), "lifting a leg")

    def test_hand_on_the_leg_reaches_the_page(self):
        k = body(80, hand=(0, 0))
        k[10, :2] = middle_of_thigh(k)
        k[8, :2] = k[10, :2] - (0, 20)
        t = self.see(k)
        self.assertEqual(self.s.touching(t), ["own leg"])
        self.assertEqual(self.s.doing(t), "lifting a leg, touching leg")

    def test_standing_still(self):
        t = self.see(body())
        self.assertIsNone(self.s.legs.doing(t))
        self.assertFalse(self.s.behaviour.leg_up)
        self.assertEqual(self.s.touching(t), [])


if __name__ == "__main__":
    unittest.main()
