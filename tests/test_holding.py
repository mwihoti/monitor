"""Tests for what is in a hand, eating, and the watch on a wrist. The models are left out."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import actions  # noqa: E402
import doing  # noqa: E402
import head  # noqa: E402
import holding  # noqa: E402
import later  # noqa: E402
import memory  # noqa: E402
import pipeline  # noqa: E402
from behaviour import State  # noqa: E402
from tests.test_bodyparts import hand_on, person  # noqa: E402


def look(thing="nothing", share=0.8, eats=-3.0, watch=None, at=(500, 400)):
    return holding.HandLook(np.array(at, float), {thing: share, "rest": 1 - share}, eats, watch)


def after(looks, every=2.0):
    held = holding.Held()
    for i, one in enumerate(looks):
        held.add([one] if one else [], i * every)
    return held, (len(looks) - 1) * every


class ThingTests(unittest.TestCase):
    def test_two_looks_are_needed(self):
        held, t = after([look("phone")])
        self.assertEqual(held.current(t), [])
        held, t = after([look("phone")] * 2)
        self.assertEqual(held.current(t), ["phone"])

    def test_unsure_looks_do_not_count(self):
        held, t = after([look("phone", 0.55)] * 5)
        self.assertEqual(held.current(t), [])

    def test_things_that_are_only_seen_by_mistake_are_not_reported(self):
        for thing in ("a pen", "a microphone", "a cigarette", "nothing"):
            held, t = after([look(thing, 0.9)] * 5)
            self.assertEqual(held.current(t), [], thing)

    def test_it_is_put_down(self):
        held, t = after([look("cup")] * 3)
        self.assertEqual(held.current(t + holding.HELD_SECONDS + 1), [])

    def test_one_look_at_a_spoon_is_enough_while_eating(self):
        held, t = after([look("spoon", eats=8.0), look("glass", 0.4, eats=5.0)])
        self.assertEqual(held.current(t), ["spoon"])

    def test_but_not_for_other_things(self):
        held, t = after([look("phone", eats=8.0), look(eats=5.0)])
        self.assertEqual(held.current(t), [])

    def test_name_is_written_at_the_hand_for_a_moment(self):
        held, t = after([look("phone", at=(300, 200))] * 2)
        self.assertEqual(held.where(t), [{"name": "phone", "at": [300, 200]}])
        self.assertEqual(held.where(t + holding.SHOWN_SECONDS + 1), [])


class EatingTests(unittest.TestCase):
    def test_hand_at_the_mouth_twice(self):
        held, t = after([look(eats=4.0), None, None, look(eats=3.0)])
        self.assertTrue(held.eats(t))

    def test_once_may_be_a_mistake(self):
        held, t = after([look(eats=9.0), look(), look()])
        self.assertFalse(held.eats(t))

    def test_resting_the_chin_is_not_eating(self):
        held, t = after([look(eats=-1.0)] * 10)
        self.assertFalse(held.eats(t))

    def test_the_meal_ends(self):
        held, t = after([look(eats=9.0)] * 4)
        self.assertFalse(held.eats(t + holding.EATING_SECONDS + 1))

    def test_activity(self):
        state = State(posture="sitting", attention="focused on the screen", at_computer=True)
        self.assertEqual(doing.name(state, [], None, eats=True), "eating")
        self.assertEqual(doing.name(state, [], None, eats=True, holds=["spoon"]), "eating with a spoon")
        self.assertEqual(doing.name(state, [], None, holds=["spoon"]), doing.KEYBOARD)

    def test_eating_is_an_activity_of_its_own(self):
        self.assertFalse(doing.quiet("eating with a spoon"))
        self.assertIn("eating with a spoon", doing.CLEAR)


class WatchTests(unittest.TestCase):
    def test_seen_a_few_times(self):
        held, _ = after([look(watch=2.0)] * 2)
        self.assertFalse(held.watch)
        held, _ = after([look(watch=2.0)] * 3)
        self.assertTrue(held.watch)

    def test_the_other_wrist_changes_nothing(self):
        held, _ = after([look(watch=2.0), look(watch=-1.0), look(watch=-1.0)] * 4)
        self.assertTrue(held.watch)

    def test_taken_off(self):
        held, _ = after([look(watch=2.0)] * 3 + [look(watch=-1.0)] * holding.NO_WATCH_LOOKS)
        self.assertFalse(held.watch)

    def test_wrist_turned_away_for_a_while(self):
        held, _ = after([look(watch=2.0)] * 3 + [look(watch=-1.0)] * holding.WATCH_LOOKS)
        self.assertTrue(held.watch)

    def test_hands_out_of_sight_keep_it_on(self):
        held, _ = after([look(watch=2.0)] * 3 + [None] * 30)
        self.assertTrue(held.watch)


class CloseUpTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((720, 1280, 3), 90, np.uint8)

    def test_squares_lie_ahead_of_the_face(self):
        for yaw, sign in ((75, 1), (-75, -1)):
            found = head.read(person(yaw))
            places = holding.squares(found)
            self.assertEqual(len(places), len(holding.SQUARES))
            self.assertGreater(sign * (places[1][0][0] - places[0][0][0]), 0)

    def test_wrist_is_turned_upright(self):
        """A band across an arm that lies flat ends up across the picture."""
        hand = np.zeros((21, 2), np.float32)
        hand[:] = (700, 300)
        hand[0], hand[9] = (600, 300), (700, 300)       # pointing to the right
        self.frame[250:350, 555:565] = 255
        turned = holding.wrist(self.frame, hand, 1.0)
        rows = turned[:, 112, 0]
        self.assertEqual(turned.shape, (224, 224, 3))
        self.assertGreater(rows.max(), 200)
        self.assertLess((rows > 200).sum(), 40)
        self.assertGreater((turned[int(rows.argmax()), :, 0] > 200).sum(), 100)

    def test_hand_outside_the_picture(self):
        self.assertIsNone(holding.close_up(self.frame, hand_on((2000, 2000)), 0.8))
        self.assertEqual(holding.close_up(self.frame, hand_on((500, 300)), 0.8).shape, (224, 224, 3))

    def test_shares(self):
        shares = holding.shared(["pen", "pen", "cup"], np.array([1.0, 1.0, 1.0]))
        self.assertAlmostEqual(shares["pen"], 2 / 3)
        self.assertAlmostEqual(sum(shares.values()), 1.0)


class ReportTests(unittest.TestCase):
    def subject(self):
        s = memory.Subject(1, (0, 0, 10, 10), 0.0, 0.0)
        s.behaviour.head = head.read(person(75))
        return s

    def test_sentence(self):
        text = actions.about(actions.Person(1, "eating with a spoon", wearing=["headphones", "watch"], holding=["spoon"]))
        self.assertIn("Wearing: headphones, watch.", text)
        self.assertIn("Holding: spoon.", text)

    def test_from_the_picture_to_the_log(self):
        p, s, events = pipeline.Pipeline.__new__(pipeline.Pipeline), self.subject(), []
        p.later, p.due = later.Later(wait=True), {}
        p.holding = types.SimpleNamespace(look=lambda frame, found: [look("spoon", eats=8.0, watch=2.0)])
        p._confirmed = lambda now: [s]
        p._log_event = lambda now, kind, text, **more: events.append(text)
        for t in (0.0, 2.0, 4.0):
            s.last_seen = t
            p._check_holding(None, t)
        self.assertEqual(events, ["Person 1 is holding a spoon", "Person 1 is wearing a watch"])
        self.assertEqual(s.wearing(), ["watch"])
        s.update_activity(4.0)
        self.assertEqual(s.activity.name, "eating with a spoon")
        self.assertEqual(s.doing(4.0), "eating with a spoon")

    def test_label_on_the_picture(self):
        s = self.subject()
        for t in (0.0, 2.0):
            s.held.add([look("phone")], t)
        self.assertIn("holding a phone", s.doing(2.0))

    def test_works_without_the_model(self):
        p = pipeline.Pipeline.__new__(pipeline.Pipeline)
        p.holding = None
        p._check_holding(None, 0.0)


if __name__ == "__main__":
    unittest.main()
