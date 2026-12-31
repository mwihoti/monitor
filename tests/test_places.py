"""Tests for hands at the computer, things on the wall, things on heads, and headphones."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import actions  # noqa: E402
import doing  # noqa: E402
import head  # noqa: E402
import memory  # noqa: E402
import touch  # noqa: E402
import wearing  # noqa: E402
from behaviour import State  # noqa: E402
from tests.test_bodyparts import person  # noqa: E402

FAR = 1000.0


def thing(label, *box):
    return SimpleNamespace(label=label, box=box)


def found(label, *box, conf=0.8):
    return SimpleNamespace(label=label, box=box, conf=conf, also={}, outline=[], weak=False)


SCREEN = thing("screen", 850, 60, 1280, 490)
BOARD = thing("whiteboard", 280, 250, 800, 640)
KEYS_AT, BOARD_AT = np.array([1100.0, 640.0]), np.array([600.0, 400.0])


class ComputerTests(unittest.TestCase):
    def test_hand_below_the_screen(self):
        self.assertTrue(touch.at_computer(KEYS_AT, [SCREEN], 10))

    def test_hand_elsewhere(self):
        for at in ((600, 640), (1100, 100)):
            self.assertFalse(touch.at_computer(np.array(at, float), [SCREEN], 10))

    def test_keyboard_that_is_seen(self):
        self.assertTrue(touch.at_computer(np.array([110.0, 110.0]), [thing("keyboard", 100, 100, 200, 130)], 5))

    def test_no_hand_or_no_computer(self):
        self.assertFalse(touch.at_computer(None, [SCREEN], 10))
        self.assertFalse(touch.at_computer(KEYS_AT, [BOARD], 10))

    def test_typing_is_touching_the_keyboard_without_much_movement(self):
        hands = touch.Touch()
        for i in range(4):
            hands.update([(KEYS_AT, False)], [SCREEN], 20, i * 0.3, "office")
        self.assertEqual(hands.current(0.9), ["keyboard"])

    def test_slow_pictures_are_enough(self):
        hands = touch.Touch()
        for i in range(3):
            hands.update([(KEYS_AT, False)], [SCREEN], 20, i * 1.8, "office")
        self.assertEqual(hands.current(3.6), ["keyboard"])

    def test_activity(self):
        state = State(posture="standing", attention="looking down", at_computer=True)
        self.assertEqual(doing.name(state, [], None), doing.KEYBOARD)
        self.assertEqual(doing.kind(doing.KEYBOARD), "at the desk")

    def test_phone_comes_first(self):
        state = State(posture="sitting", attention="looking at a phone", at_computer=True)
        self.assertEqual(doing.name(state, [], None), doing.PHONE)

    def test_hands_on_the_head_are_not_arms_held_up(self):
        state = State(posture="sitting", attention="looking down", hands=["both arms raised"])
        self.assertEqual(doing.name(state, [], None), doing.ARMS_UP)
        self.assertEqual(doing.name(state, [], None, on_head=True), doing.IN_HAND)

    def test_head_in_the_hand(self):
        state = State(posture="sitting", attention="head down", at_computer=True)
        self.assertEqual(doing.name(state, [], None, on_head=True), doing.IN_HAND)


class WallTests(unittest.TestCase):
    def work(self, at_wall):
        hands = touch.Touch()
        for i in range(5):
            hands.update([(BOARD_AT, True)], [BOARD], 20, i * 0.25, "office", at_wall)
        return hands.work, hands.current(1.0)

    def test_whiteboard_behind_somebody_is_not_touched(self):
        self.assertEqual(self.work(False), (None, []))

    def test_whiteboard_in_front_of_somebody_is(self):
        self.assertEqual(self.work(True), ("busy at the whiteboard", ["whiteboard"]))


class LyingTests(unittest.TestCase):
    BOX = (780, 640, 860, 700)

    def follow(self, hands, times=4):
        things = memory.ObjectMemory()
        for i in range(times):
            things.update([found("phone", *self.BOX)], float(i), hands=hands)
        return things

    def test_thing_without_a_hand_lies_there(self):
        self.assertTrue(self.follow([]).items[0].lying)

    def test_thing_in_a_hand_does_not(self):
        self.assertFalse(self.follow([(800, 670, 40)]).items[0].lying)

    def test_picked_up_again(self):
        things = self.follow([])
        box = (400, 300, 480, 360)
        things.items[0].box = box
        things.items[0].rest([(440, 330, 40)])
        self.assertFalse(things.items[0].lying)


class ShieldTests(unittest.TestCase):
    def names(self, *things):
        kept = memory.ObjectMemory()
        for i in range(4):
            kept.update([found(*t) for t in things], float(i))
        return sorted(o.label for o in kept.visible())

    def test_lamp_with_a_microphone_in_it_is_its_shield(self):
        self.assertEqual(self.names(("lamp", 820, 480, 1000, 700), ("microphone", 845, 580, 915, 620)), ["microphone"])

    def test_lamp_on_the_wall_stays(self):
        self.assertEqual(self.names(("lamp", 350, 50, 510, 150), ("microphone", 845, 580, 915, 620)),
                         ["lamp", "microphone"])


class OnHeadTests(unittest.TestCase):
    def setUp(self):
        self.head = head.read(person(75))
        self.x, self.y = wearing.middle(self.head)

    def test_lamp_on_a_head(self):
        self.assertTrue(wearing.on_head((self.x - 50, self.y - 60, self.x + 50, self.y + 40), self.head))

    def test_lamp_beside_it(self):
        self.assertFalse(wearing.on_head((self.x + 300, self.y - 50, self.x + 400, self.y + 50), self.head))

    def test_whiteboard_behind_it(self):
        box = (self.x - FAR / 2, self.y - FAR / 2, self.x + FAR / 2, self.y + FAR / 2)
        self.assertFalse(wearing.on_head(box, self.head))

    def test_cut_out_is_square(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        self.assertEqual(wearing.cut_out(frame, self.head).shape, (224, 224, 3))

    def test_small_head_shows_too_little(self):
        small = head.read(person(75, scale=0.1))
        self.assertIsNone(wearing.cut_out(np.zeros((720, 1280, 3), np.uint8), small))


class HeadphonesTests(unittest.TestCase):
    def after(self, *scores):
        worn = wearing.Headphones()
        for s in scores:
            worn.add(s)
        return worn.on

    def test_one_look_is_not_enough(self):
        self.assertFalse(self.after(4.0))

    def test_two_looks_are(self):
        self.assertTrue(self.after(3.0, 3.0))

    def test_one_odd_look_changes_nothing(self):
        self.assertTrue(self.after(3.0, 3.0, 3.0, -1.0))
        self.assertFalse(self.after(-1.0, -1.0, -1.0, 4.0))

    def test_taken_off(self):
        self.assertFalse(self.after(3.0, 3.0, *[-1.5] * 5))

    def test_compare_asks_for_the_difference(self):
        class Clip:
            def embed_text(self, words):
                return np.array([[1.0, 0.0] if words == wearing.WITH else [0.0, 1.0]])

            def embed_image(self, picture):
                return np.array([1.0, 0.0])

        self.assertGreater(wearing.HeadphoneCheck(Clip()).compare(None), 0)

    def test_sentence(self):
        text = actions.about(actions.Person(1, "sitting", wearing=["headphones"], touching=["own chin"]))
        self.assertIn("Wearing: headphones.", text)
        self.assertIn("Touching: own chin.", text)


class SubjectTests(unittest.TestCase):
    def subject(self):
        s = memory.Subject(1, (0, 0, 10, 10), 0.0, 0.0)
        s.behaviour.state = State(hands=["hand at face", "moving hands"])
        return s

    def test_exact_part_replaces_the_vague_words(self):
        s = self.subject()
        self.assertIn("hand at face", s.hand_words(1.0))       # nothing better is known without a head
        s.behaviour.head = head.read(person(75))
        self.assertNotIn("hand at face", s.hand_words(1.0))
        for i in range(4):
            s.own.update(["chin", None], i * 0.3)
        self.assertEqual(s.hand_words(0.9), ["moving hands"])
        self.assertEqual(s.touching(0.9), ["own chin"])
        self.assertIn("touching chin", s.doing(0.9))

    def test_top_of_the_head(self):
        s = self.subject()
        for i in range(4):
            s.own.update(["top of the head", None], i * 0.3)
        self.assertEqual(s.touching(0.9), ["top of the head"])


if __name__ == "__main__":
    unittest.main()
