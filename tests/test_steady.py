"""Tests for names and activities that stay put. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import behaviour  # noqa: E402
import doing  # noqa: E402
import memory  # noqa: E402
import naming  # noqa: E402
import orientation  # noqa: E402
import photos  # noqa: E402
import vocabulary  # noqa: E402
from detector import Detection  # noqa: E402

BOX = (100, 100, 260, 220)
FLAT = {name: 0.012 for name in set(vocabulary.PROMPTS.values())}     # a close-up that fits nothing
ROOM = "standing, looking around"


def fits(**strong):
    return {**FLAT, **strong}


class SteadyNameTests(unittest.TestCase):
    def test_new_things_are_not_steady(self):
        self.assertEqual(naming.steadiness({"desk": 0.5}, 5), 0.0)

    def test_same_name_for_long_is_steady(self):
        self.assertEqual(naming.steadiness({"desk": 0.5}, 60), 1.0)

    def test_it_grows_in_between(self):
        self.assertAlmostEqual(naming.steadiness({"desk": 0.5}, 25), 0.5)

    def test_two_names_that_take_turns_are_not_steady(self):
        self.assertEqual(naming.steadiness({"desk": 0.4, "table": 0.35}, 60), 0.0)

    def test_doubtful_thing_is_not_steady(self):
        self.assertEqual(naming.steadiness({"mouse": 0.25}, 200), 0.0)

    def test_nothing_seen(self):
        self.assertEqual(naming.steadiness({}, 60), 0.0)

    def test_steady_desk_is_believed_from_below(self):
        seen, close = {"desk": 0.41}, fits(desk=0.03, headphones=0.18, screen=0.15)
        self.assertLess(dict(naming.combine(seen, close))["desk"], naming.SURE)
        name, share = naming.combine(seen, close, steady=1.0)[0]
        self.assertEqual(name, "desk")
        self.assertGreater(share, naming.SURE)

    def test_clear_close_up_overrules_it(self):
        seen, close = {"iron": 0.45}, fits(kettle=0.6)
        self.assertEqual(naming.combine(seen, close, steady=1.0), naming.combine(seen, close))

    def test_shares_still_add_up(self):
        shares = naming.combine({"desk": 0.5, "table": 0.1}, fits(desk=0.1), steady=0.7)
        self.assertAlmostEqual(sum(share for _, share in shares), 1.0)


class NeighbourTests(unittest.TestCase):
    def test_known_neighbour_is_left_out(self):
        left = naming.without({"whiteboard": 0.75, "desk": 0.05, "screen": 0.2}, ["whiteboard"])
        self.assertEqual(set(left), {"desk", "screen"})
        self.assertAlmostEqual(left["desk"], 0.2)

    def test_something_is_always_left(self):
        self.assertEqual(naming.without({"desk": 1.0}, ["desk"]), {"desk": 1.0})

    def test_surroundings_are_a_square_around_it(self):
        x1, y1, x2, y2 = naming.surroundings((100, 100, 200, 120))
        self.assertAlmostEqual(x2 - x1, y2 - y1)
        self.assertLess(y1, 100)

    def desk(self, board=(280, 245, 806, 634), votes=None):
        """A desk whose close-ups show mostly the whiteboard behind it."""
        things = memory.ObjectMemory(checked=True)
        things.items = [
            memory.Item(1, board, 0, 0, 0.7, hits=60, votes={"whiteboard": 0.7}, announced="whiteboard"),
            memory.Item(2, (563, 591, 1278, 712), 0, 0, 0.5, hits=60, votes=votes or {"desk": 0.5})]
        for i in range(2):
            things.check(things.items[1], fits(whiteboard=0.75), i)
        return things.items[1]

    def test_desk_in_front_of_a_known_whiteboard(self):
        self.assertEqual(self.desk().name, "desk")

    def test_whiteboard_elsewhere_explains_nothing(self):
        self.assertIsNone(self.desk(board=(0, 0, 60, 60)).name)

    def test_name_the_detector_gave_is_kept(self):
        self.assertNotEqual(self.desk(votes={"desk": 0.36, "whiteboard": 0.3}).name, "desk")


class SteadyThingTests(unittest.TestCase):
    def setUp(self):
        self.things = memory.ObjectMemory(checked=True)

    def see(self, times, conf=0.45, start=0.0, label="desk", **kw):
        for i in range(times):
            self.things.update([Detection(label, conf, BOX, **kw)], start + i)
        return start + times

    def test_covered_thing_is_named_once_it_is_steady(self):
        self.see(20)
        self.assertEqual(self.things.visible(), [])
        self.see(25, start=20.0)
        self.assertEqual([o.label for o in self.things.visible()], ["desk"])

    def test_announced_name_survives_a_weaker_spell(self):
        t = self.see(45)
        self.see(10, conf=0.36, start=t)
        self.assertEqual([o.label for o in self.things.visible()], ["desk"])

    def test_weak_find_is_not_a_new_thing(self):
        self.see(50, conf=0.2, weak=True)
        self.assertEqual(self.things.items, [])

    def test_weak_find_keeps_a_known_thing(self):
        t = self.see(45)
        for i in range(0, 200, 10):
            _, left = self.things.update([Detection("desk", 0.2, BOX, weak=True)], t + i)
            self.assertEqual(left, [])

    def test_weak_find_leaves_the_name_alone(self):
        t = self.see(45)
        before = self.things.items[0].seen()
        self.things.update([Detection("desk", 0.2, BOX, weak=True)], t)
        self.assertEqual(self.things.items[0].seen(), before)

    def test_weak_find_of_something_else_proves_nothing(self):
        t = self.see(45)
        self.things.update([Detection("cat", 0.2, BOX, weak=True)], t + 50)
        self.assertLess(self.things.items[0].last_seen, t)


class Thing:
    def __init__(self, label, box):
        self.label, self.box = label, box


def body(neck=300.0, wrists=(560.0, 560.0)):
    """Somebody behind a desk, seen from the side: no knees in view."""
    k = np.zeros((17, 3))
    for i, x, y in ((0, 660, neck - 120), (4, 590, neck - 140), (5, 520, neck), (6, 620, neck),
                    (7, 610, neck + 170), (8, 690, neck + 170), (9, 760, wrists[0]), (10, 800, wrists[1]),
                    (11, 560, neck + 360), (12, 600, neck + 360)):
        k[i] = (x, y, 0.9)
    return k


class StandingTests(unittest.TestCase):
    CHAIR = Thing("chair", (0, 430, 170, 716))
    DESK = Thing("desk", (584, 587, 1277, 710))

    def state(self, k, objects, seconds=5):
        b = behaviour.Behaviour()
        for i in range(seconds * 4):
            state = b.update(k, (440, 60, 1000, 710), objects, i / 4)
        return state

    def test_above_an_empty_chair_is_standing(self):
        self.assertEqual(self.state(body(), [self.CHAIR]).posture, "standing")

    def test_low_shoulders_prove_nothing(self):
        self.assertEqual(self.state(body(neck=400), [self.CHAIR]).posture, "unknown")

    def test_without_a_chair_it_stays_unknown(self):
        self.assertEqual(self.state(body(), []).posture, "unknown")

    def test_far_away_chair_is_too_small_to_compare(self):
        self.assertEqual(self.state(body(), [Thing("chair", (0, 430, 40, 480))]).posture, "unknown")

    def test_hands_at_the_desk(self):
        self.assertTrue(self.state(body(), [self.DESK]).at_desk)

    def test_hands_far_above_the_desk(self):
        self.assertFalse(self.state(body(wrists=(350, 350)), [self.DESK]).at_desk)


class QuietActivityTests(unittest.TestCase):
    def follow(self, parts):
        """Every part is (activity, seconds), four looks a second. Returns the names in turn."""
        d, t, names = doing.Doing(), 0.0, []
        for activity, seconds in parts:
            for _ in range(int(seconds * 4)):
                name = d.update(activity, t)
                t += 0.25
                if not names or names[-1] != name:
                    names.append(name)
        return names

    def test_glance_away_is_not_a_new_activity(self):
        parts = [(doing.COMPUTER, 15)] + [(ROOM, 4), (doing.COMPUTER, 5)] * 5
        self.assertEqual(self.follow(parts), [doing.COMPUTER])

    def test_lasting_change_is_noticed(self):
        self.assertEqual(self.follow([(doing.COMPUTER, 20), (ROOM, 14)]), [doing.COMPUTER, ROOM])

    def test_clear_action_is_noticed_quickly(self):
        self.assertEqual(self.follow([(doing.COMPUTER, 20), (doing.DRINKING, 3)])[-1], doing.DRINKING)

    def test_posture_with_a_look_is_quiet(self):
        self.assertTrue(doing.quiet(ROOM))
        self.assertTrue(doing.quiet("in the room"))
        self.assertFalse(doing.quiet(doing.WALKING))
        self.assertFalse(doing.quiet(None))

    def test_name_at_the_desk(self):
        state = behaviour.State(posture="standing", attention="looking down", at_desk=True)
        self.assertEqual(doing.name(state, [], None), doing.DESK_STANDING)
        state.posture = "unknown"
        self.assertEqual(doing.name(state, [], None), doing.DESK)

    def test_screen_comes_before_the_desk(self):
        state = behaviour.State(attention="focused on the screen", at_desk=True)
        self.assertEqual(doing.name(state, [], None), doing.COMPUTER)

    def test_facing_the_camera_comes_before_the_desk(self):
        state = behaviour.State(attention="looking at the camera", at_desk=True)
        self.assertIn("facing the camera", doing.name(state, [], None))


class PhotoTests(unittest.TestCase):
    def test_turn_of_the_head_is_no_new_photo(self):
        last = ("standing, looking around", 0.0)
        self.assertFalse(photos.ActivityPhotos.due("standing, looking down", 20.0, last))
        self.assertTrue(photos.ActivityPhotos.due("standing, looking down", 61.0, last))

    def test_new_activity_is(self):
        last = ("standing, looking around", 0.0)
        self.assertTrue(photos.ActivityPhotos.due(doing.DRINKING, 6.0, last))
        self.assertTrue(photos.ActivityPhotos.due(doing.DESK, 6.0, last))

    def test_screen_and_desk_are_one_place(self):
        self.assertEqual(doing.kind(doing.COMPUTER), doing.kind(doing.DESK_STANDING))


class UpsideDownTests(unittest.TestCase):
    def test_doubt_ends_when_the_picture_is_right(self):
        scores = iter([1.0, 3.0, 3.0, 1.0])
        check = orientation.UprightCheck(lambda image: next(scores))
        frame = np.zeros((4, 4, 3), np.uint8)
        check.check(frame)
        self.assertTrue(check.doubtful)
        check.check(frame)
        self.assertFalse(check.doubtful)
        self.assertTrue(check.settled)


if __name__ == "__main__":
    unittest.main()
