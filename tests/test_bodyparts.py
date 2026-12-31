"""Tests for finding the parts of a head and a body, and for what a hand is on."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import bodyparts as bp  # noqa: E402
import hands  # noqa: E402
import head  # noqa: E402


def person(yaw=0.0, pitch=8.0, scale=0.8, at=(600.0, 250.0)):
    """Points of the body tracker for somebody who holds their head like this."""
    k = np.zeros((17, 3), np.float32)
    turned = head.POINTS @ head.turned(yaw, pitch, 0)[0].T
    k[:5, :2] = np.array(at) + scale * turned[:, :2]
    facing = (head.OUTWARD @ head.turned(yaw, pitch, 0)[0].T)[:, 2]
    k[:5, 2] = np.where(facing > 0, 0.95, 0.05)
    x, y = at
    wide = 180 * scale * max(abs(np.cos(np.radians(yaw))), 0.3)
    k[5], k[6] = (x + wide, y + 230 * scale, 0.9), (x - wide, y + 230 * scale, 0.9)
    k[7], k[8] = (x + wide + 60, y + 480 * scale, 0.9), (x - wide - 60, y + 480 * scale, 0.9)
    k[9], k[10] = (x + wide + 60, y + 700 * scale, 0.9), (x - wide - 60, y + 700 * scale, 0.9)
    k[11], k[12] = (x + 0.8 * wide, y + 720 * scale, 0.6), (x - 0.8 * wide, y + 720 * scale, 0.6)
    return k


def hand_on(place, spread=6.0):
    """21 points of a hand whose fingertips are at a place and whose palm is below it."""
    points = np.array([(place[0] + 4 * (i % 5 - 2), place[1] + 60.0) for i in range(21)], np.float32)
    for n, i in enumerate((4, 8, 12, 16, 20)):
        points[i] = (place[0] + spread * (n - 2) / 2, place[1])
    return points


def part_under(k, name, exact=True, side=0, **more):
    found = head.read(k)
    place = head.by_name(found)[name].at
    tips = bp.fingertips(hand_on(place), None, None, 1.0)
    return bp.touched(k, side, tips, bp.zones(k, found), exact, **more)


class HeadTests(unittest.TestCase):
    def test_angles_are_found_again(self):
        for yaw in (-75, -45, 0, 45, 75):
            for pitch in (0, 30) if yaw else (0, 15):       # nodding hardly shows from the front
                found = head.read(person(yaw, pitch))
                self.assertAlmostEqual(found.yaw, yaw, delta=22, msg=(yaw, pitch))
                self.assertAlmostEqual(found.pitch, pitch, delta=16, msg=(yaw, pitch))

    def test_size_is_found_again(self):
        for scale in (0.4, 0.8, 1.5):
            self.assertAlmostEqual(head.read(person(60, scale=scale)).scale, scale, delta=0.2 * scale)

    def test_level_head_from_the_side_does_not_look_down(self):
        self.assertLess(head.read(person(85, 5)).pitch, 20)

    def test_bowed_head_does(self):
        self.assertGreater(head.read(person(60, 50)).pitch, 32)

    def test_mouth_is_between_nose_and_chin(self):
        parts = head.by_name(head.read(person(70)))
        self.assertLess(parts["nose"].at[1], parts["mouth"].at[1])
        self.assertLess(parts["mouth"].at[1], parts["chin"].at[1])

    def test_back_of_the_head_is_opposite_the_nose(self):
        right = head.by_name(head.read(person(80)))
        left = head.by_name(head.read(person(-80)))
        self.assertLess(right["back of the head"].at[0], right["nose"].at[0])
        self.assertGreater(left["back of the head"].at[0], left["nose"].at[0])

    def test_too_few_points(self):
        k = person()
        k[2:5, 2] = 0.1
        self.assertIsNone(head.read(k))

    def test_points_that_are_no_head(self):
        k = person()
        k[:5, :2] = [(0, 0), (900, 0), (20, 700), (500, 30), (100, 400)]
        k[:5, 2] = 0.9
        self.assertIsNone(head.read(k))

    def test_all_points_in_one_place(self):
        k = person()
        k[:5, :2] = 100
        self.assertIsNone(head.read(k))


class TouchedPartTests(unittest.TestCase):
    def test_parts_of_the_face_from_the_side(self):
        for name in ("mouth", "chin", "nose", "forehead", "ear", "cheek"):
            self.assertEqual(part_under(person(75), name), name)

    def test_top_and_back_of_the_head(self):
        self.assertEqual(part_under(person(75), "top of the head"), "top of the head")
        self.assertEqual(part_under(person(85), "back of the head"), "back of the head")

    def test_guessed_fingers_only_say_face(self):
        self.assertEqual(part_under(person(75), "nose", exact=False), "face")

    def test_headphones_come_before_the_ear(self):
        k = person(75)
        x, y = head.by_name(head.read(k))["ear"].at
        box = (x - 40, y - 40, x + 40, y + 40)
        self.assertEqual(part_under(k, "ear", headphones=[box]), "headphones")

    def test_hand_beside_the_head_touches_nothing(self):
        k = person(75)
        found = head.read(k)
        tips = bp.fingertips(hand_on((k[0, 0] + 200, k[0, 1])), None, None, 1.0)
        self.assertIsNone(bp.touched(k, 0, tips, bp.zones(k, found), True))

    def test_back_of_the_head_is_hidden_from_the_front(self):
        names = [z.name for z in bp.zones(person(0), head.read(person(0)))]
        self.assertNotIn("back of the head", names)

    def test_other_arm(self):
        k = person(0)
        k[7, :2], k[9, :2] = (700, 600), (500, 620)
        middle = (k[7, :2] + k[9, :2]) / 2
        tips = bp.fingertips(hand_on(middle, 2), None, None, 1.0)
        zones = [z for z in bp.zones(k, head.read(k)) if z.name == "forearm"]
        self.assertEqual(bp.touched(k, 1, tips, zones, True), "forearm")
        self.assertIsNone(bp.touched(k, 0, tips, [z for z in zones if z.arm == 0], True))

    def test_guessed_fingers_never_touch_an_arm(self):
        k = person(0)
        zones = [bp.Zone("elbow", k[7, :2], k[7, :2], 50, 0)]
        tips = [(k[7, :2], 1.0)] * 3
        self.assertIsNone(bp.touched(k, 1, tips, zones, False))

    def test_hanging_arms_touch_nothing(self):
        self.assertTrue(bp.hangs(np.array([0., 0]), np.array([5., 100]), np.array([8., 200])))
        self.assertFalse(bp.hangs(np.array([0., 0]), np.array([5., 100]), np.array([100., 110])))

    def test_hidden_hand_behind_a_raised_elbow(self):
        k = person(0)
        k[7], k[9] = (k[5, 0] + 60, k[0, 1] - 40, 0.9), (0, 0, 0.05)
        self.assertEqual(bp.behind_head(k, 0), "back of the head")
        self.assertIsNone(bp.behind_head(k, 1))

    def test_unsure_legs_are_left_out(self):
        k = person(0)
        k[13], k[14] = (650, 1000, 0.5), (550, 1000, 0.5)
        self.assertNotIn("knee", {z.name for z in bp.zones(k, None)})
        k[11:15, 2] = 0.9
        self.assertIn("knee", {z.name for z in bp.zones(k, None)})

    def test_nothing_is_known_without_a_body(self):
        self.assertEqual(bp.zones(np.zeros((17, 3)), None), [])


class ForearmTests(unittest.TestCase):
    def test_rough_elbow_still_gives_the_direction(self):
        k = person()
        k[7, 2] = 0.2
        np.testing.assert_array_equal(bp.forearm(k, 0)[1], k[7, :2])

    def test_without_an_elbow_the_arm_comes_from_below(self):
        k = person()
        k[7, 2] = 0.0
        wrist, elbow = bp.forearm(k, 0)
        self.assertGreater(elbow[1], wrist[1])

    def test_without_a_wrist_there_is_nothing(self):
        k = person()
        k[9, 2] = 0.1
        self.assertEqual(bp.forearm(k, 0), (None, None))


class OwnTouchTests(unittest.TestCase):
    def follow(self, parts, step=0.3):
        own = bp.OwnTouch()
        for i, part in enumerate(parts):
            own.update([part, None], i * step)
        return own, (len(parts) - 1) * step

    def test_hand_that_stays(self):
        own, t = self.follow(["chin"] * 4)
        self.assertEqual(own.words(t), ["chin"])
        self.assertTrue(own.on_head(t))

    def test_passing_by_does_not_count(self):
        own, t = self.follow([None, None, "chin", None])
        self.assertEqual(own.words(t), [])

    def test_slow_pictures_are_enough(self):
        own, t = self.follow([None, "mouth", "mouth"], step=1.8)
        self.assertEqual(own.words(t), ["mouth"])

    def test_it_ends(self):
        own, t = self.follow(["chin"] * 4)
        self.assertEqual(own.words(t + 2), [])

    def test_one_odd_reading_changes_nothing(self):
        own, t = self.follow(["chin", "chin", "chin", "nose", "chin"])
        self.assertEqual(own.words(t), ["chin"])

    def test_both_hands(self):
        own = bp.OwnTouch()
        for i in range(4):
            own.update(["ear", "ear"], i * 0.3)
        self.assertEqual(own.words(0.9), ["both ears"])
        self.assertEqual(own.current(0.9), {"left": "ear", "right": "ear"})

    def test_words_about_somebody(self):
        self.assertEqual(bp.of_them("own chin"), "their chin")
        self.assertEqual(bp.of_them("top of the head"), "top of their head")
        self.assertEqual(bp.of_them("back of the neck"), "back of their neck")
        self.assertEqual(bp.of_them("keyboard"), "keyboard")

    def test_arm_is_not_the_head(self):
        own, t = self.follow(["elbow"] * 4)
        self.assertFalse(own.on_head(t))


class Reader:
    """Stands in for hands.HandReader."""

    def __init__(self, read=None, found=()):
        self.answer, self.found, self.reads, self.finds = read, list(found), 0, 0

    def read(self, *_):
        self.reads += 1
        return self.answer

    def find(self, *_):
        self.finds += 1
        return self.found


class LookTests(unittest.TestCase):
    def test_lost_hand_is_looked_for_at_the_head(self):
        k = person(75)
        k[9:11, 2] = 0.05
        found = head.read(k)
        reader = Reader(found=[hand_on(head.by_name(found)["mouth"].at)])
        seen = bp.look(reader, None, k, found)
        self.assertEqual([p for p in seen.parts if p], ["mouth"])
        self.assertEqual(reader.reads, 0)

    def test_busy_hands_cost_nothing(self):
        reader = Reader()
        seen = bp.look(reader, None, person(75), head.read(person(75)), busy=(True, True))
        self.assertEqual((reader.reads, reader.finds, seen.parts), (0, 0, [None, None]))

    def test_hands_far_from_the_head_are_not_looked_for(self):
        reader = Reader()
        bp.look(reader, None, person(0), head.read(person(0)))
        self.assertEqual((reader.reads, reader.finds), (2, 0))

    def test_hand_at_the_head_is_not_at_the_computer(self):
        """A whiteboard behind somebody was once taken for a screen, and so a hand on the head for typing."""
        found = head.read(person(75))
        for part in ("mouth", "top of the head", "ear"):
            self.assertTrue(head.at_head(head.by_name(found)[part].at, found))
        chin = head.by_name(found)["chin"].at
        self.assertFalse(head.at_head((chin[0], chin[1] + 250), found))
        self.assertFalse(head.at_head(None, found))
        self.assertFalse(head.at_head(chin, None))

    def test_same_hand_is_not_counted_twice(self):
        hand = hand_on((300, 300))
        points = [hand, None]
        bp.add_found(points, [hand + 3], [(None, None)] * 2, 1.0)
        self.assertIsNone(points[1])

    def test_without_a_reader_the_arms_do(self):
        self.assertEqual(bp.look(None, None, person(0), head.read(person(0))).hands, [None, None])


class FinderTests(unittest.TestCase):
    def test_places(self):
        places = hands.finder_places()
        self.assertEqual(places.shape, (2016, 2))
        self.assertTrue(((places > 0) & (places < hands.FINDER)).all())

    def test_hands_that_are_apart(self):
        a, b = np.zeros((21, 2)), np.full((21, 2), 100.0)
        self.assertEqual(len(hands.apart([a, a + 5, b], 40)), 2)

    def test_older_installation_without_the_finder(self):
        reader = hands.HandReader.__new__(hands.HandReader)
        reader.finder = None
        self.assertEqual(reader.find(None, (0, 0), 10, 1.0), [])


if __name__ == "__main__":
    unittest.main()
