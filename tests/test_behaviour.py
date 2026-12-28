"""Tests for movement, attention, gestures and expressions, using made-up body positions."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import behaviour as b  # noqa: E402
import face  # noqa: E402
import hands  # noqa: E402

CHAIR = SimpleNamespace(label="chair", box=(300, 300, 480, 720))
SCREEN = SimpleNamespace(label="screen", box=(860, 260, 1120, 710))
MICROPHONE = SimpleNamespace(label="microphone", box=(640, 300, 720, 420))
PAPERS = SimpleNamespace(label="papers", box=(520, 600, 760, 710))
PHONE = SimpleNamespace(label="phone", box=(560, 560, 600, 620))
DESK = [CHAIR, SCREEN, MICROPHONE, PAPERS]


def person(x=500.0, nose=(90, -130), ear=(10, -135), wrists=((60, 170), (120, 170)),
           elbows=((-60, 150), (70, 150))):
    """Someone seen from the side, shoulders at (x, 460), facing right. All parts are relative
    to the shoulders."""
    k = np.zeros((17, 3))

    def put(i, at):
        k[i] = (x + at[0], 460 + at[1], 0.9)

    put(0, nose)
    put(4, ear)
    put(5, (-70, 0))
    put(6, (70, 0))
    for i, at in zip((7, 8), elbows):
        put(i, at)
    for i, at in zip((9, 10), wrists):
        put(i, at)
    return k


def play(pose_at, seconds=6.0, objects=DESK, fps=4):
    """Run a person through time. `pose_at` gives the keypoints at each moment."""
    who = b.Behaviour()
    for i in range(int(seconds * fps)):
        t = i / fps
        k = pose_at(t)
        who.update(k, (k[5, 0] - 60, 300, k[6, 0] + 100, 715), objects, t)
    return who.state


class MovingTests(unittest.TestCase):
    def test_walking(self):
        state = play(lambda t: person(x=200 + 160 * t), 4)
        self.assertEqual(state.moving, "walking")
        self.assertTrue(state.text().startswith("walking"))

    def test_walking_says_nothing_about_the_desk(self):
        self.assertNotIn("screen", play(lambda t: person(x=200 + 160 * t), 4).text())

    def test_sitting_still_is_not_moving(self):
        self.assertIsNone(play(lambda t: person()).moving)

    def test_keypoint_jitter_is_not_moving(self):
        rng = np.random.default_rng(1)

        def shaky(t):
            k = person()
            k[:, :2] += rng.normal(0, 5, (17, 2))
            return k

        state = play(shaky)
        self.assertIsNone(state.moving)
        self.assertEqual(state.hands, [])

    def test_leaning_is_shifting_position(self):
        self.assertEqual(play(lambda t: person(x=500 + 50 * t), 3).moving, "shifting position")

    def test_standing_up(self):
        def rise(t):
            k = person()
            k[:, 1] -= 0 if t < 8 else 200
            return k

        self.assertEqual(play(rise, 7).posture, "sitting")
        self.assertEqual(play(rise, 14).posture, "standing")


class PostureTests(unittest.TestCase):
    """Shoulders are at y=460; the chair back in CHAIR starts at y=300."""

    @staticmethod
    def with_hips(at, **kw):
        k = person(**kw)
        k[11] = k[12] = (*at, 0.9)
        return k

    def test_shoulders_below_the_chair_back_is_sitting(self):
        self.assertEqual(play(lambda t: person()).posture, "sitting")

    def test_shoulders_above_the_chair_back_is_standing(self):
        low_chair = SimpleNamespace(label="chair", box=(300, 520, 480, 720))
        self.assertEqual(play(lambda t: person(), objects=[low_chair]).posture, "standing")

    def test_leaning_on_the_table_is_not_lying(self):
        state = play(lambda t: self.with_hips((200, 640)))
        self.assertEqual(state.posture, b.LEANING)

    def test_flat_is_lying(self):
        self.assertEqual(play(lambda t: self.with_hips((150, 480)), objects=[]).posture, "lying")


class AttentionTests(unittest.TestCase):
    def test_focused_on_the_screen(self):
        self.assertEqual(play(lambda t: person()).attention, "focused on the screen")

    def test_a_microphone_does_not_mean_talking(self):
        self.assertNotIn("talk", play(lambda t: person(), objects=[MICROPHONE]).text())

    def test_no_screen_ahead(self):
        self.assertEqual(play(lambda t: person(), objects=[CHAIR]).attention, "looking to the right")

    def test_looking_down(self):
        down = dict(nose=(60, -50), ear=(10, -120))
        self.assertEqual(play(lambda t: person(**down), objects=[CHAIR, SCREEN]).attention, "looking down")
        self.assertEqual(play(lambda t: person(**down)).attention, "looking down at papers")

    def test_lying_on_the_table(self):
        low = dict(nose=(110, 40), ear=(40, 30))
        self.assertEqual(play(lambda t: person(**low), 3).attention, "head down")
        self.assertEqual(play(lambda t: person(**low), 8).attention, "resting head")

    def test_looking_at_a_phone(self):
        state = play(lambda t: person(nose=(60, -50), ear=(10, -120)), objects=[CHAIR, PHONE])
        self.assertEqual(state.attention, "looking at a phone")

    def test_something_in_hand(self):
        held = dict(nose=(80, -80), ear=(10, -120), wrists=((60, 170), (150, 90)))
        self.assertEqual(play(lambda t: person(**held), objects=[CHAIR]).attention,
                         "looking at something in hand")

    def test_a_short_glance_does_not_change_it(self):
        state = play(lambda t: person(nose=(60, -50), ear=(10, -120)) if t > 5.5 else person())
        self.assertEqual(state.attention, "focused on the screen")


class HandTests(unittest.TestCase):
    def test_waving(self):
        state = play(lambda t: person(wrists=((60, 170), (150, -20 + 90 * (int(t * 2) % 2)))))
        self.assertIn("moving hands", state.hands)

    def test_hands_on_head(self):
        state = play(lambda t: person(wrists=((0, -190), (60, -200))))
        self.assertIn("hands on head", state.hands)

    def test_arm_raised(self):
        self.assertIn("arm raised", play(lambda t: person(wrists=((-80, -340), (120, 170)))).hands)

    def test_hands_up_beside_the_head(self):
        # As measured when both hands were held up at eye level and read as "hands on head".
        state = play(lambda t: person(wrists=((-130, -180), (230, -170))))
        self.assertIn("both arms raised", state.hands)
        self.assertNotIn("hands on head", state.hands)

    def test_new_arm_position_replaces_the_old_one(self):
        def lift(t):
            return person(wrists=((-130, -180), (230, -170) if t > 2 else (70, 300)))

        state = play(lift)
        self.assertIn("both arms raised", state.hands)
        self.assertNotIn("arm raised", state.hands)

    def test_hand_above_the_picture(self):
        def reach(t):
            k = person(elbows=((-80, -200), (70, 150)))
            k[9, 2] = 0.0
            return k

        self.assertIn("arm raised", play(reach).hands)

    def test_hand_movement_is_described(self):
        state = play(lambda t: person(wrists=((-130 + 110 * t, -20), (120, 170))), 3)
        self.assertEqual(len(state.motions), 1)
        self.assertIn("left hand moving in a", state.motions[0])
        self.assertIn("straight line to the right", state.motions[0])

    def test_walking_is_not_a_hand_movement(self):
        state = play(lambda t: person(x=200 + 160 * t), 4)
        self.assertEqual(state.motions, [])
        self.assertEqual(state.body(), "walking to the right")

    def test_arms_spread_wide(self):
        state = play(lambda t: person(wrists=((-260, 20), (260, 20))))
        self.assertIn("arms spread wide", state.hands)

    def test_hand_at_face(self):
        self.assertIn("hand at face", play(lambda t: person(wrists=((60, 170), (110, -70)))).hands)

    def test_reaching_out(self):
        state = play(lambda t: person(elbows=((-60, 150), (190, 10)), wrists=((60, 170), (310, 15))))
        self.assertIn("reaching out", state.hands)

    def test_gestures_end(self):
        state = play(lambda t: person(wrists=((0, -190), (60, -200))) if t < 3 else person(), 7)
        self.assertEqual(state.hands, [])


class SteadyTests(unittest.TestCase):
    def test_changes_only_after_lasting(self):
        s = b.Steady(1.0)
        got = [s.update(v, t) for t, v in enumerate(["a", "a", "b", "a", "b", "b"])]
        self.assertEqual(got, [None, "a", "a", "a", "a", "b"])


def hand(*stretched, ring=False):
    """21 points of an upright hand with the given fingers (0 index to 3 little) stretched."""
    p = np.zeros((21, 2))
    p[1:5] = [(-20, -20), (-35, -40), (-30, -55), (-10, -60)]
    for f, (base, joint, tip) in enumerate(hands.FINGERS):
        x = -30 + 20 * f
        p[base], p[joint] = (x, -100), (x, -135)
        p[tip] = (x, -190) if f in stretched else (x, -80)
    if ring:
        p[4] = p[8] = (-75, -120)
    return p


class HandSignTests(unittest.TestCase):
    def test_counting_fingers(self):
        self.assertEqual(hands.straight(hand(0, 1)), [True, True, False, False])
        self.assertEqual(hands.COUNTED[tuple(hands.straight(hand(0, 1, 2)))], "three fingers")

    def test_ok_sign(self):
        self.assertTrue(hands.is_ok_sign(hand(1, 2, 3, ring=True)))
        self.assertFalse(hands.is_ok_sign(hand(0, 1, 2, 3)))

    def test_a_sign_has_to_be_seen_twice(self):
        m = hands.SignMemory()
        m.add(hands.Hand(hand(), "thumbs up", 0.9), 0.0)
        self.assertEqual(m.current(0.0), [])
        m.add(None, 0.3)
        m.add(hands.Hand(hand(), "thumbs up", 0.9), 0.6)
        self.assertEqual(m.current(0.6), ["thumbs up"])
        self.assertEqual(m.current(5.0), [])


def reading(yaw=0.0, **measures):
    return face.Face((0, 0, 10, 10), yaw, 0.0, {**{k: 0.0 for k in face.MEASURES}, **measures})


class ExpressionTests(unittest.TestCase):
    def word(self, *readings):
        e = face.Expression()
        for i, r in enumerate(readings):
            e.add(r, i * 0.5)
        return e.word()

    def test_words(self):
        for want, measures in (("smiling", {"smile": 0.6}), ("calm", {}),
                               ("laughing", {"smile": 0.8, "jaw_open": 0.4}),
                               ("yawning", {"jaw_open": 0.8}), ("eyes closed", {"eyes_closed": 0.8})):
            with self.subTest(want):
                self.assertEqual(self.word(*[reading(**measures)] * 3), want)

    def test_an_unsteady_smile_is_still_a_smile(self):
        # Readings from a real smile on a dim, bowed face.
        self.assertEqual(self.word(*[reading(smile=v) for v in (0.43, 0.01, 0.29, 0.0, 0.33, 0.04)]), "smiling")
        self.assertEqual(self.word(*[reading(smile=v) for v in (0.01, 0.03, 0.01, 0.02, 0.0)]), "calm")

    def test_dark_faces_are_brightened(self):
        dark, light = np.full((200, 200, 3), 40, np.uint8), np.full((200, 200, 3), 200, np.uint8)
        self.assertLess(face.brightening(dark, (100, 100), 100), 0.5)
        self.assertEqual(face.brightening(light, (100, 100), 100), 1.0)

    def test_nothing_is_said_about_a_face_turned_away(self):
        self.assertIsNone(self.word(None, None, None))
        self.assertIsNone(self.word(*[reading(yaw=80, smile=0.9)] * 3))

    def test_one_reading_is_not_enough(self):
        self.assertIsNone(self.word(reading(smile=0.9)))

    def test_old_readings_are_forgotten(self):
        e = face.Expression()
        for t in (0, 0.5, 1):
            e.add(reading(smile=0.9), t)
        e.add(None, 10)
        self.assertIsNone(e.word())

    def test_talking_needs_a_moving_jaw(self):
        moving, still = face.Expression(), face.Expression()
        for i in range(8):
            moving.add(reading(jaw_open=0.3 * (i % 2)), i * 0.4)
            still.add(reading(jaw_open=0.3), i * 0.4)
        self.assertTrue(moving.talking())
        self.assertFalse(still.talking())


class HeadAngleTests(unittest.TestCase):
    def test_facing_the_camera_and_turned(self):
        points = np.zeros((478, 3))
        points[face.CHEEK_A], points[face.CHEEK_B] = (-1, 0, 0), (1, 0, 0)
        points[face.FOREHEAD], points[face.CHIN] = (0, -1, 0), (0, 1, 0)
        self.assertAlmostEqual(face.head_angles(points)[0], 0.0)
        a = np.radians(40)      # turned to the right of the picture
        points[face.CHEEK_A], points[face.CHEEK_B] = (-np.cos(a), 0, -np.sin(a)), (np.cos(a), 0, np.sin(a))
        self.assertAlmostEqual(face.head_angles(points)[0], 40.0, places=3)


if __name__ == "__main__":
    unittest.main()
