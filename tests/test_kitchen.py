"""Tests for people who are partly hidden, what their hands touch, and the work they do."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import memory  # noqa: E402
import pose  # noqa: E402
import shapes  # noqa: E402
import touch  # noqa: E402
from behaviour import Behaviour, State  # noqa: E402

RNG = np.random.default_rng(2)
NOISE = [RNG.normal(0, 3, (720, 1280, 3)).astype(np.float32) for _ in range(4)]


def thing(label, *box):
    return SimpleNamespace(label=label, box=box)


TAP = thing("tap", 400, 160, 500, 260)
PLATE = thing("plate", 300, 400, 420, 440)
CUP = thing("cup", 330, 380, 370, 430)
DESK = thing("desk", 200, 300, 900, 700)
SINK_WORK = "washing or tidying up at the sink"


def room(arm=None, light=1.0, screen=None):
    """A picture of a room, with an arm reaching in from the left up to x = `arm`."""
    frame = NOISE[RNG.integers(len(NOISE))] + 150
    frame[:, ::80] = frame[::80] = 90        # tiles: the detail that a person hides
    frame[:, 1::80] = frame[1::80] = 90
    frame[:, 2::80] = frame[2::80] = 90
    frame[400:, 600:900] = 60
    if screen is not None:
        frame[:, :200] = screen
    if arm:
        frame[300:380, :arm] = 20
    return np.clip(frame * np.float32(light), 0, 255).astype(np.uint8)


class Watcher:
    def __init__(self, frames=shapes.WARM_UP + 5, screen=None):
        self.empty, self.motion = shapes.EmptyRoom(), memory.MotionMap()
        for _ in range(frames):
            self.see(room(screen=screen() if screen else None), True)

    def see(self, frame, empty=False):
        self.motion.update(frame, empty)
        return self.empty.look(frame, self.motion.active(), empty)


class ShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.watcher = Watcher()

    def test_empty_room_has_no_shapes(self):
        self.assertEqual(self.watcher.see(room()), [])

    def test_arm_is_seen_with_its_hand(self):
        self.watcher.see(room(arm=400))
        found = self.watcher.see(room(arm=520))
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0].moving)
        self.assertAlmostEqual(found[0].tip[0], 510, delta=25)
        self.assertAlmostEqual(found[0].tip[1], 340, delta=25)

    def test_a_thing_left_behind_is_not_alive(self):
        for _ in range(3):
            found = self.watcher.see(room(arm=300))
        self.assertFalse(any(s.moving for s in found))

    def test_change_of_exposure(self):
        self.watcher.see(room(light=0.85))
        self.assertEqual(self.watcher.see(room(light=0.8)), [])

    def test_nothing_before_the_room_is_known(self):
        self.assertEqual(Watcher(frames=20).see(room(arm=500)), [])

    def test_playing_screen_is_part_of_the_room(self):
        watcher = Watcher(frames=300, screen=lambda: RNG.integers(0, 255))
        found = [watcher.see(room(screen=RNG.integers(0, 255))) for _ in range(10)]
        self.assertEqual(sum(len(f) for f in found), 0)

    def test_light_from_a_screen_is_not_a_person(self):
        self.watcher.see(room())
        lit = room().astype(np.float32)
        lit[:, :700] = lit[:, :700] * (0.9, 0.95, 1.25) + 15
        self.assertEqual(self.watcher.see(np.clip(lit, 0, 255).astype(np.uint8)), [])

    def test_something_accepted_is_part_of_the_room(self):
        watcher = Watcher()
        watcher.see(room(arm=400))
        self.assertTrue(watcher.see(room(arm=520)))
        watcher.empty.accept((0, 280, 560, 400), room(arm=520))
        self.assertEqual(watcher.see(room(arm=520)), [])


class SameBodyTests(unittest.TestCase):
    def body(self, dx):
        k = np.full((17, 3), 0.9)
        k[:, 0], k[:, 1] = 300 + dx, np.linspace(100, 600, 17)
        return pose.Person(1, (200 + dx, 80, 400 + dx, 640), k)

    def test_found_twice(self):
        self.assertTrue(pose.same_body(self.body(0), self.body(10)))
        self.assertFalse(pose.same_body(self.body(0), self.body(200)))


class TouchTests(unittest.TestCase):
    def test_small_things_come_first(self):
        self.assertEqual(touch.under(np.array([350, 410]), [DESK, PLATE, CUP], 10), ["cup", "plate"])

    def test_furniture_only_when_nothing_else_is_there(self):
        self.assertEqual(touch.under(np.array([800, 600]), [DESK, PLATE], 10), ["desk"])

    def test_hand_is_beyond_the_wrist(self):
        at = touch.hand_at(np.array([100.0, 100.0]), np.array([0.0, 100.0]))
        self.assertGreater(at[0], 120)
        self.assertIsNone(touch.hand_at(None, None))

    def test_passing_by_is_not_touching(self):
        t = touch.Touch()
        for i in range(8):
            at = np.array([350.0 if i == 4 else 1000.0, 410.0])
            t.update([(at, True)], [CUP], 10, i / 4, "kitchen")
        self.assertEqual(t.current(2.0), [])

    def test_touching(self):
        t = touch.Touch()
        for i in range(6):
            t.update([(np.array([350.0, 410.0]), True)], [CUP, DESK], 10, i / 4, "kitchen")
        self.assertEqual(t.current(1.5), ["cup"])
        self.assertEqual(t.current(9.0), [])

    def test_still_hand_does_not_touch(self):
        t = touch.Touch()
        for i in range(6):
            t.update([(np.array([350.0, 410.0]), False)], [CUP], 10, i / 4, "kitchen")
        self.assertEqual(t.current(1.5), [])


class WorkTests(unittest.TestCase):
    def test_places(self):
        below_tap = np.array([430, 330])
        self.assertEqual(touch.work_at(below_tap, [], [TAP], "kitchen"), SINK_WORK)
        self.assertEqual(touch.work_at(np.array([340, 600]), ["plate"], [PLATE], "kitchen"),
                         "handling the dishes")
        self.assertIsNone(touch.work_at(np.array([340, 600]), ["cup"], [CUP], "office"))

    def test_work_goes_on_through_short_pauses(self):
        d = doing.Doing()
        for i in range(120):
            busy = SINK_WORK if i % 16 < 6 else None
            d.update(busy or "standing, looking around", i / 4, busy)
        self.assertEqual(d.name, SINK_WORK)

    def test_work_ends(self):
        d = doing.Doing()
        for i in range(160):
            busy = SINK_WORK if i < 60 else None
            d.update(busy or "standing", i / 4, busy)
        self.assertEqual(d.name, "standing")

    def test_work_while_sitting_is_something_else(self):
        self.assertNotEqual(doing.name(State("sitting"), [], None, SINK_WORK), SINK_WORK)


class HiddenTests(unittest.TestCase):
    def test_hand_of_a_hidden_person_is_described(self):
        who = Behaviour()
        for i in range(12):
            state = who.update_hidden(np.array([300.0 + 30 * i, 400.0]), (0, 300, 700, 600), True, i / 4)
        self.assertTrue(state.motions[0].startswith("hand moving in a"))
        self.assertIn("to the right", state.motions[0])

    def test_tap_is_remembered(self):
        m = memory.ObjectMemory()
        for i in range(4):
            m.update([SimpleNamespace(label="tap", box=TAP.box, conf=0.8, also={})], float(i))
        self.assertEqual(m.update([], 300.0)[1], [])
        self.assertEqual(m.update([], 700.0)[1], ["tap"])

    def test_covered_things_are_not_forgotten(self):
        for people, left in (([(250, 300, 600, 700)], []), ([], ["cup"])):
            m = memory.ObjectMemory()
            for i in range(4):
                m.update([SimpleNamespace(label="cup", box=CUP.box, conf=0.8, also={})], float(i))
            gone = []
            for t in range(4, 60):
                gone += m.update([], float(t), people)[1]
            self.assertEqual(gone, left)


if __name__ == "__main__":
    unittest.main()
