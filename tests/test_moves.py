"""Tests for recognising actions by their movement."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import ingest  # noqa: E402
import later  # noqa: E402
import memory  # noqa: E402
import moves  # noqa: E402
import pipeline  # noqa: E402
from behaviour import State  # noqa: E402
from moves import DANCING, ENERGETIC, EXERCISING, Look  # noqa: E402


def clip(seconds=3.0, fps=10, moving=True):
    """A bright square that moves from side to side."""
    out = []
    for i in range(int(seconds * fps) + 1):
        picture = np.zeros((180, 320, 3), np.uint8)
        x = 100 + (40 * (i % 2) if moving else 0)
        picture[40:160, x:x + 60] = 200
        out.append((i / fps, picture))
    return out


def shares(**parts):
    """What the model says, with these shares for one action of each name."""
    out = np.zeros(400, np.float32)
    for name, share in parts.items():
        which = {"dance": moves.BELIEVED[DANCING], "squat": moves.BELIEVED[EXERCISING], "lively": moves.LIVELY}[name]
        out[which[0]] = share
    return out


class PickTests(unittest.TestCase):
    def test_number_of_pictures(self):
        self.assertEqual(len(moves.pick(clip())), moves.PICTURES)

    def test_the_newest_is_last(self):
        pictures = clip()
        self.assertIs(moves.pick(pictures)[-1], pictures[-1][1])

    def test_too_short(self):
        self.assertEqual(moves.pick(clip(seconds=1.0)), [])

    def test_too_few_pictures_to_see_a_dance(self):
        self.assertEqual(moves.pick(clip(fps=2)), [])

    def test_nothing(self):
        self.assertEqual(moves.pick([]), [])


class CutOutTests(unittest.TestCase):
    def test_size(self):
        self.assertEqual(moves.cut_out(clip()[0][1], (0.2, 0.1, 0.5, 1.0)).shape, (moves.SIZE, moves.SIZE, 3))

    def test_the_person_is_in_the_middle(self):
        out = moves.cut_out(clip()[0][1], (100 / 320, 40 / 180, 160 / 320, 160 / 180))
        self.assertGreater(out[moves.SIZE // 2, moves.SIZE // 2, 0], 150)

    def test_outside_the_picture_is_grey(self):
        out = moves.cut_out(clip()[0][1], (0.0, 0.0, 0.1, 1.0))
        self.assertEqual(tuple(out[moves.SIZE // 2, 2]), moves.GREY)

    def test_box_around_all_places(self):
        self.assertEqual(moves.around([(0, 0, 320, 360), (640, 180, 1280, 720)], (1280, 720)), (0, 0, 1, 1))


class JudgeTests(unittest.TestCase):
    def test_dancing(self):
        self.assertEqual(moves.judge(shares(dance=0.7)).name, DANCING)

    def test_kinds_of_dance_add_up(self):
        seen = np.zeros(400, np.float32)
        seen[list(moves.BELIEVED[DANCING][:4])] = 0.2
        self.assertEqual(moves.judge(seen).name, DANCING)

    def test_exercise(self):
        self.assertEqual(moves.judge(shares(squat=0.8)).name, EXERCISING)

    def test_lively(self):
        self.assertEqual(moves.judge(shares(lively=0.9)).name, ENERGETIC)

    def test_half_a_dance_is_lively(self):
        self.assertEqual(moves.judge(shares(lively=0.3, dance=0.3)).name, ENERGETIC)

    def test_not_sure(self):
        self.assertIsNone(moves.judge(shares(dance=0.3)).name)

    def test_an_action_that_is_not_believed(self):
        seen = np.zeros(400, np.float32)
        seen[290] = 1.0     # a hairdresser, say
        self.assertIsNone(moves.judge(seen).name)

    def test_no_action_counts_twice(self):
        numbers = [n for which in moves.BELIEVED.values() for n in which] + list(moves.LIVELY)
        self.assertEqual(len(numbers), len(set(numbers)))
        self.assertTrue(all(0 <= n < 400 for n in numbers))


class CheckTests(unittest.TestCase):
    def setUp(self):
        self.check = moves.MoveCheck.__new__(moves.MoveCheck)
        self.asked = []

        def model(x):
            self.asked.append(x)
            return [shares(dance=0.9)[None]]
        self.check.model = model

    def test_look(self):
        self.assertEqual(self.check.look(clip(), (0.2, 0, 0.8, 1)).name, DANCING)
        self.assertEqual(self.asked[0].shape, (1, 3, moves.PICTURES, moves.SIZE, moves.SIZE))

    def test_still_people_cost_nothing(self):
        self.assertIsNone(self.check.look(clip(moving=False), (0.2, 0, 0.8, 1)).name)
        self.assertEqual(self.asked, [])

    def test_clip_that_cannot_tell(self):
        self.assertIsNone(self.check.look([], (0, 0, 1, 1)))


class MemoryTests(unittest.TestCase):
    def after(self, *names, every=2.0):
        kept = moves.MoveMemory()
        for i, name in enumerate(names):
            kept.add(Look(name, 0.9), i * every)
        return kept, (len(names) - 1) * every

    def test_two_looks_are_not_enough(self):
        kept, t = self.after(DANCING, DANCING)
        self.assertIsNone(kept.doing(t))

    def test_three_are(self):
        kept, t = self.after(DANCING, DANCING, DANCING)
        self.assertEqual(kept.doing(t), DANCING)

    def test_with_one_miss(self):
        kept, t = self.after(DANCING, None, DANCING, DANCING)
        self.assertEqual(kept.doing(t), DANCING)

    def test_it_ends(self):
        kept, t = self.after(DANCING, DANCING, DANCING)
        self.assertIsNone(kept.doing(t + moves.KEEP + 0.1))

    def test_far_apart(self):
        kept, t = self.after(DANCING, DANCING, DANCING, every=7.0)
        self.assertIsNone(kept.doing(t))

    def test_dancing_and_lively_together(self):
        kept, t = self.after(DANCING, ENERGETIC, DANCING)
        self.assertEqual(kept.doing(t), ENERGETIC)

    def test_different_actions_do_not_add_up(self):
        kept, t = self.after(DANCING, EXERCISING, "playing the guitar")
        self.assertIsNone(kept.doing(t))

    def test_places_are_kept_for_one_clip(self):
        kept = moves.MoveMemory()
        for t in range(10):
            kept.at((t, 0, 1, 1), t)
        self.assertEqual([b[0] for _, b in kept.boxes], [7, 8, 9])


class ActivityTests(unittest.TestCase):
    def test_a_dancer_walks_and_lifts_legs_too(self):
        state = State(posture="standing", moving="walking")
        self.assertEqual(doing.name(state, [], None, leg="lifting a leg", move=DANCING), DANCING)

    def test_three_looks_need_no_vote(self):
        what = doing.Doing()
        for t in range(6):
            what.update(doing.WALKING, float(t))
        self.assertEqual(what.update(DANCING, 6.0, certain=True), DANCING)
        self.assertEqual(what.since, 6.0)

    def test_all_are_clear_actions(self):
        self.assertTrue({DANCING, EXERCISING, ENERGETIC} <= doing.CLEAR)


class CameraTests(unittest.TestCase):
    def test_clip_is_thinned_and_short(self):
        camera = ingest.Camera.__new__(ingest.Camera)
        camera._clip, camera._cond = ingest.deque(), ingest.threading.Condition()
        for i in range(200):
            camera._keep(i / 20, i)
        times = [t for t, _ in camera.clip()]
        self.assertLessEqual(times[-1] - times[0], ingest.CLIP_SECONDS)
        self.assertGreaterEqual(min(np.diff(times)), ingest.CLIP_STEP)
        self.assertGreater(len(times), 20)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        p, s = pipeline.Pipeline.__new__(pipeline.Pipeline), memory.Subject(1, (300, 0, 700, 700), 0.0, 0.0)
        p.watching, p.due, p.people, p.clip = later.Later(wait=True), {}, {1: s}, list
        p.moves = types.SimpleNamespace(look=lambda pictures, box: Look(DANCING, 0.9))
        p._confirmed = lambda now: [s]
        self.p, self.s, self.frame = p, s, np.zeros((720, 1280, 3), np.uint8)

    def dance(self, seconds):
        for t in np.arange(0, seconds, 0.5):
            self.s.last_seen = t
            self.p._check_moves(self.frame, t)
        self.s.update_activity(t)
        return t

    def test_dancing_reaches_the_screen(self):
        t = self.dance(8)
        self.assertEqual(self.s.activity.name, DANCING)
        self.assertEqual(self.s.doing(t), DANCING)

    def test_looks_are_spaced(self):
        self.dance(8)
        self.assertEqual(len(self.s.moves.looks), 6)

    def test_without_the_model(self):
        self.p.moves = None
        self.dance(8)
        self.assertNotEqual(self.s.activity.name, DANCING)

    def test_somebody_who_left_meanwhile(self):
        self.p._know_move(9, Look(DANCING, 0.9), 1.0)


if __name__ == "__main__":
    unittest.main()
