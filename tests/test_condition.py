"""Tests for judging whether a room is organized and clean. CLIP is replaced by a stand-in."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import condition as c  # noqa: E402
import memory  # noqa: E402


class FakeClip:
    """Two made-up directions: order and cleanliness. A picture is described by its colour."""

    def embed_text(self, prompts):
        bad = prompts in (c.ORDER[1], c.CLEAN[1])
        axis = 0 if prompts in c.ORDER else 1
        vector = np.zeros(2)
        vector[axis] = 1.0 if bad else -1.0
        return np.array([vector] * len(prompts))

    def embed_image(self, image):
        return (image[0, 0, :2].astype(float) - 100) / 100


def picture(order, clean):
    """A picture that scores about these values (2 is very bad, -2 very good)."""
    return np.full((60, 100, 3), (100 + order * 50, 100 + clean * 50, 0), np.uint8)


def judge(*frames):
    room = c.RoomCondition(FakeClip())
    for frame in frames:
        room.start(frame)
        while not room.step():
            pass
    return room


class ConditionTests(unittest.TestCase):
    def test_messy_and_dirty(self):
        self.assertEqual(judge(picture(1, 1)).words(), ("messy", "in need of cleaning"))

    def test_organized_and_clean(self):
        self.assertEqual(judge(picture(-1, -1)).words(), ("organized", "clean"))

    def test_unsure_about_cleanliness(self):
        self.assertEqual(judge(picture(-1, 0)).words(), ("organized", None))

    def test_words_follow_the_score(self):
        self.assertEqual([c.word(s, c.ORDER_WORDS) for s in (-2, 0, 1, 2)],
                         ["organized", "fairly organized", "a bit untidy", "messy"])

    def test_nothing_known_before_the_first_check(self):
        room = c.RoomCondition(FakeClip())
        self.assertEqual(room.words(), (None, None))
        self.assertFalse(room.step())

    def test_one_section_per_step(self):
        room = c.RoomCondition(FakeClip())
        room.start(picture(1, 1))
        self.assertEqual([room.step() for _ in range(7)], [False] * 6 + [True])

    def test_another_room_starts_again(self):
        room = judge(picture(1, 1))
        room.reset()
        self.assertEqual(room.words(), (None, None))


class RestlessTests(unittest.TestCase):
    """A screen that plays in an empty room must not count as activity."""

    def play(self, frames, empty):
        motion, rng = memory.MotionMap(), np.random.default_rng(1)
        for i in range(frames):
            frame = np.full((360, 640, 3), 90, np.uint8)
            frame[:, :120] = rng.integers(0, 255)
            motion.update(frame, empty)
        return motion

    def test_screen_is_learned_and_a_person_still_counts(self):
        motion = self.play(60, True)
        self.assertLess(motion.level, 0.002)
        frame = np.full((360, 640, 3), 90, np.uint8)
        frame[100:300, 300:400] = 200
        self.assertGreater(motion.update(frame, True), 0.05)

    def test_nothing_is_learned_while_people_are_there(self):
        self.assertGreater(self.play(60, False).level, 0.1)


class SentenceTests(unittest.TestCase):
    def test_untidy(self):
        text = c.sentence("a bit untidy", "in need of cleaning", c.left_out({"cup": 1, "bottle": 2, "oven": 1}))
        self.assertEqual(text, "It looks a bit untidy and in need of cleaning. Left out: bottle ×2, cup.")

    def test_organized_does_not_list_things(self):
        self.assertEqual(c.sentence("organized", "clean", ["cup"]), "It looks organized and clean.")

    def test_unclear(self):
        self.assertIn("not clear", c.sentence("messy", None, []))
        self.assertEqual(c.sentence(None, None, ["cup"]), "")


if __name__ == "__main__":
    unittest.main()
