"""Tests for the slow work that runs beside the live picture."""
import os
import sys
import threading
import time
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import memory  # noqa: E402
import pipeline  # noqa: E402
from later import Later  # noqa: E402


def until(true, seconds=3.0):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.005)
    return true()


class LaterTests(unittest.TestCase):
    def setUp(self):
        self.later, self.got = Later(), []
        self.addCleanup(self.later.close)

    def finished(self, name):
        return until(lambda: self.later.jobs[name][0].done())

    def test_answer_comes_when_it_is_collected(self):
        self.later.ask("sum", lambda: 1 + 1, self.got.append)
        self.assertTrue(self.finished("sum"))
        self.assertEqual(self.got, [])
        self.later.collect()
        self.assertEqual(self.got, [2])

    def test_asking_does_not_wait(self):
        gate = threading.Event()
        started = time.monotonic()
        self.later.ask("slow", gate.wait, self.got.append)
        self.later.collect()
        self.assertLess(time.monotonic() - started, 0.5)
        gate.set()

    def test_same_work_is_not_asked_twice(self):
        gate = threading.Event()
        self.later.ask("slow", gate.wait, self.got.append)
        self.assertFalse(self.later.free("slow"))
        self.later.ask("slow", lambda: "again", self.got.append)
        gate.set()
        self.finished("slow")
        self.later.collect()
        self.assertEqual(self.got, [True])

    def test_long_work_rests_afterwards(self):
        self.later.ask("slow", lambda: time.sleep(0.2), self.got.append)
        self.finished("slow")
        self.later.collect()
        self.assertFalse(self.later.free("slow"))
        self.assertTrue(until(lambda: self.later.free("slow")))

    def test_failed_work_stops_nothing(self):
        self.later.ask("bad", lambda: 1 / 0, self.got.append)
        self.finished("bad")
        with self.assertLogs("later", "WARNING"):
            self.later.collect()
        self.assertEqual(self.got, [])
        self.assertNotIn("bad", self.later.jobs)

    def test_forgotten_answers_never_come(self):
        self.later.ask("old", lambda: "old", self.got.append)
        self.finished("old")
        self.later.forget()
        self.later.collect()
        self.assertEqual(self.got, [])

    def test_an_answer_may_forget_the_others(self):
        for name in ("one", "two"):
            self.later.ask(name, lambda: 1, lambda _: (self.got.append(1), self.later.forget()))
        self.finished("two")
        self.later.collect()
        self.assertEqual(self.got, [1])

    def test_files_are_done_at_once(self):
        Later(wait=True).ask("now", lambda: 3, self.got.append)
        self.assertEqual(self.got, [3])


class NameCheckTests(unittest.TestCase):
    def test_close_up_comes_from_the_picture_that_was_searched(self):
        """The search may be seconds old when its answer arrives; names still have to be compared."""
        p = pipeline.Pipeline.__new__(pipeline.Pipeline)
        p.later, p.people, p.known_room = Later(wait=True), {}, None
        p.objects, seen = memory.ObjectMemory(checked=True), []
        p.namer = SimpleNamespace(compare=lambda frame, box, looks: seen.append(frame) or {"cup": 1.0})
        cup = SimpleNamespace(label="cup", box=(10, 10, 60, 60), conf=0.8, also={}, outline=[], weak=False)
        for t in (0.0, 2.0):
            p.objects.update([cup], t)
        p.searched = ("the old picture", 2.0)
        p._check_name(5.0)
        self.assertEqual(seen, ["the old picture"])
        self.assertEqual(p.objects.items[0].looks, 1)


if __name__ == "__main__":
    unittest.main()
