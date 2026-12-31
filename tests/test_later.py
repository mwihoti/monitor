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

