"""Tests for the live system's logic. No camera or model needed."""
import http.client
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import actions  # noqa: E402
import dashboard  # noqa: E402
import ingest  # noqa: E402
import memory  # noqa: E402
import orientation  # noqa: E402
import storage  # noqa: E402
from detector import Detection, drop_duplicates  # noqa: E402

BOX = (100, 100, 200, 200)


class ObjectMemoryTests(unittest.TestCase):
    def test_announced_once_after_several_sightings(self):
        m = memory.ObjectMemory()
        seen = [m.update([Detection("cup", 0.6, BOX)], t)[0] for t in range(5)]
        self.assertEqual(seen, [[], [], ["cup"], [], []])

    def test_flicker_is_not_reported(self):
        m = memory.ObjectMemory()
        events = [m.update([Detection("cup", 0.6, BOX)] if t % 2 else [], t) for t in range(40)]
        self.assertEqual(sum(len(a) + len(b) for a, b in events), 1)

    def test_reported_gone_after_a_while(self):
        m = memory.ObjectMemory()
        for t in range(3):
            m.update([Detection("cup", 0.6, BOX)], t)
        self.assertEqual(m.update([], 10)[1], [])
        self.assertEqual(m.update([], 40)[1], ["cup"])

