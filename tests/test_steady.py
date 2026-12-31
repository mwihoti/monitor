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

