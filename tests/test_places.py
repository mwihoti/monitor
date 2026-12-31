"""Tests for hands at the computer, things on the wall, things on heads, and headphones."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import actions  # noqa: E402
import doing  # noqa: E402
import head  # noqa: E402
import memory  # noqa: E402
import touch  # noqa: E402
import wearing  # noqa: E402
from behaviour import State  # noqa: E402
from tests.test_bodyparts import person  # noqa: E402

FAR = 1000.0


def thing(label, *box):
    return SimpleNamespace(label=label, box=box)


def found(label, *box, conf=0.8):
    return SimpleNamespace(label=label, box=box, conf=conf, also={}, outline=[], weak=False)


SCREEN = thing("screen", 850, 60, 1280, 490)
BOARD = thing("whiteboard", 280, 250, 800, 640)
KEYS_AT, BOARD_AT = np.array([1100.0, 640.0]), np.array([600.0, 400.0])


