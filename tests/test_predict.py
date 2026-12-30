"""Tests for looking ahead. Run: python -m unittest discover tests"""
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ingest  # noqa: E402
import predict  # noqa: E402
from tests.test_flow import scene  # noqa: E402

BOX = (100, 100, 300, 500)


def body(x, y, sure=0.9):
    k = np.zeros((17, 3), np.float32)
    k[9] = (x, y, sure)
    return k


class TraceTests(unittest.TestCase):
    """A square moves 2 small pixels per picture, at 20 pictures a second: 160 pixels per second."""

    def setUp(self):
        self.greys = [(i / 20, scene(100 + 2 * i)) for i in range(8)]
        self.at = ((114 + 30) * 4, 90 * 4)

    def test_hand_is_followed_back(self):
        trail = predict.trace(self.greys, self.at, 4)
        self.assertEqual(len(trail), 8)
        self.assertAlmostEqual(trail[-1][1], self.at[0] - 7 * 8, delta=5)
        self.assertAlmostEqual(trail[-1][2], self.at[1], delta=4)

    def test_speed_from_the_trail(self):
        vx, vy = predict.speed_of(predict.trace(self.greys, self.at, 4))
        self.assertAlmostEqual(vx, 160, delta=12)
        self.assertAlmostEqual(vy, 0, delta=10)

