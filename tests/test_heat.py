"""Tests for the heat map. Run: python -m unittest discover tests"""
import os
import pathlib
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import heat  # noqa: E402
import retention  # noqa: E402

SIZE = (1280, 720)
LEFT = (100, 200, 400, 600)
NOON = time.mktime((2026, 5, 4, 12, 0, 0, 0, 0, -1))
DAY = 86400


class CoverTests(unittest.TestCase):
    def test_most_in_the_middle_of_the_body(self):
        part = heat.cover(LEFT, SIZE)
        row, col = np.unravel_index(part.argmax(), part.shape)
        self.assertEqual(col, 12)
        self.assertIn(row, (19, 20))        # the middle lies between these two
        self.assertAlmostEqual(float(part.max()), 1.0, delta=0.05)

