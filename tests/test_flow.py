"""Tests for the movement arrows. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import flow  # noqa: E402

SIZE = (180, 320)


def textured(seed, shape=SIZE):
    """Something with enough structure to follow, like cloth or a wall with stains."""
    noise = np.random.default_rng(seed).integers(0, 255, shape).astype(np.uint8)
    return cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.5), None, 40, 215, cv2.NORM_MINMAX)


def scene(x, y=60):
    """A patterned square of 60 pixels in front of a still wall."""
    picture = textured(1)
    picture[y:y + 60, x:x + 60] = textured(2, (60, 60))
    return picture


def arrows_between(before, after, gap=0.25, **more):
    return flow.MovementArrows().update([(10.0, before), (10.0 + gap, after)], 4, **more)


def typical(arrows, x, y=60):
    """Typical speed of the arrows on the square, away from its edges, where they are less exact."""
    on_it = [a for a in arrows if x + 6 < a[0] / 4 < x + 54 and y + 6 < a[1] / 4 < y + 54]
    return np.median([a[2:] for a in on_it], axis=0)


class ArrowTests(unittest.TestCase):
    def test_thing_moving_right(self):
        across, down = typical(arrows_between(scene(100), scene(106)), 106)
