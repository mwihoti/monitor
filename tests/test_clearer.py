"""Tests for the sharper photos. Run: python -m unittest discover tests"""
import os
import sys
import unittest
from concurrent.futures import Future

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import annotate  # noqa: E402
import clearer  # noqa: E402
import pipeline  # noqa: E402

SHAPE = (180, 320, 3)


def room():
    """A grey wall with a white board and dark writing on it."""
    picture = np.full(SHAPE, 120, np.uint8)
    cv2.rectangle(picture, (40, 30), (200, 120), (220, 220, 220), -1)
