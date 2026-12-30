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
