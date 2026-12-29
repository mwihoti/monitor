"""Tests for the measurements in the maths view. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import geometry  # noqa: E402
import memory  # noqa: E402
from detector import Detection  # noqa: E402

SIZE = (1000, 500)
FLAT = [[100, 100], [300, 100], [300, 150], [100, 150]]
UPRIGHT = [[100, 100], [150, 100], [150, 300], [100, 300]]


