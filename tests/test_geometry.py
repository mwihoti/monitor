"""Tests for the measurements in the maths view. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import geometry  # noqa: E402
import memory  # noqa: E402
from detector import Detection  # noqa: E402

