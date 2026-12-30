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


