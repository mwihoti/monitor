"""Tests for the photos of activities."""
import os
import pathlib
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import photos  # noqa: E402
import retention  # noqa: E402
import storage  # noqa: E402

PICTURE = np.zeros((72, 128, 3), np.uint8)
NOON = time.mktime((2026, 5, 4, 12, 0, 0, 0, 0, -1))
WORK = "washing or tidying up at the sink"


