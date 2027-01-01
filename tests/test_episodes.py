"""Tests for episodes and the conclusions drawn from them."""
import os
import pathlib
import sys
import tempfile
import unittest
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import episodes  # noqa: E402
import pipeline  # noqa: E402

REST = "standing, looking around"


