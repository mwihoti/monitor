"""Tests for hands at the computer, things on the wall, things on heads, and headphones."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import actions  # noqa: E402
import doing  # noqa: E402
import head  # noqa: E402
import memory  # noqa: E402
import touch  # noqa: E402
import wearing  # noqa: E402
from behaviour import State  # noqa: E402
from tests.test_bodyparts import person  # noqa: E402

