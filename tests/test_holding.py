"""Tests for what is in a hand, eating, and the watch on a wrist. The models are left out."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import actions  # noqa: E402
import doing  # noqa: E402
import head  # noqa: E402
import holding  # noqa: E402
import later  # noqa: E402
import memory  # noqa: E402
import pipeline  # noqa: E402
from behaviour import State  # noqa: E402
from tests.test_bodyparts import hand_on, person  # noqa: E402


