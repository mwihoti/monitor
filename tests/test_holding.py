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
