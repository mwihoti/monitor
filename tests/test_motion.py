"""Tests for describing hand movements, activities and the room."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import motion as m  # noqa: E402
import scene  # noqa: E402
import scenery  # noqa: E402
from behaviour import State  # noqa: E402


