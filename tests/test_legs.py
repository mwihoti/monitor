"""Tests for lifted legs and hands on legs."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import later  # noqa: E402
import legs  # noqa: E402
import memory  # noqa: E402
import pipeline  # noqa: E402
