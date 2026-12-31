"""Tests for finding the parts of a head and a body, and for what a hand is on."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import bodyparts as bp  # noqa: E402
import hands  # noqa: E402
import head  # noqa: E402


