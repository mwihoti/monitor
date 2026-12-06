"""Tests for keypoint-based activity rules, using synthetic poses. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import activities as act  # noqa: E402
