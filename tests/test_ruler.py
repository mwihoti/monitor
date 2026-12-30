"""Tests for real sizes in centimetres. Run: python -m unittest discover tests"""
import json
import os
import pathlib
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dashboard  # noqa: E402
import heat  # noqa: E402
import ruler  # noqa: E402

SIZE = (1280, 720)
FOCUS = 900.0       # pixels: something of 100 cm at 100 cm distance is this wide


def room(near=150.0, far=400.0):
    """A floor that comes nearer towards the bottom. Returns distances in cm and depth numbers as the
    model gives them: 1/distance, with a scale and a shift nobody knows."""
