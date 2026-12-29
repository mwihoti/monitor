"""Tests for how things get their names. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import memory  # noqa: E402
import naming  # noqa: E402
import vocabulary  # noqa: E402
from detector import Detection, drop_duplicates  # noqa: E402

BOX = (100, 100, 160, 220)
SPREAD = {name: 0.01 for name in set(vocabulary.PROMPTS.values())}


def fits(**strong):
    return {**SPREAD, **strong}


