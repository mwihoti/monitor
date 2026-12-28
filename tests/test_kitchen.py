"""Tests for people who are partly hidden, what their hands touch, and the work they do."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
