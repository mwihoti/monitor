"""Tests for recognising actions by their movement."""
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import ingest  # noqa: E402
import later  # noqa: E402
import memory  # noqa: E402
import moves  # noqa: E402
