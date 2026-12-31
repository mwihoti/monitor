"""Tests for the slow work that runs beside the live picture."""
import os
import sys
import threading
import time
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import memory  # noqa: E402
import pipeline  # noqa: E402
from later import Later  # noqa: E402


