"""Tests for looking ahead. Run: python -m unittest discover tests"""
import os
import pathlib
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ingest  # noqa: E402
import predict  # noqa: E402
from tests.test_flow import scene  # noqa: E402

BOX = (100, 100, 300, 500)


