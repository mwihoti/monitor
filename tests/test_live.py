"""Tests for the live system's logic. No camera or model needed."""
import http.client
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import actions  # noqa: E402
import dashboard  # noqa: E402
import ingest  # noqa: E402
import memory  # noqa: E402
import orientation  # noqa: E402
import storage  # noqa: E402
from detector import Detection, drop_duplicates  # noqa: E402

