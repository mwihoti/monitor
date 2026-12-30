"""Tests for a camera that stops sending, and for the light going off."""
import json
import os
import pathlib
import socket
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ingest  # noqa: E402
