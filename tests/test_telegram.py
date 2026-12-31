"""Tests for the Telegram messages, against a small server that plays Telegram."""
import json
import os
import pathlib
import stat
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pipeline  # noqa: E402
import telegram  # noqa: E402

TOKEN = "123:secret"
FRAME = np.zeros((36, 64, 3), np.uint8)


