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
