"""Tests for the names that somebody gives. Run: python -m unittest discover tests"""
import json
import os
import pathlib
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dashboard  # noqa: E402
