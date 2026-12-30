"""Tests for the sharper photos. Run: python -m unittest discover tests"""
import os
import sys
import unittest
from concurrent.futures import Future

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import annotate  # noqa: E402
