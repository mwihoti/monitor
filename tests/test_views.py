"""Tests for the 3D, robot, X-ray and black-and-white views. Run: python -m unittest discover tests"""
import os
import pathlib
import re
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import cv2
