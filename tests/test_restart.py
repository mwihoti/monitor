"""Tests for restarting a camera whose video hangs. Run: python -m unittest discover tests"""
import http.server
import json
import os
import sys
import threading
import unittest
import urllib.error
