"""Tests for restarting a camera whose video hangs. Run: python -m unittest discover tests"""
import http.server
import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dashboard  # noqa: E402
import restart  # noqa: E402

TIME = """<s:Envelope><s:Body><tds:SystemDateAndTime><tt:UTCDateTime><tt:Time><tt:Hour>21</tt:Hour>
<tt:Minute>5</tt:Minute><tt:Second>9</tt:Second></tt:Time><tt:Date><tt:Year>2026</tt:Year>
<tt:Month>12</tt:Month><tt:Day>30</tt:Day></tt:Date></tt:UTCDateTime></s:Body></s:Envelope>"""
DONE = "<s:Envelope><s:Body><tds:SystemRebootResponse/></s:Body></s:Envelope>"


class FakeCamera:
    """Answers like the control service of a camera."""

    def __init__(self, status=200, done=DONE):
        self.asked = []
        camera = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"])).decode()
