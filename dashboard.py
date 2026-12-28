"""The live screen: a small web server on this computer only (http://127.0.0.1:8088).

  /             the page
  /live.mjpg    the camera picture
  /state        everything the system currently sees, pushed as it changes

It listens on the loopback address, so the camera is not exposed to the network.
"""
import json
import logging
import pathlib
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2

log = logging.getLogger(__name__)

PAGE = pathlib.Path(__file__).with_name("static") / "index.html"
VIDEO_FPS = 12
VIDEO_WIDTH = 1280
JPEG_QUALITY = 75


