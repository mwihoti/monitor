"""Write H.264 recordings through ffmpeg: much smaller than mp4v, and they play in a browser.

Files are written as fragmented MP4, so a recording cut short by a power loss or an unplugged
drive still plays up to that point.
"""
import logging
import pathlib
import shutil
import subprocess
import threading
import time
from typing import Optional

import numpy as np

import storage

log = logging.getLogger(__name__)


