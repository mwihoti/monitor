"""Photos of what people are doing: one when an activity starts, and more while it goes on.

They are kept next to the recordings. The file name holds the time, person and activity, so the
folder can be browsed without this program.
"""
import logging
import pathlib
import re
import time
from collections import deque
from typing import List, Optional

import cv2
import numpy as np

import storage

log = logging.getLogger(__name__)

