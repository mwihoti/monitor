"""Where people spend their time in the room, added up per day.

The picture is divided into cells. While somebody is there, every cell counts the seconds that they
covered it: fully in the middle of the body, less towards the edges. Each room has its own map, so that moving the
camera to another room doesn't mix them up.
"""
import logging
import os
import pathlib
import re
import time
from typing import Iterable, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

CELLS = (64, 36)            # across and down
LONGEST = 1.0               # a longer pause between two pictures counts as this many seconds
SAVE_EVERY = 60.0
FOLDER = "heat"
