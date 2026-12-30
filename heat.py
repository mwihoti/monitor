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
GLOB = "heat_*.npy"
WIDTH = 0.28                # how far a body fills its box, as a share of the box
DAYS = (1, 7)               # periods that can be asked for


def file_name(day: str, room: str) -> str:
    return f"heat_{day}_{re.sub(r'[^a-z0-9]+', '-', room.lower()).strip('-') or 'room'}.npy"


def day_of(t: float) -> str:
    return time.strftime("%Y%m%d", time.localtime(t))


def cover(box: Sequence[float], size: Sequence[int]) -> np.ndarray:
    """How much of each cell a person in this box covers, 0 to 1."""
    across, down = CELLS
    x = (np.arange(across) + 0.5) * size[0] / across
