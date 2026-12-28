"""Work out which way up the camera picture is, and notice when that changes.

The detector recognises far more in an upright picture than in an upside-down one, so the same
frame is scored both ways. The picture is only turned after several clear results in a row, and
a view with nothing recognisable in it (a blank wall) never counts.
"""
import logging
import pathlib
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)

