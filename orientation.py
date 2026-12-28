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

MIN_SCORE = 1.5     # total confidence needed before a comparison means anything
MARGIN = 1.25       # the better way up has to win by this factor
VOTES = 3           # wins in a row needed to turn the picture


class UprightCheck:
    def __init__(self, score: Callable[[np.ndarray], float]):
        self.score = score
        self.against = 0        # results in a row saying the picture is upside down
        self.settled = False    # True once the picture is known to be the right way up

