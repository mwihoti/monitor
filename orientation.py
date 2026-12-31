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

    @property
    def doubtful(self) -> bool:
        """The last look says that the picture may be upside down."""
        return self.against > 0

    def check(self, frame: np.ndarray) -> bool:
        """Look at one displayed frame. Returns True when it should be turned by 180 degrees."""
        now, turned = self.score(frame), self.score(cv2.rotate(frame, cv2.ROTATE_180))
        if max(now, turned) < MIN_SCORE:
            return False
        if turned >= now * MARGIN:
            self.against += 1
            if self.against >= VOTES:
                self.against, self.settled = 0, True
                return True
        else:
            self.against = 0
            if now >= turned * MARGIN:
                self.settled = True
        return False


def load(path: pathlib.Path) -> int:
    """The rotation in use when the monitor last ran, so a restart begins the right way up."""
    try:
        return 180 if path.read_text(encoding="utf-8").strip() == "180" else 0
    except OSError:
        return 0


def save(path: pathlib.Path, degrees: int) -> None:
    path.write_text(f"{degrees}\n", encoding="utf-8")
