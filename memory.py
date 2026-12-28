"""Steady lists of what is in the room, built from flickering per-frame detections.

An object is announced after it has been seen a few times and removed only after it has been
missing for a while. Its name is a running vote, so a box that is "papers" nine times and
"laptop" once stays "papers".
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CONFIRM_HITS = 3        # sightings before an object is announced
FORGET_SECONDS = 20.0   # missing this long before it is reported as gone
MATCH_IOU = 0.45

STILL_SECONDS = 300.0   # a "person" with no movement this long is no longer verified
PIXEL_CHANGE = 14       # brightness change that counts as movement (0-255, after blurring)
AREA_CHANGE = 0.012     # share of the box that has to move


