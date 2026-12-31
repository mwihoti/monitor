"""Where the parts of a head are, worked out from the five points the body tracker gives.

The tracker knows the nose, the eyes and the ears. A simple head of average size is turned until its
nose, eyes and ears lie where the tracker saw them. The mouth, the chin, the forehead and the back of the
head are then where that model has them. This also works from the side, where a face can't be read.

It tells which way the head is turned as well. The nose is always a bit below the ears, so comparing
just those two makes everybody look down.
"""
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

SEEN = 0.4                  # points below this confidence are not used
FEWEST = 3                  # points needed
SURE_SEEN = 0.6             # a point this certain should be on the side that faces the camera
HEAD_REACH = 170.0          # mm from the middle of the head: a hand this close is at the head
MISFIT = 8.0                # usual error of a point, in millimetres
WORST = 4.5                 # average error in MISFITs above which there is no head

# Millimetres from the middle between the ears: to the person's left, down, and forward.
POINTS = np.array([(0, 20, 105), (32, -25, 78), (-32, -25, 78), (75, 0, 0), (-75, 0, 0)], np.float32)
OUTWARD = np.array([(0, 0, 1), (0, 0, 1), (0, 0, 1), (1, 0, 0), (-1, 0, 0)], np.float32)

# Name: (where it is, how large it is). Those on both sides are listed for the left side.
