"""Which part of their own body somebody touches: the chin, an ear, the other arm.

Every part is a round or long area in the picture. The head's parts come from head.py, the others from
the shoulders, elbows, hips and knees. A part is touched when fingertips are on it, not just passing by.

The camera sees no depth. A hand held in front of the face looks the same as one on it, so this says
where a hand is in the picture. When the fingers can't be made out, only "face" or "head" is said.
"""
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import head as headmod

SEEN = 0.4                      # body points below this confidence are not used
HINT = 0.12                     # but an elbow this certain still tells where the forearm comes from
HOLD_SECONDS = 2.0              # readings of this long are looked at together
FEWEST = 2                      # as many of them have to agree, however slow the pictures come
OLDEST = 6.0                    # but readings older than this never count
SHARE = 0.5                     # and this share of them
LASTED = 0.5                    # seconds from the first of them to the last
KEEP_SECONDS = 1.2              # still shown this long after the hand left
