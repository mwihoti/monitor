"""Work out what the hands touch, and what kind of work that is.

The camera sees no depth, so "touching" means that a hand is over a thing in the picture and
moving there for a moment. A hand passing in front of a cup is too short to count.
"""
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

HOLD_SECONDS = 1.5          # things are counted over this long
MIN_SHARE = 0.4             # and have to be under a hand in this share of the frames
