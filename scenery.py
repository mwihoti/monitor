"""Describe the room in words: what kind it is, what it is equipped for, and the light."""
from collections import Counter
from typing import Dict, List, Optional, Set

import numpy as np

MIN_TIMES = 2               # one sighting can be a mistake
REMEMBER_SECONDS = 600.0    # objects hidden for a moment still belong to the room
DARK, DIM, BRIGHT = 45, 85, 170     # average brightness of the picture, 0 to 255

# (any of these objects, how to say it). The first match in each line is enough.
