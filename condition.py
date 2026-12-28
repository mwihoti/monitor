"""Judge whether a room looks organized or messy, and clean or dirty.

CLIP compares the picture with descriptions of tidy and messy, clean and dirty rooms. The whole
picture and six overlapping close-ups are scored and averaged, because clutter on a worktop is
easily lost in a view of the whole room.

The limits come from 29 labelled photos of rooms. Order separated well: 12 of 14 messy rooms scored
above every tidy one. Cleanliness overlapped, so anything but a strong score is "not clear".
"""
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

CHECK_SECONDS = 120.0       # start a new check this often
CHECKS = 3                  # checks averaged
