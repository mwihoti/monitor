"""Where everything in the picture is heading, as arrows.

Between two pictures, every small patch is looked up again nearby (dense optical flow). The picture is
divided into cells, and a cell where enough has moved gets one arrow with the typical direction and
speed. It works on anything that moves: hands, a chair that rolls, a curtain in the wind.
"""
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

CELLS = (16, 9)             # across and down
SHORTEST_GAP = 0.045        # pictures closer together than this show too little movement, in seconds
LONGEST_GAP = 1.5           # pictures further apart than this can't be compared, in seconds
CHANGE = 9                  # brightness change (0-255) that counts
LEAST = 0.6                 # smaller shifts are noise, in pixels of the small copy
