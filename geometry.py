"""Measurements on the outlines of things and on bodies, for the maths view.

Everything is measured in the picture: lengths in pixels, areas as a share of the picture. The
camera can't tell metres.
"""
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

DETAIL = 0.006          # an outline may differ this much from the original, as a share of its length
MOST_CORNERS = 60       # outlines are simplified further until they have at most this many
SEEN = 0.4              # certainty a body point needs

# The joint in the middle, between its two neighbours (numbers of the pose model's points).
