"""Read hand signs from the fingers.

The body tracker only has one point per wrist, so signs need their own model. This uses the
networks inside Google's MediaPipe Gesture Recognizer, run with OpenVINO: one places 21 points
on a hand, and two small ones turn those points into a sign. MediaPipe's own hand finder is not
needed, because the body tracker already says where the wrists and elbows are.
"""
import math
import pathlib
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from face import brightening, cut

MODELS = pathlib.Path(__file__).with_name("models") / "hand"

MIN_PRESENCE = 0.6          # the point network's own check that it is looking at a hand
MIN_SIGN = 0.55             # signs less certain than this are not reported
HAND_LENGTH = 1.0           # wrist to fingertips, in head sizes
# Where to look first: (how far past the wrist, how wide), in hand lengths. Wrist positions are
# often a little off, so the best of a few tries is taken.
LOOKS = ((0.5, 2.2), (0.8, 2.0), (0.3, 1.6))
SIGN_SECONDS = 1.6          # a sign has to be seen MIN_SEEN times within this
