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

