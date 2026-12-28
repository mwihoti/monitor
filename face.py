"""Read a face: which way it points, and its expression.

Uses the three small networks inside Google's MediaPipe Face Landmarker (4 MB together), run
with OpenVINO. The first finds the face, the second places 478 points on it, and the third
turns those points into measurements such as "smile" and "jaw open", from 0 to 1.

These are measurements of the face, not of feelings: a smile is reported as a smile.
"""
import math
import pathlib
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

