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

MODELS = pathlib.Path(__file__).with_name("models") / "face"

MIN_FACE_SCORE = 0.35       # below this there is no usable face in the crop
MIN_PRESENCE = 0.5          # the point network's own check that it is looking at a face
FACE_MARGIN = 1.5           # the point network wants this much room around the face
MAX_YAW = 60.0              # turned further away than this, the mouth can't be read

NOSE, CHIN, FOREHEAD, CHEEK_A, CHEEK_B = 1, 152, 10, 234, 454
EYE_A, EYE_B = 33, 263      # outer eye corners

# Which of the 478 points the expression network takes, from MediaPipe's
# face_blendshapes_graph.cc.
