"""Person detection with body keypoints, using the YOLO pose model.

Each person comes back with a tracking ID, a box, and 17 COCO keypoints
(x, y, confidence). The activity rules in activities.py read these keypoints.
"""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Person:
    track_id: Optional[int]
    box: tuple              # x1, y1, x2, y2 in pixels
    keypoints: np.ndarray   # shape (17, 3): x, y, confidence


class PoseEstimator:
