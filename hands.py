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
MIN_SEEN = 2

# Output order of the sign network, from its own label file.
SIGNS = [None, "fist", "open palm", "pointing up", "thumbs down", "thumbs up", "victory sign",
         "love-you sign"]

# When that network isn't sure: signs from which fingers are stretched (index to little finger).
COUNTED = {(True, True, False, False): "two fingers", (True, True, True, False): "three fingers",
           (True, False, False, True): "rock sign"}

WRIST, THUMB_TIP, INDEX_BASE, INDEX_TIP, MIDDLE_BASE, RING_BASE = 0, 4, 5, 8, 9, 13
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))      # base, middle joint, tip


@dataclass
class Hand:
    points: np.ndarray      # (21, 2) in the full picture
    sign: Optional[str]
    confidence: float


@dataclass
class Look:
    """What the point network saw in one square of the picture."""
    presence: float
    points: np.ndarray
    depth: np.ndarray
    world: np.ndarray
    right: np.ndarray

    def next_square(self) -> Tuple[np.ndarray, float, float]:
        """(centre, width, angle) of a square fitted to these points, fingers up."""
        p = self.points
        along = (p[INDEX_BASE] + 2 * p[MIDDLE_BASE] + p[RING_BASE]) / 4 - p[WRIST]
        angle = math.atan2(along[0], -along[1])
        c, s = math.cos(angle), math.sin(angle)
        upright = p @ np.array([[c, -s], [s, c]])
        low, high = upright.min(axis=0), upright.max(axis=0)
        width = float((high - low).max())
        middle = (low + high) / 2 - (0, 0.1 * width)
        return np.array([[c, -s], [s, c]]) @ middle, 2.0 * width, angle


def normalised(points: np.ndarray) -> np.ndarray:
    """Points relative to the wrist, scaled to size 1, as the sign network expects."""
    p = points - points[WRIST]
    return p / (max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) + 1e-5)


def straight(points: np.ndarray) -> List[bool]:
    """Which of the four fingers are stretched out: the tip is well beyond the middle joint."""
    reach = np.linalg.norm(points - points[WRIST], axis=1)
    return [bool(reach[tip] > 1.15 * reach[joint]) for _, joint, tip in FINGERS]


def is_ok_sign(points: np.ndarray) -> bool:
    """Thumb and index finger touching in a ring, the other three fingers stretched out."""
    palm = float(np.linalg.norm(points[MIDDLE_BASE] - points[WRIST])) + 1e-6
    touching = np.linalg.norm(points[THUMB_TIP] - points[INDEX_TIP]) < 0.3 * palm
    ring = np.linalg.norm(points[INDEX_TIP] - points[INDEX_BASE]) > 0.35 * palm
    return bool(touching and ring and all(straight(points)[1:]))


class HandReader:
    def __init__(self, folder: pathlib.Path = MODELS):
        import openvino as ov

        core = ov.Core()
        small = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 2}
        self.pointer, self.embedder, self.classifier = (
            core.compile_model(str(folder / f"{name}.tflite"), "CPU", small)
            for name in ("hand_landmarks_detector", "gesture_embedder", "canned_gesture_classifier"))

