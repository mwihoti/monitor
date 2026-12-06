"""Rule-based activity recognition from body keypoints.

Labels: standing, sitting, lying, unknown. A fall is reported when a person goes from
upright to lying within `fall_seconds`.

COCO keypoints used: 5/6 shoulders, 11/12 hips, 13/14 knees.
Coordinates are image pixels, with y growing downward.

The thresholds are plain module constants, so they can be tuned on real footage.
"""
import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

import scene

L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14

MIN_CONF = 0.3          # keypoints below this confidence are ignored
STANDING = "standing"
SITTING = "sitting"
LYING = "lying"
UNKNOWN = "unknown"

UPRIGHT_ANGLE = 35.0    # torso within this many degrees of vertical counts as upright
LYING_ANGLE = 60.0      # torso beyond this many degrees from vertical counts as lying
SIT_RATIO = 0.4         # knee-to-hip vertical gap below this share of torso length => sitting


def _mid(kps: np.ndarray, ids) -> Optional[np.ndarray]:
    """Average position of the given keypoints, using only the confident ones."""
    pts = [kps[i, :2] for i in ids if kps[i, 2] >= MIN_CONF]
    if not pts:
        return None
    return np.mean(pts, axis=0)


def torso_angle(kps: np.ndarray) -> Optional[float]:
    """Angle in degrees between the shoulder-to-hip line and vertical, or None if unseen."""
    shoulder = _mid(kps, [L_SHOULDER, R_SHOULDER])
    hip = _mid(kps, [L_HIP, R_HIP])
    if shoulder is None or hip is None:
        return None
    dx = abs(hip[0] - shoulder[0])
    dy = abs(hip[1] - shoulder[1])
    return math.degrees(math.atan2(dx, dy + 1e-9))


def classify(kps: np.ndarray) -> str:
    """Classify one pose from its keypoints. Returns one of the label constants above."""
    angle = torso_angle(kps)
    if angle is None:
        return UNKNOWN
    if angle >= LYING_ANGLE:
        return LYING
    if angle > UPRIGHT_ANGLE:
        return UNKNOWN          # leaning or bending: not clear enough to label
    knee = _mid(kps, [L_KNEE, R_KNEE])
    shoulder = _mid(kps, [L_SHOULDER, R_SHOULDER])
    hip = _mid(kps, [L_HIP, R_HIP])
    if knee is None:
        return UNKNOWN          # upright torso but legs hidden: could be seated behind furniture
    torso_len = float(np.linalg.norm(hip - shoulder)) or 1.0
    gap = knee[1] - hip[1]      # knees far below the hips => standing; level => seated
    return SITTING if gap < SIT_RATIO * torso_len else STANDING


@dataclass
class Update:
    activity: str   # smoothed label
    fall: bool      # True only on the frame a fall is detected


class ActivityTracker:
    """Keeps per-person history so labels are stable and falls can be detected."""

    def __init__(self, window: int = 5, fall_seconds: float = 2.0):
        self.window = window
        self.fall_seconds = fall_seconds
        self.raw: Dict[int, deque] = {}
        self.last_upright: Dict[int, float] = {}
        self.last_fall: Dict[int, float] = {}
        self.smoothed: Dict[int, str] = {}

    def update(self, track_id: int, t: float, kps: np.ndarray) -> Update:
        label = classify(kps)
        history = self.raw.setdefault(track_id, deque(maxlen=self.window))
        history.append(label)
        state = scene.smooth(list(history))
        self.smoothed[track_id] = state

        if label in (STANDING, SITTING):
            self.last_upright[track_id] = t

        fall = False
        if state == LYING and track_id in self.last_upright:
            recent = t - self.last_upright[track_id] <= self.fall_seconds
            cooled = t - self.last_fall.get(track_id, -math.inf) > self.fall_seconds * 5
            if recent and cooled:
                fall = True
                self.last_fall[track_id] = t
        return Update(activity=state, fall=fall)
