"""Steady lists of what is in the room, built from flickering per-frame detections.

An object is announced after it has been seen a few times and removed only after it has been
missing for a while. Its name is a running vote, so a box that is "papers" nine times and
"laptop" once stays "papers".
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CONFIRM_HITS = 3        # sightings before an object is announced
FORGET_SECONDS = 20.0   # missing this long before it is reported as gone
MATCH_IOU = 0.45

STILL_SECONDS = 300.0   # a "person" with no movement this long is no longer verified
PIXEL_CHANGE = 14       # brightness change that counts as movement (0-255, after blurring)
AREA_CHANGE = 0.012     # share of the box that has to move


def iou(a: tuple, b: tuple) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def inside(a: tuple, b: tuple) -> float:
    """Share of the smaller box that lies within the other one."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if w > 0 and h > 0 and smaller > 0 else 0.0


@dataclass
class Item:
    id: int
    box: tuple
    first_seen: float
    last_seen: float
    conf: float
    hits: int = 1
    votes: Dict[str, float] = field(default_factory=dict)
    announced: Optional[str] = None

    @property
    def label(self) -> str:
        return max(self.votes, key=self.votes.get)


class ObjectMemory:
    def __init__(self):
        self.items: List[Item] = []
        self._next = 1

