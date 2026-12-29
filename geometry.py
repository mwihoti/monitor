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
JOINTS = {
    "left elbow": (5, 7, 9), "right elbow": (6, 8, 10),
    "left shoulder": (7, 5, 11), "right shoulder": (8, 6, 12),
    "left hip": (5, 11, 13), "right hip": (6, 12, 14),
    "left knee": (11, 13, 15), "right knee": (12, 14, 16),
}


def largest_part(mask: np.ndarray) -> np.ndarray:
    """The edge of the largest piece of a mask. A thing that is partly hidden falls into several
    pieces, and joining those would give an outline that crosses itself."""
    parts, _ = cv2.findContours((mask > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not parts:
        return np.zeros((0, 2), np.float32)
    return max(parts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)


def simplify(outline: np.ndarray) -> List[List[int]]:
    """The same outline with far fewer corners. Empty when it isn't an area."""
    points = np.asarray(outline, np.float32).reshape(-1, 1, 2)
    if len(points) < 3:
        return []
    allowed = DETAIL * cv2.arcLength(points, True)
    while True:
        fewer = cv2.approxPolyDP(points, max(allowed, 0.5), True)
        if len(fewer) <= MOST_CORNERS:
            break
        allowed = max(allowed, 0.5) * 1.5
    return fewer.reshape(-1, 2).round().astype(int).tolist() if len(fewer) >= 3 else []


def tilt(outline: Sequence) -> Optional[int]:
    """Direction of the longest axis in degrees: 0 is flat, 90 is upright. None for things that
    are about as wide as they are long, because they have no direction."""
    m = cv2.moments(np.asarray(outline, np.float32).reshape(-1, 1, 2))
    if not m["m00"]:
        return None
    across, down, both = (m[k] / m["m00"] for k in ("mu20", "mu02", "mu11"))
    spread = np.hypot(2 * both, across - down)
    if spread < 0.15 * (across + down):
        return None
    # The picture's y axis points down, so the sign is turned round.
    return int(round(-np.degrees(0.5 * np.arctan2(2 * both, across - down)))) % 180


def measure(outline: Sequence, size: Tuple[int, int]) -> Optional[dict]:
    """Centre, area, length of the edge, roundness and tilt. `size` is the picture's (width, height)."""
    if len(outline) < 3:
        return None
    points = np.asarray(outline, np.float32).reshape(-1, 1, 2)
    m, around = cv2.moments(points), cv2.arcLength(points, True)
    area = abs(m["m00"])
    if area < 1 or around < 1:
        return None
    return {
        "centre": [int(round(m["m10"] / m["m00"])), int(round(m["m01"] / m["m00"]))],
        "area": round(area / (size[0] * size[1]), 4),
        "edge": int(round(around)),
        "round": round(min(4 * np.pi * area / around ** 2, 1.0), 2),    # 1 is a circle
        "tilt": tilt(outline),
    }


def angle(a: Sequence[float], middle: Sequence[float], b: Sequence[float]) -> Optional[int]:
    """The angle at `middle` between the lines to `a` and `b`, in degrees."""
    u, v = np.subtract(a, middle), np.subtract(b, middle)
    size = np.linalg.norm(u) * np.linalg.norm(v)
    if size < 1e-6:
        return None
    return int(round(np.degrees(np.arccos(np.clip(np.dot(u, v) / size, -1, 1)))))


def joints(keypoints: np.ndarray) -> List[dict]:
    """The angle in every joint that can be seen. 180 is a straight arm or leg."""
    found = []
    for name, (a, middle, b) in JOINTS.items():
        if min(keypoints[i][2] for i in (a, middle, b)) < SEEN:
            continue
        degrees = angle(keypoints[a][:2], keypoints[middle][:2], keypoints[b][:2])
        if degrees is not None:
            found.append({"name": name, "points": [a, middle, b], "degrees": degrees})
    return found
