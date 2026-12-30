"""Draw boxes, labels and the room banner onto frames."""
from typing import List, Optional

import cv2
import numpy as np

from detector import Detection

PALETTE = [
    (255, 99, 71), (65, 105, 225), (50, 205, 50), (255, 215, 0), (186, 85, 211),
    (0, 206, 209), (255, 140, 0), (219, 112, 147), (127, 255, 212), (240, 230, 140),
]


def color_for(label: str) -> tuple:
    """Stable colour per label, so the same object is always the same colour."""
    return PALETTE[sum(map(ord, label)) % len(PALETTE)]


def draw(frame: np.ndarray, dets: List[Detection], room: Optional[str] = None,
         room_conf: Optional[float] = None, fps: Optional[float] = None,
         alert: Optional[str] = None) -> np.ndarray:
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = d.box
        color = color_for(d.label)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        tag = d.label if getattr(d, "track_id", None) is None else f"{d.label} #{d.track_id}"
        tag = f"{tag} {d.conf:.2f}"
        (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1 - th - base - 4, 0)
        cv2.rectangle(out, (x1, top), (x1 + tw + 4, top + th + base + 4), color, -1)
        cv2.putText(out, tag, (x1 + 2, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if room:
        text = f"Room: {room}"
        if room_conf is not None:
            text += f" ({room_conf:.0%})"
        _banner(out, text, 0)
    if fps is not None:
        _banner(out, f"{fps:.1f} fps", 1)
    if alert:
        _banner(out, alert, 2, color=(0, 0, 255))
    return out


# COCO skeleton: pairs of keypoint indices to join with a line.
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16)]


def draw_person(frame: np.ndarray, box: tuple, track_id: Optional[int], activity: Optional[str],
                keypoints: Optional[np.ndarray] = None) -> None:
    """Draw one person's box, skeleton and activity label, in place."""
    x1, y1, x2, y2 = box
    color = color_for("person")
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    tag = "person" if track_id is None else f"person #{track_id}"
    if activity:
        tag += f": {activity}"
    (tw, th), base = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(y1 - th - base - 4, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 4, top + th + base + 4), color, -1)
    cv2.putText(frame, tag, (x1 + 2, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 0, 0), 1, cv2.LINE_AA)
    if keypoints is None:
        return
    for a, b in SKELETON:
        if keypoints[a, 2] >= 0.3 and keypoints[b, 2] >= 0.3:
            pa = (int(keypoints[a, 0]), int(keypoints[a, 1]))
            pb = (int(keypoints[b, 0]), int(keypoints[b, 1]))
            cv2.line(frame, pa, pb, color, 2)
    for i in range(len(keypoints)):
        if keypoints[i, 2] >= 0.3:
            cv2.circle(frame, (int(keypoints[i, 0]), int(keypoints[i, 1])), 3, color, -1)


def enlarge_person(box: tuple, keypoints: np.ndarray, by: float) -> tuple:
    """A person's box and body points, for a picture that was made `by` times larger."""
    points = np.array(keypoints, np.float32)
    points[:, :2] *= by
    return tuple(int(round(v * by)) for v in box), points


def _banner(img: np.ndarray, text: str, row: int, color: tuple = (0, 0, 0)) -> None:
    scale, thickness = 0.8, 2
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    y0 = 10 + row * (th + base + 14)
    cv2.rectangle(img, (10, y0), (10 + tw + 16, y0 + th + base + 12), color, -1)
    cv2.putText(img, text, (18, y0 + th + 6), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness, cv2.LINE_AA)
