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
         room_conf: Optional[float] = None, fps: Optional[float] = None) -> np.ndarray:
    out = frame.copy()
    for d in dets:
        x1, y1, x2, y2 = d.box
        color = color_for(d.label)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        tag = d.label if d.track_id is None else f"{d.label} #{d.track_id}"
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
    return out


def _banner(img: np.ndarray, text: str, row: int) -> None:
    scale, thickness = 0.8, 2
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    y0 = 10 + row * (th + base + 14)
    cv2.rectangle(img, (10, y0), (10 + tw + 16, y0 + th + base + 12), (0, 0, 0), -1)
    cv2.putText(img, text, (18, y0 + th + 6), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness, cv2.LINE_AA)
