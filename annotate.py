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
