"""Room labelling with CLIP zero-shot classification, smoothed over time.

A single frame can be ambiguous (a dark IR frame, a close-up of a wall), so the
label is the majority vote over the last `window` predictions. This stops the
banner from flickering.
"""
from collections import Counter, deque
from typing import Optional, Sequence, Tuple

import numpy as np

ROOM_LABELS = [
    "a bedroom", "a living room", "a kitchen", "a bathroom", "an office",
    "a dining room", "a hallway", "a garage", "a laundry room", "a nursery",
]


def pretty(label: str) -> str:
    """'a living room' -> 'living room'."""
    for article in ("a ", "an "):
        if label.startswith(article):
            return label[len(article):]
    return label


class RoomClassifier:
