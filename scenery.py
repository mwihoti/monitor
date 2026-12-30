"""Describe the room in words: what kind it is, what it is equipped for, and the light."""
from collections import Counter
from typing import Dict, List, Optional, Set

import cv2
import numpy as np

MIN_TIMES = 2               # one sighting can be a mistake
REMEMBER_SECONDS = 600.0    # objects hidden for a moment still belong to the room
DARK, DIM, BRIGHT = 45, 85, 170     # average brightness of the picture, 0 to 255

COLOURLESS = 6.0            # average saturation (0-255) of a picture taken with infrared light

# (any of these objects, how to say it). The first match in each line is enough.
EQUIPMENT = [
    ({"screen", "laptop", "keyboard"}, "a computer desk"),
    ({"whiteboard"}, "a whiteboard for planning"),
    ({"microphone"}, "a microphone for calls or recording"),
    ({"bed"}, "a bed"),
    ({"couch"}, "a couch"),
    ({"tv"}, "a television"),
    ({"stove", "oven", "microwave", "refrigerator"}, "cooking equipment"),
    ({"pot", "pan", "plate", "bowl", "dish rack", "kettle"}, "pots and dishes"),
    ({"sink", "tap"}, "a sink"),
    ({"washing machine"}, "a washing machine"),
    ({"toilet"}, "a toilet"),
    ({"shelf"}, "shelves"),
    ({"book"}, "books"),
    ({"neon light"}, "a neon light"),
    ({"plant"}, "plants"),
]


def listed(things: List[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    return things[0] if len(things) == 1 else f"{', '.join(things[:-1])} and {things[-1]}" if things else ""


def night_vision(frame: np.ndarray) -> bool:
    """True when the camera has switched to infrared because the light is off: the picture then has
    no colours, however bright it looks."""
    return float(cv2.cvtColor(frame[::8, ::8], cv2.COLOR_BGR2HSV)[:, :, 1].mean()) < COLOURLESS


def light(frame: np.ndarray) -> str:
    if night_vision(frame):
        return "dark"
    level = float(frame[::8, ::8].mean())
    return "dark" if level < DARK else "dimly lit" if level < DIM else "brightly lit" if level > BRIGHT \
        else "well lit"


def article(room: str) -> str:
    return f"{'an' if room[0] in 'aeiou' else 'a'} {room}"


class RoomView:
    """Remembers what was seen in the room lately, so the description doesn't jump around when
    somebody stands in front of things."""

    def __init__(self):
        self.seen: Dict[str, float] = {}        # object -> when last seen
        self.times: Counter = Counter()
        self.lighting: Optional[str] = None

    def update(self, counts: Dict[str, int], frame: np.ndarray, t: float) -> None:
        self.seen.update({label: t for label in counts})
        self.times.update(set(counts))
        self._keep({k for k, at in self.seen.items() if t - at <= REMEMBER_SECONDS})
        self.lighting = light(frame)

    def forget(self, counts: Dict[str, int]) -> None:
        """Keep only what is in view now, because this is a different room."""
        self._keep(set(counts))

    def _keep(self, labels: Set[str]) -> None:
        self.seen = {k: at for k, at in self.seen.items() if k in labels}
        self.times = Counter({k: n for k, n in self.times.items() if k in labels})

    def lasting(self) -> Set[str]:
        """Objects seen more than once."""
        return {k for k in self.seen if self.times[k] >= MIN_TIMES}

    def equipment(self) -> List[str]:
        return [words for labels, words in EQUIPMENT if labels & self.lasting()]

    def text(self, room: Optional[str]) -> str:
        """For example 'A well lit office with a computer desk and a whiteboard for planning'."""
        kind = " ".join(filter(None, [self.lighting, room or "room"]))
        things = self.equipment()
        text = article(kind) + (f" with {listed(things)}" if things else "")
        return text[0].upper() + text[1:]
