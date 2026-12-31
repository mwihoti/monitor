"""Work out what the hands touch, and what kind of work that is.

The camera sees no depth, so "touching" means that a hand is over a thing in the picture and
moving there for a moment. A hand passing in front of a cup is too short to count.

What hangs on the wall is a special case: it is behind everybody who stands in the room, so their hands
are in front of it all the time. It only counts for somebody who faces the wall.
"""
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

HOLD_SECONDS = 1.5          # things are counted over this long
MIN_SHARE = 0.4             # and have to be under a hand in this share of the frames
FEWEST = 3                  # pictures needed; when they come slowly, these take longer than HOLD_SECONDS
OLDEST = 6.0                # but older ones never count
KEEP_SECONDS = 3.0          # still shown this long after the hand left
REACH = 0.35                # the hand is this much further than the wrist, in forearm lengths

# Too large, or part of the room: only named when nothing smaller is there.
LARGE = {"desk", "table", "shelf", "cabinet", "door", "window", "curtain", "whiteboard", "bed", "couch",
         "chair", "refrigerator", "lamp", "neon light", "picture", "clock", "washing machine", "mirror",
         "carpet", "bicycle"}
NOT_TOUCHED = {"person", "cat", "dog", "hat", "jacket", "headphones", "watch", "shoe", "helmet"}  # or worn

ON_THE_WALL = {"whiteboard", "picture", "lamp", "neon light", "clock", "window", "curtain", "mirror", "socket",
               "switch"}
SCREENS = {"screen", "laptop"}
KEYS = {"keyboard", "mouse", "laptop"}
KEYBOARD = "keyboard"
BESIDE, ABOVE, BELOW = 0.1, 0.3, 1.0   # where hands are that use a screen, in its widths and heights

DISHES = {"plate", "bowl", "cup", "glass", "spoon", "fork", "dish rack", "knife", "food"}
KITCHEN_WORK = [
    (DISHES, "handling the dishes"), ({"stove", "pot", "pan", "kettle"}, "busy with the pots or the stove"),
    ({"microwave", "oven"}, "using the oven or microwave"), ({"refrigerator"}, "busy at the fridge"),
]


def hand_at(wrist: Optional[np.ndarray], elbow: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """The middle of the hand, a little beyond the wrist."""
    if wrist is None:
        return None
    return wrist if elbow is None else wrist + REACH * (wrist - elbow)


def distance(point: np.ndarray, box: tuple) -> float:
    dx = max(box[0] - point[0], 0, point[0] - box[2])
    dy = max(box[1] - point[1], 0, point[1] - box[3])
    return float(np.hypot(dx, dy))


def at_computer(point: Optional[np.ndarray], objects: list, reach: float) -> bool:
    """Is a hand where the keyboard and the mouse of a computer are? They are often hidden behind
    something, but they are always below and in front of a screen."""
    if point is None:
        return False
    for o in objects:
        x1, y1, x2, y2 = o.box
        w, h = x2 - x1, y2 - y1
        if o.label in KEYS and distance(point, o.box) <= reach:
            return True
        if o.label in SCREENS and x1 - BESIDE * w <= point[0] <= x2 + BESIDE * w \
                and y2 - ABOVE * h <= point[1] <= y2 + BELOW * h:
            return True
    return False


def under(point: np.ndarray, objects: list, reach: float, at_wall: bool = True) -> List[str]:
    """Names of up to two things at a point, small ones first. Things on the wall only count for
    somebody who is `at_wall`."""
    near = [o for o in objects if o.label not in NOT_TOUCHED and distance(point, o.box) <= reach
            and (at_wall or o.label not in ON_THE_WALL)]
    small = [o for o in near if o.label not in LARGE] or near
    small.sort(key=lambda o: (o.box[2] - o.box[0]) * (o.box[3] - o.box[1]))
    return list(dict.fromkeys(o.label for o in small))[:2]


def at_sink(point: np.ndarray, objects: list) -> bool:
    """The detector finds taps more easily than sinks; a sink is below and beside its tap."""
    for o in objects:
        x1, y1, x2, y2 = o.box
        w, h = x2 - x1, y2 - y1
        if o.label == "tap" and x1 - 1.5 * w <= point[0] <= x2 + 1.5 * w and y1 <= point[1] <= y2 + 2 * h:
            return True
        if o.label == "sink" and distance(point, o.box) <= 0.2 * h:
            return True
    return False


def work_at(point: np.ndarray, things: List[str], objects: list, room: Optional[str]) -> Optional[str]:
    """What moving hands at this place are most likely busy with."""
    touched = set(things)
    if room == "kitchen" or room is None:
        if at_sink(point, objects):
            return "washing or tidying up at the sink"
        for group, words in KITCHEN_WORK:
            if touched & group:
                return words
        return "working in the kitchen" if room else None
    if "whiteboard" in touched:
        return "busy at the whiteboard"
    return "busy at the washing machine" if "washing machine" in touched else None


class Touch:
    """What one person's hands have been on lately."""

    def __init__(self):
        self.frames: deque = deque()                # (t, names under the hands)
        self.last: Dict[str, float] = {}            # name -> when last touched
        self.work: Optional[str] = None             # in this frame

    def update(self, hands: List[Tuple[np.ndarray, bool]], objects: list, reach: float, t: float,
               room: Optional[str], at_wall: bool = True) -> None:
        """`hands` holds each hand's place and whether the picture is changing there. `at_wall` tells
        whether this person faces the wall behind them."""
        names: List[str] = []
        self.work = None
        for point, moving in hands:
            if at_computer(point, objects, reach):      # typing hardly shows, so no movement is asked for
                names.append(KEYBOARD)
                continue
            if not moving:
                continue
            things = under(point, objects, reach, at_wall)
            names += things
            self.work = self.work or work_at(point, things, objects, room)
        self.frames.append((t, set(names)))
        while t - self.frames[0][0] > OLDEST or (
                len(self.frames) > FEWEST and t - self.frames[0][0] > HOLD_SECONDS):
            self.frames.popleft()
        if len(self.frames) >= FEWEST:
            for name in set(names):
                if sum(name in seen for _, seen in self.frames) >= MIN_SHARE * len(self.frames):
                    self.last[name] = t

    def current(self, t: float) -> List[str]:
        return sorted(k for k, at in self.last.items() if t - at <= KEEP_SECONDS)
