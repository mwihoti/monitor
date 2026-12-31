"""Which part of their own body somebody touches: the chin, an ear, the other arm.

Every part is a round or long area in the picture. The head's parts come from head.py, the others from
the shoulders, elbows, hips and knees. A part is touched when fingertips are on it, not just passing by.

The camera sees no depth. A hand held in front of the face looks the same as one on it, so this says
where a hand is in the picture. When the fingers can't be made out, only "face" or "head" is said.
"""
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import head as headmod

SEEN = 0.4                      # body points below this confidence are not used
HINT = 0.12                     # but an elbow this certain still tells where the forearm comes from
HOLD_SECONDS = 2.0              # readings of this long are looked at together
FEWEST = 2                      # as many of them have to agree, however slow the pictures come
OLDEST = 6.0                    # but readings older than this never count
SHARE = 0.5                     # and this share of them
LASTED = 0.5                    # seconds from the first of them to the last
KEEP_SECONDS = 1.2              # still shown this long after the hand left
SHOULDER_WIDTH = 360.0          # millimetres, when no head is seen to measure with
FACE_FIRST = 1.15               # a tip this far from the middle of a part, in sizes, still touches it
ENOUGH = 0.8                    # weight that a part needs from the tips
ENOUGH_EXACT = 0.5              # less when the fingers themselves were seen
ENOUGH_BELOW = 1.6              # below the neck more: hands pass in front of the body all the time
LEGS_SURE = 0.7                 # legs behind a desk are guesses unless they are this certain
BEHIND = -30.0                  # parts this far behind the middle of the head are hidden by it
HANGING = 25.0                  # a straight arm this close to straight down just hangs
WRIST_SURE = 0.45               # a wrist has to be this certain before the fingers are read there
HAND_LENGTH = 190.0             # wrist to fingertips, in millimetres
NEAR_HEAD = 380.0               # a wrist this near the head may have its hand on it
AROUND_HEAD = 460.0             # hands are looked for in a square this wide around the head
HANDS = ("left", "right")

THUMB, INDEX, MIDDLE, RING, LITTLE = 4, 8, 12, 16, 20
TIPS = {THUMB: 0.7, INDEX: 1.0, MIDDLE: 1.0, RING: 0.7, LITTLE: 0.5,
        5: 0.35, 9: 0.35, 13: 0.35, 17: 0.35, 0: 0.2}      # and the palm: a head can rest in a hand

FACE = {"eye", "nose", "mouth", "cheek", "chin", "jaw", "forehead", "temple"}
HEAD = {"top of the head", "back of the head", "ear"}
NECK = {"throat", "back of the neck"}
COARSE = {**{p: "face" for p in FACE}, **{p: "head" for p in HEAD}, **{p: "neck" for p in NECK}}
UNDER_HEADPHONES = {"ear", "temple"}
ON_HEAD = FACE | HEAD | {"face", "head", "headphones"}
WHOLE = "head"                  # a hand on the head, but on none of its parts
TORSO = {"chest", "stomach", "hip", "thigh", "knee"}
ARMS = {"shoulder", "upper arm", "elbow", "forearm"}


@dataclass
class Zone:
    name: str
    a: np.ndarray               # it reaches from here
    b: np.ndarray               # to here
    size: float                 # and this far around that line
    arm: Optional[int] = None   # the arm it belongs to: a hand can't touch its own

    def off(self, point: np.ndarray) -> float:
        """Distance of a point from the middle, in sizes: below 1 is inside."""
        line = self.b - self.a
        along = float(np.clip((point - self.a) @ line / (line @ line + 1e-6), 0, 1))
        return float(np.linalg.norm(point - self.a - along * line)) / max(self.size, 1.0)


def point(k: np.ndarray, i: int, least: float = SEEN) -> Optional[np.ndarray]:
    return k[i, :2].astype(np.float32) if k[i, 2] >= least else None


def forearm(k: np.ndarray, side: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(wrist, elbow) of one arm. A hand at the face often covers the elbow or leaves the picture with
    it. Then a rough elbow does, or the arm is taken to come from below."""
    wrist = point(k, 9 + side)
    if wrist is None:
        return None, None
    elbow = point(k, 7 + side, HINT)
    return wrist, elbow if elbow is not None else wrist + np.array([0.0, 60.0], np.float32)


def middle(*points) -> Optional[np.ndarray]:
    known = [p for p in points if p is not None]
    return np.mean(known, axis=0) if known else None


def scale_of(k: np.ndarray, found: Optional[headmod.Head]) -> Optional[float]:
    """Pixels per millimetre where this person is."""
    if found is not None:
        return found.scale
    left, right = point(k, 5), point(k, 6)
    if left is None or right is None:
        return None
    wide = float(np.linalg.norm(left - right))
    down = [float(np.linalg.norm(h - s)) for s, h in ((left, point(k, 11)), (right, point(k, 12))) if h is not None]
    return max(wide / SHOULDER_WIDTH, max(down, default=0.0) / 480.0) or None


