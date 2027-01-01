"""Lifted legs, and hands on legs.

The body tracker is small, so that it can follow every picture. When only a leg and an arm are in view it
hardly believes in what it sees, and a leg that swings looks like walking. Every few seconds a larger model
therefore looks at the body as well, beside the live picture, and its hips, knees and ankles are used here.

A thigh points down when somebody stands and walks. It points forward when they sit, so for somebody who
sits only a knee above the hip, or a shin stretched out, counts as lifted.
"""
from collections import Counter, deque
from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

import activities
import pose

WEIGHTS = "models/body_openvino_model"
EVERY = 3.0                 # seconds between two looks of the large model, which is slow
EVERY_BUSY = 2.0            # the same while somebody moves, or a leg may be lifted
HINT = 0.12                 # a knee or an ankle this likely is worth a look with the large model
SEEN = 0.3                  # points below this confidence are not used
LIFTED = 55.0               # degrees between the thigh and straight down, for somebody who stands
HIGH = 105.0                # the knee is above the hip; that counts for everybody
STRETCHED = 60.0            # degrees between the shin and straight down
SHORTEST = 0.35             # a thigh this much shorter than the upper body points at the camera
SAME = 0.3                  # overlap of two boxes around the same person

THIGH, SHIN, TORSO = 430.0, 420.0, 480.0    # usual lengths in millimetres
SHOULDERS = 330.0
ON_LEG, ON_JOINT = 105.0, 110.0     # a hand this close to the middle of the leg is on it, in millimetres
BEYOND = 0.35               # the hand is this much further than the wrist, in forearm lengths

GAP = 0.6                   # looks closer together than this say the same thing twice
AGREE = 2                   # looks that have to agree
LASTS = 4.0                 # seconds; within this long
KEEP = 2.5                  # still shown this long after the last one

SHOULDER, ELBOW, WRIST, HIP, KNEE, ANKLE = (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)


class Leg(NamedTuple):
    hip: np.ndarray
    knee: np.ndarray
    ankle: Optional[np.ndarray]
    thigh: float            # degrees from straight down
    shin: Optional[float]


class Look(NamedTuple):
    lifted: Optional[str]   # "lifting a leg", "stretching a leg out" or None
    touched: Optional[str]  # "leg", "knee", "foot" or None


def point(k: np.ndarray, i: int) -> Optional[np.ndarray]:
    return k[i, :2].astype(float) if k[i, 2] >= SEEN else None


def from_down(a: np.ndarray, b: np.ndarray) -> float:
    """Degrees between the line from a to b and straight down."""
    x, y = b - a
    return float(np.degrees(np.arctan2(abs(x), y)))


def scale(k: np.ndarray) -> Optional[float]:
    """Pixels per millimetre, from the longest thing that is seen: turned away, all look shorter."""
    found = [np.linalg.norm(a - b) / size for i, j, size in (
        (5, 11, TORSO), (6, 12, TORSO), (5, 6, SHOULDERS), (11, 13, THIGH), (12, 14, THIGH), (13, 15, SHIN), (14, 16, SHIN))
        if (a := point(k, i)) is not None and (b := point(k, j)) is not None]
    return float(max(found)) if found and max(found) > 0 else None


def legs(k: np.ndarray) -> List[Leg]:
    """The legs of which at least the hip and the knee are seen."""
    size, out = scale(k), []
    for side in (0, 1):
        hip, knee, ankle = point(k, HIP[side]), point(k, KNEE[side]), point(k, ANKLE[side])
        if hip is None or knee is None or np.linalg.norm(knee - hip) < SHORTEST * THIGH * size:
            continue
        out.append(Leg(hip, knee, ankle, from_down(hip, knee), None if ankle is None else from_down(knee, ankle)))
    return out


def lifted(k: np.ndarray, posture: str) -> Optional[str]:
    """What is done with a leg, if one is lifted."""
    if posture == activities.LYING:
        return None
    for leg in sorted(legs(k), key=lambda leg: -leg.thigh):
        out = leg.shin is not None and leg.shin >= STRETCHED
        if leg.thigh >= LIFTED and out:
            return "stretching a leg out"
        if leg.thigh >= HIGH or (leg.thigh >= LIFTED and posture != activities.SITTING):
            return "lifting a leg"
    return None


def off_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """(distance from the line between a and b, how far along it from 0 to 1)."""
    along = float(np.clip((p - a) @ (b - a) / (np.dot(b - a, b - a) + 1e-9), 0, 1))
    return float(np.linalg.norm(p - (a + along * (b - a)))), along


def touched(k: np.ndarray) -> Optional[str]:
    """The part of a leg that a hand is on. An arm that hangs down ends at the thigh, so next to a
    leg that points down only the knee and what is below it count."""
    size = scale(k)
    if not size:
        return None
    found = []
    for side in (0, 1):
        wrist, elbow = point(k, WRIST[side]), point(k, ELBOW[side])
        if wrist is None:
            continue
        hand = wrist if elbow is None else wrist + BEYOND * (wrist - elbow)
        for leg in legs(k):
            for joint, name in ((leg.knee, "knee"), (leg.ankle, "foot")):
                if joint is not None:
                    found.append((np.linalg.norm(hand - joint) / (ON_JOINT * size), name))
            gap, along = off_line(hand, leg.hip, leg.knee)
            if leg.thigh >= LIFTED and along > 0.15:
                found.append((gap / (ON_LEG * size) + 0.15, "leg"))
            if leg.ankle is not None:
                found.append((off_line(hand, leg.knee, leg.ankle)[0] / (ON_LEG * size) + 0.15, "leg"))
    best = min(found, default=(9.0, None), key=lambda f: f[0])
    return best[1] if best[0] <= 1.0 else None


def in_view(k: np.ndarray) -> bool:
    """Is there a chance to see a leg? At a desk there is none, and the large model can rest."""
    return bool(k is not None and k[KNEE[0]:, 2].max() >= HINT)


def overlap(a: Sequence[float], b: Sequence[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both + 1e-9)


class LegCheck:
    """The larger body model."""

    def __init__(self, weights: str = WEIGHTS):
        self.model = pose.PoseEstimator(weights)

    def look(self, frame: np.ndarray) -> list:
        """Everybody in the picture, as pose.Person without a number."""
        return self.model.find(frame)


def of(box: Sequence[float], people: Sequence[pose.Person]) -> Optional[np.ndarray]:
    """The points of the person in this box."""
    best = max(people, key=lambda p: overlap(p.box, box), default=None)
    return best.keypoints if best is not None and overlap(best.box, box) >= SAME else None


class LegMemory:
    """What the looks at one person's legs add up to."""

    def __init__(self):
        self.seen: deque = deque()          # (t, Look)
        self.last: dict = {}                # model -> time of its last look

    def add(self, k: Optional[np.ndarray], posture: str, t: float, model: str = "large") -> None:
        """Both body models are asked: the small one sees more pictures, the large one sees more in them."""
        if t - self.last.get(model, -1e9) < GAP:
            return
        self.last[model] = t
        up = lifted(k, posture) if k is not None else None
        self.seen.append((t, Look(up, touched(k) if k is not None else None)))
        while self.seen and t - self.seen[0][0] > LASTS + KEEP:
            self.seen.popleft()

    def _agreed(self, field: str, t: float) -> Optional[str]:
        """The name that was seen most, once enough looks close together had one."""
        lately = sorted((at, getattr(look, field) or "") for at, look in self.seen if t - at <= LASTS + KEEP)
        times = [at for at, name in lately if name]
        if len(times) < AGREE or t - times[-1] > KEEP or times[-1] - times[-AGREE] > LASTS:
            return None
        return Counter(name for _, name in reversed(lately) if name).most_common(1)[0][0]

    def maybe(self, t: float) -> bool:
        """Did any look lately show a lifted leg, even a single one?"""
        return any(look.lifted and t - at <= LASTS for at, look in self.seen)

    def doing(self, t: float) -> Optional[str]:
        return self._agreed("lifted", t)

    def touching(self, t: float) -> Optional[str]:
        return self._agreed("touched", t)
