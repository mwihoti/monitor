"""Where the parts of a head are, worked out from the five points the body tracker gives.

The tracker knows the nose, the eyes and the ears. A simple head of average size is turned until its
nose, eyes and ears lie where the tracker saw them. The mouth, the chin, the forehead and the back of the
head are then where that model has them. This also works from the side, where a face can't be read.

It tells which way the head is turned as well. The nose is always a bit below the ears, so comparing
just those two makes everybody look down.
"""
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

SEEN = 0.4                  # points below this confidence are not used
FEWEST = 3                  # points needed
SURE_SEEN = 0.6             # a point this certain should be on the side that faces the camera
HEAD_REACH = 170.0          # mm from the middle of the head: a hand this close is at the head
MISFIT = 8.0                # usual error of a point, in millimetres
WORST = 4.5                 # average error in MISFITs above which there is no head

# Millimetres from the middle between the ears: to the person's left, down, and forward.
POINTS = np.array([(0, 20, 105), (32, -25, 78), (-32, -25, 78), (75, 0, 0), (-75, 0, 0)], np.float32)
OUTWARD = np.array([(0, 0, 1), (0, 0, 1), (0, 0, 1), (1, 0, 0), (-1, 0, 0)], np.float32)

# Name: (where it is, how large it is). Those on both sides are listed for the left side.
MIDDLE_PARTS = {
    "nose": ((0, 16, 100), 17), "mouth": ((0, 46, 92), 21), "chin": ((0, 82, 82), 24),
    "forehead": ((0, -62, 82), 34), "top of the head": ((0, -116, -22), 76),
    "back of the head": ((0, -22, -96), 52), "back of the neck": ((0, 62, -62), 46), "throat": ((0, 118, 34), 36),
}
SIDE_PARTS = {
    "eye": ((34, -25, 80), 19), "cheek": ((48, 26, 68), 27), "ear": ((76, 0, -4), 29),
    "temple": ((66, -42, 42), 26), "jaw": ((52, 66, 40), 25),
}
PARTS = [(name, at, size) for name, (at, size) in MIDDLE_PARTS.items()]
PARTS += [(name, (sign * x, y, z), size) for name, ((x, y, z), size) in SIDE_PARTS.items() for sign in (1, -1)]
PLACES = np.array([at for _, at, _ in PARTS], np.float32)


@dataclass
class Part:
    name: str
    at: np.ndarray          # in the picture
    size: float             # radius in pixels
    front: float            # millimetres towards the camera from the middle of the head


@dataclass
class Head:
    yaw: float              # degrees; 0 faces the camera, positive faces the right of the picture
    pitch: float            # degrees; positive looks down
    roll: float
    scale: float            # pixels per millimetre
    parts: list


def turned(yaw, pitch, roll) -> np.ndarray:
    """Matrices (n, 3, 3) from the head's own directions to right, down and towards the camera."""
    a, b, c = (np.radians(np.atleast_1d(v).astype(np.float32)) for v in (yaw, pitch, roll))
    zero, one = np.zeros_like(a), np.ones_like(a)

    def stack(*rows):
        return np.stack([np.stack(r, -1) for r in rows], -2)

    tilt = stack((np.cos(c), -np.sin(c), zero), (np.sin(c), np.cos(c), zero), (zero, zero, one))
    nod = stack((one, zero, zero), (zero, np.cos(b), np.sin(b)), (zero, -np.sin(b), np.cos(b)))
    turn = stack((np.cos(a), zero, np.sin(a)), (zero, one, zero), (-np.sin(a), zero, np.cos(a)))
    return turn @ nod @ tilt


def grid(yaws, pitches, rolls) -> Tuple[np.ndarray, np.ndarray]:
    angles = np.stack(np.meshgrid(yaws, pitches, rolls, indexing="ij"), -1).reshape(-1, 3)
    return angles, turned(*angles.T)


ROUGH = grid(np.arange(-165, 181, 15), np.arange(-40, 71, 10), (-16, 0, 16))
FINER = np.stack(np.meshgrid((-7, 0, 7), (-5, 0, 5), (-8, 0, 8), indexing="ij"), -1).reshape(-1, 3)
FINEST = FINER / 3


def misfit(angles: np.ndarray, matrices: np.ndarray, seen: np.ndarray, conf: np.ndarray):
    """How badly each way of holding the head fits, with the size and the place that fit best."""
    weight = np.where(conf >= SEEN, conf, 0.0)
    weight = weight / weight.sum()
    model = POINTS @ matrices.transpose(0, 2, 1)            # (n, 5, 3)
    flat = model[:, :, :2]
    middle = (flat * weight[None, :, None]).sum(1, keepdims=True)
    there = (seen * weight[:, None]).sum(0)
    p, q = flat - middle, seen - there
    spread = (weight[None, :, None] * p ** 2).sum((1, 2)) + 1e-6
    scale = np.maximum((weight[None, :, None] * p * q).sum((1, 2)) / spread, 1e-3)
    off = ((weight[None, :] * ((scale[:, None, None] * p - q) ** 2).sum(-1)).sum(1)) / (scale * MISFIT) ** 2
    facing = (OUTWARD @ matrices.transpose(0, 2, 1))[:, :, 2]       # -1 away from the camera, 1 towards it
    hidden = np.where(conf >= SURE_SEEN, np.maximum(-facing - 0.25, 0), 0).sum(1)
    missing = np.where(conf < 0.15, np.maximum(facing - 0.35, 0), 0).sum(1)
    habit = ((angles[:, 1] - 8) / 45) ** 2 + (angles[:, 2] / 18) ** 2    # heads are mostly held upright
    return off + 6 * hidden + 1.5 * missing + 0.35 * habit, off, scale, there - scale[:, None] * middle[:, 0]


def read(keypoints: np.ndarray) -> Optional[Head]:
    """The head from the body tracker's points, or None when too little of it is seen."""
    seen, conf = np.asarray(keypoints[:5, :2], np.float32), np.asarray(keypoints[:5, 2], np.float32)
    if (conf >= SEEN).sum() < FEWEST or np.ptp(seen[conf >= SEEN], axis=0).max() < 6:
        return None
    angles, matrices = ROUGH
    for step in (FINER, FINEST, None):
        cost, off, scale, place = misfit(angles, matrices, seen, conf)
        best = int(cost.argmin())
        if step is not None:
            angles = angles[best] + step
            matrices = turned(*angles.T)
    if off[best] > WORST ** 2:
        return None
    yaw, pitch, roll = (float(v) for v in angles[best])
    at = PLACES @ matrices[best].T
    size = float(scale[best])
    parts = [Part(name, place[best] + size * p[:2], size * r, float(p[2])) for (name, _, r), p in zip(PARTS, at)]
    return Head((yaw + 180) % 360 - 180, pitch, roll, size, parts)


def by_name(head: Head) -> Dict[str, Part]:
    """The parts by name; of those on both sides the one nearer to the camera."""
    found: Dict[str, Part] = {}
    for part in head.parts:
        if part.name not in found or part.front > found[part.name].front:
            found[part.name] = part
    return found


def at_head(point: Optional[np.ndarray], found: Optional[Head]) -> bool:
    """Is a hand in front of or on this head? Then it isn't typing, whatever is behind it."""
    if point is None or found is None:
        return False
    centre = np.mean([p.at for p in by_name(found).values()], axis=0)
    return bool(np.linalg.norm(np.asarray(point) - centre) <= HEAD_REACH * found.scale)
