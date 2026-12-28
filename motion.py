"""Describe how a hand moves: the shape of its path, its size, direction and speed.

The path is measured from the shoulders, so walking doesn't count as moving a hand, and in body
sizes, so it reads the same near the camera and far from it. Small wobbles are removed first
by keeping only the corners of the path; the shape is then read from those corners.
"""
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

PATH_SECONDS = 3.0          # length of movement that is described
MIN_POINTS = 4
GAP_SECONDS = 0.8           # a hand unseen this long starts a new path
WOBBLE = 0.2                # bends smaller than this many body sizes are ignored
MIN_REACH = 0.8             # paths that stay within this many body sizes are not described
VAGUE_REACH = 1.2           # ... and shapes without a clear form need this much
STROKE = 0.4                # a zigzag has at least three strokes this long
STOPPED_REACH = 0.15        # the hand has stopped when its last few positions are this close
SMALL, WIDE = 1.0, 2.0      # reach in body sizes
SLOW, FAST = 1.0, 3.0       # body sizes per second
SHARP = 60.0                # a corner that turns the hand by more than this many degrees
NARROW = 0.35               # a path this thin compared with its length goes back and forth
CORNER = 130.0              # circles have no corners sharper than this
FULL_TURN = 270.0           # total turning in one direction that makes a circle

STRAIGHT, ZIGZAG, CIRCLE, CURVE = "straight", "zigzag", "circle", "curve"
SIDEWAYS, UP_DOWN, BACK, LOOSE = "side to side", "up and down", "there and back", "in several directions"


@dataclass(frozen=True)
class Movement:
    shape: str
    direction: str          # where a straight line, curve or zigzag ends up
    reach: float            # size of the area covered, in body sizes
    speed: float            # body sizes per second

    def text(self) -> str:
        """For example 'in a wide zigzag to the right, quickly'."""
        size = "wide " if self.reach >= WIDE else "small " if self.reach < SMALL else ""
        if self.shape == STRAIGHT:
            words = f"in a {size.replace('small', 'short').replace('wide', 'long')}straight line {self.direction}"
        elif self.shape in (ZIGZAG, CURVE):
            words = f"in a {size}{self.shape} {self.direction}"
        elif self.shape == CIRCLE:
            words = f"in a {size}circle"
        else:
            words = {"wide ": "widely ", "small ": "slightly "}.get(size, "") + self.shape
        pace = ", slowly" if self.speed < SLOW else ", quickly" if self.speed > FAST else ""
        return words.strip() + pace


def corners(points: np.ndarray, tolerance: float = WOBBLE) -> np.ndarray:
    """Keep the ends, the points that stick out from the line between them, and the points where
    the hand turned back along that line."""
    if len(points) < 3:
        return points
    start, line = points[0], points[-1] - points[0]
    along = (points - start) @ line / (line @ line + 1e-9)
    away = np.linalg.norm(points - start - np.clip(along, 0, 1)[:, None] * line, axis=1)
    far = int(away.argmax())
    if away[far] <= tolerance:
        back = (np.maximum.accumulate(along) - along) * np.linalg.norm(line)
        if back.max() <= tolerance:
            return points[[0, -1]]
        far = int(along[:int(back.argmax()) + 1].argmax())      # where it turned back
        if far == 0:
            far = int(back.argmax())
    return np.vstack([corners(points[:far + 1], tolerance)[:-1], corners(points[far:], tolerance)])


def turns(path: np.ndarray) -> np.ndarray:
    """Degrees turned at each corner; positive is clockwise in the picture."""
    steps = np.diff(path, axis=0)
    heading = np.degrees(np.arctan2(steps[:, 1], steps[:, 0]))
    return (np.diff(heading) + 180) % 360 - 180


def direction(step: np.ndarray) -> str:
    """Where a step leads, as seen in the picture: 'up', 'down and to the left', ..."""
    x, y = step
    parts = []
    if abs(y) > 0.4 * abs(x):
        parts.append("down" if y > 0 else "up")
    if abs(x) > 0.4 * abs(y):
        parts.append("to the right" if x > 0 else "to the left")
    return " and ".join(parts)


def thinness(points: np.ndarray) -> Tuple[float, np.ndarray]:
    """(width compared with length, the long direction) of the area a path covers."""
    centred = points - points.mean(axis=0)
    _, _, axes = np.linalg.svd(centred, full_matrices=False)
    length, width = np.ptp(centred @ axes.T, axis=0)
    return float(width / (length + 1e-9)), axes[0]


def shape_of(path: np.ndarray) -> str:
    """Name the shape of a path that was reduced to its corners."""
    if len(path) < 3:
        return STRAIGHT
    turned = turns(path)
    thin, axis = thinness(path)
    sharp = turned[np.abs(turned) >= SHARP]
    onwards = np.sign(np.diff(path, axis=0) @ axis)
    returns = int((np.diff(onwards) != 0).sum())        # a zigzag keeps going forwards instead
    if thin < NARROW and returns >= 2:
        return SIDEWAYS if abs(axis[0]) >= abs(axis[1]) else UP_DOWN
    if thin < NARROW and returns == 1:
        return BACK
    if abs(turned.sum()) >= FULL_TURN and np.abs(turned).max() < CORNER and (np.sign(turned) == np.sign(turned.sum())).mean() >= 0.75:
        return CIRCLE
    strokes = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if len(sharp) >= 2 and np.all(np.diff(np.sign(sharp)) != 0) and (strokes >= STROKE).sum() >= 3:
        return ZIGZAG
    one_way = np.all(np.sign(turned) == np.sign(turned[0])) and np.abs(turned).max() < CORNER
    return CURVE if one_way else LOOSE


def describe(times: np.ndarray, points: np.ndarray) -> Optional[Movement]:
    """Describe a path given in body sizes, or None when the hand is (nearly) still."""
    if len(points) < MIN_POINTS:
        return None
    reach = float(np.linalg.norm(np.ptp(points, axis=0)))
    if reach < MIN_REACH or np.linalg.norm(np.ptp(points[-3:], axis=0)) < STOPPED_REACH:
        return None
    path = corners(points)
    shape = shape_of(path)
    if shape in (LOOSE, BACK) and reach < VAGUE_REACH:
        return None
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    moving = steps > STOPPED_REACH / 2              # waiting before the movement isn't slowness
    seconds = float(np.diff(times)[moving].sum())
    return Movement(shape, direction(path[-1] - path[0]), reach,
                    float(steps[moving].sum()) / max(seconds, 1e-3))


class HandPath:
    """The recent path of one hand."""

    def __init__(self):
        self.points: deque = deque()

    def add(self, t: float, offset: Optional[np.ndarray]) -> None:
        """`offset` is the wrist measured from the shoulders in body sizes, None when unseen."""
        if self.points and t - self.points[-1][0] > GAP_SECONDS:
            self.points.clear()
        if offset is not None:
            self.points.append((t, offset))
        while self.points and t - self.points[0][0] > PATH_SECONDS:
            self.points.popleft()

    def hold(self, t: float) -> None:
        """The hand is still: repeat its last position."""
        self.add(t, self.points[-1][1] if self.points else None)

    def travel(self, seconds: float) -> float:
        """How far the hand went lately, in body sizes."""
        recent = [p for t, p in self.points if self.points[-1][0] - t <= seconds]
        if len(recent) < 4:
            return 0.0
        smooth = [(a + b) / 2 for a, b in zip(recent, recent[1:])]
        return float(sum(np.linalg.norm(b - a) for a, b in zip(smooth, smooth[1:])))

    def movement(self) -> Optional[Movement]:
        if not self.points:
            return None
        times, points = zip(*self.points)
        return describe(np.array(times), np.array(points, dtype=float))


class Hands:
    """The paths of both hands. From the side the body model often swaps left and right, which
    would look like a wild movement, so each wrist is given to the path it is closest to."""

    def __init__(self):
        self.paths = (HandPath(), HandPath())
        self.agree = 0          # below zero: the paths mostly hold the other hand

    def clear(self) -> None:
        for path in self.paths:
            path.points.clear()

    def add(self, t: float, left: Optional[np.ndarray], right: Optional[np.ndarray],
            moving: Tuple[bool, bool]) -> None:
        wrists = [(left, moving[0]), (right, moving[1])]
        last = [p.points[-1][1] if p.points else None for p in self.paths]

        def cost(order) -> float:
            return sum(float(np.linalg.norm(w[0] - at)) for w, at in zip(order, last)
                       if w[0] is not None and at is not None)

        swapped = cost(wrists[::-1]) + 0.1 < cost(wrists) \
            and all(at is not None for at in last)
        if left is not None and right is not None:
            self.agree = max(-20, min(20, self.agree + (-1 if swapped else 1)))
        for path, (wrist, moves) in zip(self.paths, wrists[::-1] if swapped else wrists):
            if wrist is not None and not moves and path.points:
                path.hold(t)
            else:
                path.add(t, wrist)

    def words(self) -> List[str]:
        left, right = self.paths if self.agree >= 0 else self.paths[::-1]
        return together(left.movement(), right.movement(), self._opening())

    def _opening(self) -> float:
        """How much further apart the hands are than at the start of their movement."""
        ends = [(p.points[0][1], p.points[-1][1]) for p in self.paths if p.points]
        if len(ends) < 2:
            return 0.0
        (l0, l1), (r0, r1) = ends
        return float(np.linalg.norm(l1 - r1) - np.linalg.norm(l0 - r0))


def together(left: Optional[Movement], right: Optional[Movement], opening: float) -> List[str]:
    """Sentences for both hands. `opening` is how much wider apart they are than before."""
    if left and right:
        if abs(opening) >= 0.8 and left.shape == right.shape == STRAIGHT:
            return ["hands moving apart" if opening > 0 else "hands coming together"]
        if left.shape == right.shape:
            wider = left if left.reach >= right.reach else right
            same = left.direction == right.direction or left.shape not in (STRAIGHT, ZIGZAG, CURVE)
            if same:
                return [f"both hands moving {wider.text()}"]
    return [f"{side} hand moving {m.text()}" for side, m in (("left", left), ("right", right)) if m]
