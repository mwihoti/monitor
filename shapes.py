"""Notice somebody the pose model can't make out: an arm reaching into the picture, or a person so
close to the camera that they are only a dark shape.

The camera stands still, so the empty room can be learned. Whatever covers a good part of it and
moves is somebody. Light alone doesn't count: when a lamp or a screen brightens the wall, the
tiles and edges on it are still there, while a person hides them. Every part of the picture has its own limit, learned from how much it changes when
the room is empty, so a television or a flickering lamp isn't taken for a person.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

WIDTH = 320                 # the picture is made this small first
WARM_UP = 60                # frames of empty room needed before anything is reported
LEARN = 1 / 400             # how quickly the empty room is updated (about 100 s at 4 fps)
CHANGE = 26.0               # smallest colour difference that counts (0 to 255)
SPREADS = 3.5               # and it has to be this many times the usual variation
MIN_AREA = 0.012            # a shape covers at least this share of the picture
ACCEPT = 1000               # frames after which something that covers the room belongs to it
WINDOW = 11                 # detail is compared in squares this wide (in the small picture)
DETAIL = 5.0                # brightness variation that counts as detail
SAME = 0.6                  # detail that matches the empty room this well is not covered
COVERED = 0.5               # share of the detail in a shape that has to be hidden
MIN_DETAIL = 0.1            # and share of the shape that needs detail to judge by
MOVING = 0.03               # share of a shape that has to change to be alive
CLOSE = 0.25                # a shape this large is a body in front of the camera, not an arm
TIP_SHARE = 0.04            # the hand is the outermost part of an arm: this share of it


@dataclass
class Shape:
    box: tuple              # x1, y1, x2, y2 in the full picture
    area: float             # share of the picture
    moving: bool
    tip: np.ndarray         # the end that reaches furthest into the picture


class EmptyRoom:
    """What the room looks like with nobody in it."""

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.variance: Optional[np.ndarray] = None
        self.waiting: Optional[np.ndarray] = None       # how long each part has been covered
        self.light = np.ones(3, np.float32)
        self.frames = 0

    def ready(self) -> bool:
        return self.frames >= WARM_UP

    def reset(self) -> None:
        self.mean, self.variance, self.frames = None, None, 0

    @staticmethod
    def _small(frame: np.ndarray) -> np.ndarray:
        height = round(frame.shape[0] * WIDTH / frame.shape[1])
        small = cv2.resize(frame, (WIDTH, height), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (5, 5), 0).astype(np.float32)

    def accept(self, box: tuple, frame: np.ndarray) -> None:
        """What is in `box` turned out not to be a person, for example a screen that was switched
        on: make it part of the room, and expect it to change."""
        small, scale = self._small(frame), WIDTH / frame.shape[1]
        x1, y1, x2, y2 = (int(v * scale) for v in box)
        self.mean[y1:y2, x1:x2] = small[y1:y2, x1:x2]
        self.variance[y1:y2, x1:x2] = 80.0 ** 2

    def look(self, frame: np.ndarray, changed: Optional[np.ndarray], empty: bool) -> List[Shape]:
        """Shapes that don't belong to the room. `changed` marks where the picture differs from the
        frame before; the room is only learned while it is `empty`."""
        small = self._small(frame)
        if self.mean is None or self.mean.shape != small.shape:
            self.mean, self.frames = small.copy(), 0
            self.variance = np.full(small.shape[:2], 20.0, np.float32)
            self.waiting = np.zeros(small.shape[:2], np.float32)
        detail, hidden = self._hidden(small)
        small = small * self._light(small, detail & ~hidden)
        apart = np.abs(small - self.mean).max(axis=2)
        covered = np.zeros(apart.shape, bool)
        shapes = self._shapes(apart, changed, frame.shape, covered, detail, hidden) if self.ready() else []
        self.waiting = np.where(covered, self.waiting + 1, 0)
        if empty and not any(s.moving for s in shapes):
            self._learn(small, apart, ~covered | (self.waiting > ACCEPT))
        return shapes

    def _light(self, small: np.ndarray, visible: np.ndarray) -> np.ndarray:
        """The camera changes its exposure and colours when somebody walks in. How much is read, for
        each colour, from the parts of the room that are still visible."""
        if visible.sum() >= 0.02 * visible.size:
            ratio = np.median((self.mean[visible] + 8) / (small[visible] + 8), axis=0)
            self.light = np.clip(ratio, 0.4, 2.5).astype(np.float32)
        return self.light

    def _hidden(self, small: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """(where the empty room has detail, where that detail is hidden now)."""
        def blur(image: np.ndarray) -> np.ndarray:
            return cv2.blur(image, (WINDOW, WINDOW))

        now, room = small.mean(axis=2), self.mean.mean(axis=2)
        now_mid, room_mid = blur(now), blur(room)
        now_spread = np.sqrt(np.maximum(blur(now * now) - now_mid ** 2, 0))
        room_spread = np.sqrt(np.maximum(blur(room * room) - room_mid ** 2, 0))
        match = (blur(now * room) - now_mid * room_mid) / (now_spread * room_spread + 1.0)
        detail = room_spread >= DETAIL
        return detail, detail & (match < SAME)

    def _learn(self, small: np.ndarray, apart: np.ndarray, where: np.ndarray) -> None:
        """Update the empty room. Somebody who stands still must not become part of it, so parts
        that are covered wait; a thing that was put down is accepted in the end."""
        self.frames += 1
        rate = max(LEARN, 1 / self.frames)          # quickly at first
        self.mean += (small - self.mean) * (rate * where)[..., None]
        self.variance += (apart ** 2 - self.variance) * max(LEARN, 1 / (self.frames + 20)) * where

    def _shapes(self, apart: np.ndarray, changed: Optional[np.ndarray], size: tuple,
                covered: np.ndarray, detail: np.ndarray, hidden: np.ndarray) -> List[Shape]:
        """Find the shapes, and mark in `covered` where they are."""
        mask = apart > np.maximum(CHANGE, SPREADS * np.sqrt(self.variance))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        scale = size[1] / mask.shape[1]
        found = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if area < MIN_AREA * mask.size:
                continue
            part = labels == i
            seen = detail[part].sum()
            if seen < MIN_DETAIL * area or hidden[part].sum() < COVERED * seen:
                continue
            covered |= part
            moves = changed is not None and changed.shape == mask.shape \
                and float(changed[part].mean()) >= MOVING
            found.append(Shape(tuple(int(v * scale) for v in (x, y, x + w, y + h)),
                               area / mask.size, moves, tip_of(part) * scale))
        return sorted(found, key=lambda s: -s.area)


def tip_of(part: np.ndarray) -> np.ndarray:
    """Where the hand is on an arm that reaches into the picture: the points furthest from
    the side it comes from, which is the side of the picture it is closest to."""
    ys, xs = np.nonzero(part)
    from_left = xs.min() <= part.shape[1] - 1 - xs.max()
    order = np.argsort(-xs if from_left else xs)[:max(int(len(xs) * TIP_SHARE), 5)]
    return np.array([xs[order].mean(), ys[order].mean()])
