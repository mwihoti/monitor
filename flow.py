"""Where everything in the picture is heading, as arrows.

Between two pictures, every small patch is looked up again nearby (dense optical flow). The picture is
divided into cells, and a cell where enough has moved gets one arrow with the typical direction and
speed. It works on anything that moves: hands, a chair that rolls, a curtain in the wind.
"""
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

CELLS = (16, 9)             # across and down
SHORTEST_GAP = 0.045        # pictures closer together than this show too little movement, in seconds
LONGEST_GAP = 1.5           # pictures further apart than this can't be compared, in seconds
CHANGE = 9                  # brightness change (0-255) that counts
LEAST = 0.6                 # smaller shifts are noise, in pixels of the small copy
FILLED = 0.10               # share of a cell that has to move
AGREE = 0.6                 # the way there and the way back may differ by this share, plus one pixel
MOST_CHANGED = 0.6          # when more than this changes at once the light was switched, nothing moved
SPREAD = 5                  # the inside of a plain thing doesn't change when it moves, only its edges


class MovementArrows:
    def __init__(self):
        self.finder = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        self.finder.setFinestScale(1)       # half the size of the small copy, or speeds come out too low
        self.before: Optional[tuple] = None     # (time, small grey copy) of the last picture
        self.arrows: List[list] = []        # [x, y, speed to the right, speed down], pixels and seconds

    def update(self, greys: Sequence[Tuple[float, np.ndarray]], scale: float,
               ignore: Optional[np.ndarray] = None) -> List[list]:
        """`greys` are copies of the last pictures, made `scale` times smaller, with their times and the
        newest last. One is enough: it is compared with the one of the last call. With more, two
        that are close together are taken, because quick movement can't be followed over a longer
        time. Parts to `ignore` are those that change by themselves, such as a television."""
        self.arrows = []
        if not greys:
            return self.arrows
        t, now = greys[-1][0], soften(greys[-1][1])
        earlier = [g for g in greys[:-1] if t - g[0] >= SHORTEST_GAP]
        before = (earlier[-1][0], soften(earlier[-1][1])) if earlier else self.before
        self.before = (t, now)
        if before is None or before[1].shape != now.shape or not 0 < t - before[0] <= LONGEST_GAP:
            return self.arrows
        changed = cv2.absdiff(before[1], now) > CHANGE
        if ignore is not None and ignore.shape == changed.shape:
            changed &= ~ignore
        if not changed.any() or changed.mean() > MOST_CHANGED:
            return self.arrows
        gap = t - before[0]
        there = self.finder.calc(before[1], now, None)
        moved = cv2.dilate(changed.astype(np.uint8), np.ones((SPREAD, SPREAD))) > 0
        moved &= np.linalg.norm(there, axis=2) >= LEAST
        moved &= consistent(there, self.finder.calc(now, before[1], None))
        self.arrows = [[int(x * scale), int(y * scale), int(vx * scale / gap), int(vy * scale / gap)]
                       for x, y, vx, vy in per_cell(there, moved)]
        return self.arrows


def soften(grey: np.ndarray) -> np.ndarray:
    """Without the camera's noise, which would be taken for movement."""
    return cv2.GaussianBlur(grey, (5, 5), 0)


def consistent(there: np.ndarray, back: np.ndarray) -> np.ndarray:
    """Where the way there and the way back cancel out. Where they don't, something came into view
    or was covered, and its movement is a guess."""
    h, w = there.shape[:2]
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    returned = cv2.remap(back, x + there[:, :, 0], y + there[:, :, 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    return np.linalg.norm(there + returned, axis=2) <= 1 + AGREE * np.linalg.norm(there, axis=2)


def per_cell(shift: np.ndarray, moved: np.ndarray) -> List[tuple]:
    """One arrow for each cell in which enough moved: (x, y, shift right, shift down). It starts in
    the middle of what moved, and one stray patch doesn't bend it, because the median is taken."""
    h, w = moved.shape
    xs, ys = np.linspace(0, w, CELLS[0] + 1).astype(int), np.linspace(0, h, CELLS[1] + 1).astype(int)
    found = []
    for top, bottom in zip(ys, ys[1:]):
        for left, right in zip(xs, xs[1:]):
            part = moved[top:bottom, left:right]
            if not part.size or part.mean() < FILLED:
                continue
            down, across = np.nonzero(part)
            shifts = shift[top:bottom, left:right][part]
            # Around a moving thing the shift fades out over a few pixels, which isn't its speed.
            size = np.linalg.norm(shifts, axis=1)
            typical = np.median(shifts[size >= 0.6 * np.percentile(size, 75)], axis=0)
            found.append((left + across.mean(), top + down.mean(), float(typical[0]), float(typical[1])))
    return found
