"""Real sizes in centimetres, once somebody has measured something in the room.

A picture has no centimetres in it: something twice as far away looks half as large. The depth
model knows what is nearer, and its numbers grow in a straight line with 1/distance, as does the
number of pixels in a centimetre. So

    pixels per centimetre = A * depth + B

One measured thing gives A, when B is taken to be zero. With two or more at different
distances both follow from the straight line through them, and sizes get better everywhere.

The model's numbers mean something slightly different for every picture. The depth picture of the first
measurement is therefore kept, and later ones are laid over it with the help of everything that
stood still.
"""
import json
import logging
import math
import os
import pathlib
import threading
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

LEAST_PIXELS = 25           # a shorter line can't be measured well enough
LIMITS = (1.0, 2000.0)      # centimetres that make sense in a room
MOST_MARKS = 12
APART = 0.12                # depths have to differ by this share before a line is drawn through them
CLOSE = 0.15                # sizes are good for things about as far away as a measured one
SAME_ROOM = 0.6             # share of the picture that has to fit the kept depth picture
FITS = 0.08                 # what counts as fitting, as a share of the range of depths
FRESH = 5.0                 # moving things need a depth picture that is not older than this, in seconds
SAMPLES = 7                 # every so many depths are used to lay two pictures over each other


def line_through(marks: Sequence[dict]) -> Optional[Tuple[float, float]]:
    """A and B from the measured things, or None without any."""
    marks = [m for m in marks if m["depth"] > 1e-6 and m["per_cm"] > 0]
    if not marks:
        return None
    depth = np.array([m["depth"] for m in marks])
    per_cm = np.array([m["per_cm"] for m in marks])
    if len(marks) >= 2 and depth.max() - depth.min() >= APART * depth.max():
        # A mistake of a tenth counts the same near and far, so everything is divided by the size.
        a, b = np.linalg.lstsq(np.stack([depth / per_cm, 1 / per_cm], axis=1), np.ones(len(marks)), rcond=None)[0]
        if a > 0:
            return float(a), float(b)
    return float(np.exp(np.mean(np.log(per_cm / depth)))), 0.0


def lay_over(depth: np.ndarray, kept: np.ndarray) -> Optional[np.ndarray]:
    """`depth` in the numbers of the `kept` picture, or None when they don't show the same view. People
    who came or left are ignored: only parts that fit are used."""
    if depth.shape != kept.shape:
        return None
    x, y = depth.ravel()[::SAMPLES].astype(np.float64), kept.ravel()[::SAMPLES].astype(np.float64)
    span = float(np.percentile(y, 98) - np.percentile(y, 2))
    if span < 1e-6 or np.ptp(x) < 1e-6:
        return None
    use = np.ones(len(x), bool)
    for _ in range(8):
        if use.sum() < 50 or np.ptp(x[use]) < 1e-6:
            return None
        gain, shift = np.polyfit(x[use], y[use], 1)
        off = np.abs(gain * x + shift - y)
        use = off <= max(2.0 * float(np.median(off)), FITS * span / 4)
    if gain <= 0 or (off <= FITS * span).mean() < SAME_ROOM:
        return None
    return (gain * depth + shift).astype(np.float32)


def along(depth: np.ndarray, a: Sequence[float], b: Sequence[float], size: Sequence[int]) -> float:
    """Typical depth on the line from `a` to `b`, which are places in a picture of this `size`."""
    steps = np.linspace(0.05, 0.95, 40)[:, None]
    places = np.asarray(a, float) * (1 - steps) + np.asarray(b, float) * steps
    h, w = depth.shape
    cols = np.clip((places[:, 0] * w / size[0]).astype(int), 0, w - 1)
    rows = np.clip((places[:, 1] * h / size[1]).astype(int), 0, h - 1)
    return float(np.median(depth[rows, cols]))


def within(depth: np.ndarray, outline: Sequence, size: Sequence[int]) -> Optional[float]:
    """Typical depth inside an outline. Its edge is left out, because depth is blurred there."""
    h, w = depth.shape
    points = (np.asarray(outline, np.float32) * (w / size[0], h / size[1])).round().astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [points], 1)
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8), borderValue=0)
    values = depth[(inner if inner.any() else mask) > 0]
    return float(np.median(values)) if values.size else None


class Ruler:
    def __init__(self, folder: Optional[pathlib.Path] = None):
        self.file = pathlib.Path(folder) / "ruler.json" if folder else None
        self.kept_file = pathlib.Path(folder) / "ruler_depth.npy" if folder else None
        self.marks: List[dict] = []
        self.kept: Optional[np.ndarray] = None      # depth picture of the first measurement
        self.depth: Optional[np.ndarray] = None     # the newest one, in the same numbers
        self.at = -1e9          # when that was
        self.moved = False      # the camera looks somewhere else now
        self.lock = threading.Lock()
        self._load()

    def ready(self) -> bool:
        return bool(self.marks) and self.depth is not None and not self.moved

    def add(self, a: Sequence[float], b: Sequence[float], cm: float, size: Sequence[int],
            depth: np.ndarray, t: float) -> dict:
        """Somebody measured the line from `a` to `b`. Raises ValueError with the reason when it can't be used."""
        values = [float(v) for v in (*a, *b, cm)]
        if len(values) != 5 or not all(math.isfinite(v) for v in values):
            raise ValueError("Draw a line and give its length.")
        ax, ay, bx, by, cm = values
        if not (0 <= min(ax, bx) and max(ax, bx) <= size[0] and 0 <= min(ay, by) and max(ay, by) <= size[1]):
            raise ValueError("The line has to be inside the picture.")
        if not LIMITS[0] <= cm <= LIMITS[1]:
            raise ValueError(f"The length has to be between {LIMITS[0]:.0f} and {LIMITS[1]:.0f} cm.")
        pixels = math.hypot(bx - ax, by - ay)
        if pixels < LEAST_PIXELS:
            raise ValueError("The line is too short. Measure something larger.")
        with self.lock:
            if len(self.marks) >= MOST_MARKS:
                raise ValueError(f"There are {MOST_MARKS} measurements already. Remove one first.")
            if self.marks and self.kept is not None:
                aligned = lay_over(depth, self.kept)
                if aligned is None:
                    raise ValueError("The camera has moved since the first measurement. Remove the old ones first.")
            else:
                self.kept = aligned = depth.astype(np.float32)
            mark = {"id": max((m["id"] for m in self.marks), default=0) + 1, "a": [round(ax), round(ay)],
                    "b": [round(bx), round(by)], "cm": round(cm, 1), "size": [int(v) for v in size],
                    "depth": along(aligned, (ax, ay), (bx, by), size), "per_cm": pixels / cm}
            self.marks.append(mark)
            self.depth, self.at, self.moved = aligned, t, False
            self._save()
        return mark

    def remove(self, number: int) -> bool:
        with self.lock:
            left = [m for m in self.marks if m["id"] != number]
            found, self.marks = len(left) < len(self.marks), left
            if not left:
                self.kept, self.depth, self.moved = None, None, False
            self._save()
        return found

    def learn(self, depth: np.ndarray, t: float) -> None:
        """Take in a new depth picture of the live view."""
        with self.lock:
            if self.kept is None:
                return
            aligned = lay_over(depth, self.kept)
            self.moved = aligned is None
            if aligned is not None:
                self.depth, self.at = aligned, t

    def scale(self, outline: Sequence, size: Sequence[int], t: Optional[float] = None) -> Optional[Tuple[float, bool]]:
        """Pixels per centimetre at a thing, and whether that is known well. Give the time `t` for
        things that move: they need a fresh depth picture."""
        with self.lock:
            marks, depth, line = self.marks, self.depth, line_through(self.marks)
            if line is None or depth is None or self.moved or (t is not None and t - self.at > FRESH):
                return None
        if len(outline) < 3:
            return None
        here = within(depth, outline, size)
        if here is None:
            return None
        per_cm, known = line[0] * here + line[1], [m["per_cm"] for m in marks]
        if per_cm < 0.2 * min(known):       # far beyond what was measured, where the line is worth nothing
            return None
        near = min(known) * (1 - CLOSE) <= per_cm <= max(known) * (1 + CLOSE)
        return per_cm, near and (len(known) > 1 or abs(per_cm / known[0] - 1) <= CLOSE)

    def measure(self, outline: Sequence, size: Sequence[int]) -> Optional[dict]:
        """Length and width of a thing in centimetres, as it is seen from the camera. Something that
        is turned away from the camera is really longer."""
        found = self.scale(outline, size)
        if found is None:
            return None
        per_cm, sure = found
        sides = sorted(cv2.minAreaRect(np.asarray(outline, np.float32))[1], reverse=True)
        return {"long": rounded(sides[0] / per_cm), "wide": rounded(sides[1] / per_cm), "sure": sure}

    def describe(self) -> dict:
        """For the screen."""
        with self.lock:
            return {"marks": [{k: m[k] for k in ("id", "a", "b", "cm")} for m in self.marks],
                    "moved": self.moved, "ready": bool(self.marks) and self.depth is not None and not self.moved}

    def _save(self) -> None:
        if self.file is None:
            return
        try:
            partly = self.file.with_suffix(".tmp")
            partly.write_text(json.dumps(self.marks), encoding="utf-8")
            if self.kept is not None:
                np.save(self.kept_file, self.kept)
            os.replace(partly, self.file)
        except OSError as exc:
            log.warning("Measurements not saved (%s)", exc)

    def _load(self) -> None:
        if self.file is None or not self.file.exists():
            return
        try:
            marks = json.loads(self.file.read_text(encoding="utf-8"))
            if marks:
                self.kept = self.depth = np.load(self.kept_file, allow_pickle=False)
                self.marks = marks
        except (OSError, ValueError, EOFError) as exc:
            log.warning("Earlier measurements can't be read (%s)", exc)


def rounded(cm: float) -> float:
    """No more digits than such a measurement is worth."""
    return round(cm, 1) if cm < 10 else round(cm)
