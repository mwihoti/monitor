"""Judge whether a room looks organized or messy, and clean or dirty.

CLIP compares the picture with descriptions of tidy and messy, clean and dirty rooms. The whole
picture and six overlapping close-ups are scored and averaged, because clutter on a worktop is
easily lost in a view of the whole room.

The limits come from 29 labelled photos of rooms. Order separated well: 12 of 14 messy rooms scored
above every tidy one. Cleanliness overlapped, so anything but a strong score is "not clear".
"""
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

CHECK_SECONDS = 120.0       # start a new check this often
CHECKS = 3                  # checks averaged
MAX_COVERED = 0.3           # don't judge while people cover more of the picture than this

ORDER = (["a tidy, organized room"], ["a messy, cluttered room"])
CLEAN = (["a photo of a clean room", "a photo of a spotless room with clean surfaces",
          "a photo of a freshly cleaned room"],
         ["a photo of a dirty room", "a photo of a room with dirty dishes and stains",
          "a photo of a filthy, unwashed room"])

# (score up to this, word); higher scores are worse.
ORDER_WORDS = [(-1.0, "organized"), (0.4, "fairly organized"), (1.5, "a bit untidy"), (np.inf, "messy")]
CLEAN_WORDS = [(-0.9, "clean"), (1.1, None), (np.inf, "in need of cleaning")]

# Things that make a room look untidy when they stand around.
LOOSE = {"bottle", "cup", "can", "glass", "jar", "spoon", "fork", "toy", "bucket", "plate", "bowl", "food", "pot", "pan", "knife",
         "kettle", "towel", "bag", "box", "papers", "book", "pen", "shoe", "jacket", "hat", "backpack", "suitcase", "pillow"}


def sections(frame: np.ndarray) -> List[np.ndarray]:
    """The whole picture and six overlapping close-ups."""
    h, w = frame.shape[:2]
    return [frame] + [frame[int(y * h):int((y + 0.6) * h), int(x * w):int((x + 0.5) * w)]
                      for y in (0, 0.4) for x in (0, 0.25, 0.5)]


def word(score: float, words: list) -> Optional[str]:
    return next(name for limit, name in words if score <= limit)


def left_out(counts: Dict[str, int]) -> List[str]:
    """Loose things in view, the most numerous first."""
    loose = sorted(((n, k) for k, n in counts.items() if k in LOOSE), key=lambda p: (-p[0], p[1]))
    return [k if n == 1 else f"{k} ×{n}" for n, k in loose]


class RoomCondition:
    """Checks the room bit by bit: one section per call, so the live picture never stalls."""

    def __init__(self, clip):
        self.clip = clip
        self.axes = np.stack([self._axis(*ORDER), self._axis(*CLEAN)])
        self.waiting: List[np.ndarray] = []
        self.partial: List[np.ndarray] = []
        self.checks: deque = deque(maxlen=CHECKS)       # (order, cleanliness) of each check

    def _axis(self, good: List[str], bad: List[str]) -> np.ndarray:
        """The direction from good to bad among CLIP's vectors."""
        ends = []
        for prompts in (good, bad):
            mean = np.asarray(self.clip.embed_text(prompts)).mean(axis=0)
            ends.append(mean / np.linalg.norm(mean))
        return ends[1] - ends[0]

    def start(self, frame: np.ndarray) -> None:
        self.waiting, self.partial = [s.copy() for s in sections(frame)], []

    def step(self) -> bool:
        """Score one waiting section. True when that completed a check."""
        if not self.waiting:
            return False
        self.partial.append(100 * self.axes @ self.clip.embed_image(self.waiting.pop()))
        if self.waiting:
            return False
        self.checks.append(np.mean(self.partial, axis=0))
        return True

    def reset(self) -> None:
        """Forget everything, because the camera looks at another room."""
        self.waiting, self.partial = [], []
        self.checks.clear()

    def scores(self) -> Optional[Tuple[float, float]]:
        if not self.checks:
            return None
        order, clean = np.mean(list(self.checks), axis=0)
        return round(float(order), 2), round(float(clean), 2)

    def words(self) -> Tuple[Optional[str], Optional[str]]:
        """(order, cleanliness); None for what isn't known."""
        scores = self.scores()
        if scores is None:
            return None, None
        return word(scores[0], ORDER_WORDS), word(scores[1], CLEAN_WORDS)


def sentence(order: Optional[str], clean: Optional[str], things: List[str]) -> str:
    """For example 'It looks a bit untidy and in need of cleaning. Left out: bottle ×2, bag.'"""
    if order is None:
        return ""
    text = f"It looks {order}" + (f" and {clean}." if clean else "; whether it is clean is not clear.")
    if things and order in ("a bit untidy", "messy"):
        text += f" Left out: {', '.join(things)}."
    return text
