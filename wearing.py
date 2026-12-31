"""Does somebody wear headphones?

On a head the object detector calls them a lamp, a camera or a socket: it has mostly seen them lying on a
table. Here the head is cut out and compared with two descriptions, a man with headphones and one without.
One comparison is right about nine times in ten, so a few are averaged.
"""
from typing import Optional

import numpy as np

import head as headmod
import naming

WITH = ("a man wearing headphones", "headphones on a head", "a man with over-ear headphones")
WITHOUT = ("a man with short hair", "the side of a man's face", "a man's bare head")
ON, OFF = 1.3, 0.4          # the average has to be above the first to begin and below the second to end
NEW = 0.35                  # weight of a new comparison
FEWEST = 2
CHECK_SECONDS = 6.0
AROUND = 175.0              # half the width of the cut-out, in millimetres
SMALLEST = 40               # pixels; smaller heads show too little
ON_HEAD = 125.0             # a thing with its middle this close to the head's is on it
LARGEST = 330.0             # and it is no larger than this
WORN = {"hat", "helmet"}    # what else may be on a head


def middle(found: headmod.Head) -> np.ndarray:
    parts = headmod.by_name(found)
    return (parts["top of the head"].at + parts["chin"].at) / 2


def cut_out(frame: np.ndarray, found: headmod.Head) -> Optional[np.ndarray]:
    """The head with a little around it, or None when it is too small."""
    (x, y), half = middle(found), AROUND * found.scale
    part = frame[max(int(y - half), 0):int(y + half), max(int(x - half), 0):int(x + half)]
    if min(part.shape[:2], default=0) < SMALLEST:
        return None
    return naming.square(part).copy()


def on_head(box: tuple, found: headmod.Head) -> bool:
    """Is what is in this box on this head, going by its place and size?"""
    at = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    size = max(box[2] - box[0], box[3] - box[1])
    return bool(size <= LARGEST * found.scale and np.linalg.norm(at - middle(found)) <= ON_HEAD * found.scale)


class HeadphoneCheck:
    def __init__(self, clip):
        self.clip = clip
        ends = [np.asarray(clip.embed_text(words)).mean(axis=0) for words in (WITH, WITHOUT)]
        ends = [e / np.linalg.norm(e) for e in ends]
        self.axis = ends[0] - ends[1]

    def compare(self, picture: np.ndarray) -> float:
        """Above zero speaks for headphones."""
        return 100.0 * float(self.axis @ self.clip.embed_image(picture))


class Headphones:
    """What is known about one person."""

    def __init__(self):
        self.score = 0.0
        self.looks = 0
        self.on = False

    def add(self, score: float) -> None:
        self.looks += 1
        part = max(NEW, 1.0 / self.looks)
        self.score += part * (score - self.score)
        if self.looks >= FEWEST:
            self.on = self.score > (OFF if self.on else ON)
