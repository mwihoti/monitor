"""A sharper photo, made from the last few pictures instead of only the newest one.

A single picture from the camera is noisy and has compression blocks. Noise differs from picture to
picture and the room doesn't, so averaging removes the noise and keeps the room. Whatever moved
is taken from the newest picture alone, or it would leave a ghost.

It can't show more than the camera caught: no detail is invented.
"""
from collections import deque
from typing import List, Sequence

import cv2
import numpy as np

KEPT = 6                    # pictures averaged, about a second and a half
SAME, MOVED = 5.0, 14.0     # brightness change (0-255): below is noise, above is movement
SPREAD = 2                  # a moved part is widened by this many small pixels, so that no edge is left behind
SCALE = 4                   # movement is looked for in a copy this many times smaller
ENLARGE = 1.5
WIDEST = 1920               # never enlarged beyond this
FLAT, DETAIL = 3.0, 14.0    # local contrast: flat parts are left alone, detail is sharpened
SHARPEN = 0.7
HALO = 6.0                  # edges may go this far beyond their surroundings, not further
LIFT = 0.30                 # how much the darkest parts are brightened
DARK = 110.0                # parts brighter than this are not lifted


class RecentFrames:
    """The last few pictures. The camera hands out a new one every time, so none is copied."""

    def __init__(self, kept: int = KEPT):
        self.frames: deque = deque(maxlen=kept)

    def add(self, frame: np.ndarray) -> None:
        if self.frames and self.frames[-1].shape != frame.shape:
            self.frames.clear()
        self.frames.append(frame)

    def clear(self) -> None:
        self.frames.clear()

    def moment(self) -> List[np.ndarray]:
        """The pictures as they are now, the newest last. Later ones don't change this list."""
        return list(self.frames)


def still(newest: np.ndarray, older: np.ndarray) -> np.ndarray:
    """How far each part of an older picture may be used: 1 where nothing changed, 0 where
    something moved. Looked at in a small copy, where the noise is already averaged away."""
    small = [cv2.resize(f, None, fx=1 / SCALE, fy=1 / SCALE, interpolation=cv2.INTER_AREA).astype(np.float32)
             for f in (newest, older)]
    change = cv2.GaussianBlur(np.abs(small[0] - small[1]).max(axis=2), (3, 3), 0)
    change = cv2.dilate(change, np.ones((2 * SPREAD + 1,) * 2))
    weight = np.clip((MOVED - change) / (MOVED - SAME), 0, 1)
    return cv2.resize(weight, (newest.shape[1], newest.shape[0]), interpolation=cv2.INTER_LINEAR)


def average(frames: Sequence[np.ndarray]) -> np.ndarray:
    """The newest picture with its still parts averaged over the earlier ones."""
    newest = frames[-1]
    total, count = newest.astype(np.float32), np.ones(newest.shape[:2], np.float32)
    for older in frames[:-1]:
        weight = still(newest, older)
        total += older * weight[:, :, None]
        count += weight
    return total / count[:, :, None]


def enlarge(picture: np.ndarray) -> np.ndarray:
    """Enlarge along smooth curves, so that writing has no steps in it."""
    by = min(ENLARGE, WIDEST / picture.shape[1])
    return picture if by <= 1 else np.clip(cv2.resize(picture, None, fx=by, fy=by, interpolation=cv2.INTER_CUBIC),
                                           0, 255)


def sharpen(picture: np.ndarray) -> np.ndarray:
    """Make edges steeper. Flat parts are skipped, because there is only noise to sharpen."""
    grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    block = np.ones((5, 5), np.uint8)
    contrast = cv2.GaussianBlur(cv2.dilate(grey, block) - cv2.erode(grey, block), (0, 0), 1.5)
    detail = np.clip((contrast - FLAT) / (DETAIL - FLAT), 0, 1)[:, :, None]
    soft = cv2.GaussianBlur(picture, (0, 0), 1.6)
    sharp = picture + SHARPEN * detail * (picture - soft)
    return np.clip(sharp, cv2.erode(picture, block) - HALO, cv2.dilate(picture, block) + HALO)


def lift(picture: np.ndarray) -> np.ndarray:
    """Brighten the shadows and leave the rest as it is."""
    grey = cv2.GaussianBlur(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), (0, 0), 8)
    return picture * (1 + LIFT * np.clip(1 - grey / DARK, 0, 1))[:, :, None]


def clearer(frames: List[np.ndarray]) -> np.ndarray:
    """One clear photo out of several pictures, the newest last."""
    return np.clip(lift(sharpen(enlarge(average(frames)))), 0, 255).round().astype(np.uint8)
