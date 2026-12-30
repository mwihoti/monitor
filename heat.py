"""Where people spend their time in the room, added up per day.

The picture is divided into cells. While somebody is there, every cell counts the seconds that they
covered it: fully in the middle of the body, less towards the edges. Each room has its own map, so that moving the
camera to another room doesn't mix them up.
"""
import logging
import os
import pathlib
import re
import time
from typing import Iterable, Optional, Sequence

import numpy as np

log = logging.getLogger(__name__)

CELLS = (64, 36)            # across and down
LONGEST = 1.0               # a longer pause between two pictures counts as this many seconds
SAVE_EVERY = 60.0
FOLDER = "heat"
GLOB = "heat_*.npy"
WIDTH = 0.28                # how far a body fills its box, as a share of the box
DAYS = (1, 7)               # periods that can be asked for


def file_name(day: str, room: str) -> str:
    return f"heat_{day}_{re.sub(r'[^a-z0-9]+', '-', room.lower()).strip('-') or 'room'}.npy"


def day_of(t: float) -> str:
    return time.strftime("%Y%m%d", time.localtime(t))


def cover(box: Sequence[float], size: Sequence[int]) -> np.ndarray:
    """How much of each cell a person in this box covers, 0 to 1."""
    across, down = CELLS
    x = (np.arange(across) + 0.5) * size[0] / across
    y = (np.arange(down) + 0.5) * size[1] / down
    x1, y1, x2, y2 = box
    wide = max(WIDTH * (x2 - x1), size[0] / across)
    high = max(WIDTH * (y2 - y1), size[1] / down)
    part = np.outer(np.exp(-0.5 * ((y - (y1 + y2) / 2) / high) ** 2),
                    np.exp(-0.5 * ((x - (x1 + x2) / 2) / wide) ** 2))
    return np.where(part < 0.05, 0, part).astype(np.float32)


class HeatMap:
    def __init__(self, folder: pathlib.Path):
        self.folder = pathlib.Path(folder) / FOLDER
        self.key: Optional[tuple] = None        # (day, room) of the map being filled
        self.cells = np.zeros(CELLS[::-1], np.float32)
        self.before: Optional[float] = None
        self.saved = 0.0
        self.changed = False

    def add(self, boxes: Iterable[Sequence[float]], size: Sequence[int], room: Optional[str], t: float) -> None:
        """Count the time since the last picture for everybody who is there."""
        gap, self.before = min(max(t - (self.before or t), 0.0), LONGEST), t
        key = (day_of(t), room or "room")
        if key != self.key:
            self.save(t)
            self.key, self.cells = key, self._read(self.folder / file_name(*key))
        for box in boxes:
            self.cells += gap * cover(box, size)
            self.changed = True
        if t - self.saved >= SAVE_EVERY:
            self.save(t)

    def save(self, t: float) -> None:
        self.saved = t
        if not self.changed or self.key is None:
            return
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / file_name(*self.key)
            partly = path.with_suffix(".tmp")
            with open(partly, "wb") as file:
                np.save(file, self.cells)
            os.replace(partly, path)
            self.changed = False
        except OSError as exc:
            log.warning("Heat map not saved (%s)", exc)

    @staticmethod
    def _read(path: pathlib.Path) -> np.ndarray:
        try:
            cells = np.load(path, allow_pickle=False)
            if cells.shape == CELLS[::-1]:
                return cells.astype(np.float32)
        except FileNotFoundError:
            pass
        except (OSError, ValueError, EOFError) as exc:
            log.warning("Heat map %s can't be read (%s)", path.name, exc)
        return np.zeros(CELLS[::-1], np.float32)

    def total(self, days: int, now: float) -> dict:
        """The time per cell over the last days, today included, for the room of today."""
        cells = self.cells.copy()
        if self.key:
            for back in range(1, days):
                name = file_name(day_of(now - 86400 * back), self.key[1])
                if (self.folder / name).exists():
                    cells += self._read(self.folder / name)
        return {"cols": CELLS[0], "rows": CELLS[1], "days": days, "room": self.key[1] if self.key else None,
                "most": round(float(cells.max())), "seconds": cells.round().astype(int).ravel().tolist()}

