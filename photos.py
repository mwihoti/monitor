"""Photos of what people are doing: one when an activity starts, and more while it goes on.

They are kept next to the recordings. The file name holds the time, person and activity, so the
folder can be browsed without this program.
"""
import logging
import pathlib
import re
import time
from collections import deque
from typing import List, Optional

import cv2
import numpy as np

import doing
import storage

log = logging.getLogger(__name__)

FOLDER = "activity_photos"
GLOB = "activity_*.jpg"
NAME = re.compile(r"activity_(\d{8}_\d{6})_p(\d+)_([a-z0-9-]+)\.jpg")
AGAIN_SECONDS = 60.0        # another photo when the same activity goes on this long
GAP_SECONDS = 5.0           # never more often than this for one person
SHOWN = 12                  # newest photos on the dashboard
MAX_PHOTOS = 3000           # the oldest are deleted beyond this, about a gigabyte
QUALITY = 88


def file_name(now: float, person: int, activity: str) -> str:
    words = re.sub(r"[^a-z0-9]+", "-", activity.lower()).strip("-")
    return f"activity_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}_p{person}_{words}.jpg"


def describe(name: str) -> Optional[dict]:
    """What a file name says, or None when it isn't one of our photos."""
    match = NAME.fullmatch(name)
    if not match:
        return None
    at, person, words = match.groups()
    return {"name": name, "t": time.mktime(time.strptime(at, "%Y%m%d_%H%M%S")),
            "person": int(person), "activity": words.replace("-", " ")}


class ActivityPhotos:
    def __init__(self, store: storage.Storage):
        self.store = store
        self.recent: deque = deque(maxlen=SHOWN)    # paths, oldest first
        try:
            self.recent.extend(sorted(self._folder().glob(GLOB))[-SHOWN:])
        except OSError as exc:
            log.warning("Earlier photos can't be read (%s)", exc)

    def _folder(self) -> pathlib.Path:
        folder = self.store.choose()[0] / FOLDER
        folder.mkdir(exist_ok=True)
        return folder

    @staticmethod
    def due(activity: str, now: float, last: Optional[tuple]) -> bool:
        """`last` is (activity, time) of this person's previous photo."""
        if last is None:
            return True
        same = doing.kind(activity) == doing.kind(last[0])
        return now - last[1] >= (AGAIN_SECONDS if same else GAP_SECONDS)

    def save(self, picture: np.ndarray, now: float, person: int, activity: str) -> Optional[str]:
        """Write one photo and return its name; None when that wasn't possible."""
        ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        if not ok:
            return None
        try:
            folder = self._folder()
            path = folder / file_name(now, person, activity)
            path.write_bytes(data.tobytes())
            for old in sorted(folder.glob(GLOB))[:-MAX_PHOTOS]:
                old.unlink(missing_ok=True)
        except OSError as exc:      # drive unplugged or disk full
            log.warning("Photo not saved (%s)", exc)
            return None
        self.recent.append(path)
        return path.name

    def find(self, name: str) -> Optional[pathlib.Path]:
        """The file for a name shown on the dashboard. Other files are never handed out."""
        return next((p for p in list(self.recent) if p.name == name), None)

    def newest(self) -> List[dict]:
        return [d for d in (describe(p.name) for p in reversed(list(self.recent))) if d]
