"""Write H.264 recordings through ffmpeg: much smaller than mp4v, and they play in a browser.

Files are written as fragmented MP4, so a recording cut short by a power loss or an unplugged
drive still plays up to that point.
"""
import logging
import pathlib
import shutil
import subprocess
import threading
import time
from typing import Optional

import numpy as np

import storage

log = logging.getLogger(__name__)


class Recorder:
    def __init__(self, store: storage.Storage, fps: float, segment_seconds: float, live: bool = True):
        self.store, self.fps, self.segment_seconds, self.live = store, fps, segment_seconds, live
        self.proc: Optional[subprocess.Popen] = None
        self.path: Optional[pathlib.Path] = None
        self.where: Optional[str] = None
        self.size = None
        self.started = 0.0
        self.retry_at = 0.0
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is needed for recording (use --no-record to run without it)")

    def write(self, frame: np.ndarray, now: float) -> None:
        size = (frame.shape[1], frame.shape[0])
        if self.proc is None and now < self.retry_at:
            return
        try:
            if self.proc is None or size != self.size or now - self.started >= self.segment_seconds:
                self._open(size, now)
            self.proc.stdin.write(frame.tobytes())
        except OSError as exc:       # drive unplugged, disk full, or ffmpeg stopped
            log.warning("Recording interrupted (%s); starting a new file", exc)
            self.close()
            self.retry_at = now + 5.0

