"""Camera reader: reconnects by itself, and always hands out the newest frame.

A background thread decodes the stream, so slow detection never makes the picture lag. The
same frames feed the detector and the dashboard's live view. Frames are turned the right way
up here, before anything else sees them.
"""
import logging
import socket
import subprocess
import threading
import time
from collections import deque
from typing import Iterator, List, Optional, Tuple
from urllib.parse import urlsplit

import cv2
import numpy as np

log = logging.getLogger(__name__)

ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}


RETRY_SECONDS = 5.0
SMALL = 4                   # pictures are kept this many times smaller for tracing movement
TRACED = 10                 # so many of them, half a second
CLIP_SECONDS = 3.0          # small colour pictures are kept this long, to recognise movements such as dancing
CLIP_STEP = 0.09            # seconds between two of them
LONGEST_RETRY = 60.0        # a camera that keeps failing is left alone this long between two tries
UNREACHABLE = "unreachable"     # nothing answers at the camera's address
SILENT = "silent"               # the camera answers but sends no picture


def pause_after(failures: int, first: float = RETRY_SECONDS) -> float:
    """Seconds to wait after so many failures in a row. It doubles each time, because small cameras
    choke on connections that are opened over and over."""
    return min(first * 2 ** max(failures - 1, 0), LONGEST_RETRY)


def what_is_wrong(url: str, timeout: float = 4.0) -> str:
    """Why there is no picture: does the camera answer at all? One whose video server hangs may
    refuse connections and still answer a ping."""
    try:
        at = urlsplit(url)
        host, port = at.hostname, at.port or 554
        if not host:
            return UNREACHABLE
        try:
            socket.create_connection((host, port), timeout).close()
            return SILENT
        except ConnectionRefusedError:      # somebody is there to refuse
            return SILENT
        except OSError:
            return SILENT if answers_ping(host) else UNREACHABLE
    except ValueError:
        return UNREACHABLE


def answers_ping(host: str) -> bool:
    try:
        return subprocess.run(["ping", "-c", "2", "-W", "2", "--", host], capture_output=True, timeout=8,
                              check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def orient(frame: np.ndarray, degrees: int, clock_box: Optional[Tuple[int, ...]] = None) -> np.ndarray:
    """Rotate a frame clockwise. The camera prints its clock upright whatever way it is
    mounted, so with 180 degrees the clock area (x1, y1, x2, y2) is turned back to stay readable."""
    code = ROTATIONS[degrees]
    if code is None:
        return frame
    out = cv2.rotate(frame, code)
    if degrees == 180 and clock_box:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = clock_box
        if 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h:
            out[h - y2:h - y1, w - x2:w - x1] = frame[y1:y2, x1:x2]
    return out


def smaller(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(frame, None, fx=1 / SMALL, fy=1 / SMALL, interpolation=cv2.INTER_AREA)


def small_grey(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(smaller(frame), cv2.COLOR_BGR2GRAY)


class Camera:
    """Reads the stream in a thread and keeps only the newest frame."""

    def __init__(self, url: str, rotate: int = 0, clock_box: Optional[Tuple[int, ...]] = None,
                 retry_seconds: float = RETRY_SECONDS):
        self.url, self.rotate, self.clock_box = url, rotate, clock_box
        self.retry_seconds = retry_seconds
        self.online = False
        self.trouble: Optional[str] = None       # UNREACHABLE or SILENT while there is no picture
        self._frame: Optional[np.ndarray] = None
        self._seq = 0
        self._small: deque = deque(maxlen=TRACED)       # (time, small grey copy) of the newest pictures
        self._clip: deque = deque()     # (time, small colour copy) of the last seconds
        self._cond = threading.Condition()
        threading.Thread(target=self._read, name="camera", daemon=True).start()

    def _read(self) -> None:
        failures = 0
        while True:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10_000])
            if cap.isOpened():
                log.info("Stream connected")
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    failures, self.trouble = 0, None
                    frame = orient(frame, self.rotate, self.clock_box)
                    colour, now = smaller(frame), time.time()
                    small = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
                    with self._cond:
                        self._small.append((now, small))
                        self._keep(now, colour)
                        self._frame, self.online = frame, True
                        self._seq += 1
                        self._cond.notify_all()
            self.online = False
            cap.release()
            failures += 1
            self.trouble = what_is_wrong(self.url)
            pause = pause_after(failures, self.retry_seconds)
            log.warning("No camera stream (%s); retrying in %.0fs", self.trouble, pause)
            time.sleep(pause)

    def _keep(self, now: float, colour: np.ndarray) -> None:
        """Add a picture to the clip, unless the last one is hardly older."""
        if not self._clip or now - self._clip[-1][0] >= CLIP_STEP:
            self._clip.append((now, colour))
        while now - self._clip[0][0] > CLIP_SECONDS:
            self._clip.popleft()

    def clip(self) -> List[Tuple[float, np.ndarray]]:
        """Small colour copies of the last seconds with their times, the newest last."""
        with self._cond:
            return list(self._clip)

    def traces(self, frame: Optional[np.ndarray] = None) -> List[Tuple[float, np.ndarray]]:
        """Small grey copies of the last pictures with their times, the newest last. With a `frame`
        they end at that one, even when newer ones have come in since."""
        with self._cond:
            kept = list(self._small)
        if frame is None or not kept:
            return kept
        # The frame may be a few pictures old by now: find it by comparing.
        wanted = small_grey(frame)
        for i in range(len(kept) - 1, -1, -1):
            if np.array_equal(kept[i][1], wanted):
                return kept[:i + 1]
        return []

    def latest(self, after: int = -1, timeout: float = 5.0) -> Tuple[int, Optional[np.ndarray]]:
        """Newest (sequence, frame) after sequence `after`; the frame is None on timeout.
        Callers must not modify the frame: it is shared."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > max(after, 0), timeout):
                return after, None
            return self._seq, self._frame

    def frames(self, fps: float) -> Iterator[Optional[np.ndarray]]:
        """Yield the newest frame at up to `fps`. Yields None while the camera is offline."""
        seq, due = -1, time.monotonic()
        while True:
            time.sleep(max(0.0, due - time.monotonic()))
            due = max(due + 1.0 / fps, time.monotonic())
            seq, frame = self.latest(seq)
            yield frame
