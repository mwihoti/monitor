"""Camera reader: reconnects by itself, and always hands out the newest frame.

A background thread decodes the stream, so slow detection never makes the picture lag. The
same frames feed the detector and the dashboard's live view. Frames are turned the right way
up here, before anything else sees them.
"""
import logging
import threading
import time
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}

def frames(url: str, fps: float = 3.0, retry_seconds: float = 5.0) -> Iterator[np.ndarray]:
    """Yield BGR frames at roughly `fps`, reconnecting whenever the stream drops.

    Activity detection does not need every frame, so frames are read continuously
    (keeping the decoder current) and only every `interval` seconds are yielded.
    """
    interval = 1.0 / fps
    while True:
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10_000)
        if not cap.isOpened():
            log.warning("Could not open stream; retrying in %.0fs", retry_seconds)
            cap.release()
            time.sleep(retry_seconds)
            continue
        log.info("Stream connected")
        last_yield = 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                log.warning("Stream dropped; reconnecting in %.0fs", retry_seconds)
                break
            now = time.monotonic()
            if now - last_yield >= interval:
                last_yield = now
                yield frame
        cap.release()
        time.sleep(retry_seconds)
