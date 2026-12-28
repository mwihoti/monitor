"""Step 1 check: connect to the camera and save one frame per interval.

Usage:  .venv/bin/python snapshot.py [count]
"""
import logging
import pathlib
import sys
import time

import cv2

import config
import ingest

OUT = pathlib.Path("snapshots")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    url = config.camera_url()
    logging.info("Connecting to %s", config.redacted(url))
    OUT.mkdir(exist_ok=True)
    saved = 0
    camera = ingest.Camera(url, config.camera_rotation() or 0, config.camera_clock_box())
    for frame in camera.frames(fps=1.0):
        if frame is None:
            continue
        path = OUT / f"frame_{int(time.time())}.jpg"
        cv2.imwrite(str(path), frame)
        logging.info("Saved %s (%dx%d)", path, frame.shape[1], frame.shape[0])
        saved += 1
        if saved >= count:
            break


if __name__ == "__main__":
    main()
