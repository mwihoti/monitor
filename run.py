"""Run the room monitor.

Examples:
  .venv/bin/python run.py                          # live camera, from .env
  .venv/bin/python run.py --source clip.mp4        # recorded file, for testing
  .venv/bin/python run.py --max-seconds 120 --backend yolo-world
"""
import argparse
import logging
import pathlib

import config
import detector as det
import ingest
import pipeline as pl


def frames_from_file(path: str, fps: float):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(int(round(src_fps / fps)), 1)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield frame
        i += 1
    cap.release()
