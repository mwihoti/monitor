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
