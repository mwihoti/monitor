"""Glue: frames -> detection -> room label -> annotated video and event log."""
import json
import logging
import pathlib
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import cv2
import numpy as np

import annotate
import detector as det
import scene

log = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    out_dir: pathlib.Path = pathlib.Path("output")
    segment_seconds: float = 60.0      # new video file every N seconds
    scene_every: float = 5.0           # run room classifier every N seconds
    fps: float = 3.0                   # output frame rate
    detector: det.DetectorConfig = None
    room_model: str = "openai/clip-vit-base-patch32"


class Pipeline:
