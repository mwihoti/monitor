"""Object detection and tracking with Ultralytics.

Two backends:
- "yolo11n": COCO's 80 classes. Fastest; the default.
- "yolo-world": open vocabulary. Set ROOM_VOCAB to any list of names.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

DEFAULT_VOCAB = [
    "person", "chair", "couch", "bed", "dining table", "table", "desk", "tv",
    "laptop", "keyboard", "mouse", "cell phone", "book", "clock", "vase",
    "potted plant", "lamp", "refrigerator", "oven", "sink", "toilet", "bottle",
    "cup", "bowl", "backpack", "handbag", "suitcase", "cat", "dog", "teddy bear",
    "pillow", "rug", "curtain", "window", "door", "shelf", "picture frame",
]


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple  # x1, y1, x2, y2 in pixels
    track_id: Optional[int] = None


@dataclass
class DetectorConfig:
    backend: str = "yolo11n"
    weights: str = "yolo11n.pt"
    conf: float = 0.3
    imgsz: int = 640
    vocab: List[str] = field(default_factory=lambda: list(DEFAULT_VOCAB))


class Detector:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO, YOLOWorld

        self.cfg = cfg
        if cfg.backend == "yolo-world":
            self.model = YOLOWorld(cfg.weights)
            self.model.set_classes(cfg.vocab)
        elif cfg.backend == "yolo11n":
            self.model = YOLO(cfg.weights)
        else:
            raise ValueError(f"unknown backend: {cfg.backend}")
