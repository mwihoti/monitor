"""Object detection and tracking with Ultralytics.

Three backends:
- "openvino": YOLOE-26s with the names in vocabulary.py, built by export_models.py. The default.
- "yolo11n": COCO's 80 classes.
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


FLAT_THINGS = {"laptop", "keyboard"}    # never much taller than wide
SMALL_THINGS = {"phone", "mouse", "pen", "watch", "cup"}
SMALL_SHARE = 0.04                      # and these never fill more of the picture than this


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple  # x1, y1, x2, y2 in pixels
    track_id: Optional[int] = None


@dataclass
class DetectorConfig:
    backend: str = "openvino"
    weights: str = "models/objects_openvino_model"
    conf: float = 0.3
    imgsz: int = 640
    vocab: List[str] = field(default_factory=lambda: list(DEFAULT_VOCAB))


class Detector:
    def __init__(self, cfg: DetectorConfig):
        from ultralytics import YOLO, YOLOWorld

        self.cfg = cfg
        self.names = {}
        if cfg.backend == "openvino":
            import vocabulary

            self.names = vocabulary.PROMPTS
            self.model = YOLO(cfg.weights, task="segment")
        elif cfg.backend == "yolo-world":
            self.model = YOLOWorld(cfg.weights)
            self.model.set_classes(cfg.vocab)
        elif cfg.backend == "yolo11n":
            self.model = YOLO(cfg.weights)
        else:
            raise ValueError(f"unknown backend: {cfg.backend}")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run detection and tracking on one BGR frame."""
        results = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.cfg.conf,
            imgsz=self.cfg.imgsz,
            verbose=False,
        )
        out: List[Detection] = []
        for r in results:
            names = r.names
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
            for xyxy, conf, cls, tid in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.int().tolist(), ids
            ):
                out.append(
                    Detection(
                        label=names[cls],
                        conf=float(conf),
                        box=tuple(int(v) for v in xyxy),
                        track_id=tid,
                    )
                )
        return out


def summarize(dets: List[Detection]) -> dict:
    """Count detections per label, e.g. {'person': 2, 'chair': 3}."""
    counts: dict = {}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
