"""Object detection and tracking with Ultralytics.

Three backends:
- "openvino": YOLOE-26s with the names in vocabulary.py, built by export_models.py. The default.
- "yolo11n": COCO's 80 classes.
- "yolo-world": open vocabulary. Set ROOM_VOCAB to any list of names.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

import geometry

DEFAULT_VOCAB = [
    "person", "chair", "couch", "bed", "dining table", "table", "desk", "tv",
    "laptop", "keyboard", "mouse", "cell phone", "book", "clock", "vase",
    "potted plant", "lamp", "refrigerator", "oven", "sink", "toilet", "bottle",
    "cup", "bowl", "backpack", "handbag", "suitcase", "cat", "dog", "teddy bear",
    "pillow", "rug", "curtain", "window", "door", "shelf", "picture frame",
]


FLAT_THINGS = {"laptop", "keyboard"}    # never much taller than wide
SMALL_THINGS = {"phone", "mouse", "pen", "watch", "cup", "can", "glass", "remote", "spoon", "fork",
                "switch", "socket", "scissors"}
SMALL_SHARE = 0.04                      # and these never fill more of the picture than this


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple  # x1, y1, x2, y2 in pixels
    track_id: Optional[int] = None
    also: Dict[str, float] = field(default_factory=dict)    # other names given to the same thing
    outline: list = field(default_factory=list)     # corners of its edge, [x, y] in pixels
    weak: bool = False      # too uncertain to be a new thing, but enough to say a known one is still there


@dataclass
class DetectorConfig:
    backend: str = "openvino"
    weights: str = "models/objects_openvino_model"
    conf: float = 0.3
    weak: float = 0.15      # less certain finds only confirm things that are already known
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

    def detect(self, frame: np.ndarray, weak: bool = False) -> List[Detection]:
        """Find objects in one BGR frame. Tracking over time is done by memory.ObjectMemory. With
        `weak`, finds that are too uncertain to stand alone are included and marked."""
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Find objects in one BGR frame. Tracking over time is done by memory.ObjectMemory."""
        size = (384, 640) if self.cfg.backend == "openvino" else self.cfg.imgsz
        result = self.model.predict(frame, conf=self.cfg.conf, imgsz=size, verbose=False)[0]
        found: List[Detection] = []
        area = frame.shape[0] * frame.shape[1]
        outlines = self._outlines(result, frame.shape)
        for xyxy, conf, cls, outline in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(),
                                            result.boxes.cls.int().tolist(), outlines):
            name = result.names[cls]
            x1, y1, x2, y2 = box = tuple(int(v) for v in xyxy)
            label = self.names.get(name, name)
            if label in FLAT_THINGS and y2 - y1 > 1.5 * (x2 - x1):
                continue
            if label in SMALL_THINGS and (x2 - x1) * (y2 - y1) > SMALL_SHARE * area:
                continue
            found.append(Detection(label=label, conf=float(conf), box=box,
                                   outline=geometry.simplify(outline)))
        return drop_duplicates(found)

    @staticmethod
    def _outlines(result, shape: tuple) -> list:
        """The edge of every thing found, in pixels of the frame."""
        if result.masks is None:
            return [[]] * len(result.boxes)
        from ultralytics.utils.ops import scale_coords

        masks = result.masks.data.cpu().numpy()
        return [scale_coords(masks.shape[1:], geometry.largest_part(m), shape) for m in masks]


def drop_duplicates(dets: List[Detection], overlap: float = 0.7) -> List[Detection]:
    """Keep one box when several cover the same thing, under the most confident name. The other
    names are remembered in `also`, because they are evidence too. A part that carries the same name
    as the whole (a chair's back inside the chair) is dropped."""
    from memory import inside, iou

    kept: List[Detection] = []
    for d in sorted(dets, key=lambda d: -d.conf):
        same = next((k for k in kept if iou(d.box, k.box) >= overlap), None)
        if same is not None:
            if d.label != same.label:
                same.also[d.label] = max(same.also.get(d.label, 0.0), d.conf)
        elif not any(d.label == k.label and inside(d.box, k.box) > 0.8 for k in kept):
            kept.append(d)
    return kept


def summarize(dets: List[Detection]) -> dict:
    """Count detections per label, e.g. {'person': 2, 'chair': 3}."""
    counts: dict = {}
    for d in dets:
        counts[d.label] = counts.get(d.label, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
