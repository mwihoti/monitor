"""Person detection with body keypoints, using the YOLO pose model.

Each person comes back with a tracking ID, a box, and 17 COCO keypoints
(x, y, confidence). The activity rules in activities.py read these keypoints.
"""
import pathlib
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

TRACKER = str(pathlib.Path(__file__).with_name("tracker.yaml"))


@dataclass
class Person:
    track_id: Optional[int]
    box: tuple              # x1, y1, x2, y2 in pixels
    keypoints: np.ndarray   # shape (17, 3): x, y, confidence


def same_body(a: Person, b: Person) -> bool:
    """True when two results have their arms and shoulders in the same places. Somebody who is
    half hidden is sometimes found twice, once as a whole and once in part."""
    both = (a.keypoints[5:13, 2] >= 0.4) & (b.keypoints[5:13, 2] >= 0.4)
    if both.sum() < 3:
        return False
    apart = np.linalg.norm(a.keypoints[5:13, :2] - b.keypoints[5:13, :2], axis=1)[both]
    height = min(a.box[3] - a.box[1], b.box[3] - b.box[1])
    return bool(np.median(apart) < 0.08 * height)


class PoseEstimator:
    def __init__(self, weights: str = "models/pose_openvino_model", conf: float = 0.2,
                 imgsz: tuple = (384, 640)):
        from ultralytics import YOLO

        self.model = YOLO(weights, task="pose")
        self.conf = conf
        self.imgsz = imgsz

    def track(self, frame: np.ndarray) -> List[Person]:
        """Detect and track people in one BGR frame, with keypoints."""
        results = self.model.track(
            frame,
            persist=True,
            tracker=TRACKER,
            conf=self.conf,
            imgsz=self.imgsz,
            verbose=False,
        )
        return self._people(results)

    def find(self, frame: np.ndarray) -> List[Person]:
        """The people in one frame alone, without following them."""
        return self._people(self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False))

    @staticmethod
    def _people(results) -> List[Person]:
        people: List[Person] = []
        for r in results:
            if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
                continue
            boxes = r.boxes
            ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
            kps = r.keypoints.data.cpu().numpy()
            for xyxy, tid, k in zip(boxes.xyxy.tolist(), ids, kps):
                people.append(Person(track_id=tid, box=tuple(int(v) for v in xyxy), keypoints=k))
        return people
