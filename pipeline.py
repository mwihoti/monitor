"""Glue: frames -> detection -> room label -> annotated video and event log."""
import json
import logging
import pathlib
import time
from dataclasses import dataclass
from typing import Iterable, Optional

import cv2
import numpy as np

import activities
import annotate
import detector as det
import pose as posemod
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
    pose: bool = True                  # track people and their activities
    pose_weights: str = "yolo11n-pose.pt"


class Pipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        self.detector = det.Detector(cfg.detector or det.DetectorConfig())
        self.rooms = None
        if cfg.room_model and cfg.room_model.lower() != "none":
            try:
                self.rooms = scene.RoomClassifier(cfg.room_model)
            except Exception as exc:  # no network or model cache: fall back to object cues
                log.warning("Room model unavailable (%s); using object cues only", exc)
        self.room: Optional[str] = None
        self.room_conf: Optional[float] = None
        self.last_scene_t = -1e9
        self.writer: Optional[cv2.VideoWriter] = None
        self.segment_started = 0.0
        self.events = open(cfg.out_dir / "events.jsonl", "a", encoding="utf-8")
        self.last_kinds: frozenset = frozenset()
        self.pose = posemod.PoseEstimator(cfg.pose_weights) if cfg.pose else None
        self.acts = activities.ActivityTracker()
        self.person_activity: dict = {}
        self.alert_until = 0.0

    def _open_segment(self, frame: np.ndarray, now: float) -> None:
        self._close_segment()
        h, w = frame.shape[:2]
        path = self.cfg.out_dir / f"room_{time.strftime('%Y%m%d_%H%M%S', time.localtime(now))}.mp4"
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                      self.cfg.fps, (w, h))
        self.segment_started = now
        self.segment_path = path
        log.info("Recording %s", path)

    def _close_segment(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            log.info("Closed %s", self.segment_path)

    def _log_event(self, kind: str, **data) -> None:
        rec = {"t": time.time(), "kind": kind, **data}
        self.events.write(json.dumps(rec) + "\n")
        self.events.flush()

    def process(self, frame: np.ndarray, now: float, fps: Optional[float] = None) -> np.ndarray:
        dets = self.detector.detect(frame)
        people = self.pose.track(frame) if self.pose else []
        # With pose on, people come from the pose model (they carry keypoints and IDs),
        # so the object detector's person boxes are dropped to avoid duplicates.
        objects = [d for d in dets if d.label != "person"] if self.pose else dets
        counts = det.summarize(objects)
        if people:
            counts["person"] = len(people)
            counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

        if now - self.last_scene_t >= self.cfg.scene_every:
            self.last_scene_t = now
            hint = scene.room_from_objects(counts)
            if self.rooms is not None:
                room, conf = self.rooms.update(frame)
            else:
                room, conf = hint, None
            if room != self.room:
                self._log_event("room", room=room, confidence=None if conf is None else round(conf, 3),
                                hint=hint)
            self.room, self.room_conf = room, conf

        kinds = frozenset(counts)
        if kinds != self.last_kinds:
            self._log_event("objects", counts=counts)
            self.last_kinds = kinds

        for person in people:
            if person.track_id is None:
                continue
            upd = self.acts.update(person.track_id, now, person.keypoints)
            if self.person_activity.get(person.track_id) != upd.activity:
                self._log_event("activity", person=person.track_id, activity=upd.activity)
                self.person_activity[person.track_id] = upd.activity
            if upd.fall:
                self._log_event("fall", person=person.track_id)
                self.alert_until = now + 5.0
                log.warning("Possible fall: person #%s", person.track_id)

        alert = "FALL DETECTED" if now < self.alert_until else None
        drawn = annotate.draw(frame, objects, room=scene.pretty(self.room or "unknown"),
                              room_conf=self.room_conf, fps=fps, alert=alert)
        for person in people:
            annotate.draw_person(drawn, person.box, person.track_id,
                                 self.person_activity.get(person.track_id), person.keypoints)
        if self.writer is None or now - self.segment_started >= self.cfg.segment_seconds:
            self._open_segment(drawn, now)
        self.writer.write(drawn)
        return drawn

    def run(self, frames: Iterable[np.ndarray], max_seconds: Optional[float] = None) -> None:
        start = time.time()
        last = start
        try:
            for frame in frames:
                now = time.time()
                fps = 1.0 / max(now - last, 1e-6)
                last = now
                self.process(frame, now, fps=fps)
                if max_seconds is not None and now - start >= max_seconds:
                    break
        finally:
            self._close_segment()
            self.events.close()
