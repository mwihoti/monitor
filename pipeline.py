"""Glue: frames -> objects, people, activities, room -> dashboard, recording and event log.

To stay light, each model runs only as often as it is useful: people are followed on every
frame while something is moving and once a second when the room is still, objects are looked up
every second or two, faces about once a second, and the room a few times a minute.

The slow models run beside all this, in later.py, so that hands are followed even while a busy laptop
needs a second or two to look for objects.
"""
import json
import logging
import pathlib
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np

import actions
import activities
import annotate
import behaviour
import bodyparts
import clearer
import condition
import detector as det
import episodes
import face as facemod
import flow
import geometry
import hands as handsmod
import heat
import holding
import ingest
import later
import legs
import memory
import moves
import naming
import orientation
import photos
import pose as posemod
import predict
import recorder
import retention
import scene
import scenery
import shapes
import status as statusfile
import storage
import teach
import touch
import wearing

log = logging.getLogger(__name__)

ACTIVE_LEVEL = 0.002        # share of the picture that must change to count as activity
ACTIVE_SECONDS = 8.0        # stay at full speed this long after the last movement
BACK_SECONDS = 120.0        # someone alone who returns within this keeps their number
SHAPE_HITS = 6              # a shape is a new person when seen this often within SHAPE_SECONDS
SHAPE_SECONDS = 3.0
NO_BODY_SECONDS = 45.0      # a shape that never shows a body for this long is not a person
LEFT_SECONDS = 15.0         # a person unseen this long has left
TAUGHT_EVERY = 0.5          # look at one of the things that somebody named this often
GESTURE_GAP = 10.0          # log the same gesture again only after this long
TOUCH_GAP = 20.0            # log touching the same thing again only after this long
MOTION_GAP = 3.0            # log at most one hand movement per person this often
CONCLUSIONS = 20            # so many are kept for the screen
SHOWN_SECONDS = 2.0         # stop drawing a person this long after they were last seen
FACE_SEARCH = 1.8           # look for the face in a square this many head sizes wide
SURE_HAT = 0.55             # hats less certain than this may just be hair
UPRIGHT_SOON = 1.5          # look again this soon while it isn't clear which way up the picture is
UPRIGHT_WAIT = 45.0         # but don't hold activities and photos back for longer than this
HAND_REST = 1.0             # after reading hands, rest this many times as long as that took
HELD_REACH = 0.6            # something this many body sizes around a hand may be held by it
HIDDEN_SECONDS = 1.0        # after this without a skeleton, the object detector may vouch for them


@dataclass
class PipelineConfig:
    out_dir: pathlib.Path = pathlib.Path("output")     # event log and status file
    segment_seconds: float = 300.0
    fps: float = 4.0
    detector: det.DetectorConfig = field(default_factory=det.DetectorConfig)
    room_model: str = "openai/clip-vit-base-patch32"
    room_min_confidence: float = scene.MIN_ROOM_CONFIDENCE
    pose: bool = True
    faces: bool = True
    second_opinion: bool = True     # compare close-ups of things with their names
    hands: bool = True
    pose_weights: str = "models/pose_openvino_model"
    retention_days: float = 7.0
    record: bool = True
    photos: bool = True         # keep photos of what people do
    clear_photos: bool = True   # make them from several pictures, so that they are sharper
    storage: Optional[storage.Storage] = None
    live: bool = True
    beside: bool = False        # run the slow models beside the rest; for a live camera
    status_every: float = 5.0
    scene_every: float = 15.0
    objects_every: float = 1.5
    objects_every_still: float = 5.0
    people_every_still: float = 1.0
    face_every: float = 0.7
    hands_every: float = 0.3
    upright_every: float = 20.0


class Pipeline:
    messenger = None            # a telegram.Messenger, for news on the phone

    def __init__(self, cfg: PipelineConfig, publish: Optional[Callable[[dict], None]] = None,
                 turn: Optional[Callable[[], None]] = None):
        self.cfg = cfg
        self.publish = publish
        self.turn = turn        # turns the camera picture upside down; None when it is fixed
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        self.store = cfg.storage or storage.Storage(cfg.out_dir)
        self.detector = det.Detector(cfg.detector)
        self.pose = posemod.PoseEstimator(cfg.pose_weights) if cfg.pose else None
        self.faces = None
        if cfg.pose and cfg.faces:
            try:
                self.faces = facemod.FaceReader()
            except Exception as exc:
                log.warning("Face model unavailable (%s); no expressions", exc)
        self.hands = None
        if cfg.pose and cfg.hands:
            try:
                self.hands = handsmod.HandReader()
            except Exception as exc:
                log.warning("Hand model unavailable (%s); no hand signs", exc)
        self.view = scenery.RoomView()
        self.rooms = None
        if cfg.room_model and cfg.room_model.lower() != "none":
            try:
                self.rooms = scene.RoomClassifier(cfg.room_model)
            except Exception as exc:  # no network or model cache: fall back to object cues
                log.warning("Room model unavailable (%s); using object cues only", exc)
        self.condition = condition.RoomCondition(self.rooms) if self.rooms else None
        self.namer = None
        if self.rooms and cfg.second_opinion and cfg.detector.backend == "openvino":
            self.namer = naming.SecondOpinion(self.rooms, self.detector.names)
        self.headphones = wearing.HeadphoneCheck(self.rooms) if self.rooms else None
        self.holding = None
        if cfg.pose and cfg.hands:
            try:
                self.holding = holding.HandCheck(self.rooms)
            except Exception as exc:
                log.warning("Holding model unavailable (%s); run export_models.py to see what hands hold", exc)
        self.legs = None
        if cfg.pose and pathlib.Path(legs.WEIGHTS).exists():
            self.legs = legs.LegCheck()
        elif cfg.pose:
            log.warning("No large body model; run export_models.py to see lifted legs better")
        self.moves = None
        if cfg.pose and moves.MODEL.exists():
            self.moves = moves.MoveCheck()
        elif cfg.pose:
            log.warning("No video model; run export_models.py to recognise dancing")
        self.episodes = episodes.Episodes()
        self.conclusions: deque = deque(maxlen=CONCLUSIONS)
        self.clip: Callable[[], list] = list    # the camera's pictures of the last seconds
        self.later = later.Later(wait=not cfg.beside)
        self.watching = later.Later(wait=not cfg.beside)    # the video model is quick, so it needn't queue for the slow ones
        self.searched = None            # the picture that was last searched for objects, and its time
        self.turned = False             # the picture was turned while this frame was looked at
        self.judged = (None, None)      # how organized and how clean the room looks
        self.known_room: Optional[str] = None       # the last room that was recognised
        self.recorder = (recorder.Recorder(self.store, cfg.fps, cfg.segment_seconds, cfg.live)
                         if cfg.record else None)
        self.photos = photos.ActivityPhotos(self.store) if cfg.photos else None
        self.frames = clearer.RecentFrames() if cfg.photos and cfg.clear_photos else None
        self.darkroom = ThreadPoolExecutor(1, "photos")     # a clear photo takes half a second
        self.developing: list = []      # (photo being made, what to log once it is there)
        self.trouble: Callable[[], Optional[str]] = lambda: None        # why there is no picture
        self.offline = False
        self.first_frame_t: Optional[float] = None
        self.upright = orientation.UprightCheck(
            lambda image: sum(d.conf for d in self.detector.detect(image)))
        self.motion = memory.MotionMap()
        self.arrows = flow.MovementArrows()
        self.predictor = predict.Predictor(cfg.out_dir / "predictions.json")
        self.traces: Callable[[np.ndarray], list] = lambda frame: []    # the camera's pictures in between
        self.heat = heat.HeatMap(cfg.out_dir)
        self.ruler = None       # a ruler.Ruler, when the dashboard is there to measure with
        self.taught = teach.Taught(cfg.out_dir)     # the things that somebody named
        self.objects = self._new_memory()
        self.empty_room = shapes.EmptyRoom()
        self.shape_times: deque = deque()       # when unexplained shapes were seen
        self.gone: Dict[int, memory.Subject] = {}       # people who left lately
        self.acts = activities.ActivityTracker()
        self.people: Dict[int, memory.Subject] = {}     # by our own number
        self.numbers: Dict[int, int] = {}               # tracker ID -> our number
        self.next_number = 1
        self.room: Optional[str] = None
        self.room_conf: Optional[float] = None
        self.alert_until = 0.0
        self.due: Dict[str, float] = {}
        self.last_motion_t = -1e9
        self.recent: deque = deque(maxlen=60)
        self.event_id = 0
        self.speed: deque = deque(maxlen=20)
        self.disk: dict = {}
        self.last_frame_t: Optional[float] = None
        self.events = open(cfg.out_dir / "events.jsonl", "a", encoding="utf-8")

    def _is_due(self, name: str, now: float, every: float) -> bool:
        if now < self.due.get(name, -1e9):
            return False
        self.due[name] = now + every
        return True

    def _log_event(self, now: float, kind: str, text: str, **data) -> None:
        self.events.write(json.dumps({"t": now, "kind": kind, **data}) + "\n")
        self.events.flush()
        self.event_id += 1
        self.recent.append({"id": self.event_id, "t": now, "kind": kind, "text": text})
        if self.messenger:
            self.messenger.event(now, kind, text, data.get("person", 0))

    def _mark(self, what: str) -> None:
        """Log that the monitor starts or stops, so that the diary doesn't take a restart for somebody staying."""
        self.events.write(json.dumps({"t": time.time(), "kind": "monitor", "what": what}) + "\n")
        self.events.flush()

    # --- one frame -------------------------------------------------------------------------

    def process(self, frame: np.ndarray, now: float) -> None:
        self.last_frame_t = now
        self.turned = False
        self.later.collect()
        self.watching.collect()
        if self.turned:         # this frame is still the wrong way up
            return
        self.first_frame_t = self.first_frame_t or now
        if self.frames:
            self.frames.add(frame)
        present = any(s.skeletons >= 3 for s in self._confirmed(now, LEFT_SECONDS))
        if self.motion.update(frame, empty=not present) >= ACTIVE_LEVEL or present:
            self.last_motion_t = now
        greys = self.traces(frame) or [(now, ingest.small_grey(frame))]
        self.arrows.update(greys, ingest.SMALL, self.motion.by_itself())
        active = now - self.last_motion_t < ACTIVE_SECONDS

        if self.turn and self._is_due("upright", now, self.cfg.upright_every):
            self._check_upright(frame, now)
            if self.turned:
                return

        if self.pose and (active or self._is_due("people", now, self.cfg.people_every_still)):
            self._see_people(frame, now)
        self._see_shapes(frame, now, empty=not present)
        if self._is_due("objects", now, self.cfg.objects_every) if active else \
                self._is_due("objects_still", now, self.cfg.objects_every_still):
            self._see_objects(frame, now)
        if self._is_due("taught", now, TAUGHT_EVERY):
            self._see_taught(frame, now)
        self._check_name(now)
        self._check_headphones(frame, now)
        self._check_holding(frame, now)
        self._check_legs(frame, now)
        self._check_moves(frame, now)
        if self._is_due("room", now, self.cfg.scene_every):
            self._see_room(frame, now)
        self._judge_room(frame, now)
        self._read_hands(frame, now)
        self._read_faces(frame, now)
        self._look_ahead(greys, now)
        self.heat.add([s.box for s in self._confirmed(now)], (frame.shape[1], frame.shape[0]),
                      self._room_name(), now)
        self._log_activities(now)
        self._take_photos(frame, now)
        if self.recorder:
            self.recorder.write(self._draw(frame, now), now)

    def _look_ahead(self, greys: list, now: float) -> None:
        """Work out where hands and people will be a moment later."""
        here = [s for s in self._confirmed(now) if s.last_seen == now and not s.hidden]
        for s in here:
            self.predictor.see(s.number, s.keypoints, s.box, now, greys, ingest.SMALL)
        self.predictor.forget(list(self.people))

    def _right_way_up(self, now: float) -> bool:
        """Can what the body does be trusted? In a picture that is upside down everybody seems to be
        lying down. A view with nothing recognisable never settles, so this doesn't wait for ever."""
        if not self.turn or (self.upright.settled and not self.upright.doubtful):
            return True
        return not self.upright.doubtful and now - self.first_frame_t > UPRIGHT_WAIT

    def _check_upright(self, frame: np.ndarray, now: float) -> None:
        self.later.ask("upright", lambda: self.upright.check(frame), lambda wrong: self._know_upright(wrong, now))

    def _know_upright(self, wrong: bool, now: float) -> None:
        """Turn the picture if it is upside down, and forget what was seen the wrong way up."""
        if not wrong:
            if self.upright.doubtful or not self.upright.settled:
                self.due["upright"] = now + UPRIGHT_SOON
            return
        self.turned = True
        self.later.forget()
        self.watching.forget()
        self.turn()
        if self.frames:
            self.frames.clear()
        self.motion, self.searched = memory.MotionMap(), None
        self.objects = self._new_memory()
        self.taught.start_over()
        self.acts, self.people, self.numbers = activities.ActivityTracker(), {}, {}
        self.empty_room, self.gone = shapes.EmptyRoom(), {}
        self.arrows = flow.MovementArrows()
        self.predictor.forget([])
        self._log_event(now, "camera", "Picture was upside down; turned it the right way up")

    def _see_objects(self, frame: np.ndarray, now: float) -> None:
        self.later.ask("objects", lambda: self.detector.detect(frame, weak=True),
                       lambda dets: self._know_objects(dets, frame, now))

    def _know_objects(self, dets: List[det.Detection], frame: np.ndarray, now: float) -> None:
        """Take in what was found in the picture of the time `now`."""
        self.searched = (frame, now)
        if self.pose:       # people come from the pose model, which also gives keypoints
            self._vouch([d.box for d in dets if d.label == "person" and not d.weak], now)
            dets = [d for d in dets if d.label != "person" and not self._is_hair(d) and not self._on_a_head(d)]
        appeared, left = self.objects.update(dets, now, [s.box for s in self._confirmed(now)], self._hands_now(now))
        if appeared or left:
            text = "; ".join(filter(None, [
                appeared and "Now visible: " + ", ".join(appeared),
                left and "No longer visible: " + ", ".join(left)]))
            self._log_event(now, "objects", text, appeared=appeared, left=left, counts=self.counts())

    def _new_memory(self) -> memory.ObjectMemory:
        objects = memory.ObjectMemory(checked=self.namer is not None)
        objects.taught = self.taught
        return objects

    def _see_taught(self, frame: np.ndarray, now: float) -> None:
        """Check whether the things that somebody named are still where they were."""
        words = {"gone": "The {} is gone", "back": "The {} is back", "moved": "The {} was moved"}
        for what, name in self.taught.look(frame, [s.box for s in self._shown(now)], now):
            self._log_event(now, "objects", words[what].format(name), thing=name, what=what)

    def _check_name(self, now: float) -> None:
        """Get a second opinion on one thing. The close-up is cut from the picture in which things were
        found, because by now they may be elsewhere or have somebody in front of them."""
        if self.namer is None or self.searched is None or not self.later.free("name"):
            return
        frame, then = self.searched
        self.objects.room = self._room_name()
        people = [s.box for s in self._shown(now)]
        thing = naming.next_to_check(self.objects.items, then, people)
        if thing is not None:
            box, looks = thing.box, thing.looks
            self.later.ask("name", lambda: self.namer.compare(frame, box, looks),
                           lambda fits: self.objects.check(thing, fits, now))

    def _check_headphones(self, frame: np.ndarray, now: float) -> None:
        """See now and then whether somebody wears headphones. A hand on the head would cover them."""
        if self.headphones is None or not self.later.free("headphones"):
            return
        for s in self._confirmed(now):
            found = s.behaviour.head
            if s.last_seen != now or found is None or s.own.on_head(now) \
                    or not self._is_due(f"headphones{s.number}", now, wearing.CHECK_SECONDS):
                continue
            picture = wearing.cut_out(frame, found)
            if picture is not None:
                self.later.ask("headphones", lambda: self.headphones.compare(picture),
                               lambda score: self._know_headphones(s, score, now))
                return

    def _know_headphones(self, s: memory.Subject, score: float, now: float) -> None:
        before = s.headphones.on
        s.headphones.add(score)
        if s.headphones.on != before:
            what = "is wearing headphones" if s.headphones.on else "took the headphones off"
            self._log_event(now, "objects", f"Person {s.number} {what}", person=s.number, thing="headphones",
                            what="on" if s.headphones.on else "off")

    def _check_holding(self, frame: np.ndarray, now: float) -> None:
        """See what is in somebody's hands and on their wrists, and whether they eat."""
        if self.holding is None or not self.later.free("holding"):
            return
        for s in self._confirmed(now):
            found = s.behaviour.head
            if s.last_seen == now and found is not None and self._is_due(f"holding{s.number}", now, holding.EVERY):
                self.later.ask("holding", lambda: self.holding.look(frame, found),
                               lambda looks: self._know_holding(s, looks, now))
                return

    def _know_holding(self, s: memory.Subject, looks: List[holding.HandLook], now: float) -> None:
        worn, held = s.held.watch, s.held.current(now)
        s.held.add(looks, now)
        if s.held.watch != worn:
            what = "is wearing a watch" if s.held.watch else "has no watch on"
            self._log_event(now, "objects", f"Person {s.number} {what}", person=s.number, thing="watch", what="on" if s.held.watch else "off")
        for thing in s.held.current(now):
            if thing not in held:
                self._log_event(now, "touch", f"Person {s.number} is holding a {thing}", person=s.number, thing=thing)

    def _check_legs(self, frame: np.ndarray, now: float) -> None:
        """Follow lifted legs with the points of the small body model, and now and then with a large one."""
        seen = [s for s in self._confirmed(now) if s.last_seen == now and not s.hidden and legs.in_view(s.keypoints)
                and not s.moves.doing(now)]      # what the legs do is part of the dance
        for s in seen:
            s.legs.add(s.keypoints, s.state.posture, now, "small")
        busy = any(s.state.moving or s.legs.maybe(now) for s in seen)
        if seen and self.legs is not None and self.later.free("legs") \
                and self._is_due("legs", now, legs.EVERY_BUSY if busy else legs.EVERY):
            boxes = {s.number: s.box for s in seen}
            self.later.ask("legs", lambda: self.legs.look(frame), lambda found: self._know_legs(boxes, found, now))
        for s in self.people.values():
            s.behaviour.leg_up = s.legs.doing(now) is not None

    def _know_legs(self, boxes: Dict[int, tuple], found: list, now: float) -> None:
        for number, box in boxes.items():
            s = self.people.get(number)
            if s is not None:
                s.legs.add(legs.of(box, found), s.state.posture, now)

    def _check_moves(self, frame: np.ndarray, now: float) -> None:
        """Let the video model look at one person after the other."""
        seen = [s for s in self._confirmed(now) if s.last_seen == now]
        for s in seen:
            s.moves.at(s.box, now)
        if not seen or self.moves is None or not self.watching.free("moves") \
                or not self._is_due("moves", now, moves.EVERY / len(seen)):
            return
        s = min(seen, key=lambda s: s.moves.looks[-1][0] if s.moves.looks else -1e9)
        clip, box = self.clip(), moves.around([b for _, b in s.moves.boxes], (frame.shape[1], frame.shape[0]))
        self.watching.ask("moves", lambda: self.moves.look(clip, box), lambda look: self._know_move(s.number, look, now))

    def _know_move(self, number: int, look: Optional[moves.Look], now: float) -> None:
        s = self.people.get(number)
        if s is not None and look is not None:
            s.moves.add(look, now)

    def _conclude(self, found: List[episodes.Conclusion], now: float) -> None:
        """Log what somebody did for a while, now that it is over."""
        for c in found:
            self.conclusions.append({"person": c.person, "what": c.what, "start": c.start, "end": c.end, "text": c.text})
            self._log_event(now, "conclusion", c.text, person=c.person, what=c.what, start=c.start, end=c.end)

    def _on_a_head(self, d: det.Detection) -> bool:
        """What the detector sees on a head is hair, or headphones that it calls a lamp or a camera.
        Whether they are headphones is decided by _check_headphones()."""
        return d.label not in wearing.WORN and any(
            s.behaviour.head is not None and wearing.on_head(d.box, s.behaviour.head) for s in self.people.values())

    def _hands_now(self, now: float) -> List[tuple]:
        """Where hands are, as (x, y, reach)."""
        out = []
        for s in self._confirmed(now):
            body = behaviour.Body(s.keypoints)
            reach = HELD_REACH * (body.size() or 0.3 * (s.box[2] - s.box[0]))
            hands = [touch.hand_at(w, e) for w, e in zip(body.wrists, body.elbows)]
            out += [(float(h[0]), float(h[1]), reach) for h in hands if h is not None]
        return out

    def _is_hair(self, d: det.Detection) -> bool:
        """Dark hair is easily taken for a hat: an unsure hat on a real person's head is dropped."""
        if d.label != "hat" or d.conf >= SURE_HAT:
            return False
        centre = ((d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2)
        for s in self.people.values():
            body = behaviour.Body(s.keypoints)
            size = body.size()
            if s.hat_votes < 3 and size and body.head is not None \
                    and np.hypot(*(body.head - centre)) < size:
                return True
        return False

    def _vouch(self, boxes: List[tuple], now: float) -> None:
        """Keep a person who is still there but whose skeleton can't be made out, for example
        when they are lying across the table."""
        for s in self.people.values():
            if now - s.last_seen >= HIDDEN_SECONDS and any(memory.iou(s.box, b) >= 0.3 for b in boxes):
                s.last_seen = now

    def _see_people(self, frame: np.ndarray, now: float) -> None:
        found = self._without_doubles([p for p in self.pose.track(frame) if p.track_id is not None])
        boxes = [p.box for p in found]
        hats = [o.box for o in self.objects.visible() if o.label == "hat"]
        seen = {self.numbers.get(p.track_id) for p in found}
        for i, p in enumerate(found):
            number = self.numbers.get(p.track_id)
            if number not in self.people:
                alone = len(found) == 1 and self._could_be_back(p.box, boxes[:i] + boxes[i + 1:])
                number = self._same_person(p.box, seen, now, alone) or self._new_number(now, alone)
                self.numbers[p.track_id] = number
                seen.add(number)
            s = self.people.setdefault(number, memory.Subject(number, p.box, now, now))
            s.box, s.keypoints, s.last_seen, s.hits = p.box, p.keypoints, now, s.hits + 1
            s.skeletons, s.hidden = s.skeletons + 1, False
            was_verified = s.verified(now)
            is_hat = memory.face_is_hat(p.keypoints, hats)
            s.hat_votes = min(max(s.hat_votes + (1 if is_hat else -1), 0), 10)
            if s.hits > 1 and self.motion.inside(p.box, boxes[:i] + boxes[i + 1:]) >= memory.AREA_CHANGE:
                s.last_moved = now
            update = self.acts.update(number, now, p.keypoints)
            s.behaviour.update(p.keypoints, p.box, self.objects.visible(), now, update.activity,
                               lambda at, reach: self.motion.near(at, reach) >= memory.HAND_CHANGE)
            if s.state.moving == "walking":
                s.last_walked = now
            if not was_verified and s.verified(now) and s.said is None:
                self._log_event(now, "arrived", f"Person {number} detected", person=number)
            self._follow_touch(s, now)
            if update.fall and s.verified(now) and self._looks_fallen(p):
                self._log_event(now, "fall", f"Possible fall: person {number}", person=number)
                self.alert_until = now + 15.0
                log.warning("Possible fall: person %d", number)
        self._forget_people(now)

    def _forget_people(self, now: float) -> None:
        for number, s in list(self.people.items()):
            if now - s.last_seen > LEFT_SECONDS:
                del self.people[number]
                if s.skeletons >= 3 and s.verified(now):
                    self.gone[number] = s
                self.numbers = {k: v for k, v in self.numbers.items() if v != number}
                if s.said is not None:
                    self._log_event(now, "left", f"Person {number} left the view", person=number)
                self._conclude(self.episodes.leave(number), now)

    def _could_be_back(self, box: tuple, others: List[tuple]) -> bool:
        """Somebody who comes back moves. A hat on a chair, taken for a person once they have left, doesn't."""
        return self.motion.inside(box, others) >= memory.AREA_CHANGE

    def _new_number(self, now: float, back: bool = True) -> int:
        """A number for somebody who just appeared. When exactly one person left a moment ago and
        nobody else is here, it is taken to be them again."""
        self.gone = {n: s for n, s in self.gone.items() if now - s.last_seen <= BACK_SECONDS}
        if back and len(self.gone) == 1 and not self._shown(now):
            number, s = self.gone.popitem()
            self.people[number] = s
            s.last_seen = s.last_moved = now
            s.said = s.said or "back"
            self._log_event(now, "arrived", f"Person {number} is back", person=number)
            return number
        self.next_number += 1
        return self.next_number - 1

    def _see_shapes(self, frame: np.ndarray, now: float, empty: bool) -> None:
        """Follow people the pose model can't make out, such as an arm at the edge."""
        found = self.empty_room.look(frame, self.motion.active(), empty)
        moving = [f for f in found if f.moving]
        bodies = [s.box for s in self.people.values() if s.last_seen == now]
        # Parts of somebody who is already followed don't count.
        moving = [f for f in moving if all(memory.inside(f.box, b) < 0.3 for b in bodies)]
        if not moving:
            return
        self.shape_times.append(now)
        while now - self.shape_times[0] > SHAPE_SECONDS:
            self.shape_times.popleft()
        shape = moving[0]       # the largest; more than one can't be told apart reliably
        lost = [s for s in self.people.values() if s.last_seen < now and s.hat_votes < 3]
        if lost:
            s = max(lost, key=lambda s: s.last_seen)
        elif len(self.shape_times) < SHAPE_HITS:
            return
        else:
            number = self._new_number(now)
            s = self.people.setdefault(number, memory.Subject(number, shape.box, now, now))
        first = not s.verified(now)
        s.box, s.hidden, s.last_seen, s.hits = shape.box, True, now, s.hits + 1
        s.keypoints = np.zeros((17, 3), np.float32)
        if not s.skeletons and now - s.first_seen > NO_BODY_SECONDS:
            self.empty_room.accept(shape.box, frame)
            del self.people[s.number]
            return
        if s.hits < 3:
            return
        s.last_moved = now
        if first and s.said is None:
            self._log_event(now, "arrived", f"Person {s.number} detected, partly hidden", person=s.number)
        reach = 0.03 * frame.shape[1]
        at_hand = shape.area < shapes.CLOSE and self.motion.near(shape.tip, 2 * reach) >= memory.HAND_CHANGE / 2
        s.behaviour.update_hidden(shape.tip, shape.box, at_hand, now)
        s.touch.update([(shape.tip, at_hand)], self.objects.visible(), reach, now, self._room_name())

    def _follow_touch(self, s: memory.Subject, now: float) -> None:
        body = behaviour.Body(s.keypoints)
        size = body.size() or 0.3 * (s.box[2] - s.box[0])
        hands = []
        for wrist, elbow in zip(body.wrists, body.elbows):
            at = touch.hand_at(wrist, elbow)
            # A hand that swings past things while walking doesn't touch them.
            # A hand at the head is on the person, not on what is behind them.
            if at is not None and s.state.moving != "walking" and not bodyparts.headmod.at_head(at, s.behaviour.head):
                hands.append((at, self.motion.near(at, behaviour.HAND_AREA * size) >= memory.HAND_CHANGE))
        s.touch.update(hands, self.objects.visible(), 0.2 * size, now, self._room_name(), s.state.to_wall)

    def _room_name(self) -> Optional[str]:
        return scene.pretty(self.known_room) if self.known_room else None

    def _without_doubles(self, found: List[posemod.Person]) -> List[posemod.Person]:
        """The pose model sometimes returns one person twice. Keep the one known longest."""
        def known(p: posemod.Person) -> int:
            s = self.people.get(self.numbers.get(p.track_id))
            return s.hits if s else 0

        kept: List[posemod.Person] = []
        for p in sorted(found, key=known, reverse=True):
            if not any(memory.iou(p.box, k.box) >= 0.7 or posemod.same_body(p, k) for k in kept):
                kept.append(p)
        return kept

    def _same_person(self, box: tuple, seen: set, now: float, alone: bool) -> Optional[int]:
        """The tracker gives someone a new ID after losing them for a moment, for example when
        they walk quickly or are half hidden. Give them their old number if they are close to where
        they were, or when they are `alone` and only one person can be meant."""
        lost = [n for n, s in self.people.items() if n not in seen and s.skeletons + s.hits > 3]
        if alone and len(lost) == 1 and self.people[lost[0]].hat_votes < 3 \
                and self.people[lost[0]].verified(now):
            return lost[0]
        width, height = box[2] - box[0], box[3] - box[1]
        best = (1.0, None)
        for number, s in self.people.items():
            if number in seen or s.hits < 2 or s.hat_votes >= 3:
                continue
            if memory.iou(box, s.box) >= 0.4:
                return number
            gap = abs((box[0] + box[2]) - (s.box[0] + s.box[2])) / 2 / max(width, 0.5 * height)
            if now - s.last_seen <= 3.0 and gap < best[0]:
                best = (gap, number)
        return best[1]

    def _looks_fallen(self, p: posemod.Person) -> bool:
        """Second opinion before a fall alarm: a wide body shape, a clearly seen torso, and a
        picture known to be the right way up."""
        x1, y1, x2, y2 = p.box
        torso = p.keypoints[[5, 6, 11, 12], 2].mean()
        if self.people[self.numbers[p.track_id]].state.posture == behaviour.LEANING:
            return False
        return x2 - x1 >= 0.9 * (y2 - y1) and torso >= 0.5 and (not self.turn or self.upright.settled)

    def _see_room(self, frame: np.ndarray, now: float) -> None:
        self.view.update(self.counts(), frame, now)
        hint = scene.room_from_objects(self.view.lasting() | set(self.counts()))
        if self.rooms is None:
            self._know_room(frame, now, hint, hint, None)
        else:
            self.later.ask("room", lambda: self.rooms.update(frame, hint),
                           lambda found: self._know_room(frame, now, hint, *found))

    def _know_room(self, frame: np.ndarray, now: float, hint: Optional[str], room: Optional[str],
                   conf: Optional[float]) -> None:
        if self.rooms is not None:
            if self.known_room and room != self.known_room and conf < scene.NIGHT_CONFIDENCE \
                    and scenery.night_vision(frame):
                return      # the light went off, which doesn't make it another room
            room = scene.accept_room(room, conf, scene.KEEP_CONFIDENCE if room == self.room
                                     else self.cfg.room_min_confidence)
        if room != self.room:
            if room and self.known_room not in (None, room):        # the camera was moved: forget what the last room held
                self.view.forget(self.counts())
                self.empty_room.reset()
                if self.condition:
                    self.condition.reset()
                    self.due.pop("condition", None)
                    self.judged = (None, None)
            name = scene.pretty(room) if room else "unknown"
            self._log_event(now, "room", f"Room identified: {name}" if room else "Room not recognised",
                            room=room, confidence=None if conf is None else round(conf, 3), hint=hint)
        self.room, self.room_conf = room, (conf if room else None)
        self.known_room = room or self.known_room

    def _judge_room(self, frame: np.ndarray, now: float) -> None:
        """Is the room organized and clean? Checked now and then, when people don't block it."""
        if self.condition is None or not self.later.free("condition"):
            return
        people = sum((s.box[2] - s.box[0]) * (s.box[3] - s.box[1]) for s in self._confirmed(now))
        if people < condition.MAX_COVERED * frame.shape[0] * frame.shape[1] \
                and self._is_due("condition", now, condition.CHECK_SECONDS):
            self.condition.start(frame)
        if self.condition.waiting:
            self.later.ask("condition", self.condition.step, lambda done: self._know_condition(done, now))

    def _know_condition(self, done: bool, now: float) -> None:
        if not done:
            return
        words = self.condition.words()
        if words != self.judged:
            self.judged = words
            self._log_event(now, "condition", self._condition_text(), order=words[0],
                            cleanliness=words[1], scores=self.condition.scores(),
                            left_out=condition.left_out(self.counts()))

    def _condition_text(self) -> str:
        return condition.sentence(*self.judged, condition.left_out(self.counts()))

    def _read_hands(self, frame: np.ndarray, now: float) -> None:
        """Find the fingers, and with them the part of the body a hand is on and the sign it makes.
        Hands that work at the computer are skipped, which also keeps this cheap."""
        for s in self._confirmed(now):
            if s.last_seen != now or s.state.moving == "walking" \
                    or not self._is_due(f"hands{s.number}", now, self.cfg.hands_every):
                continue
            started = time.monotonic()
            objects = self.objects.visible()
            worn = [box for box in (self._headphones_box(s),) if box]
            places = [touch.hand_at(*bodyparts.forearm(s.keypoints, side)) for side in (0, 1)]
            busy = [touch.at_computer(at, objects, 0.0) and not bodyparts.headmod.at_head(at, s.behaviour.head)
                    for at in places]
            seen = bodyparts.look(self.hands, frame, s.keypoints, s.behaviour.head, worn, busy)
            s.own.update(seen.parts, now)
            for hand, part in zip(seen.hands, seen.parts):
                if hand is not None and part is None and self._held_up(s, hand.points) \
                        and not bodyparts.headmod.at_head(hand.points.mean(axis=0), s.behaviour.head):
                    s.signs.add(hand, now)
            self.due[f"hands{s.number}"] = max(self.due[f"hands{s.number}"],
                                               now + (1 + HAND_REST) * (time.monotonic() - started))

    @staticmethod
    def _held_up(s: memory.Subject, points: np.ndarray) -> bool:
        """Signs are made at chest height or above."""
        body = behaviour.Body(s.keypoints)
        size = body.size()
        return size is not None and body.neck is not None and points[handsmod.WRIST][1] < body.neck[1] + 0.8 * size

    @staticmethod
    def _headphones_box(s: memory.Subject) -> Optional[tuple]:
        """Where the ear cup of the headphones of this person is."""
        if not s.headphones.on or s.behaviour.head is None:
            return None
        found = s.behaviour.head
        parts, r = bodyparts.headmod.by_name(found), 45 * found.scale
        points = np.array([parts[name].at for name in ("ear", "temple")])
        (x1, y1), (x2, y2) = points.min(axis=0) - r, points.max(axis=0) + r
        return int(x1), int(y1), int(x2), int(y2)

    def _read_faces(self, frame: np.ndarray, now: float) -> None:
        """Read one person's face per frame at most, so the picture never stalls."""
        if self.faces is None:
            return
        for s in self._confirmed(now):
            if s.last_seen != now or not self._is_due(f"face{s.number}", now, self.cfg.face_every):
                continue
            body = behaviour.Body(s.keypoints)
            size = body.head_size()
            if size:
                s.expression.add(self.faces.read(frame, tuple(body.head), FACE_SEARCH * size), now)
            else:
                s.expression.add(None, now)
            return

    def _log_activities(self, now: float) -> None:
        if not self._right_way_up(now):
            return
        for s in self._confirmed(now):
            s.update_activity(now)
            main = s.activity.name
            self._conclude(self.episodes.see(s.number, main, now), now)
            if main != s.said and self._is_due(f"say{s.number}", now, 2.0):
                s.said = main
                self._log_event(now, "activity", f"Person {s.number} is {main}", person=s.number,
                                activity=main, posture=s.state.posture, moving=s.state.moving,
                                heading=s.state.heading, attention=s.state.attention)
            if s.state.motions and s.state.motions != s.moved \
                    and self._is_due(f"move{s.number}", now, MOTION_GAP):
                s.moved = s.state.motions
                self._log_event(now, "motion", f"Person {s.number}: {'; '.join(s.moved)}",
                                person=s.number, motions=s.moved)
            for thing in s.touching(now):
                if now - s.touched.get(thing, -1e9) >= TOUCH_GAP:
                    self._log_event(now, "touch", f"Person {s.number} is touching: {bodyparts.of_them(thing)}",
                                    person=s.number, thing=thing)
                s.touched[thing] = now
            for gesture in s.hand_words(now):
                if gesture == "moving hands":       # described above, in more detail
                    continue
                if now - s.gestures.get(gesture, -1e9) >= GESTURE_GAP:
                    self._log_event(now, "gesture", f"Person {s.number}: {gesture}",
                                    person=s.number, gesture=gesture)
                s.gestures[gesture] = now       # a gesture that goes on is logged once
            word = s.face_word()
            if word and word != s.looked and self._is_due(f"look{s.number}", now, 3.0):
                s.looked = word
                self._log_event(now, "expression", f"Person {s.number} looks {word}"
                                if word in actions.LOOKS else f"Person {s.number}: {word}",
                                person=s.number, expression=word)

    def _take_photos(self, frame: np.ndarray, now: float) -> None:
        self._log_photos()
        for s in self._confirmed(now):
            # Only while they are in the picture, and only once the activity is certain.
            if not self.photos or not s.said or s.said != s.activity.name or s.last_seen < now \
                    or not self.photos.due(s.said, now, s.photo):
                continue
            s.photo = (s.said, now)
            touching = s.touching(now)
            holds = s.held.current(now)
            words = s.said + (f", holding: {', '.join(holds)}" if holds else "")
            words += f", touching: {', '.join(touching)}" if touching else ""
            pictures = self.frames.moment() if self.frames else [frame]
            photo = self.darkroom.submit(self._make_photo, pictures, s.box, s.keypoints.copy(), words,
                                         now, s.number, s.said)
            self.developing.append((photo, now, s.number, s.said))

    def _make_photo(self, pictures: List[np.ndarray], box: tuple, keypoints: np.ndarray, words: str,
                    now: float, person: int, activity: str) -> Optional[str]:
        """Runs beside the analysis. Returns the file name."""
        picture = clearer.clearer(pictures) if self.frames else pictures[-1].copy()
        box, keypoints = annotate.enlarge_person(box, keypoints, picture.shape[1] / pictures[-1].shape[1])
        annotate.draw_person(picture, box, person, words, keypoints)
        return self.photos.save(picture, now, person, activity)

    def _log_photos(self) -> None:
        """Log the photos that are finished. Done here, because only one thread may write the log."""
        waiting, self.developing = self.developing, []
        for photo, at, person, activity in waiting:
            if not photo.done():
                self.developing.append((photo, at, person, activity))
            elif photo.exception():
                log.warning("Photo failed (%s)", photo.exception())
            elif photo.result():
                self._log_event(at, "photo", f"Photo of person {person}: {activity}",
                                person=person, activity=activity, file=photo.result())

    # --- what we know ----------------------------------------------------------------------

    def _confirmed(self, now: float, seconds: float = SHOWN_SECONDS) -> List[memory.Subject]:
        return [s for s in self._shown(now, seconds) if s.verified(now)]

    def _shown(self, now: float, seconds: float = SHOWN_SECONDS) -> List[memory.Subject]:
        return [s for s in self.people.values() if s.hits >= 3 and now - s.last_seen <= seconds]

    def counts(self) -> Dict[str, int]:
        return det.summarize(self.objects.visible())

    def snapshot(self, now: float, size: tuple) -> dict:
        confirmed = self._confirmed(now)
        ids = {s.number for s in confirmed}
        unverified = [s for s in self._shown(now) if s.number not in ids]
        room = scene.pretty(self.room) if self.room else None
        doing = {s.number: s.doing(now) for s in confirmed}
        return {
            "t": now, "size": size, "online": True, "room": room,
            "room_confidence": self.room_conf, "motion": round(self.motion.level, 4),
            "fps": round(self.rate(), 1), "alert": "Possible fall" if now < self.alert_until else None,
            "scenery": self.view.text(room),
            "order": self.judged[0], "cleanliness": self.judged[1],
            "summary": actions.summary([self._describe(s, now) for s in confirmed],
                                       len(unverified), self.counts(), self.view.text(room),
                                       self._condition_text()),
            "people": [{
                "id": s.number, "box": s.box, "verified": s.number in ids, "since": s.first_seen,
                "posture": s.state.posture, "moving": s.state.moving,
                "attention": s.state.attention, "hands": s.hand_words(now),
                "touching": s.touching(now), "wearing": s.wearing(),
                "holding": s.held.current(now), "held_at": s.held.where(now),
                "hands_at": s.own.current(now), "hidden": s.hidden,
                "body": s.state.body(), "motions": s.state.motions, "activity": s.activity.text(now),
                "going_on": self.episodes.going_on(s.number),
                "expression": s.face_word(), "face_hidden": s.expression.turned_away,
                "doing": doing.get(s.number, "not moving, may be an object"),
                "ahead": self.predictor.paths(s.number, now),
                "per_cm": self._per_cm(s, size, now),
                "joints": geometry.joints(s.keypoints),
                "keypoints": [[int(x), int(y), round(float(c), 2)] for x, y, c in s.keypoints],
            } for s in confirmed + unverified],
            "objects": [{"id": o.id, "label": o.label, "box": o.box, "since": o.first_seen,
                         "outline": o.outline, "maths": geometry.measure(o.outline, size),
                         "cm": self.ruler.measure(o.outline, size) if self.ruler else None,
                         "taught": o.id < 0,
                         "conf": round(o.share if o.fits else o.conf, 2)}
                        for o in self.objects.visible()],
            "unsure": [{"id": o.id, "guess": o.guess, "box": o.box, "conf": round(o.share, 2),
                        "outline": o.outline, "maths": geometry.measure(o.outline, size)}
                       for o in self.objects.unsure(now)],
            "taught": self.taught.describe(),
            "arrows": self.arrows.arrows, "prediction": self.predictor.score(),
            "ruler": self.ruler.describe() if self.ruler else None,
            "photos": self.photos.newest() if self.photos else [],
            "events": list(self.recent), "conclusions": list(self.conclusions), "recording": self.disk,
        }

    def _per_cm(self, s: memory.Subject, size: tuple, now: float) -> Optional[float]:
        """Pixels per centimetre where this person is, for the speed of the hands."""
        if self.ruler is None:
            return None
        x1, y1, x2, y2 = s.box
        middle = [[x1 + (x2 - x1) * a, y1 + (y2 - y1) * b] for a, b in ((.3, .3), (.7, .3), (.7, .7), (.3, .7))]
        found = self.ruler.scale(middle, size, now)
        return round(found[0], 3) if found else None

    @staticmethod
    def _describe(s: memory.Subject, now: float) -> actions.Person:
        details = ", ".join(filter(None, ["partly hidden" if s.hidden else None, s.state.body(),
                                          s.state.attention]))
        return actions.Person(s.number, s.activity.text(now), details, s.hand_words(now),
                              s.state.motions, s.face_word(), s.touching(now),
                              s.wearing(), s.held.current(now))

    def rate(self) -> float:
        if len(self.speed) < 2 or self.speed[-1] == self.speed[0]:
            return 0.0
        return (len(self.speed) - 1) / (self.speed[-1] - self.speed[0])

    def _draw(self, frame: np.ndarray, now: float) -> np.ndarray:
        room = scene.pretty(self.room or "unknown")
        drawn = annotate.draw(frame, self.objects.visible(), room=room, room_conf=self.room_conf,
                              alert="POSSIBLE FALL" if now < self.alert_until else None)
        for s in self._confirmed(now):
            annotate.draw_person(drawn, s.box, s.number,
                                 s.doing(now), s.keypoints)
        return drawn

    def _housekeeping(self, now: float) -> None:
        """Write the status file, and prune old recordings about once an hour."""
        if self._is_due("status", now, self.cfg.status_every):
            rec = self.recorder
            self.disk = {"on": bool(rec and rec.proc), "where": rec.where if rec else None}
            if rec and rec.path:
                try:
                    self.disk["free_gb"] = round(storage.free_gb(rec.path.parent), 1)
                except OSError:
                    pass        # the drive was just unplugged
            confirmed = self._confirmed(now)
            statusfile.write_status(self.cfg.out_dir / "status.json", {
                "online": True, "room": scene.pretty(self.room) if self.room else None,
                "room_confidence": None if self.room_conf is None else round(float(self.room_conf), 3),
                "people_in_view": len(confirmed),
                "scenery": self.view.text(scene.pretty(self.room) if self.room else None),
                "order": self.judged[0], "cleanliness": self.judged[1],
                "activities": {s.number: s.activity.text(now) for s in confirmed},
                "touching": {s.number: s.touching(now) for s in confirmed},
                "motions": {s.number: s.state.motions for s in confirmed},
                "expressions": {s.number: s.face_word() for s in confirmed},
                "objects": self.counts(),
                "last_frame_at": self.last_frame_t,
                "recording": str(rec.path) if rec and rec.proc else None,
            }, now=now)
        if self.cfg.retention_days > 0 and self._is_due("prune", now, 3600):
            folders = {self.cfg.out_dir}
            if self.recorder and self.recorder.path:
                folders.add(self.recorder.path.parent)
            for folder in folders:
                retention.prune(folder, self.cfg.retention_days, now=time.time())
                retention.prune(folder / photos.FOLDER, self.cfg.retention_days, time.time(), photos.GLOB)
            retention.prune(self.heat.folder, self.cfg.retention_days, time.time(), heat.GLOB)
            self.predictor.save()

    def _without_picture(self, now: float) -> None:
        """The camera sends nothing. Say so everywhere, and keep the last known state."""
        why = self.trouble()
        if not self.offline:
            self.offline = True
            self._log_event(now, "camera", "No picture from the camera", why=why)
            if self.recorder:       # finish the file, so that it can be watched meanwhile
                self.recorder.close(wait=False)
        if self.last_frame_t is None or self._is_due("status", now, self.cfg.status_every):
            statusfile.write_status(self.cfg.out_dir / "status.json", {
                "online": False, "trouble": why, "last_frame_at": self.last_frame_t}, now=now)
        if self.publish:
            self.publish({"t": now, "online": False, "trouble": why, "last_frame_at": self.last_frame_t,
                          "events": list(self.recent)})

    def _picture_is_back(self, now: float) -> None:
        self.offline = False
        away = f" after {round((now - self.last_frame_t) / 60)} min" if self.last_frame_t else ""
        self._log_event(now, "camera", f"The camera sends pictures again{away}")
        if self.frames:
            self.frames.clear()
        self.later.forget()
        self.watching.forget()

    def run(self, frames: Iterable[Optional[np.ndarray]], max_seconds: Optional[float] = None) -> None:
        start = time.time()
        self._mark("started")
        try:
            for frame in frames:
                now = time.time()
                if frame is None:
                    self._without_picture(now)
                else:
                    if self.offline:
                        self._picture_is_back(now)
                    self.speed.append(now)
                    self.process(frame, now)
                    self._housekeeping(now)
                    if self.publish:
                        self.publish(self.snapshot(now, (frame.shape[1], frame.shape[0])))
                if max_seconds is not None and now - start >= max_seconds:
                    break
        finally:
            if self.recorder:
                self.recorder.close()
            self.later.close()
            self.watching.close()
            self.darkroom.shutdown()
            self._log_photos()
            self.heat.save(time.time())
            self.predictor.save()
            self._mark("stopped")
            self.events.close()
