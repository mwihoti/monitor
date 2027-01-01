"""Steady lists of what is in the room, built from flickering per-frame detections.

An object is announced after it has been seen a few times and removed only after it has been
missing for a while. Its name is a running vote, so a box that is "papers" nine times and
"laptop" once stays "papers". When a second model is there to compare close-ups, a name is only
announced once both together make it likely enough; until then the thing is "not sure".
"""
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import naming
from behaviour import Behaviour, State
from bodyparts import OwnTouch
from doing import CLEAR, Doing, name
from face import Expression
from hands import SignMemory
from holding import Held
from legs import LegMemory
from moves import MoveMemory
from touch import Touch
from wearing import Headphones

CONFIRM_HITS = 3        # sightings before an object is announced
FORGET_SECONDS = 20.0   # missing this long before it is reported as gone
SETTLED_HITS = 40       # something seen this often is part of the room
SETTLED_SECONDS = 90.0  # and is missed for longer before it is reported as gone
FIXED = {"tap", "sink"}      # these stay where they are, even when the detector loses them
FIXED_SECONDS = 600.0
MATCH_IOU = 0.45
LYING_HITS = 3          # sightings without a hand after which a thing lies there by itself
FADE = 0.9              # weight of older sightings, each time a thing is seen again
MIN_LOOKS = 2           # close-ups compared before a name is announced
UNCHECKED_HITS = 8      # sightings needed when no close-up can be compared
KEEP_PLAIN = 0.8        # an announced name needs this part of the certainty it took to announce it
UNSURE_SECONDS = 6.0    # things without a sure name are only shown while they are really seen

STILL_SECONDS = 300.0   # a "person" with no movement this long is no longer verified
PIXEL_CHANGE = 14       # brightness change that counts as movement (0-255, after blurring)
RESTLESS = 0.04         # parts changing in this share of the frames, with nobody there, are ignored
RESTLESS_FRAMES = 240   # frames over which that is learned (a minute at 4 fps)
HAND_CHANGE = 0.2       # share of the square around a wrist that has to change
AREA_CHANGE = 0.012     # share of the box that has to move
VAGUE = {"hand at face", "hand on head", "hands on head"}       # said less exactly than by bodyparts.py


def iou(a: tuple, b: tuple) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def inside(a: tuple, b: tuple) -> float:
    """Share of the smaller box that lies within the other one."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if w > 0 and h > 0 and smaller > 0 else 0.0


def weak(d) -> bool:
    """Too uncertain to count as a sighting of its own."""
    return getattr(d, "weak", False)


@dataclass
class Item:
    id: int
    box: tuple
    first_seen: float
    last_seen: float
    conf: float
    hits: int = 1
    votes: Dict[str, float] = field(default_factory=dict)
    announced: Optional[str] = None
    sightings: float = 1.0      # the number of votes, with older ones fading
    fits: Dict[str, float] = field(default_factory=dict)    # how well names fit the close-ups
    looks: int = 0              # close-ups compared so far
    looked: float = -1e9        # when the last one was compared
    name: Optional[str] = None  # the name that is believed
    share: float = 0.0          # and how much of the evidence is for the strongest name
    outline: list = field(default_factory=list)     # its edge when last seen
    guess: Optional[str] = None     # the strongest name, believed or not
    spot: Optional[tuple] = None    # where it was when somebody last had no hand near it
    alone: int = 0                  # sightings in that place without a hand near it

    @property
    def lying(self) -> bool:
        """It lies there by itself, so a hand that comes near isn't holding it."""
        return self.alone >= LYING_HITS

    def rest(self, hands: Sequence[tuple]) -> None:
        """Take note of whether a hand is near. `hands` holds (x, y, reach)."""
        if self.spot is None or iou(self.spot, self.box) < MATCH_IOU:
            self.spot, self.alone = self.box, 0
        x1, y1, x2, y2 = self.box
        if not any(x1 - r <= x <= x2 + r and y1 - r <= y <= y2 + r for x, y, r in hands):
            self.alone += 1

    @property
    def label(self) -> str:
        return self.name or self.guess or max(self.votes, key=self.votes.get)

    def seen(self) -> Dict[str, float]:
        """How sure the detector was of each name, averaged over the sightings."""
        return {k: v / self.sightings for k, v in self.votes.items()}

    def steady(self) -> float:
        """How far this thing has kept its name so far, 0 to 1."""
        return naming.steadiness(self.seen(), self.hits)

    def known_as(self, label: str) -> bool:
        """Has the detector called it this before, or is this what it is announced as?"""
        return label == self.announced or label in self.votes

    def vote(self, d) -> None:
        """Count one more sighting. Its other names count as well, for what they are worth."""
        self.votes = {k: v * FADE for k, v in self.votes.items()}
        self.sightings = self.sightings * FADE + 1
        for label, conf in {**d.also, d.label: d.conf}.items():
            self.votes[label] = self.votes.get(label, 0.0) + conf

    def decide(self, room: Optional[str], neighbours: Sequence[str] = ()) -> None:
        """Work out the name from everything known so far. What the close-ups say about known
        `neighbours` is left out."""
        fits = naming.without(self.fits, neighbours) if neighbours else self.fits
        self.guess, self.share = naming.combine(self.seen(), fits, room, self.steady())[0]
        self.name = self.guess if naming.believed(self.guess, self.share, self.name) else None


class ObjectMemory:
    def __init__(self, checked: bool = False):
        self.checked = checked      # names need a second opinion before they are announced
        self.room: Optional[str] = None     # the kind of room, which makes some things unlikely
        self.items: List[Item] = []
        self.taught = None          # a teach.Taught: names that somebody gave, which always win
        self._next = 1

    def update(self, dets: list, t: float, people: Sequence[tuple] = (),
               hands: Sequence[tuple] = ()) -> Tuple[List[str], List[str]]:
        """Take one frame of detections. Returns (names that appeared, names that left). Things
        behind the boxes of `people` are only hidden, so they are not forgotten. `hands` tells which
        things somebody may be holding."""
        pairs = sorted(((iou(d.box, it.box) + (0.1 if d.label == it.label else 0), i, j)
                        for i, d in enumerate(dets) for j, it in enumerate(self.items)), reverse=True)
        used_d, used_i = set(), set()
        for score, i, j in pairs:
            if score < MATCH_IOU or i in used_d or j in used_i:
                continue
            used_d.add(i)
            used_i.add(j)
            d, it = dets[i], self.items[j]
            if weak(d):
                self._confirm(it, d, t)
                continue
            it.vote(d)
            it.box, it.conf, it.last_seen, it.hits = d.box, d.conf, t, it.hits + 1
            it.outline = getattr(d, "outline", [])
            it.rest(hands)
        for i, d in enumerate(dets):
            if i not in used_d and not weak(d):
                self.items.append(Item(self._next, d.box, t, t, d.conf,
                                       votes={**d.also, d.label: d.conf},
                                       outline=getattr(d, "outline", [])))
                self._next += 1

        appeared, left, keep = [], [], []
        for it in self.items:
            if it.announced and any(inside(it.box, p) > 0.5 for p in people):
                it.last_seen = max(it.last_seen, t - FORGET_SECONDS / 2)
            # Unconfirmed sightings are dropped quickly; confirmed ones get more patience.
            if t - it.last_seen > self._patience(it):
                if it.announced:
                    left.append(it.announced)
                continue
            if self.checked:
                it.decide(self.room, self._neighbours(it))
            if it.hits >= CONFIRM_HITS and self._named(it) and not self._replaced(it):
                if it.announced is None:
                    appeared.append(it.label)
                it.announced = it.label
            elif it.announced:      # it is still there, but the name was wrong
                it.announced = None
            keep.append(it)
        self.items = keep
        return appeared, left

    @staticmethod
    def _confirm(it: Item, d, t: float) -> None:
        """An uncertain find where a thing is known to be: it is still there. It says little about
        the name or the exact edge, so those stay as they are."""
        if it.announced and it.known_as(d.label):
            it.last_seen = t

    def _named(self, it: Item) -> bool:
        """Is the name of this thing known well enough to say it?"""
        if not self.checked:
            return True
        if it.looks == 0:       # somebody is in front of it: the detector alone has to be sure
            needed = naming.STEADY_PLAIN if it.steady() >= 1 else naming.PLAIN
            if it.announced:
                needed *= KEEP_PLAIN
            return it.hits >= UNCHECKED_HITS and max(it.seen().values()) >= needed
        return it.looks >= MIN_LOOKS and it.name is not None

    def check(self, it: Item, fits: Optional[Dict[str, float]], t: float) -> None:
        """Add one comparison of a close-up. `fits` is None when the thing is too small for it."""
        it.looks, it.looked = it.looks + 1, t
        if fits:
            it.fits = naming.average(it.fits, fits, it.looks)
        it.decide(self.room, self._neighbours(it))

    def _neighbours(self, it: Item) -> List[str]:
        """Names of known things that a close-up of this one shows as well. A name that the detector
        gave to this very thing is kept: it may be a second one of the same kind."""
        view = naming.surroundings(it.box)
        return [o.label for o in self.items + self._given() if o is not it and o.announced
                and o.label not in it.votes
                and naming.covered(view, o.box) >= naming.NEIGHBOUR]

    def _replaced(self, it: Item) -> bool:
        """Did somebody say what this is, or that it isn't to be shown?"""
        return self.taught is not None and self.taught.replaces(it.box)

    def _given(self) -> List[Item]:
        """The things that somebody named, as far as they are in view. Their numbers are below zero, so
        that they can't be mixed up with the others."""
        if self.taught is None:
            return []
        return [Item(-x.id, x.box, x.since, x.looked, 1.0, hits=SETTLED_HITS, votes={x.name: 1.0},
                     announced=x.name, name=x.name, share=1.0, outline=x.outline()) for x in self.taught.present()]

    def unsure(self, t: float) -> List[Item]:
        """Things that are there, but that no name fits well enough."""
        named = self.visible()
        return [it for it in self.items if not it.announced and not self._replaced(it) and it.hits >= CONFIRM_HITS
                and it.looks >= MIN_LOOKS and t - it.last_seen <= UNSURE_SECONDS
                and all(iou(it.box, n.box) < MATCH_IOU for n in named)]

    @staticmethod
    def _patience(it: Item) -> float:
        """How long something may go unseen before it is taken to be gone."""
        if not it.announced:
            return FORGET_SECONDS / 3
        if it.label in FIXED:
            return FIXED_SECONDS
        return SETTLED_SECONDS if it.hits >= SETTLED_HITS else FORGET_SECONDS

    def visible(self) -> List[Item]:
        """Announced objects, without parts that carry the same name as a larger whole. Things that
        somebody named come first."""
        shown: List[Item] = self._given()
        for it in sorted((i for i in self.items if i.announced and not self._replaced(i)),
                         key=lambda i: (i.box[0] - i.box[2]) * (i.box[3] - i.box[1])):
            if all(it.label != s.label or inside(it.box, s.box) <= 0.8 for s in shown):
                shown.append(it)
        return [it for it in shown if not self._shield(it)]

    def _shield(self, it: Item) -> bool:
        """The round shield in front of a microphone looks like a lamp on a bent arm. A lamp with a
        microphone in it is that."""
        return it.label == "lamp" and it.id > 0 and any(
            o is not it and o.hits >= CONFIRM_HITS and "microphone" in (o.guess, o.announced)
            and inside(o.box, it.box) > 0.6 for o in self.items + self._given())


class MotionMap:
    """Finds where the picture changed since the previous frame, on a small grey copy."""

    SCALE = 4

    def __init__(self):
        self.previous: Optional[np.ndarray] = None
        self.changed: Optional[np.ndarray] = None
        self.level = 1.0        # share of the picture that changed, without its restless parts
        self.restless: Optional[np.ndarray] = None      # how often each part changes by itself

    def update(self, frame: np.ndarray, empty: bool = False) -> float:
        """Compare with the previous frame. While the room is `empty`, learn which parts change
        all the time, such as a television, so they don't count as activity."""
        small = cv2.resize(frame, None, fx=1 / self.SCALE, fy=1 / self.SCALE,
                           interpolation=cv2.INTER_AREA)
        grey = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.previous is None or self.previous.shape != grey.shape:
            self.changed, self.level = np.zeros(grey.shape, bool), 1.0
            self.restless = np.zeros(grey.shape, np.float32)
        else:
            self.changed = cv2.absdiff(grey, self.previous) > PIXEL_CHANGE
            if empty:
                spread = cv2.dilate(self.changed.astype(np.float32), np.ones((9, 9)))
                self.restless += (spread - self.restless) / RESTLESS_FRAMES
            calm = self.restless < RESTLESS
            # When nearly everything is restless, ignoring it would mean seeing nothing.
            self.level = float((self.changed & calm).mean() if calm.mean() > 0.3
                               else self.changed.mean())
        self.previous = grey
        return self.level

    def active(self) -> Optional[np.ndarray]:
        """Where the picture changed, without the parts that change by themselves."""
        return None if self.changed is None else self.changed & (self.restless < RESTLESS)

    def by_itself(self) -> Optional[np.ndarray]:
        """The parts that change all the time without anybody there."""
        return None if self.restless is None else self.restless >= RESTLESS

    def near(self, point: np.ndarray, radius: float) -> float:
        """Share of the square around `point` that changed."""
        if self.changed is None:
            return 0.0
        x, y, r = (float(v) / self.SCALE for v in (*point, radius))
        part = self.changed[max(int(y - r), 0):int(y + r) + 1, max(int(x - r), 0):int(x + r) + 1]
        return float(part.mean()) if part.size else 0.0

    def inside(self, box: tuple, others: List[tuple]) -> float:
        """Share of `box` that changed, ignoring parts covered by the `others` boxes."""
        if self.changed is None:
            return 0.0
        s = self.SCALE
        x1, y1, x2, y2 = (max(int(v) // s, 0) for v in box)
        mask = np.ones_like(self.changed)
        for o in others:
            pad = 0.06 * (o[2] - o[0])      # moving people spill slightly past their box
            ox1, oy1, ox2, oy2 = (max(int(v) // s, 0) for v in
                                  (o[0] - pad, o[1] - pad, o[2] + pad, o[3] + pad))
            mask[oy1:oy2, ox1:ox2] = False
        usable = mask[y1:y2, x1:x2]
        if usable.sum() < 50:
            return 0.0
        return float(self.changed[y1:y2, x1:x2][usable].mean())


@dataclass
class Subject:
    """One tracked person."""
    number: int
    box: tuple
    first_seen: float
    last_seen: float
    keypoints: np.ndarray = None
    hits: int = 0
    last_moved: Optional[float] = None
    last_walked: Optional[float] = None
    skeletons: int = 0      # frames in which the body itself was recognised
    hidden: bool = False    # only a shape is seen now, such as an arm
    hat_votes: int = 0      # recent frames where the "face" was really a hat
    behaviour: Behaviour = field(default_factory=Behaviour)
    expression: Expression = field(default_factory=Expression)
    signs: SignMemory = field(default_factory=SignMemory)
    touch: Touch = field(default_factory=Touch)
    own: OwnTouch = field(default_factory=OwnTouch)         # hands on their own body
    headphones: Headphones = field(default_factory=Headphones)
    held: Held = field(default_factory=Held)                # what is in their hands and on their wrists
    legs: LegMemory = field(default_factory=LegMemory)      # lifted legs, and hands on them
    moves: MoveMemory = field(default_factory=MoveMemory)   # dancing and other actions told by movement
    activity: Doing = field(default_factory=Doing)
    gestures: Dict[str, float] = field(default_factory=dict)    # gesture -> when last logged
    photo: Optional[Tuple[str, float]] = None      # (activity, time) of the last photo
    touched: Dict[str, float] = field(default_factory=dict)     # thing -> when last logged
    moved: List[str] = field(default_factory=list)      # hand movement last logged
    looked: Optional[str] = None    # expression last written to the log
    said: Optional[str] = None      # activity text last written to the log

    @property
    def state(self) -> State:
        return self.behaviour.state

    def hand_words(self, t: float) -> List[str]:
        """Hand signs first, then what the arms are doing."""
        words = self.signs.current(t) + self.state.hands
        # A wrist near the head may be holding a phone. Where the head's parts are known, only a hand
        # that was seen on one of them counts, and that is told by touching().
        return [w for w in words if w not in VAGUE] if self.behaviour.head is not None else words

    def touching(self, t: float) -> List[str]:
        """Things, and the parts of their own body."""
        parts = self.own.words(t)
        leg = self.legs.touching(t)
        if leg and leg not in parts:
            parts = parts + [leg]
        return self.touch.current(t) + [part if " of the " in part else f"own {part}" for part in parts]

    def wearing(self) -> List[str]:
        return [name for name, on in (("headphones", self.headphones.on), ("watch", self.held.watch)) if on]

    def update_activity(self, t: float) -> None:
        work, move = self.touch.work, self.moves.doing(t)
        self.activity.update(name(self.state, self.signs.current(t), self.face_word(), work,
                                  self.own.on_head(t), self.held.eats(t), self.held.current(t),
                                  self.legs.doing(t), move), t, work, certain=move is not None)

    def doing(self, t: float) -> str:
        """Short text for the label on the picture."""
        move = self.moves.doing(t)
        if move:
            return move
        leg = self.legs.doing(t)
        if leg or (self.held.eats(t) and self.activity.name in CLEAR):
            on = [part for part in self.touching(t) if part.startswith("own ")] if leg else []
            return ", ".join([leg or self.activity.name] + [f"touching {part[4:]}" for part in on])
        on = [f"holding a {thing}" for thing in self.held.current(t)]
        on += [f"touching {part}" for part in self.own.words(t)]
        return replace(self.state, hands=on + self.hand_words(t)).text()

    def face_word(self) -> Optional[str]:
        """Expression to show, with talking added when the mouth keeps moving."""
        word = self.expression.word()
        if word and self.expression.talking():
            return "talking" if word == "calm" else f"{word} and talking"
        return word

    def verified(self, t: float) -> bool:
        """True once real movement was seen. Clothes on a chair can look like a person to the
        model, but they don't move by themselves. When the face is a hat, the chair may just have
        been nudged, so only walking counts."""
        proof = self.last_walked if self.hat_votes >= 3 else self.last_moved
        return proof is not None and t - proof < STILL_SECONDS


def face_is_hat(keypoints: np.ndarray, hats: List[tuple]) -> bool:
    """True when the nose is in the middle of a hat. A real face is below the hat, not in it."""
    x, y, conf = keypoints[0]
    return conf >= 0.3 and any(
        x1 <= x <= x2 and y1 + 0.2 * (y2 - y1) <= y <= y1 + 0.85 * (y2 - y1) for x1, y1, x2, y2 in hats)
