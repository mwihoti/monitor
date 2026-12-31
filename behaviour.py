"""What a person is doing, measured from how their body moves.

Everything here comes from the body keypoints over the last few seconds and the positions of
nearby objects: how far the shoulders travelled, what the wrists did, where the head points.
Nothing is guessed from the look of the room, so a microphone on the desk no longer means
"talking".

Distances are compared with the person's own size in the picture, so the rules work near the
camera and far from it. The thresholds were set on real footage from the room.
"""
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

import activities
import head as headmod
import motion
import touch

NOSE, EYES, EARS = 0, (1, 2), (3, 4)
SHOULDERS, ELBOWS, WRISTS, HIPS = (5, 6), (7, 8), (9, 10), (11, 12)

LEANING = "leaning on the table"

SEEN = 0.4                  # keypoints below this confidence are ignored
SURE = 0.55                 # wrists have to be this certain before their path is described
WINDOW = 1.5                # seconds of movement looked at

WALK_TRAVEL = 0.9           # shoulders moved this many body sizes within WINDOW => walking
SHIFT_TRAVEL = 0.35         # ... and this many => shifting position
HAND_TRAVEL = 0.85          # path of a wrist relative to the shoulders => moving hands
LOOK_DOWN = 32.0            # nose this many degrees below the ear => looking down
SCREEN_PITCH = 28.0         # looking at a screen allows this much up or down
HEAD_LOW = 0.05             # nose this close above the shoulder line (or below) => head down
REST_SECONDS = 4.0          # head down and still this long => resting on the table
STAND_RISE = 1.0            # shoulders this far above their usual seated height => standing
ABOVE_CHAIR = 0.5           # shoulders this far above the back of a chair somebody isn't on => standing
AT_DESK = 0.35              # a wrist this close to a desk is at it
LEAN_ANGLE = 40.0           # torso tipped this many degrees from upright => leaning
HOLD_ANGLE = 50.0           # a hand this close to the line of sight => looking at what it holds
RAISED_GAP = 1.25           # a high hand this many head sizes from the head => raised, not on the head
SPREAD = 2.6                # wrists this many body sizes apart => arms spread wide
MOTION_HOLD = 1.2           # show the description of a hand movement at least this long
HAND_AREA = 0.4             # look for changes this many body sizes around a wrist
ARM_STRAIGHT = 150.0        # elbow angle of a stretched-out arm

SCREENS = {"screen", "tv", "laptop", "tablet"}
READING = {"papers", "book"}
DRINKS = {"cup", "bottle"}
DESKS = {"desk", "table"}


@dataclass
class State:
    posture: str = "unknown"            # standing, sitting, leaning, lying, unknown
    moving: Optional[str] = None        # walking, shifting position
    attention: Optional[str] = None     # focused on the screen, looking down at papers, ...
    hands: List[str] = field(default_factory=list)
    heading: Optional[str] = None       # to the left, to the right (while walking)
    motions: List[str] = field(default_factory=list)    # how each hand moves
    at_desk: bool = False               # a hand is at a desk or table
    at_computer: bool = False           # a hand is where a keyboard and a mouse are
    to_wall: bool = False               # turned to the wall behind them

    def body(self) -> str:
        """Posture and movement, e.g. 'walking to the left'."""
        if self.moving == "walking":
            return " ".join(filter(None, ["walking", self.heading]))
        posture = self.posture if self.posture != activities.UNKNOWN else None
        return ", ".join(filter(None, [posture, self.moving]))

    def text(self) -> str:
        """One line for the screen, e.g. 'sitting, focused on the screen, moving hands'."""
        looking = self.attention if self.moving != "walking" else None
        return ", ".join(filter(None, [self.body(), looking, *self.hands])) or "in view"


class Steady:
    """Holds a value until a different one has lasted `seconds`, so labels don't flicker."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.value = None
        self._next = None
        self._since = 0.0

    def update(self, value, t: float):
        if value == self.value:
            self._next = None
        elif self._next is None or value != self._next[0]:
            self._next, self._since = (value,), t
        elif t - self._since >= self.seconds:
            self.value, self._next = value, None
        return self.value


class Body:
    """Positions read from one set of keypoints, or None where they aren't visible."""

    def __init__(self, k: np.ndarray):
        self.k = k
        self.nose = self._point(NOSE)
        self.neck = self._mean(SHOULDERS)
        self.hips = self._mean(HIPS)
        self.ears = self._mean(EARS)
        self.head = self._mean((NOSE, *EYES, *EARS))
        self.wrists = [self._point(i) for i in WRISTS]
        self.elbows = [self._point(i) for i in ELBOWS]
        self.shoulders = [self._point(i) for i in SHOULDERS]

    def _point(self, i: int) -> Optional[np.ndarray]:
        return self.k[i, :2] if self.k[i, 2] >= SEEN else None

    def _mean(self, ids) -> Optional[np.ndarray]:
        points = [self.k[i, :2] for i in ids if self.k[i, 2] >= SEEN]
        return np.mean(points, axis=0) if points else None

    def size(self) -> Optional[float]:
        """A length that stays similar when the person turns: shoulder width from the front,
        head depth from the side."""
        found = []
        if self.shoulders[0] is not None and self.shoulders[1] is not None:
            found.append(abs(self.shoulders[0][0] - self.shoulders[1][0]))
        if self.nose is not None and self.ears is not None:
            found.append(1.8 * float(np.linalg.norm(self.nose - self.ears)))
        return max(found) if found else None

    def head_size(self) -> Optional[float]:
        """Distance across the visible parts of the head (ears, eyes, nose)."""
        points = [self.k[i, :2] for i in (NOSE, *EYES, *EARS) if self.k[i, 2] >= SEEN]
        if len(points) < 2:
            return None
        return float(np.linalg.norm(np.ptp(points, axis=0)))

    def tilt(self) -> float:
        """Degrees the torso is tipped from upright; 0 when the hips can't be seen."""
        if self.neck is None or self.hips is None:
            return 0.0
        dx, dy = np.abs(self.hips - self.neck)
        return math.degrees(math.atan2(dx, dy + 1e-6))

    def looks_at_hand(self, size: float) -> bool:
        """True when a raised hand is close to the line from the ears through the nose."""
        if self.nose is None or self.ears is None:
            return False
        for wrist in self.wrists:
            if wrist is None or self.neck is None or wrist[1] > self.neck[1] + 1.0 * size:
                continue
            gap = float(np.linalg.norm(wrist - self.nose))
            # angle_at gives 180 when ears, nose and wrist are in one line.
            if 0.5 * size <= gap <= 2.2 * size and 180 - angle_at(self.ears, self.nose, wrist) <= HOLD_ANGLE:
                return True
        return False

    def facing(self) -> Tuple[Optional[str], float]:
        """(left, right, camera or away in the picture; degrees the head is tipped down)."""
        ears_seen = [self.k[i, 2] >= 0.6 for i in EARS]
        if self.nose is None:
            return ("away" if any(ears_seen) else None), 0.0
        if self.ears is None:
            return "camera", 0.0
        dx, dy = self.nose - self.ears
        if all(ears_seen):
            spread = abs(self.k[EARS[0], 0] - self.k[EARS[1], 0]) or 1.0
            if abs(dx) < 0.35 * spread:
                return "camera", math.degrees(math.atan2(dy, spread / 2))
        return ("right" if dx > 0 else "left"), math.degrees(math.atan2(dy, abs(dx) + 1e-6))


def near(point: np.ndarray, box: tuple, reach: float) -> bool:
    return (box[0] - reach <= point[0] <= box[2] + reach
            and box[1] - reach <= point[1] <= box[3] + reach)


def at_desk(body: Body, objects: list, size: float) -> bool:
    """Is a hand on, or just above, a desk or table?"""
    desks = [o.box for o in objects if o.label in DESKS]
    return any(w is not None and near(w, d, AT_DESK * size) for w in body.wrists for d in desks)


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle in degrees at b between a and c."""
    u, v = a - b, c - b
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-6)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(cos)))))


class Behaviour:
    """Follows one person over time."""

    def __init__(self):
        self.track: deque = deque()                 # (t, neck) over WINDOW
        self.sizes: deque = deque(maxlen=60)
        self.seat_heights: deque = deque(maxlen=240)
        self.low_since: Optional[float] = None
        self.moving = Steady(0.4)
        self.attention = Steady(1.0)
        self.posture = Steady(1.5)
        self.at_desk = Steady(1.5)
        self.at_computer = Steady(0.8)
        self.head: Optional[headmod.Head] = None    # in the newest picture
        self.hands: Dict[str, float] = {}           # what the hands did -> when last seen
        self.paths = motion.Hands()
        self.hidden = False                         # only a shape was seen last time
        self.leg_up = False                         # set from outside, by what legs.py found
        self.motions: Tuple[float, List[str]] = (-1e9, [])      # since when, words shown
        self.state = State()

    def update(self, keypoints: np.ndarray, box: tuple, objects: list, t: float,
               posture: str = activities.UNKNOWN,
               changing: Optional[Callable[[np.ndarray, float], bool]] = None) -> State:
        """`changing(point, radius)` tells whether the picture is changing around a point."""
        if self.hidden:
            self.paths.clear()
            self.hidden = False
        body = Body(keypoints)
        self.head = headmod.read(keypoints)
        size = body.size()
        if size:
            self.sizes.append(size)
        size = max(float(np.median(self.sizes)), 1.0) if self.sizes else 0.3 * (box[3] - box[1])
        self.track.append((t, body.neck))
        while t - self.track[0][0] > WINDOW:
            self.track.popleft()

        moving = self._moving(size)
        if self.leg_up and moving == "walking":     # on one leg nobody walks
            moving = "shifting position"
        self.moving.update(moving, t)
        state = State(moving=self.moving.value)
        state.heading = self._heading(size) if state.moving == "walking" else None
        state.posture = self.posture.update(self._posture(body, box, objects, size, posture), t)
        state.posture = state.posture or activities.UNKNOWN
        state.attention = self.attention.update(self._attention(body, objects, size, moving, t), t)
        state.at_desk = bool(self.at_desk.update(at_desk(body, objects, size), t))
        places = [touch.hand_at(w, e) for w, e in zip(body.wrists, body.elbows)]
        typing = any(touch.at_computer(at, objects, 0.2 * size) and not headmod.at_head(at, self.head) for at in places)
        state.at_computer = bool(self.at_computer.update(typing and state.moving != "walking", t))
        state.to_wall = body.facing()[0] == "away"
        self._follow_hands(body, size, t, changing)
        state.hands = self._hands(body, objects, size, t)
        state.motions = self._motions(t)
        self.state = state
        return state

    def update_hidden(self, hand: np.ndarray, box: tuple, moving: bool, t: float) -> State:
        """The same for somebody of whom only a shape is seen, with one hand sticking out."""
        if not self.hidden:
            self.paths.clear()
            self.track.clear()
            self.hidden = True
        size = max(float(np.median(self.sizes)), 1.0) if self.sizes else 0.3 * (box[3] - box[1])
        self.moving.update(None, t)
        self.paths.add(t, None, hand / size, (False, moving))
        words = [w.replace("left hand", "hand").replace("right hand", "hand") for w in self._motions(t)]
        self.state = State(posture=self.posture.value or activities.UNKNOWN, motions=words)
        return self.state

    # --- moving ----------------------------------------------------------------------------

    def _moving(self, size: float) -> Optional[str]:
        necks = [n for _, n in self.track if n is not None]
        if len(necks) < 3:
            return None
        # Averaging both ends keeps one misplaced keypoint from looking like a step.
        travel = float(np.linalg.norm(np.mean(necks[-2:], axis=0) - np.mean(necks[:2], axis=0))) / size
        if travel >= WALK_TRAVEL:
            return "walking"
        return "shifting position" if travel >= SHIFT_TRAVEL else None

    def _heading(self, size: float) -> Optional[str]:
        """Which way a walking person goes in the picture, None when it is mostly towards it."""
        necks = [n for _, n in self.track if n is not None]
        across = float(necks[-1][0] - necks[0][0]) / size if len(necks) > 1 else 0.0
        if abs(across) < WALK_TRAVEL / 2:
            return None
        return "to the right" if across > 0 else "to the left"

    def _posture(self, body: Body, box: tuple, objects: list, size: float, seen: str) -> str:
        """Posture from the torso, the chair and shoulder height. The desk usually hides the
        legs, so they are only used when nothing else can tell."""
        if body.neck is None:
            return self.posture.value or activities.UNKNOWN
        height = float(body.neck[1])
        if body.tilt() >= LEAN_ANGLE:
            level = height > body.hips[1] - 0.35 * size     # shoulders no higher than the hips
            return activities.LYING if level else LEANING
        backs = [o.box[1] for o in objects if o.label == "chair" and near(body.neck, (
            o.box[0], 0, o.box[2], box[3]), 1.0 * size)]
        if backs and height < min(backs):       # shoulders above the back of the chair
            return activities.STANDING
        if len(self.seat_heights) >= 20 and np.median(self.seat_heights) - height > STAND_RISE * size:
            return activities.STANDING
        chairs = [o.box for o in objects if o.label in ("chair", "couch", "stool")]
        seated = seen == activities.SITTING or any(near(body.neck, c, 0.8 * size) for c in chairs)
        if seated and self.moving.value != "walking":
            self.seat_heights.append(height)
            return activities.SITTING
        if seen == activities.STANDING or self._above_chairs(body, objects, size):
            return activities.STANDING
        return self.posture.value or activities.UNKNOWN

    @staticmethod
    def _above_chairs(body: Body, objects: list, size: float) -> bool:
        """The desk hides the legs, but somebody whose shoulders are well above the back of a chair
        they aren't on is standing: a seated person's shoulders are lower than a chair's back."""
        backs = [o.box[1] for o in objects if o.label == "chair" and o.box[3] - o.box[1] > size]
        return bool(backs) and min(backs) - float(body.neck[1]) > ABOVE_CHAIR * size

    # --- head ------------------------------------------------------------------------------

    def _attention(self, body: Body, objects: list, size: float, moving: Optional[str],
                   t: float) -> Optional[str]:
        low = (body.nose is not None and body.neck is not None
               and body.nose[1] > body.neck[1] - HEAD_LOW * size)
        if not low or moving:
            self.low_since = None
        elif self.low_since is None:
            self.low_since = t
        phone = any(o.label == "phone" and not getattr(o, "lying", False) and any(w is not None and near(w, o.box, 0.5 * size)
                                               for w in body.wrists) for o in objects)
        direction, pitch = body.facing()
        if self.head is not None:       # comparing the nose with the ears makes everybody look down
            pitch = self.head.pitch
        if phone and (low or pitch > SCREEN_PITCH):
            return "looking at a phone"
        if pitch > 15 and body.looks_at_hand(size):
            return "looking at something in hand"
        if low:
            rested = self.low_since is not None and t - self.low_since >= REST_SECONDS
            return "resting head" if rested else "head down"
        if direction is None:
            return None
        if pitch > LOOK_DOWN:
            papers = any(o.label in READING and any(w is not None and near(w, o.box, 0.4 * size)
                                                    for w in body.wrists) for o in objects)
            return "looking down at papers" if papers else "looking down"
        if direction in ("left", "right") and abs(pitch) <= SCREEN_PITCH:
            for o in objects:
                centre = (o.box[0] + o.box[2]) / 2
                ahead = centre - body.nose[0] if direction == "right" else body.nose[0] - centre
                level = o.box[1] - 1.5 * size <= body.nose[1] <= o.box[3]
                if o.label in SCREENS and ahead > 0 and level:
                    return "focused on the screen"
        return {"camera": "looking at the camera", "away": "facing away"}.get(
            direction, f"looking to the {direction}")

    # --- hands -----------------------------------------------------------------------------

    def _hands(self, body: Body, objects: list, size: float, t: float) -> List[str]:
        on_head = raised = 0
        head = body.head_size() or 0.55 * size
        for side in (0, 1):
            wrist, elbow, shoulder = body.wrists[side], body.elbows[side], body.shoulders[side]
            if body.head is None:
                continue
            if wrist is None:       # the hand may be above the picture: go by the elbow
                if elbow is not None and elbow[1] < body.head[1]:
                    raised += 1
                continue
            offset = wrist - body.head
            gap = float(np.linalg.norm(offset))
            if offset[1] < 0.1 * head:
                if gap > RAISED_GAP * head:
                    raised += 1
                else:
                    on_head += 1
            elif gap < 0.95 * size:
                drink = any(o.label in DRINKS and near(wrist, o.box, 0.3 * size) for o in objects)
                self.hands["drinking" if drink else "hand at face"] = t
            elif (elbow is not None and shoulder is not None
                    and angle_at(shoulder, elbow, wrist) > ARM_STRAIGHT
                    and wrist[1] < shoulder[1] + 0.5 * size
                    and abs(wrist[0] - shoulder[0]) > 1.3 * size):
                self.hands["reaching out"] = t
            if self.paths.paths[side].travel(WINDOW) > HAND_TRAVEL:
                self.hands["moving hands"] = t
        left, right = body.wrists
        if left is not None and right is not None and body.neck is not None \
                and abs(left[0] - right[0]) > SPREAD * size \
                and min(left[0], right[0]) < body.neck[0] < max(left[0], right[0]) \
                and max(left[1], right[1]) < body.neck[1] + size:
            self.hands["arms spread wide"] = t
        if on_head or raised:       # the arms are somewhere new: drop where they were before
            for old in ("hand on head", "hands on head", "arm raised", "both arms raised"):
                self.hands.pop(old, None)
        if on_head:
            self.hands["hands on head" if on_head == 2 else "hand on head"] = t
        if raised:
            self.hands["both arms raised" if raised == 2 else "arm raised"] = t
        self.hands = {k: seen for k, seen in self.hands.items() if t - seen <= 1.0}
        return sorted(self.hands, key=lambda k: (k == "moving hands", k))

    def _follow_hands(self, body: Body, size: float, t: float,
                      changing: Optional[Callable[[np.ndarray, float], bool]]) -> None:
        """Extend the path of each hand. Hidden hands make their keypoints jump about, so a hand
        only counts as moved where the picture itself is changing."""
        if self.moving.value == "walking" or body.neck is None:
            self.paths.clear()          # arms swing while walking; that is not a gesture
            return
        # Forearms that are half hidden are left out: their wrists are guesses.
        clear = [w if w is not None and e is not None and body.k[i, 2] >= SURE else None
                 for i, w, e in zip(WRISTS, body.wrists, body.elbows)]
        moves = tuple(w is not None and (changing is None or changing(w, HAND_AREA * size))
                      for w in clear)
        left, right = ((w - body.neck) / size if w is not None else None for w in clear)
        self.paths.add(t, left, right, moves)

    def _motions(self, t: float) -> List[str]:
        """How the hands move, in words that stay long enough to be read."""
        words = self.paths.words()
        since, shown = self.motions
        if self.moving.value == "walking":
            self.motions = (-1e9, [])
        elif words and (not shown or t - since >= MOTION_HOLD):
            self.motions = (t, words)
        elif t - since > MOTION_HOLD:
            self.motions = (t, [])
        return self.motions[1]
