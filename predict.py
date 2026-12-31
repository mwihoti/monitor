"""Where a hand or a person will be a moment later, and how sure that is.

The analysis looks about four times a second. In that time a hand has often turned round already, so
the speed between two looks says nothing about the next moment: on recordings, following it was
twice as far off as "the hand stays where it is". Two things are done about that.

  trace   The camera sends many more pictures than are analysed. A hand is traced back through the
          pictures of the last third of a second, which gives its speed at this very moment.
  learn   Every prediction is compared with what really happened. From that the monitor learns how
          much of the speed to believe (nothing, if it doesn't help) and how wide a circle has to be
          to hold the hand four times out of five.
"""
import json
import logging
import math
import os
import pathlib
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

AHEAD = (0.25, 0.5, 1.0)    # how far to look ahead, in seconds
FADE = 0.35                 # a speed has dropped to a third after this long, because hands stop
FASTEST = 2500.0            # quicker than this is a mistake, in pixels per second
MOVING = 45.0               # slower things are taken to stay where they are
SEEN = 0.4                  # certainty a body point needs
GAP = 0.6                   # longest time between two looks that can be compared, in seconds
HELD = 0.8                  # share of the outcomes that the circle holds
KEPT = 300                  # outcomes remembered for its width
FEW = 25                    # nothing is claimed about how good predictions are before so many outcomes
FORGET = 0.995              # weight of older outcomes, each time a new one comes in
DOUBT = 40 * 50.0 ** 2      # it takes about this much evidence before a speed is believed
WIDEST = 130.0              # a circle wider than this says nothing, so it is left out
SMALLEST = 12.0             # a circle is at least this wide, in pixels; places are not seen more exactly
WRISTS = {"left hand": 9, "right hand": 10}

TRACED = 0.35               # how far back a hand is traced, in seconds
PATCH = (15, 15)            # what is looked up in the next picture, in pixels of the small copy
AROUND = 3                  # places next to the hand that are traced as well
RETURN = 1.0                # tracing there and back has to end within this distance


def trace(greys: Sequence[Tuple[float, np.ndarray]], at: Sequence[float], scale: float) -> List[tuple]:
    """Where a place in the newest picture was in the pictures before: (time, x, y), newest first.
    `greys` are small copies with their times, the newest last. Stops where the trace is lost."""
    if not greys:
        return []
    t, now = greys[-1]
    start = np.float32(at) / scale
    offsets = np.float32([(0, 0), (AROUND, 0), (-AROUND, 0), (0, AROUND), (0, -AROUND)])
    points, found = (start + offsets)[:, None], [(t, float(at[0]), float(at[1]))]
    for before_t, before in reversed(greys[:-1]):
        if t - before_t > TRACED or before.shape != now.shape:
            break
        there, ok, _ = cv2.calcOpticalFlowPyrLK(now, before, points, None, winSize=PATCH, maxLevel=3)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(before, now, there, None, winSize=PATCH, maxLevel=3)
        good = (ok[:, 0] == 1) & (ok_back[:, 0] == 1) & (np.linalg.norm((back - points)[:, 0], axis=1) < RETURN)
        if good.sum() < 3:
            break
        points = points + np.median((there - points)[good], axis=0)     # they keep their arrangement
        x, y = points[0, 0] * scale
        found.append((before_t, float(x), float(y)))
        now = before
    return found


def speed_of(trail: Sequence[tuple]) -> Optional[Tuple[float, float]]:
    """Speed along a trail in pixels per second: the straight line that fits it best."""
    if len(trail) < 3:
        return None
    trail = np.array(trail, float)
    t = trail[:, 0] - trail[:, 0].mean()
    if (t ** 2).sum() < 1e-4:
        return None
    vx, vy = (t @ (trail[:, 1:] - trail[:, 1:].mean(axis=0))) / (t ** 2).sum()
    size = math.hypot(vx, vy)
    return None if size > FASTEST else (float(vx), float(vy))


def reach(seconds: float) -> float:
    """How far something gets in this time per unit of speed, when the speed fades."""
    return FADE * (1 - math.exp(-seconds / FADE))


class Experience:
    """What came of the predictions for one moment ahead."""

    def __init__(self):
        self.agree = 0.0        # how much of the movement went the way the speed pointed
        self.weight = DOUBT     # starts with doubt, so a speed is believed only once it has proved itself
        self.spread: deque = deque(maxlen=KEPT)     # misses, compared with how far it could have got
        self.miss: deque = deque(maxlen=KEPT)       # and in pixels
        self.stay: deque = deque(maxlen=KEPT)       # the same when it is said to stay where it is

    def believed(self) -> float:
        """The share of the speed that is used, 0 to 1."""
        return min(max(self.agree / self.weight, 0.0), 1.0)

    def width(self, far: float) -> float:
        """Radius of the circle that holds the outcome most of the time."""
        ratio = float(np.quantile(self.spread, HELD)) if len(self.spread) >= FEW else 1.0
        return max(ratio * (SMALLEST + far), SMALLEST)

    def add(self, moved: np.ndarray, expected: np.ndarray) -> None:
        """`moved` is how far it really went; `expected` is what its speed alone had said."""
        miss = float(np.hypot(*(moved - self.believed() * expected)))
        self.miss.append(miss)
        self.stay.append(float(np.hypot(*moved)))
        self.spread.append(miss / (SMALLEST + float(np.hypot(*expected))))
        self.agree = self.agree * FORGET + float(moved @ expected)
        self.weight = (self.weight - DOUBT) * FORGET + float(expected @ expected) + DOUBT


class Predictor:
    """Follows both hands and the middle of the body of every person."""

    def __init__(self, path: Optional[pathlib.Path] = None):
        self.path = path        # where the experience is kept between two runs
        self.last: Dict[tuple, tuple] = {}      # (person, name) -> (place, time, speed)
        self.waiting: Dict[tuple, deque] = {}   # predictions whose moment has yet to come
        self.known = {(kind, s): Experience() for kind in ("hand", "body") for s in AHEAD}
        self._load()

    def see(self, person: int, keypoints: np.ndarray, box: Sequence[float], t: float,
            greys: Sequence[Tuple[float, np.ndarray]] = (), scale: float = 4.0) -> None:
        """Take in where somebody is now. `greys` are the pictures that came since, for tracing."""
        seen = {name: keypoints[i][:2] for name, i in WRISTS.items() if keypoints[i][2] >= SEEN}
        seen["body"] = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        for name, at in seen.items():
            key, at = (person, name), np.asarray(at, float)
            before = self.last.get(key)
            if before is not None and not 0 < t - before[1] <= GAP:
                before = None
                self.waiting.pop(key, None)
            self._compare(key, at, t, before)
            speed = speed_of(trace(greys, at, scale)) if name in WRISTS else None
            if speed is None:
                speed = (at - before[0]) / (t - before[1]) if before else (0.0, 0.0)
            speed = np.asarray(speed, float)
            self.last[key] = (at, t, speed)
            if np.hypot(*speed) >= MOVING:
                self.waiting.setdefault(key, deque(maxlen=40)).extend(
                    (t + s, s, at, reach(s) * speed) for s in AHEAD)

    def _compare(self, key: tuple, at: np.ndarray, t: float, before: Optional[tuple]) -> None:
        """Look up what became of the predictions for the time between the last look and this one."""
        later = deque(maxlen=40)
        for when, seconds, start, expected in self.waiting.get(key, ()):
            if when > t:
                later.append((when, seconds, start, expected))
            elif before is not None and when >= before[1]:
                # Looks don't come at the exact moment, so the place is taken from between the two.
                real = before[0] + (at - before[0]) * (when - before[1]) / (t - before[1])
                self.known[kind(key[1]), seconds].add(real - start, expected)
        self.waiting[key] = later

    def forget(self, people: Sequence[int]) -> None:
        """Drop everybody who is not one of these people any more."""
        for known in (self.last, self.waiting):
            for key in [k for k in known if k[0] not in people]:
                del known[key]

    def paths(self, person: int, t: float) -> List[dict]:
        """The way ahead of everything of this person that moves: for each moment the most likely
        place, and the radius of the circle around it. It ends where the circle gets too wide."""
        found = []
        for (who, name), (at, seen_t, speed) in self.last.items():
            size = float(np.hypot(*speed))
            if who != person or t - seen_t > GAP or size < MOVING:
                continue
            path = []
            for s in AHEAD:
                known, far = self.known[kind(name), s], reach(s) * speed
                place, width = at + known.believed() * far, known.width(reach(s) * size)
                if width > WIDEST:
                    break       # it could be anywhere by then, and later even more so
                path.append([int(place[0]), int(place[1]), int(width), s])
            if not path:
                place = at + known.believed() * far
                path.append([int(place[0]), int(place[1]), int(known.width(reach(s) * size)), s])
            found.append({"name": name, "from": [int(v) for v in at], "speed": [int(v) for v in speed],
                          "path": path})
        return found

    def score(self, seconds: float = 0.5) -> Optional[dict]:
        """How far off predictions for the hands were lately, in pixels, next to how far off "it stays
        where it is" would have been. None while there are too few."""
        known = self.known["hand", seconds]
        if len(known.miss) < FEW:
            return None
        return {"seconds": seconds, "miss": round(float(np.mean(known.miss))),
                "stay": round(float(np.mean(known.stay))), "believed": round(known.believed(), 2),
                "count": len(known.miss)}

    def save(self) -> None:
        if self.path is None:
            return
        data = [{"kind": k, "seconds": s, "agree": e.agree, "weight": e.weight, "spread": list(e.spread),
                 "miss": list(e.miss), "stay": list(e.stay)} for (k, s), e in self.known.items()]
        partly = self.path.with_suffix(".tmp")
        partly.write_text(json.dumps(data), encoding="utf-8")
        os.replace(partly, self.path)

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            for one in json.loads(self.path.read_text(encoding="utf-8")):
                known = self.known.get((one["kind"], one["seconds"]))
                if known:
                    known.agree, known.weight = float(one["agree"]), max(float(one["weight"]), DOUBT)
                    for name in ("spread", "miss", "stay"):
                        getattr(known, name).extend(float(v) for v in one[name])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("Earlier experience with predictions can't be read (%s)", exc)


def kind(name: str) -> str:
    return "hand" if name in WRISTS else "body"
