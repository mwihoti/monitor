"""Which part of their own body somebody touches: the chin, an ear, the other arm.

Every part is a round or long area in the picture. The head's parts come from head.py, the others from
the shoulders, elbows, hips and knees. A part is touched when fingertips are on it, not just passing by.

The camera sees no depth. A hand held in front of the face looks the same as one on it, so this says
where a hand is in the picture. When the fingers can't be made out, only "face" or "head" is said.
"""
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import head as headmod

SEEN = 0.4                      # body points below this confidence are not used
HINT = 0.12                     # but an elbow this certain still tells where the forearm comes from
HOLD_SECONDS = 2.0              # readings of this long are looked at together
FEWEST = 2                      # as many of them have to agree, however slow the pictures come
OLDEST = 6.0                    # but readings older than this never count
SHARE = 0.5                     # and this share of them
LASTED = 0.5                    # seconds from the first of them to the last
KEEP_SECONDS = 1.2              # still shown this long after the hand left
SHOULDER_WIDTH = 360.0          # millimetres, when no head is seen to measure with
FACE_FIRST = 1.15               # a tip this far from the middle of a part, in sizes, still touches it
ENOUGH = 0.8                    # weight that a part needs from the tips
ENOUGH_EXACT = 0.5              # less when the fingers themselves were seen
ENOUGH_BELOW = 1.6              # below the neck more: hands pass in front of the body all the time
LEGS_SURE = 0.7                 # legs behind a desk are guesses unless they are this certain
BEHIND = -30.0                  # parts this far behind the middle of the head are hidden by it
HANGING = 25.0                  # a straight arm this close to straight down just hangs
WRIST_SURE = 0.45               # a wrist has to be this certain before the fingers are read there
HAND_LENGTH = 190.0             # wrist to fingertips, in millimetres
NEAR_HEAD = 380.0               # a wrist this near the head may have its hand on it
AROUND_HEAD = 460.0             # hands are looked for in a square this wide around the head
HANDS = ("left", "right")

THUMB, INDEX, MIDDLE, RING, LITTLE = 4, 8, 12, 16, 20
TIPS = {THUMB: 0.7, INDEX: 1.0, MIDDLE: 1.0, RING: 0.7, LITTLE: 0.5,
        5: 0.35, 9: 0.35, 13: 0.35, 17: 0.35, 0: 0.2}      # and the palm: a head can rest in a hand

FACE = {"eye", "nose", "mouth", "cheek", "chin", "jaw", "forehead", "temple"}
HEAD = {"top of the head", "back of the head", "ear"}
NECK = {"throat", "back of the neck"}
COARSE = {**{p: "face" for p in FACE}, **{p: "head" for p in HEAD}, **{p: "neck" for p in NECK}}
UNDER_HEADPHONES = {"ear", "temple"}
ON_HEAD = FACE | HEAD | {"face", "head", "headphones"}
WHOLE = "head"                  # a hand on the head, but on none of its parts
TORSO = {"chest", "stomach", "hip", "thigh", "knee"}
ARMS = {"shoulder", "upper arm", "elbow", "forearm"}


@dataclass
class Zone:
    name: str
    a: np.ndarray               # it reaches from here
    b: np.ndarray               # to here
    size: float                 # and this far around that line
    arm: Optional[int] = None   # the arm it belongs to: a hand can't touch its own

    def off(self, point: np.ndarray) -> float:
        """Distance of a point from the middle, in sizes: below 1 is inside."""
        line = self.b - self.a
        along = float(np.clip((point - self.a) @ line / (line @ line + 1e-6), 0, 1))
        return float(np.linalg.norm(point - self.a - along * line)) / max(self.size, 1.0)


def point(k: np.ndarray, i: int, least: float = SEEN) -> Optional[np.ndarray]:
    return k[i, :2].astype(np.float32) if k[i, 2] >= least else None


def forearm(k: np.ndarray, side: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(wrist, elbow) of one arm. A hand at the face often covers the elbow or leaves the picture with
    it. Then a rough elbow does, or the arm is taken to come from below."""
    wrist = point(k, 9 + side)
    if wrist is None:
        return None, None
    elbow = point(k, 7 + side, HINT)
    return wrist, elbow if elbow is not None else wrist + np.array([0.0, 60.0], np.float32)


def middle(*points) -> Optional[np.ndarray]:
    known = [p for p in points if p is not None]
    return np.mean(known, axis=0) if known else None


def scale_of(k: np.ndarray, found: Optional[headmod.Head]) -> Optional[float]:
    """Pixels per millimetre where this person is."""
    if found is not None:
        return found.scale
    left, right = point(k, 5), point(k, 6)
    if left is None or right is None:
        return None
    wide = float(np.linalg.norm(left - right))
    down = [float(np.linalg.norm(h - s)) for s, h in ((left, point(k, 11)), (right, point(k, 12))) if h is not None]
    return max(wide / SHOULDER_WIDTH, max(down, default=0.0) / 480.0) or None


def zones(k: np.ndarray, found: Optional[headmod.Head]) -> List[Zone]:
    """Every part of the body that can be told where it is."""
    scale = scale_of(k, found)
    if not scale:
        return []
    out = [Zone(p.name, p.at, p.at, p.size) for p in visible_parts(found)] if found else []
    if found:
        near = headmod.by_name(found)
        middle_of_it = (near["top of the head"].at + near["chin"].at) / 2
        out.append(Zone(WHOLE, middle_of_it, middle_of_it, 135 * scale))
    shoulders, elbows, wrists = ([point(k, i) for i in pair] for pair in ((5, 6), (7, 8), (9, 10)))
    hips, knees = ([point(k, i) for i in pair] for pair in ((11, 12), (13, 14)))
    for side in (0, 1):
        s, e, w = shoulders[side], elbows[side], wrists[side]
        if s is not None:
            out.append(Zone("shoulder", s, s, 75 * scale, side))
        if e is not None:
            out.append(Zone("elbow", e, e, 48 * scale, side))
            if s is not None:
                out.append(Zone("upper arm", s + 0.3 * (e - s), s + 0.85 * (e - s), 48 * scale, side))
            if w is not None:
                out.append(Zone("forearm", e + 0.2 * (w - e), e + 0.85 * (w - e), 40 * scale, side))
        if hips[side] is not None and knees[side] is not None and min(k[11 + side, 2], k[13 + side, 2]) >= LEGS_SURE:
            h, n = hips[side], knees[side]
            out += [Zone("thigh", h + 0.25 * (n - h), h + 0.85 * (n - h), 75 * scale), Zone("knee", n, n, 65 * scale)]
    top, bottom = middle(*shoulders), middle(*hips)
    if top is not None and bottom is not None:
        half = 105 * scale
        if shoulders[0] is not None and shoulders[1] is not None:
            half = max(half, 0.42 * float(np.linalg.norm(shoulders[0] - shoulders[1])))
        down = bottom - top
        out += [Zone("chest", top + 0.18 * down, top + 0.42 * down, half),
                Zone("stomach", top + 0.55 * down, top + 0.85 * down, half)]
        out += [Zone("hip", h, h, 70 * scale) for i, h in enumerate(hips) if h is not None and k[11 + i, 2] >= LEGS_SURE]
    return out


def visible_parts(found: headmod.Head) -> list:
    """The head's parts on the side of the camera. What is behind the head can't be seen being touched,
    unless it sticks out at the edge."""
    near = headmod.by_name(found)
    centre = np.mean([near["top of the head"].at, near["chin"].at], axis=0)
    out = []
    for part in near.values():
        sticks_out = np.linalg.norm(part.at - centre) > 62 * found.scale
        if part.front >= BEHIND or sticks_out:
            out.append(part)
    return out


def fingertips(points: Optional[np.ndarray], wrist, elbow, scale: float) -> List[Tuple[np.ndarray, float]]:
    """Where the hand can touch something: (place, weight). Without finger points it is guessed from
    the direction of the forearm."""
    if points is not None:
        return [(points[i], w) for i, w in TIPS.items()]
    if wrist is None or elbow is None:
        return []
    arm = wrist - elbow
    arm = arm / (np.linalg.norm(arm) + 1e-6)
    return [(wrist + arm * reach * scale, w) for reach, w in ((60, 0.8), (100, 1.0), (140, 1.0))]


def hangs(shoulder, elbow, wrist) -> bool:
    """An arm that hangs down ends at the hip and the thigh without touching them on purpose."""
    if shoulder is None or elbow is None or wrist is None:
        return False
    down = np.array([0.0, 1.0])
    parts = [(elbow - shoulder), (wrist - elbow)]
    return all(np.degrees(np.arccos(np.clip(p @ down / (np.linalg.norm(p) + 1e-6), -1, 1))) < HANGING
               for p in parts)


def touched(k: np.ndarray, side: int, tips: Sequence[Tuple[np.ndarray, float]], places: Sequence[Zone],
            exact: bool, headphones: Sequence[tuple] = ()) -> Optional[str]:
    """The part of the body under one hand, or None."""
    weights: Dict[str, float] = {}
    places = [z for z in places if z.name != WHOLE or exact]
    for at, weight in tips:
        best = min(((z.off(at) + (1.0 if z.name == WHOLE and z.off(at) <= 1 else 0.0), z.name)
                    for z in places if z.arm != side), default=None)
        if best and best[0] <= (2.0 if best[1] == WHOLE else FACE_FIRST):
            name = best[1] if exact else COARSE.get(best[1], best[1])
            if best[1] in UNDER_HEADPHONES and any(inside(at, box) for box in headphones):
                name = "headphones"
            weights[name] = weights.get(name, 0.0) + weight * (1.0 - 0.5 * min(best[0], 1.0))
    if not weights:
        return behind_head(k, side)
    if len(weights) > 1 and weights.get(WHOLE, 0.0) < 2 * max(v for n, v in weights.items() if n != WHOLE):
        weights.pop(WHOLE, None)        # a part says more than just "head"
    name = max(weights, key=weights.get)
    below = name in TORSO or name in ARMS
    if (below and not exact) or weights[name] < (
            ENOUGH_BELOW if below else ENOUGH_EXACT if exact else ENOUGH):
        return None         # arms that lie on the desk cross in the picture without touching
    if name in TORSO and hangs(*(point(k, i + side) for i in (5, 7, 9))):
        return None
    return name


def inside(at: np.ndarray, box: tuple) -> bool:
    return bool(box[0] <= at[0] <= box[2] and box[1] <= at[1] <= box[3])


def behind_head(k: np.ndarray, side: int) -> Optional[str]:
    """An elbow up beside the head with the hand out of sight: the hand is behind the head."""
    shoulder, elbow, wrist = (point(k, i + side) for i in (5, 7, 9))
    face = middle(*(point(k, i) for i in range(5)))
    if wrist is not None or elbow is None or shoulder is None or face is None:
        return None
    upper = float(np.linalg.norm(elbow - shoulder))
    level = elbow[1] < shoulder[1] - 0.4 * upper
    return "back of the head" if level and np.linalg.norm(elbow - face) < 2.2 * upper else None


class OwnTouch:
    """What each hand of one person has been on lately."""

    def __init__(self):
        self.seen = {side: deque() for side in (0, 1)}      # (t, part or None)
        self.last: Dict[Tuple[int, str], float] = {}        # (hand, part) -> when last touched

    def update(self, parts: Sequence[Optional[str]], t: float) -> None:
        for side, part in enumerate(parts):
            seen = self.seen[side]
            seen.append((t, part))
            while t - seen[0][0] > OLDEST or (len(seen) > FEWEST + 1 and t - seen[0][0] > HOLD_SECONDS):
                seen.popleft()
            if part is None:
                continue
            when = [at for at, p in seen if p == part]
            if len(when) >= FEWEST and len(when) >= SHARE * len(seen) and when[-1] - when[0] >= LASTED:
                self.last[side, part] = t

    def current(self, t: float) -> Dict[str, str]:
        """hand -> the part it is on."""
        out: Dict[str, str] = {}
        for (side, part), at in sorted(self.last.items(), key=lambda item: item[1]):
            if t - at <= KEEP_SECONDS:
                out[HANDS[side]] = part
        return out

    def on_head(self, t: float) -> bool:
        return any(part in ON_HEAD for part in self.current(t).values())

    def words(self, t: float) -> List[str]:
        """For example ["chin"] or ["both ears"]."""
        parts = list(self.current(t).values())
        if len(parts) == 2 and parts[0] == parts[1] and parts[0] in ("ear", "eye", "cheek", "knee", "hip", "temple"):
            return [f"both {parts[0]}s"]
        return list(dict.fromkeys(parts))


def of_them(thing: str) -> str:
    """"own chin" and "top of the head", said about somebody."""
    for name in ("head", "neck"):
        thing = thing.replace(f"of the {name}", f"of their {name}")
    return thing.replace("own ", "their ")


@dataclass
class Seen:
    """Both hands of one person in one picture; the left one first."""
    zones: List[Zone]
    tips: list                      # (places that can touch, were the fingers seen) for each hand
    parts: List[Optional[str]]      # what each hand is on
    hands: list                     # what the finger reader returned, or None


def look(reader, frame: np.ndarray, k: np.ndarray, found: Optional[headmod.Head], headphones: Sequence[tuple] = (),
         busy: Sequence[bool] = (False, False)) -> Seen:
    """Where both hands of one person are. `reader` is a hands.HandReader, or None to go by the arms
    alone. Hands that are `busy` elsewhere are left out."""
    places, scale = zones(k, found), scale_of(k, found)
    points: List[Optional[np.ndarray]] = [None, None]
    hands = [None, None]
    arms = [(None, None) if busy[side] else forearm(k, side) for side in (0, 1)]
    if reader is not None and scale:
        for side, (wrist, elbow) in enumerate(arms):
            if wrist is not None and k[9 + side, 2] >= WRIST_SURE:
                hands[side] = reader.read(frame, wrist, elbow, HAND_LENGTH * scale)
                points[side] = hands[side].points if hands[side] is not None else None
        if found is not None and any(may_be_up(arms[i], points[i], busy[i], found) for i in (0, 1)):
            centre = np.mean([p.at for p in headmod.by_name(found).values()], axis=0)
            add_found(points, reader.find(frame, centre, AROUND_HEAD * scale, scale), arms, scale)
    tips = [([], False) if busy[side] else (fingertips(points[side], *arms[side], scale or 1.0),
                                            points[side] is not None) for side in (0, 1)]
    return Seen(places, tips, [None if busy[side] else touched(k, side, tips[side][0], places, tips[side][1], headphones)
                               for side in (0, 1)], hands)


def may_be_up(arm: tuple, points: Optional[np.ndarray], busy: bool, found: headmod.Head) -> bool:
    """Could this hand be on the head without having been seen there?"""
    if busy or points is not None:
        return False
    if arm[0] is None:
        return True
    centre = np.mean([p.at for p in headmod.by_name(found).values()], axis=0)
    return bool(np.linalg.norm(arm[0] - centre) <= NEAR_HEAD * found.scale)


def add_found(points: list, hands: Sequence[np.ndarray], arms: Sequence[tuple], scale: float) -> None:
    """Give the hands that were found around the head to the arms whose hand wasn't seen."""
    for hand in hands:
        if any(p is not None and np.linalg.norm(p.mean(axis=0) - hand.mean(axis=0)) < 60 * scale for p in points):
            continue        # that one was read already
        free = [side for side in (0, 1) if points[side] is None]
        if not free:
            return
        away = [np.linalg.norm(arms[side][0] - hand[0]) if arms[side][0] is not None else 300 * scale for side in free]
        points[free[int(np.argmin(away))]] = hand
