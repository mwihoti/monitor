"""Decide what a thing is called, from more than one opinion.

The detector always answers with the closest name it knows, so a single answer proves little: the
corner of a sheet of paper becomes a bottle. Three kinds of evidence are therefore combined, as in
Bayes' rule, by multiplying them:

  seen      how sure the detector was of each name, averaged over all sightings
  compared  how well each name fits a close-up, judged by CLIP, a model trained separately
  expected  how likely the thing is in this kind of room

The result is shared out over all names. A name that gets too small a share is not reported as a
fact, but as "not sure".
"""
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

SURE = 0.55                 # share of the evidence a name needs before it is believed
UNSURE = 0.45               # a believed name is dropped again below this
SEEN_FLOOR = 0.04           # odds of a name that the detector never gave
MOST_SURE = 0.95            # the detector is never taken to be more certain than this
FIT_FLOOR = 0.03            # what a name gets that does not fit the close-up at all
OUT_OF_PLACE = 0.1          # weight of a thing that does not belong in this kind of room
LOOKS = 4                   # close-ups compared before a name is settled
LOOK_AGAIN = 300.0          # settled names are compared again this often, in seconds
LOOK_GAP = 1.0              # at least this long between two close-ups of one thing
SEEN_LATELY = 0.5           # the thing must have been seen this recently, or the box may be wrong
LOOKS_KEPT = 6              # older close-ups count less than this many
MARGINS = (0.1, 0.4)        # room around the thing, in turn, as a share of its size
COVERED = 0.45              # things behind somebody for more than this have to wait
PLAIN = 0.58                # the detector alone has to be this sure of things that keep waiting
STEADY_FROM, STEADY_FULL = 10, 40   # sightings from which, and by which, a steady name counts in full
STEADY_ODDS = 6.0           # a name that never changes gains this many times its odds
STEADY_AGREES = 0.6         # share of all votes the name needs to be called steady
STEADY_SEEN = 0.35          # and how sure the detector has to be of it on average
STEADY_PLAIN = 0.4          # a steady name needs only this much when no close-up can be compared
OTHERWISE = 0.4             # a close-up that fits another name this well overrules steadiness
NEIGHBOUR = 0.06            # a known thing that fills this much of a close-up explains what CLIP says of it
MIN_SIDE = 12               # smaller things show too little to compare, in pixels
CLOSE_UP = 224              # the size CLIP looks at

# Things that belong in some rooms only.
BELONGS = {
    "toilet": {"bathroom"},
    "bed": {"bedroom", "nursery"},
    "washing machine": {"laundry room", "bathroom", "kitchen", "garage"},
    "oven": {"kitchen"},
    "stove": {"kitchen"},
    "refrigerator": {"kitchen", "dining room", "garage"},
    "dish rack": {"kitchen", "laundry room"},
    "pan": {"kitchen", "dining room"},
    "pot": {"kitchen", "dining room"},
    "tap": {"kitchen", "bathroom", "laundry room", "garage"},
    "sink": {"kitchen", "bathroom", "laundry room", "garage"},
}


def expected(label: str, room: Optional[str]) -> float:
    """How well a thing fits in this kind of room, up to 1."""
    if room is None or label not in BELONGS or room in BELONGS[label]:
        return 1.0
    return OUT_OF_PLACE


def odds(sure: float) -> float:
    """Certainty as odds: 0.5 is one to one, 0.84 is five to one. Being sure counts for much more
    than being half sure."""
    sure = min(sure, MOST_SURE)
    return sure / (1 - sure)


def steadiness(seen: Dict[str, float], hits: int) -> float:
    """How far a thing has proved to keep its name, 0 to 1. A camera that looks up from the desk shows
    things from an angle that fits no close-up well; seeing the same thing fifty times then says more."""
    total = sum(seen.values())
    best = max(seen.values(), default=0.0)
    if not total or best < STEADY_SEEN or best < STEADY_AGREES * total:
        return 0.0
    return min(max((hits - STEADY_FROM) / (STEADY_FULL - STEADY_FROM), 0.0), 1.0)


def overruled(name: str, fits: Dict[str, float]) -> bool:
    """Does the close-up clearly show something else? Then it doesn't matter how often the detector
    said this name: it can be wrong in the same way every time."""
    return any(fit >= OTHERWISE for other, fit in fits.items() if other != name)


def combine(seen: Dict[str, float], fits: Optional[Dict[str, float]],
            room: Optional[str] = None, steady: float = 0.0) -> List[Tuple[str, float]]:
    """Share the evidence out over all names, the strongest first. Without a comparison only the
    detector's word is left, which is then taken as it is. `steady` comes from steadiness()."""
    if not fits:
        total = sum(seen.values())
        shares = {k: v / total for k, v in seen.items()} if total else {}
    else:
        sure = {k: odds(v) for k, v in seen.items()}
        most = max(seen, key=seen.get, default=None)
        if steady and not overruled(most, fits):
            sure[most] *= 1 + (STEADY_ODDS - 1) * steady
        shares = {k: (sure.get(k, 0.0) + SEEN_FLOOR) * (fits.get(k, 0.0) + FIT_FLOOR) * expected(k, room)
                  for k in set(seen) | set(fits)}
        total = sum(shares.values())
        shares = {k: v / total for k, v in shares.items()}
    return sorted(shares.items(), key=lambda kv: (-kv[1], kv[0]))


def believed(name: str, share: float, before: Optional[str]) -> bool:
    """Is this share enough? A name that was believed before is kept a little longer, so that it
    doesn't flicker."""
    return share >= (UNSURE if name == before else SURE)


def average(old: Optional[Dict[str, float]], new: Dict[str, float], count: int) -> Dict[str, float]:
    """Running average of the comparisons; `count` includes the new one."""
    if not old:
        return dict(new)
    part = 1.0 / min(count, LOOKS_KEPT)
    return {k: old.get(k, 0.0) * (1 - part) + new.get(k, 0.0) * part for k in set(old) | set(new)}


def without(fits: Dict[str, float], names: Iterable[str]) -> Dict[str, float]:
    """The comparison without these names, adding up to 1 again. A close-up of a desk also shows the
    whiteboard behind it; when that one is known, "whiteboard" says nothing about the desk."""
    names = set(names)
    left = {k: v for k, v in fits.items() if k not in names}
    total = sum(left.values())
    return {k: v / total for k, v in left.items()} if total else dict(fits)


def surroundings(box: tuple) -> tuple:
    """Everything that the widest close-up of a thing shows."""
    x1, y1, x2, y2 = box
    half = (0.5 + max(MARGINS)) * max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return cx - half, cy - half, cx + half, cy + half


def close_up(frame: np.ndarray, box: tuple, margin: float) -> Optional[np.ndarray]:
    """A square cut around a thing. It is never stretched, because a can that is made wider looks
    like a cup."""
    x1, y1, x2, y2 = box
    if min(x2 - x1, y2 - y1) < MIN_SIDE:
        return None
    half = (0.5 + margin) * max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = frame.shape[:2]
    part = frame[max(int(cy - half), 0):min(int(cy + half) + 1, h),
                 max(int(cx - half), 0):min(int(cx + half) + 1, w)]
    if not part.size:
        return None
    return square(part)


def square(part: np.ndarray) -> np.ndarray:
    """Fill up the short side with the picture's edge, and make it the size CLIP looks at."""
    h, w = part.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    part = cv2.copyMakeBorder(part, top, side - h - top, left, side - w - left, cv2.BORDER_REPLICATE)
    return cv2.resize(part, (CLOSE_UP, CLOSE_UP),
                      interpolation=cv2.INTER_AREA if side > CLOSE_UP else cv2.INTER_CUBIC)


class SecondOpinion:
    """Compares close-ups of things with every name in the vocabulary."""

    def __init__(self, clip, prompts: Dict[str, str]):
        self.clip = clip
        self.words = [w for w, name in prompts.items() if name != "person"]
        self.names = [prompts[w] for w in self.words]
        self.text = np.asarray(clip.embed_text([f"a photo of a {w}" for w in self.words]))

    def compare(self, frame: np.ndarray, box: tuple, look: int = 0) -> Optional[Dict[str, float]]:
        """How well each name fits what is in the box, adding up to 1. None when it is too small.
        Each `look` takes a wider or narrower cut than the one before."""
        view = close_up(frame, box, MARGINS[look % len(MARGINS)])
        if view is None:
            return None
        fits: Dict[str, float] = {}
        for name, score in zip(self.names, self.clip.score(view, self.text)):   # several wordings can mean one thing
            fits[name] = fits.get(name, 0.0) + float(score)
        return fits


def covered(box: tuple, other: tuple) -> float:
    """Share of `box` that lies behind the `other` one."""
    w = min(box[2], other[2]) - max(box[0], other[0])
    h = min(box[3], other[3]) - max(box[1], other[1])
    size = (box[2] - box[0]) * (box[3] - box[1])
    return w * h / size if w > 0 and h > 0 and size > 0 else 0.0


def next_to_check(items: Iterable, t: float, people: Iterable[tuple] = ()):
    """The thing whose name needs a comparison most, or None. Things that somebody is in front of
    have to wait, because the close-up would show the person."""
    people = list(people)
    waiting = [it for it in items
               if it.hits >= 2 and t - it.looked >= (LOOK_GAP if it.looks < LOOKS else LOOK_AGAIN)
               and t - it.last_seen <= SEEN_LATELY
               and not any(covered(it.box, p) > COVERED for p in people)]
    return min(waiting, key=lambda it: (it.looks, it.looked), default=None)
