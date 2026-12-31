"""Things that somebody has named, and keeping an eye on them.

No model knows everything: a hat that hangs upside down on a whiteboard is a cat to one and a mirror to
the other. Somebody who clicks on it and types "hat" settles that. From then on the thing is
recognised by its edges.

Edges are used because they stay when the light changes. Every small part of a picture gets the
direction in which its brightness changes, and two places are alike when those directions agree.
Measured on the camera, by day and in infrared, the same thing scores 0.6 to 0.9 and any other place
less than 0.45. CLIP, which knows the meaning of pictures, can't tell the two apart that well.

A thing that is no longer in its place is looked for in the rest of the picture. It is found again when it
still looks about the same: not when it was turned round or is much nearer now.
"""
import base64
import json
import logging
import math
import os
import pathlib
import re
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

SIDE = 48                   # things are compared at this size, in pixels
FAINT = 50.0                # weaker edges than this count for less, so that noise says nothing
NEAR = 0.08                 # a thing may shift by this share of its size and still be in its place
WOBBLE = 1.5                # differences in place up to this are not movement, in small pixels
THERE = 0.5                 # alike enough to be there, when it is looked for in its place
FOUND = 0.65                # and this much when it is looked for in the whole picture
SAME = 0.5                  # share that two boxes have in common when they are about the same thing
COVERED = 0.3               # things behind somebody for more than this are not judged
MISSES = 3                  # looks in a row without it before it is taken to be gone
LOOK_SECONDS = 2.0          # between two looks at the same thing
SEARCH_SECONDS = 10.0       # between two searches of the whole picture for it
TOO_DARK = 6.0              # a picture with less contrast than this shows nothing
LEAST_SIDE = 16             # smaller things can't be compared, in pixels
LEAST_EDGES = 0.02          # nor can things without any edges, such as a piece of wall
MOST_THINGS = 40
LONGEST_NAME = 30


def edges(grey: np.ndarray) -> np.ndarray:
    """The direction in which the brightness changes at every place, weaker where it hardly does."""
    grey = cv2.GaussianBlur(grey.astype(np.float32), (3, 3), 0)
    across, down = cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    strength = np.hypot(across, down) + FAINT
    return np.dstack([across / strength, down / strength])


def alike(view: np.ndarray, thing: np.ndarray) -> Tuple[float, Tuple[int, int]]:
    """How well the edges of a thing fit the best place in a view (up to 1), and where that is."""
    if view.shape[0] < thing.shape[0] or view.shape[1] < thing.shape[1]:
        return 0.0, (0, 0)
    fit = sum(cv2.matchTemplate(view[..., i], thing[..., i], cv2.TM_CCORR) for i in (0, 1))
    ones = np.ones(thing.shape[:2], np.float32)
    there = cv2.matchTemplate((view ** 2).sum(axis=2), ones, cv2.TM_CCORR)
    own = float((thing ** 2).sum())
    # Places with next to no edges would otherwise fit anything, or nothing, by chance.
    fit = fit / np.sqrt(own * (np.maximum(there, 0) + 0.1 * own) + 1e-6)
    y, x = np.unravel_index(int(fit.argmax()), fit.shape)
    return float(fit[y, x]) * math.sqrt(1.1), (int(x), int(y))


def cut(grey: np.ndarray, box: Sequence[float], margin: float = 0.0) -> Tuple[np.ndarray, Tuple[int, int]]:
    """The part of a picture inside a box and a margin around it, and its top left corner."""
    x1, y1, x2, y2 = box
    more = margin * max(x2 - x1, y2 - y1)
    left, top = max(int(x1 - more), 0), max(int(y1 - more), 0)
    return grey[top:int(math.ceil(y2 + more)), left:int(math.ceil(x2 + more))], (left, top)


def shrink(grey: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 1:
        return grey
    return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def tidy(name: object) -> str:
    """A name as it is stored, or ValueError with the reason why it can't be used."""
    if not isinstance(name, str):
        raise ValueError("Type a name.")
    name = re.sub(r"\s+", " ", name).strip().lower()
    if not name:
        raise ValueError("Type a name.")
    if len(name) > LONGEST_NAME:
        raise ValueError(f"The name can have {LONGEST_NAME} letters at most.")
    if not all(c.isalnum() or c in " -'&.+/" for c in name):
        raise ValueError("Use letters, numbers and spaces only.")
    if name == "person":
        raise ValueError("People are followed by themselves. Name things only.")
    return name


@dataclass
class Lesson:
    """One thing that somebody has named, or that is never to be shown (`hidden`)."""
    id: int
    name: str
    box: tuple
    picture: np.ndarray         # small and grey
    since: float
    hidden: bool = False
    there: bool = False         # seen at the last looks
    score: float = 0.0
    misses: int = 0
    looked: float = -1e9
    searched: float = -1e9
    known: bool = False         # whether it was looked for since the start
    edges: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        self.edges = edges(self.picture)

    @property
    def scale(self) -> float:
        return min(SIDE / max(self.box[2] - self.box[0], self.box[3] - self.box[1]), 1.0)

    def outline(self) -> list:
        x1, y1, x2, y2 = self.box
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    def shifted(self, box: tuple) -> bool:
        """Is this another place, or the same one as exactly as it can be told at this size?"""
        return max(abs(box[0] - self.box[0]), abs(box[1] - self.box[1])) > WOBBLE / self.scale

    def compare(self, grey: np.ndarray) -> Tuple[float, tuple]:
        """Is it still in its place? Returns how alike it is, and where exactly."""
        part, corner = cut(grey, self.box, NEAR)
        score, at = alike(edges(shrink(part, self.scale)), self.edges)
        return score, self._moved_to(corner, at)

    def search(self, grey: np.ndarray) -> Tuple[float, tuple]:
        """The same for the best place in the whole picture."""
        score, at = alike(edges(shrink(grey, self.scale)), self.edges)
        return score, self._moved_to((0, 0), at)

    def _moved_to(self, corner: Tuple[int, int], at: Tuple[int, int]) -> tuple:
        x, y = (round(corner[i] + at[i] / self.scale) for i in (0, 1))
        return x, y, x + self.box[2] - self.box[0], y + self.box[3] - self.box[1]


def shared(a: Sequence[float], b: Sequence[float]) -> float:
    """What two boxes have in common, as a share of what they cover together."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def behind(box: Sequence[float], people: Sequence[Sequence[float]]) -> bool:
    """Is somebody in front of so much of it that it can't be judged?"""
    size = (box[2] - box[0]) * (box[3] - box[1])
    for p in people:
        w, h = min(box[2], p[2]) - max(box[0], p[0]), min(box[3], p[3]) - max(box[1], p[1])
        if w > 0 and h > 0 and w * h > COVERED * size:
            return True
    return False


class Taught:
    def __init__(self, folder: Optional[pathlib.Path] = None):
        self.file = pathlib.Path(folder) / "names.json" if folder else None
        self.lessons: List[Lesson] = []
        self.lock = threading.RLock()       # the page adds things while the analysis looks at them
        self._load()

    # --- what somebody tells -----------------------------------------------------------------

    def add(self, name: object, box: Sequence[float], frame: np.ndarray, t: float,
            hidden: bool = False) -> Lesson:
        """Somebody named what is in this box, or wants it `hidden`. ValueError says what is wrong."""
        name = "" if hidden else tidy(name)
        box = self._checked(box, frame.shape)
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        side = max(box[2] - box[0], box[3] - box[1])
        picture = shrink(cut(grey, box)[0], min(SIDE / side, 1.0))
        if float((edges(picture) ** 2).sum(axis=2).mean()) < LEAST_EDGES:
            raise ValueError("There is too little to see here to recognise it again.")
        with self.lock:
            # Naming the same thing again corrects the name.
            kept = [x for x in self.lessons if shared(x.box, box) < SAME]
            if len(kept) >= MOST_THINGS:
                raise ValueError(f"There are {MOST_THINGS} names already. Remove one first.")
            lesson = Lesson(max((x.id for x in self.lessons), default=0) + 1, name, box, picture, t, hidden,
                            there=True, score=1.0, looked=t, known=True)
            self.lessons = kept + [lesson]
            self._save()
        return lesson

    @staticmethod
    def _checked(box: Sequence[float], shape: Sequence[int]) -> tuple:
        values = [float(v) for v in box]
        if len(values) != 4 or not all(math.isfinite(v) for v in values):
            raise ValueError("Click on a thing or draw a box around it.")
        h, w = shape[:2]
        x1, x2 = (min(max(v, 0), w) for v in sorted((values[0], values[2])))
        y1, y2 = (min(max(v, 0), h) for v in sorted((values[1], values[3])))
        box = tuple(int(round(v)) for v in (x1, y1, x2, y2))
        if min(box[2] - box[0], box[3] - box[1]) < LEAST_SIDE:
            raise ValueError("The box is too small. Draw it around the whole thing.")
        if box[2] - box[0] > 0.95 * w and box[3] - box[1] > 0.95 * h:
            raise ValueError("That is the whole picture. Draw the box around one thing.")
        return box

    def remove(self, number: int) -> None:
        with self.lock:
            self.lessons = [x for x in self.lessons if x.id != number]
            self._save()

    # --- looking ---------------------------------------------------------------------------

    def look(self, frame: np.ndarray, people: Sequence[tuple], t: float) -> List[Tuple[str, str]]:
        """Look at the thing whose turn it is. Returns what is new: ("gone", "back" or "moved", name)."""
        with self.lock:
            waiting = [x for x in self.lessons if t - x.looked >= LOOK_SECONDS]
            if not waiting:
                return []
            lesson = min(waiting, key=lambda x: x.looked)
            lesson.looked = t
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if behind(lesson.box, people) or float(grey[::8, ::8].std()) < TOO_DARK:
                return []
            before, first = lesson.there, not lesson.known
            score, box = lesson.compare(grey)
            lesson.score = score
            if score >= THERE:
                lesson.misses, lesson.there, lesson.known = 0, True, True
                if score >= FOUND and lesson.shifted(box):
                    lesson.box = self._inside(box, frame.shape)
                return [] if before or first or lesson.hidden else [("back", lesson.name)]
            lesson.misses += 1
            if lesson.misses < MISSES:
                return []
            lesson.there, lesson.known = False, True
            return self._search(lesson, grey, people, t, before)

    def _search(self, lesson: Lesson, grey: np.ndarray, people: Sequence[tuple], t: float,
                before: bool) -> List[Tuple[str, str]]:
        """It isn't in its place: is it anywhere else?"""
        if lesson.hidden:
            return []
        if t - lesson.searched >= SEARCH_SECONDS:
            lesson.searched = t
            score, box = lesson.search(grey)
            taken = any(shared(x.box, box) >= SAME for x in self.lessons if x is not lesson and x.there)
            if score >= FOUND and not taken and not behind(box, people):
                lesson.box, lesson.score = self._inside(box, grey.shape), score
                lesson.there, lesson.misses = True, 0
                self._save()
                return [("moved", lesson.name)]
        return [("gone", lesson.name)] if before else []

    @staticmethod
    def _inside(box: tuple, shape: Sequence[int]) -> tuple:
        """The same box, pushed back when it sticks out of the picture."""
        h, w = shape[:2]
        x = min(max(box[0], 0), max(w - (box[2] - box[0]), 0))
        y = min(max(box[1], 0), max(h - (box[3] - box[1]), 0))
        return x, y, x + box[2] - box[0], y + box[3] - box[1]

    def start_over(self) -> None:
        """The picture was turned: nothing is known to be there until it is seen again."""
        with self.lock:
            for x in self.lessons:
                x.there, x.known, x.misses, x.looked = False, False, 0, -1e9

    # --- what is known ------------------------------------------------------------------------

    def present(self) -> List[Lesson]:
        """Named things that are there now."""
        with self.lock:
            return [x for x in self.lessons if x.there and not x.hidden]

    def replaces(self, box: tuple) -> bool:
        """Has somebody said what is in this box, or that it isn't to be shown?"""
        with self.lock:
            return any(x.there and shared(x.box, box) >= SAME for x in self.lessons)

    def describe(self) -> List[dict]:
        with self.lock:
            return [{"id": x.id, "name": x.name, "hidden": x.hidden, "there": x.there, "box": list(x.box)}
                    for x in self.lessons]

    # --- on disk ---------------------------------------------------------------------------

    def _save(self) -> None:
        if self.file is None:
            return
        data = [{"id": x.id, "name": x.name, "box": list(x.box), "since": x.since, "hidden": x.hidden,
                 "picture": base64.b64encode(cv2.imencode(".png", x.picture)[1].tobytes()).decode()}
                for x in self.lessons]
        partly = self.file.with_suffix(".tmp")
        try:
            partly.write_text(json.dumps(data), encoding="utf-8")
            os.replace(partly, self.file)
        except OSError as exc:
            log.warning("Names not saved (%s)", exc)

    def _load(self) -> None:
        if self.file is None or not self.file.exists():
            return
        try:
            for x in json.loads(self.file.read_text(encoding="utf-8")):
                data = np.frombuffer(base64.b64decode(x["picture"]), np.uint8)
                picture = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
                if picture is None:
                    raise ValueError("a picture is damaged")
                self.lessons.append(Lesson(int(x["id"]), str(x["name"]), tuple(int(v) for v in x["box"]), picture,
                                           float(x["since"]), bool(x["hidden"])))
        except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
            log.warning("Names given earlier can't be read (%s)", exc)
