"""Read hand signs from the fingers.

The body tracker only has one point per wrist, so signs need their own model. This uses the
networks inside Google's MediaPipe Gesture Recognizer, run with OpenVINO: one places 21 points
on a hand, and two small ones turn those points into a sign.

The body tracker mostly says where the wrists are. It loses them when a hand is on the head or in front
of the face, so there MediaPipe's own hand finder looks as well. That one takes headphones for a hand now
and then; what it finds only counts when the point network is nearly certain of it too.
"""
import math
import pathlib
from collections import Counter
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from face import apply, brightening, cut

MODELS = pathlib.Path(__file__).with_name("models") / "hand"

MIN_PRESENCE = 0.6          # the point network's own check that it is looking at a hand
MIN_SIGN = 0.55             # signs less certain than this are not reported
HAND_LENGTH = 1.0           # wrist to fingertips, in head sizes
# Where to look first: (how far past the wrist, how wide), in hand lengths. Wrist positions are
# often a little off, so the best of a few tries is taken.
LOOKS = ((0.5, 2.2), (0.8, 2.0), (0.3, 1.6))
FOUND = 0.2                 # the finder's own certainty; low, because every find is checked again
FOUND_PRESENCE = 0.93       # a found hand needs this from the point network
TRIED = 3                   # places the finder may suggest at a time
FINDER = 192                # the finder looks at a square of this many pixels
PALM = (45.0, 125.0)        # wrist to the middle finger's base, in millimetres; hands seen end on are shorter
LEAST_FIND = 45.0           # and finds smaller than this are no palms
SIGN_SECONDS = 1.6          # a sign has to be seen MIN_SEEN times within this
MIN_SEEN = 2

# Output order of the sign network, from its own label file.
SIGNS = [None, "fist", "open palm", "pointing up", "thumbs down", "thumbs up", "victory sign",
         "love-you sign"]

# When that network isn't sure: signs from which fingers are stretched (index to little finger).
COUNTED = {(True, True, False, False): "two fingers", (True, True, True, False): "three fingers",
           (True, False, False, True): "rock sign"}

WRIST, THUMB_TIP, INDEX_BASE, INDEX_TIP, MIDDLE_BASE, RING_BASE = 0, 4, 5, 8, 9, 13
FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))      # base, middle joint, tip


@dataclass
class Hand:
    points: np.ndarray      # (21, 2) in the full picture
    sign: Optional[str]
    confidence: float


@dataclass
class Look:
    """What the point network saw in one square of the picture."""
    presence: float
    points: np.ndarray
    depth: np.ndarray
    world: np.ndarray
    right: np.ndarray

    def next_square(self) -> Tuple[np.ndarray, float, float]:
        """(centre, width, angle) of a square fitted to these points, fingers up."""
        p = self.points
        along = (p[INDEX_BASE] + 2 * p[MIDDLE_BASE] + p[RING_BASE]) / 4 - p[WRIST]
        angle = math.atan2(along[0], -along[1])
        c, s = math.cos(angle), math.sin(angle)
        upright = p @ np.array([[c, -s], [s, c]])
        low, high = upright.min(axis=0), upright.max(axis=0)
        width = float((high - low).max())
        middle = (low + high) / 2 - (0, 0.1 * width)
        return np.array([[c, -s], [s, c]]) @ middle, 2.0 * width, angle


def finder_places() -> np.ndarray:
    """Centres of the 2016 places the finder looks at, in its own pixels."""
    out = []
    for cells, each in ((24, 2), (12, 6)):
        for y in range(cells):
            for x in range(cells):
                out += [((x + 0.5) / cells, (y + 0.5) / cells)] * each
    return np.array(out, np.float32) * FINDER


def normalised(points: np.ndarray) -> np.ndarray:
    """Points relative to the wrist, scaled to size 1, as the sign network expects."""
    p = points - points[WRIST]
    return p / (max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) + 1e-5)


def straight(points: np.ndarray) -> List[bool]:
    """Which of the four fingers are stretched out: the tip is well beyond the middle joint."""
    reach = np.linalg.norm(points - points[WRIST], axis=1)
    return [bool(reach[tip] > 1.15 * reach[joint]) for _, joint, tip in FINGERS]


def apart(hands: Sequence[np.ndarray], least: float) -> List[np.ndarray]:
    """Without those that are the same hand once more."""
    kept: List[np.ndarray] = []
    for points in hands:
        if all(np.linalg.norm(points.mean(axis=0) - k.mean(axis=0)) >= least for k in kept):
            kept.append(points)
    return kept


def is_ok_sign(points: np.ndarray) -> bool:
    """Thumb and index finger touching in a ring, the other three fingers stretched out."""
    palm = float(np.linalg.norm(points[MIDDLE_BASE] - points[WRIST])) + 1e-6
    touching = np.linalg.norm(points[THUMB_TIP] - points[INDEX_TIP]) < 0.3 * palm
    ring = np.linalg.norm(points[INDEX_TIP] - points[INDEX_BASE]) > 0.35 * palm
    return bool(touching and ring and all(straight(points)[1:]))


class HandReader:
    def __init__(self, folder: pathlib.Path = MODELS):
        import openvino as ov

        core = ov.Core()
        small = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 2}
        self.pointer, self.embedder, self.classifier = (
            core.compile_model(str(folder / f"{name}.tflite"), "CPU", small)
            for name in ("hand_landmarks_detector", "gesture_embedder", "canned_gesture_classifier"))
        found = folder / "hand_detector.tflite"     # older installations don't have it
        self.finder = core.compile_model(str(found), "CPU", small) if found.exists() else None
        self.places = finder_places()

    def find(self, frame: np.ndarray, centre, width: float, scale: float,
             least: float = FOUND_PRESENCE) -> List[np.ndarray]:
        """Hands in a square around `centre`, as their 21 points, the surest first. `scale` is pixels
        per millimetre there, to leave out what can't be a hand by its size; `least` is how sure
        the point network has to be."""
        if self.finder is None:
            return []
        light = brightening(frame, centre, width / 2)
        crop, back = cut(frame, np.asarray(centre, np.float32), width, 0.0, FINDER)
        boxes, scores = self.finder(crop[None] ** light).values()
        if boxes.shape[-1] != 18:
            boxes, scores = scores, boxes
        scores = 1 / (1 + np.exp(-np.clip(scores[0, :, 0], -50, 50)))
        found: List[Look] = []
        for at, angle, size in self._suggested(boxes[0], scores, back, width / FINDER, scale):
            ahead = np.array([math.sin(angle), -math.cos(angle)]) * 0.5 * size
            look = self._look(frame, at + ahead, 2.6 * size, angle, light)
            if look.presence > 0.5:
                again = self._look(frame, *look.next_square(), light)
                look = max(look, again, key=lambda v: v.presence)
            palm = float(np.linalg.norm(look.points[MIDDLE_BASE] - look.points[WRIST])) / scale
            if look.presence >= least and PALM[0] <= palm <= PALM[1]:
                found.append(look)
        found.sort(key=lambda v: -v.presence)
        return apart([v.points for v in found], 40 * scale)

    def _suggested(self, boxes: np.ndarray, scores: np.ndarray, back: np.ndarray, pixel: float, scale: float):
        """(place, direction of the fingers, size) of the best few palms, in the picture's pixels."""
        taken: List[np.ndarray] = []
        for i in np.argsort(-scores)[:40]:
            if scores[i] < FOUND or len(taken) >= TRIED:
                return
            at = boxes[i, :2] + self.places[i]
            size = float(boxes[i, 2]) * pixel
            if size < LEAST_FIND * scale or any(np.linalg.norm(at - other) < 15 for other in taken):
                continue
            taken.append(at)
            wrist, finger = (apply(back, boxes[i, j:j + 2] + self.places[i]) for j in (4, 8))
            yield apply(back, at), math.atan2(finger[0] - wrist[0], wrist[1] - finger[1]), size

    def read(self, frame: np.ndarray, wrist, elbow, head_size: float) -> Optional[Hand]:
        """Read the hand beyond `wrist`, on the line from `elbow`."""
        arm = np.asarray(wrist, np.float32) - np.asarray(elbow, np.float32)
        arm /= np.linalg.norm(arm) + 1e-6
        length, angle = HAND_LENGTH * head_size, math.atan2(arm[0], -arm[1])    # fingers up
        start = np.asarray(wrist, np.float32)
        light = brightening(frame, start + arm * length * 0.5, 4 * length)
        best = None
        for past, room in LOOKS:
            look = self._look(frame, start + arm * length * past, room * length, angle, light)
            if best is None or look.presence > best.presence:
                best = look
            if best.presence >= 0.9:
                break
        # The second look is centred on the points from the first.
        again = self._look(frame, *best.next_square(), light)
        if again.presence >= best.presence or again.presence >= MIN_PRESENCE:
            best = again
        if best.presence < MIN_PRESENCE:
            return None
        points, depth, world, right = best.points, best.depth, best.world, best.right
        sign, confidence = self._sign(np.column_stack([points, depth]), world, right)
        if is_ok_sign(points):
            sign, confidence = "OK sign", max(confidence, MIN_SIGN)
        elif sign is None or confidence < MIN_SIGN:
            sign = COUNTED.get(tuple(straight(points)))
            confidence = MIN_SIGN if sign else confidence
        return Hand(points, sign if confidence >= MIN_SIGN else None, confidence)

    def _look(self, frame, centre, width, angle, light) -> "Look":
        crop, back = cut(frame, centre, width, angle, 224)
        out = self.pointer(crop[None] ** light)
        flat = out["Identity"].reshape(21, 3)
        return Look(presence=float(out["Identity_1"].ravel()[0]),
                    points=flat[:, :2] @ back[:, :2].T + back[:, 2], depth=flat[:, 2] * width / 224,
                    world=turn(out["Identity_3"].reshape(21, 3), angle),
                    right=out["Identity_2"].reshape(1, 1))

    def _sign(self, points, world, right) -> Tuple[Optional[str], float]:
        inputs = {"hand": normalised(points), "world_hand": normalised(world)}
        inputs = {k: v[None].astype(np.float32) for k, v in inputs.items()}
        embedding = self.embedder({**inputs, "handedness": right.astype(np.float32)})[0]
        scores = np.asarray(self.classifier(embedding)[0]).ravel()
        best = int(scores.argmax())
        return SIGNS[best], float(scores[best])


def turn(points: np.ndarray, angle: float) -> np.ndarray:
    """Turn points from the cut-out back to how the picture shows them."""
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], np.float32)


class SignMemory:
    """Reports a sign once it has been seen more than once in a short time."""

    def __init__(self):
        self.seen: List[Tuple[float, str]] = []

    def add(self, hand: Optional[Hand], t: float) -> None:
        if hand is not None and hand.sign:
            self.seen.append((t, hand.sign))

    def current(self, t: float) -> List[str]:
        self.seen = [s for s in self.seen if t - s[0] <= SIGN_SECONDS]
        return sorted(k for k, n in Counter(name for _, name in self.seen).items() if n >= MIN_SEEN)
