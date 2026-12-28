"""Read a face: which way it points, and its expression.

Uses the three small networks inside Google's MediaPipe Face Landmarker (4 MB together), run
with OpenVINO. The first finds the face, the second places 478 points on it, and the third
turns those points into measurements such as "smile" and "jaw open", from 0 to 1.

These are measurements of the face, not of feelings: a smile is reported as a smile.
"""
import math
import pathlib
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

MODELS = pathlib.Path(__file__).with_name("models") / "face"

MIN_FACE_SCORE = 0.35       # below this there is no usable face in the crop
MIN_PRESENCE = 0.5          # the point network's own check that it is looking at a face
FACE_MARGIN = 1.5           # the point network wants this much room around the face
MAX_YAW = 60.0              # turned further away than this, the mouth can't be read

NOSE, CHIN, FOREHEAD, CHEEK_A, CHEEK_B = 1, 152, 10, 234, 454
EYE_A, EYE_B = 33, 263      # outer eye corners

# Which of the 478 points the expression network takes, from MediaPipe's
# face_blendshapes_graph.cc.
EXPRESSION_POINTS = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65,
    66, 67, 70, 78, 80, 81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136,
    144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160, 161, 162, 163, 168, 172,
    173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270, 276, 282, 283,
    284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324,
    332, 334, 336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385,
    386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472,
    473, 474, 475, 476, 477]

# Positions of the measurements we use in the expression network's output of 52 values.
MEASURES = {
    "smile": (44, 45), "frown": (30, 31), "jaw_open": (25,), "eyes_closed": (9, 10),
    "brow_down": (1, 2), "brow_up": (3,), "eyes_wide": (21, 22), "pucker": (38,),
}


@dataclass
class Face:
    box: Tuple[int, int, int, int]      # in the full picture
    yaw: float      # degrees; 0 faces the camera, positive faces the right of the picture
    pitch: float    # degrees; positive looks down
    measures: Dict[str, float] = field(default_factory=dict)

    @property
    def readable(self) -> bool:
        """True when enough of the face is visible to trust the expression."""
        return abs(self.yaw) <= MAX_YAW


def anchors() -> np.ndarray:
    """Centres of the 896 places the face finder looks, in 0-1 coordinates."""
    out = []
    for cells, each in ((16, 2), (8, 6)):
        for y in range(cells):
            for x in range(cells):
                out += [((x + 0.5) / cells, (y + 0.5) / cells)] * each
    return np.array(out, np.float32)


def head_angles(points: np.ndarray) -> Tuple[float, float]:
    """(yaw, pitch) in degrees from the 3D face points. Depth is negative towards the camera."""
    across = points[CHEEK_B] - points[CHEEK_A]
    down = points[CHIN] - points[FOREHEAD]
    # Points out of the front of the face, towards what the person is facing.
    x, y, z = np.cross(down, across)
    length = math.sqrt(x * x + y * y + z * z) or 1.0
    return math.degrees(math.atan2(x, -z)), math.degrees(math.asin(y / length))


class FaceReader:
    def __init__(self, folder: pathlib.Path = MODELS):
        import openvino as ov

        core = ov.Core()
        small = {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": 2}
        self.finder, self.pointer, self.expression = (
            core.compile_model(str(folder / f"{name}.tflite"), "CPU", small)
            for name in ("face_detector", "face_landmarks_detector", "face_blendshapes"))
        self.anchors = anchors()

    def read(self, frame: np.ndarray, head: Tuple[float, float], size: float) -> Optional[Face]:
        """Read the face near `head` (x, y), searching a square `size` pixels wide."""
        light = brightening(frame, head, size)
        found = self._find(frame, head, size, light)
        if found is None:
            return None
        centre, width, angle = found
        points = None
        for _ in range(2):      # the second pass is centred on the points from the first
            points = self._points(frame, centre, width, angle, light)
            if points is None:
                return None
            low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
            centre, width = (low + high) / 2, float((high - low).max()) * FACE_MARGIN
            eyes = points[EYE_B, :2] - points[EYE_A, :2]
            # In profile the eye corners nearly coincide, so their angle means nothing.
            if np.hypot(*eyes) > 0.25 * width / FACE_MARGIN:
                angle = math.atan2(eyes[1], eyes[0])
        yaw, pitch = head_angles(points)
        values = self.expression(points[EXPRESSION_POINTS, :2][None].astype(np.float32))[0].ravel()
        return Face(box=(int(low[0]), int(low[1]), int(high[0]), int(high[1])), yaw=yaw, pitch=pitch,
                    measures={k: float(np.mean([values[i] for i in at])) for k, at in MEASURES.items()})

    def _find(self, frame, head, size, light):
        """Locate the face: (centre, width of square to read, tilt in radians) or None."""
        crop, back = cut(frame, np.array(head, np.float32), size, 0.0, 128)
        boxes, scores = self.finder(crop[None] ** light * 2 - 1).values()
        if boxes.shape[-1] != 16:
            boxes, scores = scores, boxes
        scores = 1 / (1 + np.exp(-np.clip(scores[0, :, 0], -50, 50)))
        best = int(scores.argmax())
        if scores[best] < MIN_FACE_SCORE:
            return None
        raw, anchor = boxes[0, best], self.anchors[best] * 128
        eyes = [apply(back, raw[i:i + 2] + anchor) for i in (4, 6)]
        tilt = math.atan2(eyes[1][1] - eyes[0][1], eyes[1][0] - eyes[0][0])
        return (apply(back, raw[:2] + anchor), float(max(raw[2:4])) * size / 128 * FACE_MARGIN,
                tilt if abs(tilt) < 1.0 else 0.0)

    def _points(self, frame, centre, width, angle, light) -> Optional[np.ndarray]:
        """The 478 face points in picture coordinates, or None when it isn't a face."""
        crop, back = cut(frame, centre, width, angle, 256)
        out = self.pointer(crop[None] ** light)
        flat = [np.asarray(v).ravel() for v in out.values()]
        points = next(v for v in flat if v.size == 1434).reshape(478, 3)
        presence = next(v for v in flat if v.size == 1)[0]
        if presence < MIN_PRESENCE:
            return None
        placed = points[:, :2] @ back[:, :2].T + back[:, 2]
        return np.column_stack([placed, points[:, 2] * width / 256])


def brightening(frame: np.ndarray, head, size: float) -> float:
    """Exponent that brings a dark face to medium brightness; 1 leaves the picture as it is."""
    x, y, r = int(head[0]), int(head[1]), max(int(size / 4), 1)
    area = frame[max(y - r, 0):y + r, max(x - r, 0):x + r]
    if area.size == 0:
        return 1.0
    mean = min(max(float(area.mean()) / 255, 0.02), 0.98)
    return min(max(math.log(0.5) / math.log(mean), 0.4), 1.0)


def cut(frame: np.ndarray, centre, width: float, angle: float, out: int):
    """Cut a turned square from the picture as RGB 0-1. Also returns the matrix that maps
    positions in the cut-out back to the picture."""
    scale, c, s = width / out, math.cos(angle), math.sin(angle)
    back = np.array([[c * scale, -s * scale, 0], [s * scale, c * scale, 0]], np.float32)
    back[:, 2] = np.asarray(centre) - back[:, :2] @ np.array([out / 2, out / 2], np.float32)
    crop = cv2.warpAffine(frame, back, (out, out), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return crop[:, :, ::-1].astype(np.float32) / 255.0, back


def apply(matrix: np.ndarray, point) -> np.ndarray:
    return matrix[:, :2] @ np.asarray(point, np.float32) + matrix[:, 2]


# On a dim or bowed face, single smile readings jump between 0 and 0.5 while smiling but stay
# below 0.05 otherwise, so the average over a few seconds is compared with a low limit.
SMILE = 0.12
SMILE_ENDS = 0.05           # once smiling, the average has to drop below this to end it
MIN_READINGS = 3
LAUGH_JAW = 0.25            # smiling with the mouth open at least this much => laughing
YAWN_JAW = 0.6
FROWN = 0.35
SURPRISE_EYES = 0.35
CLOSED_EYES = 0.65
TALK_CHANGE = 0.08          # how much the jaw has to vary while talking
KEEP_SECONDS = 5.0          # readings older than this are forgotten


class Expression:
    """Smooths one person's face readings and puts a word to them."""

    def __init__(self):
        self.readings = []      # (t, measures) from faces that could be read
        self.turned_away = True
        self.smiling = False

    def add(self, face: Optional[Face], t: float) -> None:
        self.readings = [r for r in self.readings if t - r[0] <= KEEP_SECONDS]
        self.turned_away = face is None or not face.readable
        if not self.turned_away:
            self.readings.append((t, face.measures))
        if len(self.readings) < MIN_READINGS:
            self.smiling = False
        else:
            self.smiling = self._average("smile") >= (SMILE_ENDS if self.smiling else SMILE)

    def _average(self, name: str) -> float:
        return float(np.mean([m[name] for _, m in self.readings]))

    def word(self) -> Optional[str]:
        """The expression, or None when the face hasn't been seen well enough to say."""
        if len(self.readings) < MIN_READINGS:
            return None
        jaw = self._average("jaw_open")
        if self.smiling:
            return "laughing" if jaw >= LAUGH_JAW else "smiling"
        if jaw >= YAWN_JAW:
            return "yawning"
        if self._average("eyes_closed") >= CLOSED_EYES:
            return "eyes closed"
        if self._average("eyes_wide") >= SURPRISE_EYES and self._average("brow_up") >= 0.3:
            return "surprised"
        if self._average("frown") >= FROWN:
            return "frowning"
        return "calm"

    def talking(self) -> bool:
        """The jaw keeps opening and closing. This is seen, not heard."""
        return (len(self.readings) >= 5
                and float(np.std([m["jaw_open"] for _, m in self.readings])) >= TALK_CHANGE)
