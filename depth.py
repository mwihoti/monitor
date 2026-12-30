"""How far away everything in a picture is, estimated from the picture alone.

The camera has a single lens, so it can't measure distance. Depth Anything V2 (small) has learned
what depth looks like from millions of pictures. It tells what is nearer and what is further away,
not how many metres that is.

The model is only used while somebody looks at one of the 3D views. It is loaded at the first
request and dropped again when nobody has asked for a while, because memory is short.
"""
import logging
import pathlib
import threading
import time
from typing import Callable, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL = pathlib.Path(__file__).resolve().parent / "models" / "depth" / "depth.xml"
SIZE = (196, 350)           # height, width: multiples of 14, close to 16:9
MEAN = np.array([0.485, 0.456, 0.406], np.float32)      # what the model was trained with
SPREAD = np.array([0.229, 0.224, 0.225], np.float32)
THREADS = 3                 # leaves a core for the rest
FRESH_SECONDS = 0.8         # a live answer younger than this is handed out again
IDLE_SECONDS = 120.0        # the model is dropped after this long without requests
ENDS = (1, 99)              # percentiles taken as furthest and nearest, so specks don't count
STEADY = 0.3                # how quickly the range follows a changing live picture
FLAT = 1e-3                 # a smaller range than this has no depth in it


def prepare(frame: np.ndarray) -> np.ndarray:
    """A BGR picture as the model wants it."""
    small = cv2.resize(frame, (SIZE[1], SIZE[0]), interpolation=cv2.INTER_AREA)
    rgb = small[:, :, ::-1].astype(np.float32) / 255
    return ((rgb - MEAN) / SPREAD).transpose(2, 0, 1)[None]


def ends(raw: np.ndarray, before: Optional[Tuple[float, float]] = None) -> Tuple[float, float]:
    """The values of the furthest and the nearest parts. With the range from `before` it changes
    slowly, so that the room doesn't jump when somebody walks up to the camera."""
    far, near = (float(v) for v in np.percentile(raw, ENDS))
    if before is None:
        return far, near
    return (before[0] + STEADY * (far - before[0]), before[1] + STEADY * (near - before[1]))


def to_grey(raw: np.ndarray, limits: Tuple[float, float]) -> np.ndarray:
    """Depth as a grey picture: 0 is the furthest and 255 the nearest."""
    far, near = limits
    if near - far < FLAT:
        return np.zeros(raw.shape, np.uint8)
    return (np.clip((raw - far) / (near - far), 0, 1) * 255).round().astype(np.uint8)


class DepthReader:
    def __init__(self, model: pathlib.Path = MODEL):
        self.model = pathlib.Path(model)
        self.net = None
        self.limits: Optional[Tuple[float, float]] = None
        self.last: Tuple[float, Optional[np.ndarray]] = (-1e9, None)     # newest live answer
        self.told: Callable[[np.ndarray], None] = lambda raw: None      # hears every new live depth picture
        self.lock = threading.Lock()
        self.timer: Optional[threading.Timer] = None

    def available(self) -> bool:
        return self.model.exists()

    def _load(self) -> None:
        import openvino

        started = time.monotonic()
        self.net = openvino.Core().compile_model(
            str(self.model), "CPU", {"PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": THREADS})
        log.info("Depth model loaded in %.1f s", time.monotonic() - started)

    def _measure(self, frame: np.ndarray) -> np.ndarray:
        if self.net is None:
            self._load()
        return self.net(prepare(frame))[0][0]

    def live(self, frame: np.ndarray) -> np.ndarray:
        """Depth of the live picture. Several screens share one answer."""
        with self.lock:
            at, grey = self.last
            if grey is None or time.monotonic() - at > FRESH_SECONDS:
                raw = self._measure(frame)
                self.told(raw)
                self.limits = ends(raw, self.limits)
                grey = to_grey(raw, self.limits)
                self.last = (time.monotonic(), grey)
            self._keep_awake()
            return grey

    def raw(self, frame: np.ndarray) -> np.ndarray:
        """Depth in the model's own numbers, which have no unit and no fixed zero."""
        with self.lock:
            raw = self._measure(frame)
            self._keep_awake()
            return raw

    def still(self, picture: np.ndarray) -> np.ndarray:
        """Depth of a single photo."""
        with self.lock:
            raw = self._measure(picture)
            self._keep_awake()
            return to_grey(raw, ends(raw))

    def _keep_awake(self) -> None:
        """Start the time until the model is dropped again."""
        if self.timer:
            self.timer.cancel()
        self.timer = threading.Timer(IDLE_SECONDS, self.sleep)
        self.timer.daemon = True
        self.timer.start()

    def sleep(self) -> None:
        """Drop the model and what it knew."""
        with self.lock:
            self.net, self.limits, self.last = None, None, (-1e9, None)
        log.info("Depth model dropped, nobody is looking at a 3D view")
