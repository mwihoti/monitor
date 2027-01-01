"""Actions that can only be told from movement, such as dancing.

Dancing has no shape of its own in one picture, and no rule about swaying tells it from mopping the floor: tried
on 110 clips, it didn't. So this is learned from examples instead. X3D-S, a small video model, was trained
on hundreds of thousands of clips of 400 actions. It gets two and a half seconds of the camera's own pictures, cut out
around one person, because the few pictures a second that the rest of the monitor looks at miss most of a step.

The model has to choose one of its 400 actions for everything it sees. In a small room, close to the camera,
it takes somebody at a desk for a hairdresser. Therefore only a few actions are believed, those it told apart
well in tests, and only when several looks in a row agree.
"""
import pathlib
from collections import deque
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import cv2
import numpy as np

MODEL = pathlib.Path(__file__).with_name("models") / "moves" / "x3d_s.xml"
SIZE = 182                  # the model's picture, in pixels
PICTURES = 13               # and how many of them it gets
SECONDS = 2.6               # that they cover
ENOUGH = 0.6                # share of these pictures that the camera has to deliver as different ones
MIDDLE, SPREAD = 0.45, 0.225
AROUND = 1.15               # the cut-out is this much wider than the person
GREY = (114, 114, 114)

EVERY = 1.5                 # seconds between two looks at the same person
STILL = 0.012               # less change than this between pictures, and nobody has to look
AGREE = 3                   # looks that have to agree
WITHIN = 10.0               # seconds; within this long
KEEP = 5.0                  # still shown this long after the last one

DANCING, EXERCISING = "dancing", "exercising"
ENERGETIC = "moving energetically on the spot"

# What is believed: our name -> numbers of the model's actions.
BELIEVED: Dict[str, Tuple[int, ...]] = {
    # Gangnam style, Charleston, macarena, krumping, jumpstyle, belly, line, ballet, zumba, breakdance, salsa,
    # aerobics, tap, tango, swing. Without robot dancing: that is what somebody looks like who hardly moves.
    DANCING: (86, 85, 87, 179, 173, 18, 75, 84, 399, 34, 283, 95, 349, 348, 342),
    # squats, lunges, push-ups, sit-ups, skipping rope, hula hoop
    EXERCISING: (330, 183, 260, 305, 311, 159),
    "cleaning the floor": (198, 338, 60),
    "brushing the teeth": (37,),
    "playing the guitar": (232,),
}
# Running on a treadmill, jogging, a punching bag, boxing, headbanging, drumming in the air, robot dancing: there is
# no treadmill here, but whoever looks like that moves the whole body without going anywhere.
LIVELY = (281, 168, 258, 259, 149, 1, 277)
SURE = 0.5                  # share that an action needs in one look


class Look(NamedTuple):
    name: Optional[str]
    share: float


def pick(clip: Sequence[Tuple[float, np.ndarray]]) -> List[np.ndarray]:
    """Evenly spaced pictures from the end of a clip, or none when the camera sent too few to see a movement."""
    if not clip or clip[-1][0] - clip[0][0] < 0.85 * SECONDS:
        return []
    times = np.array([t for t, _ in clip])
    wanted = np.linspace(max(times[-1] - SECONDS, times[0]), times[-1], PICTURES)
    nearest = [int(np.abs(times - t).argmin()) for t in wanted]
    return [clip[i][1] for i in nearest] if len(set(nearest)) >= ENOUGH * PICTURES else []


def cut_out(picture: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """A square around the box, which is given in shares of the picture's width and height."""
    h, w = picture.shape[:2]
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    zoom = SIZE / max(AROUND * max(x2 - x1, y2 - y1), 1.0)
    place = np.float32([[zoom, 0, SIZE / 2 - zoom * (x1 + x2) / 2], [0, zoom, SIZE / 2 - zoom * (y1 + y2) / 2]])
    return cv2.warpAffine(picture, place, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderValue=GREY)


def around(boxes: Sequence[Sequence[float]], size: Tuple[int, int]) -> tuple:
    """The box that holds all of these, in shares of the picture's (width, height)."""
    b = np.array(boxes, float)
    return (b[:, 0].min() / size[0], b[:, 1].min() / size[1], b[:, 2].max() / size[0], b[:, 3].max() / size[1])


def change(pictures: Sequence[np.ndarray]) -> float:
    """How much the pictures differ from one to the next, 0 to 1."""
    if len(pictures) < 2:
        return 0.0
    return float(np.mean([cv2.absdiff(a, b).mean() for a, b in zip(pictures, pictures[1:])])) / 255


def judge(shares: np.ndarray) -> Look:
    """The action that is believed after one look, if there is one."""
    name, share = max(((name, float(shares[list(which)].sum())) for name, which in BELIEVED.items()),
                      key=lambda found: found[1])
    if share >= SURE:
        return Look(name, share)
    lively = float(shares[list(LIVELY + BELIEVED[DANCING])].sum())
    return Look(ENERGETIC, lively) if lively >= SURE else Look(None, share)


class MoveCheck:
    """The video model."""

    def __init__(self, path: pathlib.Path = MODEL):
        import openvino

        self.model = openvino.Core().compile_model(str(path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})

    def look(self, clip: Sequence[Tuple[float, np.ndarray]], box: Sequence[float]) -> Optional[Look]:
        """What the person in the box did in this clip; None when the clip can't tell."""
        pictures = [cut_out(p, box) for p in pick(clip)]
        if not pictures:
            return None
        if change(pictures) < STILL:
            return Look(None, 0.0)
        x = (np.float32(pictures)[..., ::-1] / 255 - MIDDLE) / SPREAD
        return judge(self.model(x.transpose(3, 0, 1, 2)[None])[0][0])


class MoveMemory:
    """What the looks at one person add up to."""

    def __init__(self):
        self.looks: deque = deque()         # (t, Look)
        self.boxes: deque = deque()         # (t, box) for as long as a clip lasts

    def at(self, box: Sequence[float], t: float) -> None:
        self.boxes.append((t, tuple(box)))
        while t - self.boxes[0][0] > SECONDS:
            self.boxes.popleft()

    def add(self, look: Look, t: float) -> None:
        self.looks.append((t, look))
        while t - self.looks[0][0] > WITHIN + KEEP:
            self.looks.popleft()

    def doing(self, t: float) -> Optional[str]:
        """The action that enough looks agree on. Dancing also counts as moving energetically: when some looks say
        the one and some the other, at least the second is certain."""
        lately = [(at, look.name) for at, look in self.looks if look.name and t - at <= WITHIN + KEEP]
        for names in ({DANCING}, {EXERCISING}, *({n} for n in BELIEVED if n not in (DANCING, EXERCISING)),
                      {ENERGETIC, DANCING}):
            times = [at for at, name in lately if name in names]
            if len(times) >= AGREE and t - times[-1] <= KEEP and times[-1] - times[-AGREE] <= WITHIN:
                return ENERGETIC if ENERGETIC in names else next(iter(names))
        return None
