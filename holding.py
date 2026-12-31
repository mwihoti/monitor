"""What a hand holds, whether somebody eats, and whether there is a watch on the wrist.

A spoon is about thirty pixels long in the camera's picture. The object detector doesn't notice it, and the
body tracker often gives both wrists to the same arm, so that the hand with the spoon isn't even followed.
Here hands are looked for on their own, wherever this person can reach. Each one is cut out, enlarged and
compared with descriptions, by two models:

  SigLIP 2   what the hand holds, and whether it brings food to the mouth
  CLIP       whether there is a watch on the wrist, in a cut-out turned so that the hand points up

One comparison is often wrong, for a spoon seen from its edge is only a line. So nothing is said before
several looks agree. All this takes a second or two and runs beside the live picture.
"""
import logging
import math
import pathlib
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

import hands as handsmod
import head as headmod
import naming

log = logging.getLogger(__name__)

FOLDER = pathlib.Path(__file__).with_name("models") / "held"
MODEL, WORDS = FOLDER / "looks.xml", FOLDER / "words.npz"
CLOSE_UP = 224
SHARPNESS = 113.0           # turns likeness into shares; the model was trained with this number

# What a hand may hold. Those that are None only take their share: they are often behind the hand, or were
# only ever seen by mistake, such as a pen in an empty hand in front of a whiteboard.
HELD = {
    "a spoon": "spoon", "a fork": "fork", "a knife": "knife", "a phone": "phone",
    "a cup": "cup", "a drinking glass": "glass", "a bottle": "bottle",
    "a pen": None, "a marker": None, "a toothbrush": None, "food": None, "a cigarette": None, "a remote control": None,
    "a computer mouse": None, "a microphone": None,
}
CUTLERY = {"spoon", "fork"}     # one look is enough for these while somebody eats
EMPTY = ("an empty hand", "a bare hand", "a hand holding nothing", "a hand resting on a desk")
EATS = ("a man eating with a spoon", "a spoon at a mouth")
RESTS = ("a man resting his chin on his hand", "a hand on a shoulder", "a hand on a head")
WATCH = ("a wrist with a watch", "a hand with a wrist watch", "an arm wearing a smart watch")
BARE = ("a bare wrist", "a bare arm", "a hand without a watch")

# Where hands are looked for: (forward, down) from the head and the width of the square, in millimetres.
SQUARES = ((0, 0, 460), (260, 120, 520), (260, 420, 520), (-100, 420, 520))
SURE_HAND = 0.8
AROUND_HAND = 260.0         # width of the close-up of a hand, in millimetres
FEW_PIXELS = 40             # smaller close-ups show too little
WRIST_BACK, WRIST_WIDE = 0.4, 1.5       # the wrist's close-up, in palm lengths

EVERY = 1.5                 # seconds between two looks
SURE = 0.6                  # share a held thing needs in one look
EATING = 2.0                # and the likeness to eating, less that to a hand at rest
SEES_WATCH = 1.2
AGREE = 2                   # looks that have to agree on a thing in the hand, or on eating
HELD_SECONDS, EATING_SECONDS = 20.0, 45.0   # within this long
SHOWN_SECONDS = 4.0         # the hand has moved on after this
WATCHES, WATCH_LOOKS = 3, 14    # a watch has to be seen in this many of this many looks at wrists
NO_WATCH_LOOKS = 40         # and in none of this many to be gone: a wrist is often turned away


@dataclass
class HandLook:
    """One hand in one picture."""
    at: np.ndarray                      # its middle
    shares: Dict[str, float] = field(default_factory=dict)  # thing -> how likely it is held
    eats: float = 0.0
    watch: Optional[float] = None


def squares(found: headmod.Head) -> list:
    """(middle, width) of the places where this person's hands can be, in pixels."""
    forward = 1 if math.sin(math.radians(found.yaw)) >= 0 else -1
    middle = np.mean([p.at for p in headmod.by_name(found).values()], axis=0)
    return [(middle + np.array([ahead * forward, down]) * found.scale, wide * found.scale)
            for ahead, down, wide in SQUARES]


def close_up(frame: np.ndarray, hand: np.ndarray, scale: float) -> Optional[np.ndarray]:
    """The hand and what is near it, upright as in the picture."""
    (x, y), half = hand.mean(axis=0), AROUND_HAND / 2 * scale
    part = frame[max(int(y - half), 0):int(y + half), max(int(x - half), 0):int(x + half)]
    return naming.square(part) if min(part.shape[:2], default=0) >= FEW_PIXELS else None


def wrist(frame: np.ndarray, hand: np.ndarray, scale: float) -> np.ndarray:
    """The wrist, turned so that the hand is above it. A watch is then a band from side to side."""
    along = hand[handsmod.MIDDLE_BASE] - hand[handsmod.WRIST]
    middle = hand[handsmod.WRIST] - WRIST_BACK * along
    wide = WRIST_WIDE * max(float(np.linalg.norm(along)), 60 * scale)
    turn = cv2.getRotationMatrix2D((float(middle[0]), float(middle[1])),
                                   math.degrees(math.atan2(along[0], -along[1])), CLOSE_UP / wide)
    turn[:, 2] += CLOSE_UP / 2 - middle
    return cv2.warpAffine(frame, turn, (CLOSE_UP, CLOSE_UP), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def direction(vectors: np.ndarray) -> np.ndarray:
    """The average of several descriptions."""
    middle = np.asarray(vectors).mean(axis=0)
    return middle / np.linalg.norm(middle)


class HandCheck:
    def __init__(self, clip=None):
        """`clip` is a scene.RoomClassifier; without it nothing is said about watches."""
        import openvino

        self.model = openvino.Core().compile_model(str(MODEL), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        words = np.load(WORDS)
        self.things, self.names, self.eating = words["things"], [str(n) for n in words["names"]], words["eating"]
        self.reader = handsmod.HandReader()     # its own, because this runs in another thread
        self.clip = clip
        self.watch = None
        if clip is not None:
            self.watch = direction(clip.embed_text(WATCH)) - direction(clip.embed_text(BARE))

    def describe(self, picture: np.ndarray) -> np.ndarray:
        """A close-up as a vector that descriptions can be compared with."""
        pixels = picture[None, :, :, ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 127.5 - 1
        out = self.model(pixels)[0][0]
        return out / np.linalg.norm(out)

    def look(self, frame: np.ndarray, found: headmod.Head) -> List[HandLook]:
        """All hands within this person's reach."""
        points: list = []
        for middle, wide in squares(found):
            points += self.reader.find(frame, middle, wide, found.scale, SURE_HAND)
        seen = []
        for hand in handsmod.apart(points, 60 * found.scale):
            picture = close_up(frame, hand, found.scale)
            if picture is None:
                continue
            vector = self.describe(picture)
            look = HandLook(hand.mean(axis=0), shared(self.names, SHARPNESS * self.things @ vector),
                            SHARPNESS * float(self.eating @ vector))
            if self.watch is not None:
                look.watch = 100 * float(self.watch @ self.clip.embed_image(wrist(frame, hand, found.scale)))
            seen.append(look)
        return seen


def shared(names: Sequence[str], likeness: np.ndarray) -> Dict[str, float]:
    """Likeness as shares that add up to 1; two descriptions of one thing are added."""
    parts = np.exp(likeness - likeness.max())
    parts /= parts.sum()
    shares: Dict[str, float] = {}
    for name, part in zip(names, parts):
        shares[name] = shares.get(name, 0.0) + float(part)
    return shares


class Held:
    """What the looks at one person's hands add up to."""

    def __init__(self):
        self.things: deque = deque()        # (t, name)
        self.meals: deque = deque()         # times at which it looked like eating
        self.wrists: deque = deque(maxlen=NO_WATCH_LOOKS)
        self.watch = False
        self.places: Dict[str, tuple] = {}  # thing -> (t, x, y) of the hand it was last seen in

    def add(self, looks: Sequence[HandLook], t: float) -> None:
        for look in looks:
            name = max(look.shares, key=look.shares.get, default=None)
            if name and name in HELD.values() and look.shares[name] >= SURE:
                self.things.append((t, name))
                self.places[name] = (t, int(look.at[0]), int(look.at[1]))
            if look.watch is not None:
                self.wrists.append(look.watch >= SEES_WATCH)
        if any(look.eats >= EATING for look in looks):
            self.meals.append(t)
        if sum(list(self.wrists)[-WATCH_LOOKS:]) >= WATCHES:
            self.watch = True
        elif len(self.wrists) == NO_WATCH_LOOKS and not any(self.wrists):
            self.watch = False

    def current(self, t: float) -> List[str]:
        """What is in the hands."""
        while self.things and t - self.things[0][0] > EATING_SECONDS:
            self.things.popleft()
        lately = Counter(name for at, name in self.things if t - at <= HELD_SECONDS)
        held = {name for name, n in lately.items() if n >= AGREE}
        if self.eats(t):
            held |= {name for _, name in self.things if name in CUTLERY}
        return sorted(held)

    def where(self, t: float) -> List[dict]:
        """Where to write the names of held things in the picture."""
        return [{"name": name, "at": list(self.places[name][1:])} for name in self.current(t)
                if name in self.places and t - self.places[name][0] <= SHOWN_SECONDS]

    def eats(self, t: float) -> bool:
        while self.meals and t - self.meals[0] > EATING_SECONDS:
            self.meals.popleft()
        return len(self.meals) >= AGREE
