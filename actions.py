"""What a person is doing: posture words plus an activity read from the picture.

The room model (CLIP) compares a crop of each person with a list of short descriptions. The
answer is a vote over recent readings and is only shown when the model is clearly in favour.
"""
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

import scene

ACTIONS = {
    "a person writing on paper at a desk": "working on papers",
    "a person using a laptop or computer": "using a computer",
    "a person looking at a phone": "looking at a phone",
    "a person talking on the phone": "talking on the phone",
    "a person eating food": "eating",
    "a person drinking from a cup": "drinking",
    "a person reading a book": "reading",
    "a person sleeping": "sleeping",
    "a person talking into a microphone": "talking into a microphone",
    "a person cleaning a room": "cleaning",
    "a person lifting or carrying something": "carrying something",
    "a person getting dressed": "getting dressed",
    "a person walking": None,           # known, but movement is measured directly
    "a person sitting and doing nothing": None,
    "a person standing": None,
}
MIN_ACTION_CONFIDENCE = 0.4

WRISTS = (9, 10)
HANDHELD = {"phone", "cup", "bottle", "book", "papers", "laptop", "keyboard", "mouse", "pen",
            "tablet", "microphone", "bag", "plate", "bowl", "food", "headphones"}


class ActionReader:
    def __init__(self, clip: "scene.RoomClassifier", window: int = 5):
        self.clip = clip
        self.prompts = list(ACTIONS)
        self.text = clip.embed_text(self.prompts)
        self.window = window
        self.history: Dict[int, deque] = {}

    def update(self, number: int, frame: np.ndarray, box: tuple) -> Tuple[Optional[str], float]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        px, py = int(0.15 * (x2 - x1)), int(0.08 * (y2 - y1))   # include what the hands hold
        crop = frame[max(y1 - py, 0):min(y2 + py, h), max(x1 - px, 0):min(x2 + px, w)]
        if min(crop.shape[:2]) < 40:
            return None, 0.0
        history = self.history.setdefault(number, deque(maxlen=self.window))
        history.append(self.clip.score(crop, self.text))
        probs = np.mean(history, axis=0)
        best = int(probs.argmax())
        conf = float(probs[best])
        return (ACTIONS[self.prompts[best]] if conf >= MIN_ACTION_CONFIDENCE else None), conf

    def forget(self, number: int) -> None:
        self.history.pop(number, None)


def near_hands(keypoints: np.ndarray, box: tuple, objects: list) -> List[str]:
    """Names of small objects touching or right next to a person's wrists."""
    reach = 0.08 * max(box[3] - box[1], 1)
    found = []
    for item in objects:
        if item.label not in HANDHELD:
            continue
        x1, y1, x2, y2 = item.box
        for i in WRISTS:
            x, y, c = keypoints[i]
            if c >= 0.4 and x1 - reach <= x <= x2 + reach and y1 - reach <= y <= y2 + reach:
                found.append(item.label)
                break
    return sorted(set(found))


def describe(posture: str, action: Optional[str], walking: bool) -> str:
    """Short activity text, e.g. 'sitting, using a computer'."""
    parts = []
    if walking:
        parts.append("moving around")
    elif posture != "unknown":
        parts.append(posture)
    if action:
        parts.append(action)
    return ", ".join(parts) or "present"


def a(name: str) -> str:
    if name == "papers":
        return "papers"
    return f"{'an' if name[0] in 'aeiou' else 'a'} {name}"


def join(words: List[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def summary(people: List[Tuple[int, str, List[str]]], unverified: int, counts: Dict[str, int],
            room: Optional[str]) -> str:
    """Plain-English description of the room right now."""
    where = f"the {room}" if room else "the room"
    if people:
        lines = [f"{len(people)} {'person' if len(people) == 1 else 'people'} in {where}."]
        for number, doing, near in people:
            text = f"Person {number} is {doing}"
            if near:
                text += f", with {join([a(n) for n in near])} at hand"
            lines.append(text + ".")
    else:
        lines = [f"Nobody is confirmed in {where}."]
    if unverified:
        lines.append("Something person-shaped is not moving." if unverified == 1
                     else f"{unverified} person-shaped things are not moving.")
    if counts:
        names = [k if n == 1 else f"{k} ×{n}" for k, n in counts.items()]
        lines.append(f"I can see: {', '.join(names)}.")
    return " ".join(lines)
