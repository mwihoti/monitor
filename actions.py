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

