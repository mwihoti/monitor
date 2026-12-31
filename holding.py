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
