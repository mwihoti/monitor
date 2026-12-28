"""Notice somebody the pose model can't make out: an arm reaching into the picture, or a person so
close to the camera that they are only a dark shape.

The camera stands still, so the empty room can be learned. Whatever covers a good part of it and
moves is somebody. Light alone doesn't count: when a lamp or a screen brightens the wall, the
tiles and edges on it are still there, while a person hides them. Every part of the picture has its own limit, learned from how much it changes when
the room is empty, so a television or a flickering lamp isn't taken for a person.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

WIDTH = 320                 # the picture is made this small first
WARM_UP = 60                # frames of empty room needed before anything is reported
LEARN = 1 / 400             # how quickly the empty room is updated (about 100 s at 4 fps)
