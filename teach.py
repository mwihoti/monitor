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
