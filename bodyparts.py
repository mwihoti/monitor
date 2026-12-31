"""Which part of their own body somebody touches: the chin, an ear, the other arm.

Every part is a round or long area in the picture. The head's parts come from head.py, the others from
the shoulders, elbows, hips and knees. A part is touched when fingertips are on it, not just passing by.

The camera sees no depth. A hand held in front of the face looks the same as one on it, so this says
where a hand is in the picture. When the fingers can't be made out, only "face" or "head" is said.
"""
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import head as headmod

