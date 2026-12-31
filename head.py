"""Where the parts of a head are, worked out from the five points the body tracker gives.

The tracker knows the nose, the eyes and the ears. A simple head of average size is turned until its
nose, eyes and ears lie where the tracker saw them. The mouth, the chin, the forehead and the back of the
head are then where that model has them. This also works from the side, where a face can't be read.

It tells which way the head is turned as well. The nose is always a bit below the ears, so comparing
just those two makes everybody look down.
"""
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

