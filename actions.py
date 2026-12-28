"""What a person is doing: posture words plus an activity read from the picture.

The room model (CLIP) compares a crop of each person with a list of short descriptions. The
answer is a vote over recent readings and is only shown when the model is clearly in favour.
"""
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

import scene

