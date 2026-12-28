"""Describe how a hand moves: the shape of its path, its size, direction and speed.

The path is measured from the shoulders, so walking doesn't count as moving a hand, and in body
sizes, so it reads the same near the camera and far from it. Small wobbles are removed first
by keeping only the corners of the path; the shape is then read from those corners.
"""
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

