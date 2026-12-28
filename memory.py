"""Steady lists of what is in the room, built from flickering per-frame detections.

An object is announced after it has been seen a few times and removed only after it has been
missing for a while. Its name is a running vote, so a box that is "papers" nine times and
"laptop" once stays "papers".
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

