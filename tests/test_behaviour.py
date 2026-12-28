"""Tests for movement, attention, gestures and expressions, using made-up body positions."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import behaviour as b  # noqa: E402
import face  # noqa: E402

CHAIR = SimpleNamespace(label="chair", box=(300, 300, 480, 720))
SCREEN = SimpleNamespace(label="screen", box=(860, 260, 1120, 710))
MICROPHONE = SimpleNamespace(label="microphone", box=(640, 300, 720, 420))
PAPERS = SimpleNamespace(label="papers", box=(520, 600, 760, 710))
PHONE = SimpleNamespace(label="phone", box=(560, 560, 600, 620))
DESK = [CHAIR, SCREEN, MICROPHONE, PAPERS]


def person(x=500.0, nose=(90, -130), ear=(10, -135), wrists=((60, 170), (120, 170)),
           elbows=((-60, 150), (70, 150))):
    """Someone seen from the side, shoulders at (x, 460), facing right. All parts are relative
    to the shoulders."""
    k = np.zeros((17, 3))

