"""Tests for finding the parts of a head and a body, and for what a hand is on."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import bodyparts as bp  # noqa: E402
import hands  # noqa: E402
import head  # noqa: E402


def person(yaw=0.0, pitch=8.0, scale=0.8, at=(600.0, 250.0)):
    """Points of the body tracker for somebody who holds their head like this."""
    k = np.zeros((17, 3), np.float32)
    turned = head.POINTS @ head.turned(yaw, pitch, 0)[0].T
    k[:5, :2] = np.array(at) + scale * turned[:, :2]
    facing = (head.OUTWARD @ head.turned(yaw, pitch, 0)[0].T)[:, 2]
    k[:5, 2] = np.where(facing > 0, 0.95, 0.05)
    x, y = at
    wide = 180 * scale * max(abs(np.cos(np.radians(yaw))), 0.3)
    k[5], k[6] = (x + wide, y + 230 * scale, 0.9), (x - wide, y + 230 * scale, 0.9)
    k[7], k[8] = (x + wide + 60, y + 480 * scale, 0.9), (x - wide - 60, y + 480 * scale, 0.9)
    k[9], k[10] = (x + wide + 60, y + 700 * scale, 0.9), (x - wide - 60, y + 700 * scale, 0.9)
    k[11], k[12] = (x + 0.8 * wide, y + 720 * scale, 0.6), (x - 0.8 * wide, y + 720 * scale, 0.6)
    return k


