"""Tests for judging whether a room is organized and clean. CLIP is replaced by a stand-in."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import condition as c  # noqa: E402
import memory  # noqa: E402


class FakeClip:
    """Two made-up directions: order and cleanliness. A picture is described by its colour."""

    def embed_text(self, prompts):
        bad = prompts in (c.ORDER[1], c.CLEAN[1])
        axis = 0 if prompts in c.ORDER else 1
        vector = np.zeros(2)
        vector[axis] = 1.0 if bad else -1.0
        return np.array([vector] * len(prompts))

    def embed_image(self, image):
        return (image[0, 0, :2].astype(float) - 100) / 100


