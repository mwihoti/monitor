"""Tests for keypoint-based activity rules, using synthetic poses. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import activities as act  # noqa: E402


def pose(shoulder=(100, 100), hip=(100, 200), knee=(100, 280), conf=0.9):
    """Build a (17, 3) keypoint array. Pass knee=None to hide the knees."""
    kps = np.zeros((17, 3), dtype=float)
    for i in (5, 6):
        kps[i] = [shoulder[0] + (i - 5) * 4, shoulder[1], conf]
    for i in (11, 12):
        kps[i] = [hip[0] + (i - 11) * 4, hip[1], conf]
    if knee is not None:
        for i in (13, 14):
            kps[i] = [knee[0] + (i - 13) * 4, knee[1], conf]
    return kps


class ClassifyTests(unittest.TestCase):
    def test_standing(self):
        self.assertEqual(act.classify(pose(knee=(100, 280))), act.STANDING)

    def test_sitting_knees_level_with_hips(self):
        self.assertEqual(act.classify(pose(knee=(160, 205))), act.SITTING)

    def test_lying_torso_horizontal(self):
        self.assertEqual(act.classify(pose(shoulder=(100, 100), hip=(250, 110))), act.LYING)

    def test_unknown_when_legs_hidden(self):
        self.assertEqual(act.classify(pose(knee=None)), act.UNKNOWN)

    def test_unknown_when_shoulders_missing(self):
        kps = pose()
        kps[5, 2] = kps[6, 2] = 0.0
        self.assertEqual(act.classify(kps), act.UNKNOWN)

    def test_unknown_when_leaning(self):
        # torso about 45 degrees from vertical: between upright and lying
        self.assertEqual(act.classify(pose(shoulder=(100, 100), hip=(170, 170), knee=(170, 260))),
                         act.UNKNOWN)

    def test_low_confidence_keypoints_are_ignored(self):
        kps = pose(conf=0.1)
        self.assertEqual(act.classify(kps), act.UNKNOWN)


class TrackerTests(unittest.TestCase):
    def _feed(self, tracker, track, start, poses, step=0.1):
        out = None
        for i, kps in enumerate(poses):
            out = tracker.update(track, start + i * step, kps)
        return out

    def test_label_settles_after_majority(self):
        tr = act.ActivityTracker(window=5)
        out = self._feed(tr, 1, 0.0, [pose()] * 5)
        self.assertEqual(out.activity, act.STANDING)
        self.assertFalse(out.fall)

    def test_fall_detected_once_when_upright_then_lying(self):
        tr = act.ActivityTracker(window=5, fall_seconds=2.0)
        falls = 0
        standing = [pose()] * 5
        lying = [pose(shoulder=(100, 100), hip=(250, 110))] * 8
        t = 0.0
        for kps in standing + lying:
            if tr.update(7, t, kps).fall:
                falls += 1
            t += 0.1
        self.assertEqual(falls, 1)
        self.assertEqual(tr.smoothed[7], act.LYING)

    def test_no_fall_when_lying_without_prior_upright(self):
        tr = act.ActivityTracker(window=5)
        falls = 0
        for i in range(8):
            if tr.update(9, i * 0.1, pose(shoulder=(100, 100), hip=(250, 110))).fall:
                falls += 1
        self.assertEqual(falls, 0)

    def test_no_fall_when_upright_was_too_long_ago(self):
        tr = act.ActivityTracker(window=5, fall_seconds=2.0)
        falls = 0
        for i in range(5):
            tr.update(3, i * 0.1, pose())
        t = 10.0  # upright history is now 10 seconds old
        for i in range(8):
            if tr.update(3, t + i * 0.1, pose(shoulder=(100, 100), hip=(250, 110))).fall:
                falls += 1
        self.assertEqual(falls, 0)


if __name__ == "__main__":
    unittest.main()
