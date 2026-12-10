"""Tests for logic that does not need a model or a camera. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import annotate  # noqa: E402
import config  # noqa: E402
import detector as det  # noqa: E402
import scene  # noqa: E402


class SmoothTests(unittest.TestCase):
    def test_empty_history_is_unknown(self):
        self.assertEqual(scene.smooth([]), "unknown")

    def test_majority_wins(self):
        self.assertEqual(scene.smooth(["a kitchen", "a bedroom", "a kitchen"]), "a kitchen")

    def test_tie_goes_to_most_recent(self):
        self.assertEqual(scene.smooth(["a kitchen", "a bedroom"]), "a bedroom")


class AcceptRoomTests(unittest.TestCase):
    def test_confident_label_is_kept(self):
        self.assertEqual(scene.accept_room("a kitchen", 0.7), "a kitchen")

    def test_low_confidence_label_is_dropped(self):
        self.assertIsNone(scene.accept_room("a garage", 0.28))

    def test_threshold_is_inclusive(self):
        self.assertEqual(scene.accept_room("a hallway", 0.5, min_confidence=0.5), "a hallway")


class RoomHintTests(unittest.TestCase):
    def test_bed_means_bedroom(self):
        self.assertEqual(scene.room_from_objects({"bed": 1, "person": 1}), "bedroom")

    def test_toilet_and_sink_means_bathroom(self):
        self.assertEqual(scene.room_from_objects({"toilet": 1, "sink": 1}), "bathroom")

    def test_no_clear_hint_returns_none(self):
        self.assertIsNone(scene.room_from_objects({"cup": 2}))

    def test_pretty_strips_article(self):
        self.assertEqual(scene.pretty("a living room"), "living room")
        self.assertEqual(scene.pretty("an office"), "office")


class SummarizeTests(unittest.TestCase):
    def test_counts_and_orders_by_frequency(self):
        dets = [det.Detection("chair", 0.9, (0, 0, 1, 1)),
                det.Detection("person", 0.8, (0, 0, 1, 1)),
                det.Detection("chair", 0.7, (0, 0, 1, 1))]
        self.assertEqual(det.summarize(dets), {"chair": 2, "person": 1})

    def test_empty(self):
        self.assertEqual(det.summarize([]), {})


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self._saved = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._saved)

    def test_url_without_credentials(self):
        os.environ.update({"CAMERA_HOST": "10.0.0.5", "CAMERA_RTSP_PORT": "554",
                           "CAMERA_RTSP_PATH": "/", "CAMERA_USER": "", "CAMERA_PASSWORD": ""})
        self.assertEqual(config.camera_url(), "rtsp://10.0.0.5:554/")

    def test_url_with_credentials(self):
        os.environ.update({"CAMERA_HOST": "10.0.0.5", "CAMERA_RTSP_PORT": "554",
                           "CAMERA_RTSP_PATH": "/live", "CAMERA_USER": "u", "CAMERA_PASSWORD": "p"})
        self.assertEqual(config.camera_url(), "rtsp://u:p@10.0.0.5:554/live")

    def test_redaction_hides_password(self):
        self.assertEqual(config.redacted("rtsp://u:secret@10.0.0.5:554/live"),
                         "rtsp://***@10.0.0.5:554/live")

    def test_redaction_leaves_plain_url(self):
        self.assertEqual(config.redacted("rtsp://10.0.0.5:554/"), "rtsp://10.0.0.5:554/")

    def test_missing_host_raises(self):
        os.environ.pop("CAMERA_HOST", None)
        with self.assertRaises(RuntimeError):
            config.camera_url()


class AnnotateTests(unittest.TestCase):
    def test_color_is_stable(self):
        self.assertEqual(annotate.color_for("chair"), annotate.color_for("chair"))

    def test_draw_keeps_shape_and_does_not_touch_input(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        dets = [det.Detection("chair", 0.9, (10, 10, 60, 60), track_id=3)]
        out = annotate.draw(frame, dets, room="living room", room_conf=0.8, fps=3.0)
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(int(frame.sum()), 0)
        self.assertGreater(int(out.sum()), 0)


if __name__ == "__main__":
    unittest.main()
