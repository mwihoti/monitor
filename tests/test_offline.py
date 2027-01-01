"""Tests for a camera that stops sending, and for the light going off."""
import json
import os
import pathlib
import socket
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ingest  # noqa: E402
import memory  # noqa: E402
import later  # noqa: E402
import pipeline  # noqa: E402
import scenery  # noqa: E402
import status  # noqa: E402
from detector import Detection  # noqa: E402

BOX = (100, 100, 200, 200)
FRAME = np.zeros((72, 128, 3), np.uint8)


class RetryTests(unittest.TestCase):
    def test_pause_doubles_up_to_a_minute(self):
        self.assertEqual([ingest.pause_after(n) for n in range(1, 7)], [5, 10, 20, 40, 60, 60])

    def test_camera_that_answers_is_silent(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            url = f"rtsp://user:secret@127.0.0.1:{server.getsockname()[1]}/live"
            self.assertEqual(ingest.what_is_wrong(url), ingest.SILENT)

    def test_camera_that_refuses_is_still_there(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            port = server.getsockname()[1]
        self.assertEqual(ingest.what_is_wrong(f"rtsp://127.0.0.1:{port}/live", 1), ingest.SILENT)

    def test_hanging_camera_is_found_with_a_ping(self):
        with mock.patch.object(socket, "create_connection", side_effect=TimeoutError):
            for answers, expected in ((True, ingest.SILENT), (False, ingest.UNREACHABLE)):
                with mock.patch.object(ingest, "answers_ping", return_value=answers):
                    self.assertEqual(ingest.what_is_wrong("rtsp://camera/live"), expected)

    def test_strange_address_does_not_stop_the_reader(self):
        self.assertEqual(ingest.what_is_wrong("rtsp://camera:port/live"), ingest.UNREACHABLE)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = pathlib.Path(folder.name)
        self.told = []
        p = self.p = pipeline.Pipeline.__new__(pipeline.Pipeline)       # without loading models
        p.cfg = pipeline.PipelineConfig(out_dir=self.dir)
        p.later, p.watching = later.Later(wait=True), later.Later(wait=True)
        p.trouble, p.offline, p.frames, p.recorder = (lambda: ingest.SILENT), False, None, None
        p.publish, p.last_frame_t, p.due, p.recent, p.event_id = self.told.append, 100.0, {}, [], 0
        p.events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self.addCleanup(p.events.close)

    def log(self):
        return [json.loads(line) for line in (self.dir / "events.jsonl").read_text().splitlines()]

    def test_logged_once(self):
        for t in (105.0, 110.0, 115.0):
            self.p._without_picture(t)
        self.assertEqual([(e["kind"], e["why"]) for e in self.log()], [("camera", "silent")])

    def test_screen_is_told_why(self):
        self.p._without_picture(160.0)
        self.assertEqual((self.told[0]["online"], self.told[0]["trouble"], self.told[0]["last_frame_at"]),
                         (False, "silent", 100.0))

    def test_status_file_says_so(self):
        self.p._without_picture(160.0)
        self.assertFalse(status.read_status(self.dir / "status.json")["online"])

    def test_recording_is_finished(self):
        closed = []
        self.p.recorder = types.SimpleNamespace(close=lambda wait: closed.append(wait))
        self.p._without_picture(105.0)
        self.p._without_picture(110.0)
        self.assertEqual(closed, [False])

    def test_return_is_logged_with_the_time_away(self):
        self.p._without_picture(105.0)
        self.p._picture_is_back(100.0 + 600)
        self.assertEqual(self.p.recent[-1]["text"], "The camera sends pictures again after 10 min")
        self.assertFalse(self.p.offline)


class NightTests(unittest.TestCase):
    def test_infrared_has_no_colours(self):
        bright = np.full((72, 128, 3), 140, np.uint8)
        self.assertTrue(scenery.night_vision(bright))
        self.assertEqual(scenery.light(bright), "dark")

    def test_colours_mean_the_light_is_on(self):
        lit = np.full((72, 128, 3), (90, 120, 160), np.uint8)
        self.assertFalse(scenery.night_vision(lit))
        self.assertEqual(scenery.light(lit), "well lit")


class RoomAtNightTests(unittest.TestCase):
    def see(self, frame, conf):
        p = pipeline.Pipeline.__new__(pipeline.Pipeline)
        p.cfg, p.view = pipeline.PipelineConfig(), scenery.RoomView()
        p.later, p.watching = later.Later(wait=True), later.Later(wait=True)
        p.objects, p.room, p.known_room, p.room_conf = memory.ObjectMemory(), "an office", "an office", 0.9
        p.rooms = types.SimpleNamespace(update=lambda frame, hint: ("a laundry room", conf))
        p.condition, p._log_event = None, lambda *a, **k: None
        p.empty_room, p.judged = types.SimpleNamespace(reset=lambda: None), (None, None)
        p._see_room(frame, 0.0)
        return p.room

    def test_light_going_off_does_not_change_the_room(self):
        self.assertEqual(self.see(np.full((72, 128, 3), 140, np.uint8), 0.55), "an office")

    def test_with_colours_the_room_may_change(self):
        self.assertEqual(self.see(np.full((72, 128, 3), (90, 120, 160), np.uint8), 0.55), "a laundry room")

    def test_very_sure_at_night_is_believed(self):
        self.assertEqual(self.see(np.full((72, 128, 3), 140, np.uint8), 0.9), "a laundry room")


class SettledTests(unittest.TestCase):
    def seen(self, times):
        m = memory.ObjectMemory()
        for t in range(times):
            m.update([Detection("chair", 0.6, BOX)], t)
        return m, times

    def test_settled_thing_survives_a_minute_unseen(self):
        m, t = self.seen(memory.SETTLED_HITS)
        self.assertEqual(m.update([], t + 60)[1], [])
        self.assertEqual(m.update([], t + 120)[1], ["chair"])

    def test_passing_thing_is_soon_gone(self):
        m, t = self.seen(5)
        self.assertEqual(m.update([], t + 30)[1], ["chair"])


if __name__ == "__main__":
    unittest.main()
