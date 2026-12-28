"""Tests for the live system's logic. No camera or model needed."""
import http.client
import os
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import actions  # noqa: E402
import dashboard  # noqa: E402
import ingest  # noqa: E402
import memory  # noqa: E402
import orientation  # noqa: E402
import storage  # noqa: E402
from detector import Detection, drop_duplicates  # noqa: E402

BOX = (100, 100, 200, 200)


class ObjectMemoryTests(unittest.TestCase):
    def test_announced_once_after_several_sightings(self):
        m = memory.ObjectMemory()
        seen = [m.update([Detection("cup", 0.6, BOX)], t)[0] for t in range(5)]
        self.assertEqual(seen, [[], [], ["cup"], [], []])

    def test_flicker_is_not_reported(self):
        m = memory.ObjectMemory()
        events = [m.update([Detection("cup", 0.6, BOX)] if t % 2 else [], t) for t in range(40)]
        self.assertEqual(sum(len(a) + len(b) for a, b in events), 1)

    def test_reported_gone_after_a_while(self):
        m = memory.ObjectMemory()
        for t in range(3):
            m.update([Detection("cup", 0.6, BOX)], t)
        self.assertEqual(m.update([], 10)[1], [])
        self.assertEqual(m.update([], 40)[1], ["cup"])

    def test_name_is_a_vote(self):
        m = memory.ObjectMemory()
        for t, name in enumerate(["papers", "papers", "papers", "laptop"]):
            m.update([Detection(name, 0.5, BOX)], t)
        self.assertEqual([i.label for i in m.visible()], ["papers"])

    def test_duplicates(self):
        dets = [Detection("chair", 0.7, (0, 0, 100, 200)), Detection("chair", 0.4, (0, 0, 50, 100)),
                Detection("hat", 0.5, (0, 0, 50, 40)), Detection("couch", 0.3, (0, 0, 100, 195))]
        self.assertEqual([d.label for d in drop_duplicates(dets)], ["chair", "hat"])


class MotionTests(unittest.TestCase):
    def test_only_the_moving_box_counts(self):
        m, a = memory.MotionMap(), np.zeros((400, 800, 3), np.uint8)
        m.update(a)
        b = a.copy()
        b[100:300, 100:300] = 200
        m.update(b)
        self.assertGreater(m.inside((100, 100, 300, 300), []), 0.5)
        self.assertEqual(m.inside((500, 100, 700, 300), []), 0.0)
        # A still shape overlapping a moving person is not credited with their movement.
        self.assertEqual(m.inside((200, 100, 500, 300), [(100, 100, 300, 300)]), 0.0)

    def test_a_shape_that_never_moves_is_not_verified(self):
        s = memory.Subject(1, BOX, 0, 0)
        self.assertFalse(s.verified(10))
        s.last_moved = 10
        self.assertTrue(s.verified(20))
        self.assertFalse(s.verified(10 + memory.STILL_SECONDS + 1))


    def test_a_hat_on_a_chair_has_to_walk_to_count(self):
        # Positions measured on the real camera.
        kps = np.zeros((17, 3))
        kps[0] = (315, 251, 0.97)
        self.assertTrue(memory.face_is_hat(kps, [(247, 166, 420, 326)]))
        kps[0] = (315, 330, 0.97)       # a face below its hat
        self.assertFalse(memory.face_is_hat(kps, [(247, 166, 420, 326)]))
        s = memory.Subject(1, BOX, 0, 0, last_moved=10, hat_votes=5)
        self.assertFalse(s.verified(11))
        s.last_walked = 10
        self.assertTrue(s.verified(11))


class OrientationTests(unittest.TestCase):
    def setUp(self):
        self.up = np.zeros((40, 80, 3), np.uint8)
        self.up[0, 0] = 255     # marks the top of the scene
        self.down = np.rot90(self.up, 2).copy()

    def test_turns_only_after_repeated_evidence(self):
        c = orientation.UprightCheck(lambda f: 5.0 if f[0, 0, 0] else 1.0)
        self.assertEqual([c.check(self.down) for _ in range(3)], [False, False, True])
        self.assertFalse(any(c.check(self.up) for _ in range(5)))

    def test_blank_view_is_not_evidence(self):
        c = orientation.UprightCheck(lambda f: 0.5 if f[0, 0, 0] else 0.0)
        self.assertFalse(any(c.check(self.down) for _ in range(10)))
        self.assertFalse(c.settled)

    def test_camera_clock_stays_readable(self):
        frame = np.arange(40 * 80 * 3, dtype=np.uint16).reshape(40, 80, 3)
        out = ingest.orient(frame, 180, (60, 0, 80, 10))
        np.testing.assert_array_equal(out[30:40, 0:20], frame[0:10, 60:80])
        np.testing.assert_array_equal(out[0, 0], frame[-1, -1])


class StorageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = pathlib.Path(tmp.name)

    def test_missing_drive_falls_back_to_the_laptop(self):
        store = storage.Storage(self.dir / "out", usb_uuid="no-such-drive", min_free_gb=0)
        self.assertEqual(store.choose(), (self.dir / "out", "laptop"))

    def test_oldest_recordings_go_first_and_other_files_stay(self):
        for name in ("room_1.mp4", "room_2.mp4", "room_3.mp4", "holiday.mp4"):
            (self.dir / name).write_bytes(b"x" * 1000)
        with mock.patch.object(storage, "GB", 1000):
            storage.make_room(self.dir, 2, 0)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()),
                         ["holiday.mp4", "room_2.mp4", "room_3.mp4"])


class SummaryTests(unittest.TestCase):
    def test_reads_like_a_sentence(self):
        who = actions.Person(1, "using the computer", "sitting, focused on the screen",
                             ["arm raised", "moving hands"], ["left hand moving in a zigzag"], "calm")
        text = actions.summary([who], 0, {"chair": 2}, "A well lit office")
        self.assertEqual(text, "A well lit office. 1 person is here. Person 1 is using the computer "
                               "(sitting, focused on the screen). Left hand moving in a zigzag. "
                               "Hands: arm raised. The face looks calm. I can see: chair ×2.")

    def test_unknown_things_are_left_out(self):
        text = actions.summary([actions.Person(2, "walking around")], 0, {}, "A dark room")
        self.assertEqual(text, "A dark room. 1 person is here. Person 2 is walking around.")


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Camera:
            def latest(self, after, timeout=5.0):
                return after + 2, np.zeros((36, 64, 3), np.uint8)

        cls.board = dashboard.Dashboard(Camera(), 0)
        cls.port = cls.board.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.board.server.shutdown()
        cls.board.server.server_close()

    def get(self, path, **headers):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(c.close)
        c.request("GET", path, headers=headers)
        return c.getresponse()

    def test_page_video_and_state(self):
        self.assertEqual(self.get("/").status, 200)
        self.assertIn(b"image/jpeg", self.get("/live.mjpg?123").read(200))
        self.board.publish({"online": True})
        self.assertEqual(self.get("/state").readline(), b'data: {"online": true}\n')

    def test_other_sites_are_refused(self):
        self.assertEqual(self.get("/", Host="evil.example:8088").status, 403)
        self.assertEqual(self.get("/live.mjpg", **{"Sec-Fetch-Site": "cross-site"}).status, 403)


if __name__ == "__main__":
    unittest.main()
