"""Tests for the 3D, robot, X-ray and black-and-white views. Run: python -m unittest discover tests"""
import os
import pathlib
import re
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dashboard  # noqa: E402
import depth  # noqa: E402

STATIC = pathlib.Path(__file__).resolve().parents[1] / "static"


class PrepareTests(unittest.TestCase):
    def test_shape_the_model_wants(self):
        self.assertEqual(depth.prepare(np.zeros((720, 1280, 3), np.uint8)).shape, (1, 3, *depth.SIZE))

    def test_red_comes_first(self):
        red = np.zeros((720, 1280, 3), np.uint8)
        red[:, :, 2] = 255
        ready = depth.prepare(red)[0]
        self.assertGreater(ready[0].mean(), 2)
        self.assertLess(ready[2].mean(), 0)

    def test_size_fits_the_patches(self):
        self.assertEqual([side % 14 for side in depth.SIZE], [0, 0])


class GreyTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.linspace(1, 5, 1000).reshape(20, 50)

    def test_near_is_bright(self):
        grey = depth.to_grey(self.raw, (1, 5))
        self.assertEqual((grey[0, 0], grey[-1, -1]), (0, 255))

    def test_beyond_the_range_is_cut_off(self):
        grey = depth.to_grey(self.raw, (2, 4))
        self.assertEqual((grey.min(), grey.max()), (0, 255))

    def test_flat_wall_has_no_depth(self):
        flat = np.full((20, 50), 3.0)
        self.assertEqual(depth.to_grey(flat, depth.ends(flat)).max(), 0)

    def test_one_speck_does_not_set_the_range(self):
        self.raw[3, 3] = 900
        self.assertLess(depth.ends(self.raw)[1], 6)

    def test_range_follows_slowly(self):
        far, near = depth.ends(self.raw + 10, (1.0, 5.0))
        self.assertTrue(1 < far < 11 and 5 < near < 15)


class FakeNet:
    """Finds that the lower a thing is in the picture, the nearer it is."""

    def __init__(self):
        self.calls = 0

    def __call__(self, picture):
        self.calls += 1
        h, w = depth.SIZE
        return [[np.repeat(np.linspace(0, 5, h)[:, None], w, axis=1)]]


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.reader = depth.DepthReader()
        self.reader.net = self.net = FakeNet()
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.addCleanup(lambda: self.reader.timer and self.reader.timer.cancel())

    def test_floor_is_nearer_than_the_ceiling(self):
        grey = self.reader.live(self.frame)
        self.assertGreater(grey[-1, 0], grey[0, 0])

    def test_two_screens_share_one_answer(self):
        self.reader.live(self.frame)
        self.reader.live(self.frame)
        self.assertEqual(self.net.calls, 1)

    def test_old_answer_is_measured_again(self):
        self.reader.live(self.frame)
        self.reader.last = (self.reader.last[0] - 10, self.reader.last[1])
        self.reader.live(self.frame)
        self.assertEqual(self.net.calls, 2)

    def test_photo_does_not_disturb_the_live_range(self):
        self.reader.live(self.frame)
        before = self.reader.limits
        self.reader.still(self.frame)
        self.assertEqual(self.reader.limits, before)

    def test_model_is_dropped_when_nobody_looks(self):
        self.reader.live(self.frame)
        self.reader.sleep()
        self.assertIsNone(self.reader.net)
        self.assertIsNone(self.reader.last[1])

    def test_missing_model_is_reported(self):
        self.assertFalse(depth.DepthReader(pathlib.Path("/nowhere/depth.xml")).available())


class FakeDepth:
    def __init__(self):
        self.ready = True

    def available(self):
        return self.ready

    def live(self, frame):
        return np.full(depth.SIZE, 100, np.uint8)

    def still(self, picture):
        return np.full(depth.SIZE, 200, np.uint8)


class FakeCamera:
    frame = np.zeros((72, 128, 3), np.uint8)

    def latest(self, after=-1, timeout=5.0):
        return 1, self.frame


class AddressTests(unittest.TestCase):
    def setUp(self):
        self.board = dashboard.Dashboard(FakeCamera(), 0)
        self.board.depth = FakeDepth()
        self.at = f"http://127.0.0.1:{self.board.server.server_address[1]}"
        self.addCleanup(self.board.server.server_close)
        self.addCleanup(self.board.server.shutdown)

    def get(self, path):
        with urllib.request.urlopen(self.at + path, timeout=5) as reply:
            return reply.headers["Content-Type"], reply.read()

    def status(self, path):
        try:
            self.get(path)
            return 200
        except urllib.error.HTTPError as error:
            error.close()
            return error.code

    def grey(self, path):
        kind, body = self.get(path)
        self.assertEqual(kind, "image/png")
        return cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_UNCHANGED)

    def test_script_is_served(self):
        kind, body = self.get("/views.js")
        self.assertIn("javascript", kind)
        self.assertIn(b"const Views", body)

    def test_live_depth(self):
        picture = self.grey("/depth.png")
        self.assertEqual((picture.shape, picture[0, 0]), (depth.SIZE, 100))

    def test_depth_of_a_photo(self):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "a.jpg"
            cv2.imwrite(str(path), FakeCamera.frame)
            self.board.find_photo = {"a.jpg": path}.get
            self.assertEqual(self.grey("/depth/a.jpg")[0, 0], 200)

    def test_only_known_photos_are_read(self):
        self.assertEqual(self.status("/depth/..%2f.env"), 404)
        self.assertEqual(self.status("/depth/../.env"), 404)

    def test_no_picture_from_the_camera(self):
        self.board.camera = type("Off", (), {"latest": lambda self: (-1, None)})()
        self.assertEqual(self.status("/depth.png"), 404)

    def test_missing_model_says_so(self):
        self.board.depth.ready = False
        self.assertEqual(self.status("/depth.png"), 503)

    def test_other_files_are_not_served(self):
        self.assertEqual(self.status("/dashboard.py"), 404)


class ScriptTests(unittest.TestCase):
    """The page and the depth model have to agree with each other."""

    @classmethod
    def setUpClass(cls):
        cls.script = (STATIC / "views.js").read_text()
        cls.page = (STATIC / "index.html").read_text()

    def test_points_match_the_depth_picture(self):
        cols, rows = map(int, re.search(r"COLS=(\d+),ROWS=(\d+)", self.script).groups())
        self.assertEqual((rows, cols), depth.SIZE)

    def test_all_views_are_offered(self):
        names = re.findall(r"^  \['(\w+)','", self.script, re.M)
        self.assertEqual(names, ["real", "3d", "robot", "xray", "bw", "maths"])

    def test_page_has_what_the_script_needs(self):
        for name in re.findall(r"getElementById\('(\w+)'\)", self.script):
            self.assertTrue(f'id="{name}"' in self.page or f"id='{name}'" in self.script, name)

    def test_scripts_are_served(self):
        for file in re.findall(r'<script src="(/\w+\.js)"', self.page):
            self.assertTrue((STATIC / dashboard.PAGES[file][0]).exists())

    def test_overlays_have_what_they_need(self):
        script = (STATIC / "overlays.js").read_text()
        for name in set(re.findall(r"\$\('(\w+)'\)", script)):
            self.assertIn(f'id="{name}"', self.page)

    def test_overlays_draw_what_the_monitor_sends(self):
        script = (STATIC / "overlays.js").read_text()
        sent = (STATIC.parent / "pipeline.py").read_text()
        for name in ("arrows", "ahead", "prediction", "ruler"):
            self.assertIn(f".{name}", script)
            self.assertIn(f'"{name}": ', sent)

    def test_no_key_is_used_twice(self):
        keys = re.findall(r"^  \['\w+','[\w ]+','(\w)'", (STATIC / "overlays.js").read_text(), re.M)
        self.assertEqual(len(keys), 5)
        self.assertEqual(len({*keys, "c", *"123456"}), 12)

    def test_typing_a_length_does_not_switch_the_view(self):
        for file in ("views.js", "overlays.js"):
            self.assertIn("closest?.('input')", (STATIC / file).read_text())

    def test_maths_is_drawn_from_what_the_monitor_sends(self):
        script = (STATIC / "maths.js").read_text()
        for name in ("outline", "maths", "joints", "keypoints"):
            self.assertIn(f".{name}", script)

    def test_script_is_loaded_before_it_is_used(self):
        self.assertLess(self.page.index('src="/views.js"'), self.page.index("Views.start()"))


if __name__ == "__main__":
    unittest.main()
