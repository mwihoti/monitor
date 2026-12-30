"""Tests for real sizes in centimetres. Run: python -m unittest discover tests"""
import json
import os
import pathlib
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dashboard  # noqa: E402
import heat  # noqa: E402
import ruler  # noqa: E402

SIZE = (1280, 720)
FOCUS = 900.0       # pixels: something of 100 cm at 100 cm distance is this wide


def room(near=150.0, far=400.0):
    """A floor that comes nearer towards the bottom. Returns distances in cm and depth numbers as the
    model gives them: 1/distance, with a scale and a shift nobody knows."""
    distance = np.repeat(np.linspace(far, near, 196)[:, None], 350, axis=1)
    return distance, (700.0 / distance + 0.4).astype(np.float32)


def square(x, y, side):
    return [[x, y], [x + side, y], [x + side, y + side], [x, y + side]]


class RulerTests(unittest.TestCase):
    def setUp(self):
        self.distance, self.depth = room()
        self.ruler = ruler.Ruler()

    def per_cm(self, y):
        return FOCUS / self.distance[int(y * 196 / 720), 0]

    def mark(self, y, cm=60):
        half = cm * self.per_cm(y) / 2
        return self.ruler.add((640 - half, y), (640 + half, y), cm, SIZE, self.depth, 0.0)

    def size_of(self, y, cm):
        """What the ruler says about a square thing of `cm` centimetres."""
        side = cm * self.per_cm(y)
        return self.ruler.measure(square(300, y - side / 2, side), SIZE)

    def test_nothing_measured_nothing_known(self):
        self.assertIsNone(self.size_of(300, 40))
        self.assertFalse(self.ruler.ready())

    def test_same_distance_is_exact(self):
        self.mark(300)
        size = self.size_of(300, 40)
        self.assertAlmostEqual(size["long"], 40, delta=1.5)
        self.assertTrue(size["sure"])

    def test_far_from_the_only_mark_is_a_guess(self):
        self.mark(100)
        self.assertFalse(self.size_of(650, 20)["sure"])

    def test_two_marks_make_every_distance_right(self):
        self.mark(80)
        self.mark(660, 40)
        for y in (150, 300, 450, 600):
            size = self.size_of(y, 25)
            self.assertAlmostEqual(size["long"], 25, delta=1.5)
            self.assertTrue(size["sure"])

    def test_two_marks_beat_one(self):
        self.mark(80)
        one = abs(self.size_of(600, 25)["long"] - 25)
        self.mark(660, 40)
        self.assertLess(abs(self.size_of(600, 25)["long"] - 25), one)

    def test_marks_at_the_same_distance_are_averaged(self):
        self.mark(300)
        self.mark(305)
        a, b = ruler.line_through(self.ruler.marks)
        self.assertEqual(b, 0.0)
        self.assertGreater(a, 0)

    def test_nonsense_marks_do_not_turn_the_line_round(self):
        a, _ = ruler.line_through([{"depth": 1.0, "per_cm": 9.0}, {"depth": 5.0, "per_cm": 2.0}])
        self.assertGreater(a, 0)

    def test_other_numbers_from_the_model_change_nothing(self):
        self.mark(300)
        self.ruler.learn(self.depth * 1.7 - 0.9, 5.0)
        self.assertAlmostEqual(self.size_of(300, 40)["long"], 40, delta=1.5)

    def test_somebody_in_the_picture_changes_nothing(self):
        self.mark(300)
        visited = self.depth.copy()
        visited[40:196, 100:200] = 6.0
        self.ruler.learn(visited, 5.0)
        self.assertFalse(self.ruler.moved)
        self.assertAlmostEqual(self.size_of(300, 40)["long"], 40, delta=2)

    def test_moved_camera_is_noticed(self):
        self.mark(300)
        self.ruler.learn(self.depth[::-1].copy(), 5.0)
        self.assertTrue(self.ruler.moved)
        self.assertIsNone(self.size_of(300, 40))
        self.ruler.learn(self.depth, 6.0)
        self.assertIsNotNone(self.size_of(300, 40))

    def test_moving_things_need_a_fresh_picture(self):
        self.mark(300)
        thing = square(300, 280, 100)
        self.assertIsNotNone(self.ruler.scale(thing, SIZE, 2.0))
        self.assertIsNone(self.ruler.scale(thing, SIZE, 60.0))

    def test_bad_lines_are_refused(self):
        for a, b, cm in (((10, 10), (12, 10), 50), ((10, 10), (9000, 10), 50), ((10, 10), (500, 10), 0),
                         ((10, 10), (500, 10), 99999), ((10, 10), (500, float("nan")), 50)):
            with self.assertRaises(ValueError):
                self.ruler.add(a, b, cm, SIZE, self.depth, 0.0)
        self.assertEqual(self.ruler.marks, [])

    def test_removing_the_last_mark_starts_afresh(self):
        number = self.mark(300)["id"]
        self.assertFalse(self.ruler.remove(99))
        self.assertTrue(self.ruler.remove(number))
        self.assertIsNone(self.ruler.kept)

    def test_kept_between_two_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            self.ruler = ruler.Ruler(pathlib.Path(folder))
            self.mark(300)
            self.ruler = ruler.Ruler(pathlib.Path(folder))
            self.assertAlmostEqual(self.size_of(300, 40)["long"], 40, delta=1.5)


class AddressTests(unittest.TestCase):
    def setUp(self):
        class Camera:
            def latest(self, after=-1, timeout=5.0):
                return 1, np.zeros((720, 1280, 3), np.uint8)

        class Depth:
            def available(self):
                return True

            def raw(self, frame):
                return room()[1]

        self.board = dashboard.Dashboard(Camera(), 0)
        self.board.depth, self.board.ruler = Depth(), ruler.Ruler()
        self.at = f"http://127.0.0.1:{self.board.server.server_address[1]}"
        self.addCleanup(self.board.server.server_close)
        self.addCleanup(self.board.server.shutdown)

    def ask(self, path, data=None, kind="application/json", **headers):
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(self.at + path, body, {"Content-Type": kind, **headers})
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status, json.loads(reply.read())
        except urllib.error.HTTPError as error:
            with error:
                text = error.read()
                return error.code, json.loads(text) if text.startswith(b"{") else None

    LINE = {"a": [300, 300], "b": [700, 300], "cm": 100}

    def test_measure_and_remove(self):
        status, answer = self.ask("/ruler", self.LINE)
        self.assertEqual((status, answer["ready"], answer["marks"][0]["cm"]), (200, True, 100))
        self.assertEqual(self.ask("/ruler")[1], answer)
        self.assertEqual(self.ask("/ruler", {"remove": 1})[1]["marks"], [])

    def test_reason_is_given(self):
        status, answer = self.ask("/ruler", {**self.LINE, "cm": 0})
        self.assertEqual(status, 400)
        self.assertIn("between 1 and 2000 cm", answer["error"])

    def test_broken_requests(self):
        for data in ({}, [], {"a": 1, "b": 2, "cm": 3}, {"a": ["x", 1], "b": [1, 2], "cm": 5}, {"remove": None}):
            self.assertEqual(self.ask("/ruler", data)[0], 400, data)

    def test_other_websites_cannot_write(self):
        self.assertEqual(self.ask("/ruler", self.LINE, kind="text/plain")[0], 415)
        self.assertEqual(self.ask("/ruler", self.LINE, **{"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.ask("/ruler", self.LINE, Host="evil.example")[0], 403)
        self.assertEqual(self.board.ruler.marks, [])

    def test_only_the_ruler_takes_anything(self):
        self.assertEqual(self.ask("/state", {"a": 1})[0], 404)

    def test_heat_map(self):
        self.assertEqual(self.ask("/heat")[0], 404)
        with tempfile.TemporaryDirectory() as folder:
            self.board.heat = heat.HeatMap(pathlib.Path(folder))
            for days in (1, 7):
                answer = self.ask(f"/heat?days={days}")[1]
                self.assertEqual((answer["days"], len(answer["seconds"])), (days, answer["cols"] * answer["rows"]))


if __name__ == "__main__":
    unittest.main()
