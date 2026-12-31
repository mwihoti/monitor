"""Tests for the names that somebody gives. Run: python -m unittest discover tests"""
import json
import os
import pathlib
import sys
import tempfile
import unittest
import urllib.error
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dashboard  # noqa: E402
import memory  # noqa: E402
import teach  # noqa: E402
from detector import Detection  # noqa: E402

HAT = (100, 80, 180, 150)
SIZE = (360, 640, 3)


def room(hat=HAT, light=1.0, noise=0):
    """A wall with a table, and a hat with a pattern of its own at `hat`, or none."""
    frame = np.full(SIZE, 150, np.uint8)
    cv2.rectangle(frame, (400, 250), (639, 359), (60, 70, 80), -1)
    if hat:
        x, y = hat[:2]
        cv2.ellipse(frame, (x + 40, y + 40), (36, 26), 20, 0, 360, (40, 60, 90), -1)
        cv2.circle(frame, (x + 28, y + 34), 8, (220, 220, 220), -1)
        cv2.line(frame, (x + 45, y + 20), (x + 60, y + 55), (230, 230, 230), 3)
    frame = frame.astype(np.float32) * light
    if noise:
        frame += np.random.default_rng(3).normal(0, noise, frame.shape)
    return np.clip(frame, 0, 255).astype(np.uint8)


class NameTests(unittest.TestCase):
    def test_name_is_tidied(self):
        self.assertEqual(teach.tidy("  Coffee   Mug "), "coffee mug")

    def test_other_languages_are_fine(self):
        self.assertEqual(teach.tidy("Kikombe cha chaï"), "kikombe cha chaï")

    def test_names_that_make_no_sense(self):
        for name in ("", "   ", None, 7, "x" * 31, "<b>hat</b>", "person"):
            with self.assertRaises(ValueError, msg=repr(name)):
                teach.tidy(name)


class EdgesTests(unittest.TestCase):
    def grey(self, **kw):
        return cv2.cvtColor(room(**kw), cv2.COLOR_BGR2GRAY)

    def test_thing_fits_itself(self):
        whole = teach.edges(self.grey())
        score, at = teach.alike(whole, whole[80:150, 100:180])
        self.assertEqual(at, (100, 80))
        self.assertGreater(score, 0.95)

    def test_plain_wall_fits_nothing(self):
        thing = teach.edges(self.grey())[80:150, 100:180]
        self.assertLess(teach.alike(teach.edges(self.grey(hat=None))[60:170, 80:200], thing)[0], 0.2)

    def test_view_smaller_than_the_thing(self):
        whole = teach.edges(self.grey())
        self.assertEqual(teach.alike(whole[:10, :10], whole)[0], 0.0)

    def test_cut_stops_at_the_edge_of_the_picture(self):
        part, corner = teach.cut(self.grey(), (0, 0, 50, 50), 0.5)
        self.assertEqual(corner, (0, 0))
        self.assertEqual(part.shape, (75, 75))


class LookingTests(unittest.TestCase):
    def setUp(self):
        self.taught = teach.Taught()
        self.t = 0.0
        self.hat = self.taught.add("hat", HAT, room(), self.t)

    def look(self, frame, times=1, people=()):
        news = []
        for _ in range(times):
            self.t += teach.LOOK_SECONDS
            news += self.taught.look(frame, people, self.t)
        return news

    def names(self):
        return [x.name for x in self.taught.present()]

    def test_it_stays_while_nothing_changes(self):
        self.assertEqual(self.look(room(noise=6), 10), [])
        self.assertEqual(self.names(), ["hat"])

    def test_it_stays_when_the_light_changes(self):
        self.assertEqual(self.look(room(light=0.6), 10), [])
        self.assertEqual(self.names(), ["hat"])

    def test_it_is_gone_after_a_few_looks(self):
        self.assertEqual(self.look(room(hat=None), teach.MISSES - 1), [])
        self.assertEqual(self.look(room(hat=None), 1), [("gone", "hat")])
        self.assertEqual(self.names(), [])
        self.assertEqual(self.look(room(hat=None), 10), [])     # said once

    def test_it_comes_back(self):
        self.look(room(hat=None), 5)
        self.assertEqual(self.look(room(), 1), [("back", "hat")])

    def test_it_is_found_somewhere_else(self):
        self.assertEqual(self.look(room(hat=(300, 40)), 5), [("moved", "hat")])
        x, y = self.taught.present()[0].box[:2]
        self.assertLess(abs(x - 300) + abs(y - 40), 8)

    def test_small_shift_is_followed_silently(self):
        self.assertEqual(self.look(room(hat=(105, 83)), 5), [])
        self.assertLess(abs(self.taught.present()[0].box[0] - 105), 4)

    def test_somebody_in_front_proves_nothing(self):
        self.assertEqual(self.look(room(hat=None), 10, people=[(80, 0, 300, 360)]), [])
        self.assertEqual(self.names(), ["hat"])

    def test_dark_picture_proves_nothing(self):
        self.assertEqual(self.look(np.zeros(SIZE, np.uint8), 10), [])
        self.assertEqual(self.names(), ["hat"])

    def test_not_looked_at_all_the_time(self):
        self.assertEqual(self.taught.look(room(hat=None), [], self.t + 0.1), [])
        self.assertEqual(self.hat.misses, 0)

    def test_turned_picture_starts_over(self):
        self.taught.start_over()
        self.assertEqual(self.names(), [])
        self.assertEqual(self.look(room(), 1), [])      # it was never gone, so it isn't back
        self.assertEqual(self.names(), ["hat"])


class AddingTests(unittest.TestCase):
    def setUp(self):
        self.taught = teach.Taught()

    def refused(self, why, name="hat", box=HAT):
        with self.assertRaisesRegex(ValueError, why):
            self.taught.add(name, box, room(), 0.0)

    def test_boxes_that_make_no_sense(self):
        self.refused("too small", box=(100, 80, 110, 150))
        self.refused("whole picture", box=(0, 0, 640, 360))
        self.refused("draw a box", box=(1, 2, 3))
        self.refused("draw a box", box=(1, 2, float("nan"), 4))

    def test_plain_wall_cannot_be_recognised(self):
        self.refused("too little to see", box=(300, 20, 380, 100))

    def test_box_can_be_drawn_from_any_corner(self):
        self.assertEqual(self.taught.add("hat", (180, 150, 100, 80), room(), 0.0).box, HAT)

    def test_box_is_kept_inside_the_picture(self):
        self.assertEqual(self.taught.add("table", (390, 240, 900, 900), room(), 0.0).box, (390, 240, 640, 360))

    def test_naming_it_again_corrects_the_name(self):
        self.taught.add("cat", HAT, room(), 0.0)
        self.taught.add("hat", (102, 82, 182, 152), room(), 1.0)
        self.assertEqual([x["name"] for x in self.taught.describe()], ["hat"])

    def test_forgetting(self):
        number = self.taught.add("hat", HAT, room(), 0.0).id
        self.taught.remove(number + 5)
        self.assertEqual(len(self.taught.describe()), 1)
        self.taught.remove(number)
        self.assertEqual(self.taught.describe(), [])

    def test_there_is_a_limit(self):
        self.taught.lessons = [teach.Lesson(i, "x", (0, 0, 20, 20), np.zeros((20, 20), np.uint8), 0.0)
                               for i in range(teach.MOST_THINGS)]
        self.refused("Remove one first")


class DiskTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)

    def test_names_survive_a_restart(self):
        teach.Taught(self.folder).add("hat", HAT, room(), 5.0)
        again = teach.Taught(self.folder)
        self.assertEqual(again.present(), [])       # not claimed before it has been seen
        self.assertEqual(again.look(room(), [], 10.0), [])
        self.assertEqual([x.name for x in again.present()], ["hat"])

    def test_damaged_file_is_no_disaster(self):
        for text in ("nonsense", "[{}]", '[{"id":1,"name":"x","box":[1],"picture":"AAAA","since":0,"hidden":false}]'):
            (self.folder / "names.json").write_text(text, encoding="utf-8")
            self.assertEqual(teach.Taught(self.folder).describe(), [])


class MemoryTests(unittest.TestCase):
    """What somebody says always wins over what the detector says."""

    def setUp(self):
        self.things = memory.ObjectMemory()
        self.things.taught = self.taught = teach.Taught()

    def see(self, label="cat", times=5):
        for i in range(times):
            appeared, _ = self.things.update([Detection(label, 0.6, HAT)], float(i))
        return appeared

    def shown(self):
        return [o.label for o in self.things.visible()]

    def test_given_name_replaces_the_detected_one(self):
        self.see()
        self.assertEqual(self.shown(), ["cat"])
        self.taught.add("hat", HAT, room(), 5.0)
        self.see()
        self.assertEqual(self.shown(), ["hat"])

    def test_named_thing_needs_no_detector(self):
        self.taught.add("hat", HAT, room(), 0.0)
        self.assertEqual(self.shown(), ["hat"])
        self.assertLess(self.things.visible()[0].id, 0)

    def test_hidden_thing_is_not_shown(self):
        self.taught.add(None, HAT, room(), 0.0, hidden=True)
        self.see()
        self.assertEqual(self.shown(), [])
        self.assertEqual(self.things.unsure(5.0), [])

    def test_forgotten_name_gives_the_old_one_back(self):
        number = self.taught.add("hat", HAT, room(), 0.0).id
        self.see()
        self.taught.remove(number)
        self.see()
        self.assertEqual(self.shown(), ["cat"])


class AddressTests(unittest.TestCase):
    def setUp(self):
        class Camera:
            frame = room()

            def latest(self, after=-1, timeout=5.0):
                return 1, self.frame

        self.camera = Camera()
        self.board = dashboard.Dashboard(self.camera, 0)
        self.board.taught = teach.Taught()
        self.addCleanup(self.board.server.server_close)
        self.addCleanup(self.board.server.shutdown)

    def ask(self, data=None, path="/names", **headers):
        port = self.board.server.server_address[1]
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", body,
                                         {"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as error:
            with error:
                text = error.read()
                return error.code, json.loads(text) if text.startswith(b"{") else None

    def test_naming_hiding_and_forgetting(self):
        status, answer = self.ask({"box": HAT, "name": "Hat"})
        self.assertEqual((status, answer["taught"][0]["name"]), (200, "hat"))
        status, answer = self.ask({"box": (380, 230, 640, 360), "hide": True})
        self.assertEqual([x["hidden"] for x in answer["taught"]], [False, True])
        for thing in answer["taught"]:
            status, answer = self.ask({"remove": thing["id"]})
        self.assertEqual((status, answer["taught"]), (200, []))

    def test_words_to_choose_from(self):
        words = self.ask()[1]["words"]
        self.assertIn("hat", words)
        self.assertNotIn("person", words)

    def test_reason_reaches_the_page(self):
        status, answer = self.ask({"box": HAT, "name": "x" * 40})
        self.assertEqual(status, 400)
        self.assertIn("30 letters", answer["error"])

    def test_nonsense_is_refused(self):
        for data in ({}, {"name": "hat"}, {"box": "abcd", "name": "hat"}, {"box": None, "name": "hat"}, [1]):
            self.assertEqual(self.ask(data)[0], 400, data)

    def test_other_websites_cannot_name_things(self):
        self.assertEqual(self.ask({"box": HAT, "name": "hat"}, **{"Sec-Fetch-Site": "cross-site"})[0], 403)
        self.assertEqual(self.board.taught.describe(), [])

    def test_without_a_picture(self):
        self.camera.frame = None
        self.assertIn("no picture", self.ask({"box": HAT, "name": "hat"})[1]["error"])


class PageTests(unittest.TestCase):
    def test_page_has_what_the_script_needs(self):
        folder = pathlib.Path(__file__).parent.parent / "static"
        page, script = ((folder / name).read_text(encoding="utf-8") for name in ("index.html", "names.js"))
        for name in ("naming", "namebox", "nametext", "nameform", "thing", "words", "namehide", "namedone", "given", "taught"):
            self.assertIn(f'id="{name}"', page)
            self.assertIn(f"$('{name}')", script)
        self.assertLess(page.index("/names.js"), page.index("/overlays.js"))


if __name__ == "__main__":
    unittest.main()
