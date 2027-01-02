"""Tests for the diary. Run: python -m unittest discover tests"""
import json
import os
import pathlib
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import dashboard  # noqa: E402
import diary  # noqa: E402
import pipeline as pl  # noqa: E402

DAY = "2026-05-04"
NOON = time.mktime((2026, 5, 4, 12, 0, 0, 0, 0, -1))
MINUTE, HOUR = 60, 3600
LOOKING, COMPUTER = "sitting, looking around", "using the computer"


class DiaryCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = pathlib.Path(folder.name) / "events.jsonl"
        self.diary = diary.Diary(self.path)

    def log(self, t, kind, **data):
        with open(self.path, "a", encoding="utf-8") as file:
            file.write(json.dumps({"t": NOON + t, "kind": kind, **data}) + "\n")

    def stay(self, person, *parts, start=0.0):
        """Somebody comes, does one thing after the other, and leaves. Returns when they were last seen."""
        self.log(start, "arrived", person=person)
        for activity, seconds in parts:
            self.log(start, "activity", person=person, activity=activity)
            start += seconds
        self.log(start + diary.UNSEEN, "left", person=person)
        return start

    def day(self, now=6 * HOUR, day=DAY):
        return self.diary.day(day, NOON + now)

    def row(self, what, **when):
        return next((r for r in self.day(**when)["rows"] if r["what"] == what), None)


class TimeTests(DiaryCase):
    def test_time_in_view_and_at_the_computer(self):
        self.stay(1, (LOOKING, 300), (COMPUTER, 1200), (LOOKING, 60))
        d = self.day()
        self.assertAlmostEqual(d["present"], 1560)
        self.assertAlmostEqual(d["quiet"], 360)
        self.assertAlmostEqual(self.row("at the computer")["seconds"], 1200)

    def test_different_work_at_the_computer_is_one_activity(self):
        self.stay(1, (COMPUTER, 100), ("working at the keyboard", 100))
        row = self.row("at the computer")
        self.assertEqual((row["seconds"], row["times"]), (200, 1))

    def test_a_short_pause_is_not_a_second_time(self):
        self.stay(1, ("dancing", 60), (LOOKING, 30), ("dancing", 60), (LOOKING, 300), ("dancing", 30))
        row = self.row("dancing")
        self.assertEqual((row["seconds"], row["times"], row["longest"]), (150, 2, 120))

    def test_two_people_at_once_are_not_counted_twice(self):
        self.log(0, "arrived", person=1)
        self.log(0, "activity", person=1, activity=COMPUTER)
        self.log(50, "arrived", person=2)
        self.log(50, "activity", person=2, activity=COMPUTER)
        self.log(100 + diary.UNSEEN, "left", person=1)
        self.log(150 + diary.UNSEEN, "left", person=2)
        self.assertEqual(self.row("at the computer")["seconds"], 150)
        self.assertEqual(self.day()["present"], 150)

    def test_what_still_goes_on_counts_up_to_now(self):
        self.log(0, "arrived", person=1)
        self.log(0, "activity", person=1, activity=COMPUTER)
        self.assertEqual(self.row("at the computer", now=600)["seconds"], 600)
        self.assertEqual(self.row("at the computer", now=900)["seconds"], 900)

    def test_somebody_back_goes_on_with_what_they_did(self):
        self.stay(1, (COMPUTER, 100))
        self.log(130, "arrived", person=1)
        self.log(200 + diary.UNSEEN, "left", person=1)
        self.assertEqual(self.row("at the computer")["seconds"], 170)

    def test_midnight_divides_the_time(self):
        self.stay(1, (COMPUTER, 2 * HOUR), start=11 * HOUR)
        self.assertEqual(self.row("at the computer", now=20 * HOUR)["seconds"], HOUR)
        self.assertEqual(self.row("at the computer", now=20 * HOUR, day="2026-05-05")["seconds"], HOUR)
        self.assertEqual(self.day(now=20 * HOUR)["days"], [DAY, "2026-05-05"])


class InterruptionTests(DiaryCase):
    def test_camera_away(self):
        self.log(0, "arrived", person=1)
        self.log(0, "activity", person=1, activity=COMPUTER)
        self.log(100, "camera", why="silent")
        self.log(HOUR, "camera")
        self.log(HOUR + 5, "left", person=1)
        d = self.day()
        self.assertEqual(d["present"], 100)
        self.assertEqual(diary.total(d["blind"]), HOUR - 100)
        self.assertIn("saw nothing for 58 minutes", d["text"][-1])

    def test_still_there_when_the_camera_is_back(self):
        self.log(0, "arrived", person=1)
        self.log(0, "activity", person=1, activity=COMPUTER)
        self.log(100, "camera", why=None)
        self.log(200, "camera")
        self.log(300 + diary.UNSEEN, "left", person=1)
        self.assertEqual(self.row("at the computer")["seconds"], 200)

    def test_turning_the_picture_is_no_interruption(self):
        self.log(0, "arrived", person=1)
        self.log(0, "activity", person=1, activity=COMPUTER)
        self.log(50, "camera")
        self.log(100 + diary.UNSEEN, "left", person=1)
        self.assertEqual(self.row("at the computer")["seconds"], 100)

    def test_stop_and_start(self):
        self.log(-10, "monitor", what="started")
        self.log(0, "arrived", person=1)
        self.log(0, "activity", person=1, activity=COMPUTER)
        self.log(100, "monitor", what="stopped")
        self.log(700, "monitor", what="started")
        d = self.day()
        self.assertEqual((d["present"], diary.total(d["blind"])), (100, 600))

    def test_start_after_a_crash(self):
        self.log(-10, "monitor", what="started")
        self.log(0, "arrived", person=1)
        self.log(0, "activity", person=1, activity=COMPUTER)
        self.log(80, "gesture", person=1)
        self.log(5000, "monitor", what="started")
        self.assertEqual(self.day()["present"], 80)

    def test_quiet_for_hours_while_the_monitor_runs(self):
        self.log(-10, "monitor", what="started")
        self.stay(1, (COMPUTER, 2 * HOUR))
        self.assertEqual(self.day()["present"], 2 * HOUR)

    def test_old_log_with_a_restart_that_was_not_logged(self):
        for n in (1, 2):
            self.stay(n, (LOOKING, 10), start=100 * n)
        self.log(1000, "arrived", person=3)
        self.log(1000, "activity", person=3, activity=COMPUTER)
        self.log(1060, "gesture", person=3)
        self.stay(1, (LOOKING, 10), start=3000)     # numbers start again
        self.assertEqual(self.row("at the computer")["seconds"], 60)

    def test_old_log_that_falls_silent(self):
        self.log(0, "arrived", person=1)
        self.log(0, "activity", person=1, activity=COMPUTER)
        self.log(90, "touch", person=1, thing="desk")
        self.assertEqual(self.day()["present"], 90)
        self.log(5 * HOUR, "objects")
        self.assertEqual(self.day()["present"], 90)


class WordsTests(DiaryCase):
    def text(self, **when):
        return " ".join(self.day(**when)["text"])

    def test_a_day(self):
        self.stay(1, (COMPUTER, 1800), ("having a drink", 10), (COMPUTER, 600))
        self.stay(2, (LOOKING, 1200), ("dancing", 31), start=HOUR)
        text = self.text()
        for words in ("in view for 1 h 1 min, between 12:00 and 13:20.",
                      "at the computer (40 minutes)", "dancing (31 seconds)", "Drinking was noticed once.",
                      "Out of view once for 5 minutes or longer, at most 20 minutes."):
            self.assertIn(words, text)

    def test_empty_day(self):
        self.assertEqual(self.text(), "Nobody was seen on this day.")

    def test_a_fall_comes_first(self):
        self.stay(1, (LOOKING, 100))
        self.log(50, "fall", person=1)
        self.assertEqual(self.day()["text"][0], "Possible fall at 12:00.")

    def test_visits(self):
        self.stay(1, (COMPUTER, 300))
        self.stay(2, (LOOKING, 90), start=HOUR)
        self.stay(3, (LOOKING, 20), start=2 * HOUR)
        d = self.day()
        self.assertEqual([v["text"] for v in d["visits"]], ["at the computer (5 minutes)", "nothing in particular"])
        self.assertEqual(d["passing"], 1)

    def test_time_without_a_picture_is_no_absence(self):
        self.stay(1, (COMPUTER, 300))
        self.log(400, "camera", why="silent")
        self.log(HOUR, "camera")
        self.stay(2, (COMPUTER, 300), start=HOUR + 60)
        self.assertNotIn("Out of view", self.text())


class FileTests(DiaryCase):
    def test_line_that_is_still_being_written(self):
        self.stay(1, (COMPUTER, 100))
        with open(self.path, "a") as file:
            file.write('{"t": 12')
        self.assertEqual(self.day()["present"], 100)
        with open(self.path, "a") as file:
            file.write('.5, "kind": "fall"}\n')
        self.assertEqual((self.day()["present"], self.diary.reader.falls), (100, [12.5]))

    def test_damaged_line(self):
        self.path.write_text('oops\n[1]\n{"kind": "fall"}\n')
        self.stay(1, (COMPUTER, 100))
        with self.assertLogs("diary", "WARNING") as logs:
            self.assertEqual(self.day()["present"], 100)
        self.assertEqual(len(logs.output), 3)

    def test_new_log(self):
        self.stay(1, (COMPUTER, 100))
        self.day()
        self.path.write_text("")
        self.assertEqual(self.day()["present"], 0)

    def test_same_times_as_the_pipeline(self):
        self.assertEqual((diary.UNSEEN, diary.BACK), (pl.LEFT_SECONDS, pl.BACK_SECONDS))


class PipelineTests(DiaryCase):
    def test_start_and_stop_are_logged(self):
        with open(self.path, "a", encoding="utf-8") as events:
            p = pl.Pipeline.__new__(pl.Pipeline)
            p.events = events
            p._mark("started")
        self.assertEqual(json.loads(self.path.read_text())["what"], "started")


class ServerTests(DiaryCase):
    def setUp(self):
        super().setUp()
        self.board = dashboard.Dashboard(None, 0)
        self.at = f"http://127.0.0.1:{self.board.server.server_address[1]}"
        self.addCleanup(self.board.server.server_close)
        self.addCleanup(self.board.server.shutdown)

    def ask(self, path, **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.at + path, headers=headers), timeout=5) as reply:
                return reply.status, reply.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read()

    def test_one_day(self):
        self.board.diary = self.diary
        self.stay(1, (COMPUTER, 100))
        status, body = self.ask(f"/diary.json?day={DAY}")
        self.assertEqual((status, json.loads(body)["present"]), (200, 100))

    def test_not_a_day(self):
        self.board.diary = self.diary
        for day in ("yesterday", "2026-02-30", "../../etc", "0001-01-01"):
            with self.subTest(day):
                self.assertIn(self.ask(f"/diary.json?day={day}")[0], (200, 400) if day[0] == "0" else (400,))

    def test_page(self):
        status, body = self.ask("/diary")
        self.assertEqual(status, 200)
        self.assertIn(b"/diary.json", body)

    def test_not_for_other_websites(self):
        self.board.diary = self.diary
        self.assertEqual(self.ask("/diary.json", **{"Sec-Fetch-Site": "cross-site"})[0], 403)

    def test_without_a_diary(self):
        self.assertEqual(self.ask("/diary.json")[0], 404)


if __name__ == "__main__":
    unittest.main()
