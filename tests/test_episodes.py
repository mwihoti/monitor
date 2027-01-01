"""Tests for episodes and the conclusions drawn from them."""
import os
import pathlib
import sys
import tempfile
import unittest
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import doing  # noqa: E402
import episodes  # noqa: E402
import pipeline  # noqa: E402

REST = "standing, looking around"


class WordsTests(unittest.TestCase):
    def test_lasting(self):
        for seconds, text in ((0.2, "1 second"), (42, "42 seconds"), (180, "3 minutes"), (3900, "1 h 5 min")):
            self.assertEqual(episodes.lasting(seconds), text)

    def test_computer_work_belongs_together(self):
        self.assertEqual({episodes.family(a) for a in (doing.COMPUTER, doing.KEYBOARD, doing.COMPUTER_STANDING)},
                         {episodes.COMPUTER})

    def test_being_there_is_no_activity(self):
        for activity in (REST, "sitting", "in the room", None):
            self.assertIsNone(episodes.family(activity))

    def test_others_stay_as_they_are(self):
        self.assertEqual(episodes.family("dancing"), "dancing")


class EpisodeTests(unittest.TestCase):
    def play(self, *parts, start=1000.0, every=0.5):
        """Each part is (activity, seconds). Returns the episodes and all conclusions."""
        self.t, self.all, found = start, episodes.Episodes(), []
        for activity, seconds in parts:
            for _ in range(int(seconds / every)):
                found += self.all.see(1, activity, self.t)
                self.t += every
        return found

    def test_a_dance(self):
        found = self.play((REST, 5), ("dancing", 40), (REST, 15))
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].what, "dancing")
        self.assertAlmostEqual(found[0].end - found[0].start, 40, delta=1)
        self.assertIn("Person 1 was dancing for 40 seconds, without a break", found[0].text)

    def test_nothing_is_concluded_while_it_goes_on(self):
        self.assertEqual(self.play(("dancing", 60)), [])
        self.assertEqual(self.all.going_on(1), "dancing for 60 seconds, without a break")

    def test_a_short_pause_belongs_to_it(self):
        found = self.play(("dancing", 20), (REST, 6), ("dancing", 20), (REST, 15))
        self.assertEqual(len(found), 1)
        self.assertIn("46 seconds, with short breaks", found[0].text)

    def test_something_else_in_between(self):
        found = self.play(("dancing", 20), ("walking around", 5), ("dancing", 20), (REST, 15))
        self.assertEqual([c.what for c in found], ["dancing"])

    def test_one_after_the_other(self):
        found = self.play(("dancing", 30), ("exercising", 30), (REST, 15))
        self.assertEqual([c.what for c in found], ["dancing", "exercising"])
        self.assertAlmostEqual(found[1].start, 1030, delta=1)

    def test_too_short(self):
        self.assertEqual(self.play(("dancing", 5), (REST, 20)), [])
        self.assertIsNone(self.all.going_on(1))

    def test_the_computer_needs_longer(self):
        self.assertEqual(self.play((doing.KEYBOARD, 60), (REST, 15)), [])
        found = self.play((doing.KEYBOARD, 100), (doing.COMPUTER, 100), (REST, 15))
        self.assertEqual([c.what for c in found], [episodes.COMPUTER])

    def test_visit(self):
        self.play((doing.COMPUTER, 300), ("dancing", 60), (REST, 20))
        found = self.all.leave(1)
        self.assertEqual([c.what for c in found], ["visit"])
        self.assertIn("here for 6 minutes: mostly at the computer (5 minutes), dancing (60 seconds)", found[0].text)

    def test_leaving_in_the_middle(self):
        self.play(("dancing", 30))
        self.assertEqual([c.what for c in self.all.leave(1)], ["dancing"])

    def test_visit_without_anything(self):
        self.play((REST, 90))
        self.assertIn("without doing anything in particular", self.all.leave(1)[0].text)

    def test_short_visit(self):
        self.play((REST, 20))
        self.assertEqual(self.all.leave(1), [])

    def test_somebody_unknown(self):
        self.assertEqual(episodes.Episodes().leave(5), [])
        self.assertIsNone(episodes.Episodes().going_on(5))

    def test_time_without_a_picture_is_not_counted(self):
        self.play(("dancing", 20))
        self.all.see(1, "dancing", self.t + 8)
        self.assertIn("with short breaks", self.all.going_on(1))

    def test_two_people(self):
        both = episodes.Episodes()
        for t in range(30):
            both.see(1, "dancing", float(t))
            both.see(2, "exercising", float(t))
        self.assertIn("dancing", both.going_on(1))
        self.assertIn("exercising", both.going_on(2))


class PipelineTests(unittest.TestCase):
    def test_conclusions_are_logged_and_shown(self):
        with tempfile.TemporaryDirectory() as folder, open(pathlib.Path(folder) / "events", "w") as events:
            p = pipeline.Pipeline.__new__(pipeline.Pipeline)
            p.events, p.event_id, p.recent, p.conclusions = events, 0, [], deque()
            p._conclude([episodes.Conclusion(1, "dancing", 5.0, 50.0, "Person 1 was dancing")], 60.0)
            self.assertEqual(p.recent[0]["kind"], "conclusion")
            self.assertEqual(p.conclusions[0]["text"], "Person 1 was dancing")


if __name__ == "__main__":
    unittest.main()
