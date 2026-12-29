"""Tests for how things get their names. Run: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import memory  # noqa: E402
import naming  # noqa: E402
import vocabulary  # noqa: E402
from detector import Detection, drop_duplicates  # noqa: E402

BOX = (100, 100, 160, 220)
SPREAD = {name: 0.01 for name in set(vocabulary.PROMPTS.values())}


def fits(**strong):
    return {**SPREAD, **strong}


class CombineTests(unittest.TestCase):
    def test_agreement_is_believed(self):
        name, share = naming.combine({"can": 0.53}, fits(can=0.78))[0]
        self.assertEqual(name, "can")
        self.assertGreater(share, 0.8)

    def test_corner_of_paper_is_not_a_bottle(self):
        name, share = naming.combine({"bottle": 0.42}, fits(papers=0.71))[0]
        self.assertFalse(naming.believed(name, share, None))

    def test_thing_that_fits_nothing_is_not_sure(self):
        name, share = naming.combine({"mouse": 0.3}, SPREAD)[0]
        self.assertFalse(naming.believed(name, share, None))

    def test_comparison_settles_two_names(self):
        seen = {"cup": 0.35, "can": 0.3}
        self.assertEqual(naming.combine(seen, fits(can=0.6))[0][0], "can")

    def test_detector_alone_is_taken_at_its_word(self):
        self.assertEqual(naming.combine({"cup": 0.4}, None), [("cup", 1.0)])

    def test_nothing_seen_gives_nothing(self):
        self.assertEqual(naming.combine({}, None), [])

    def test_shares_add_up_to_one(self):
        shares = naming.combine({"cup": 0.4, "can": 0.2}, fits(can=0.3))
        self.assertAlmostEqual(sum(s for _, s in shares), 1.0)

    def test_toilet_in_an_office_needs_more_evidence(self):
        seen, close = {"toilet": 0.4}, fits(toilet=0.3)
        in_bathroom = naming.combine(seen, close, "bathroom")[0][1]
        in_office = dict(naming.combine(seen, close, "office"))["toilet"]
        self.assertGreater(in_bathroom, 0.6)
        self.assertLess(in_office, naming.UNSURE)


class OddsTests(unittest.TestCase):
    def test_half_sure_is_one_to_one(self):
        self.assertEqual(naming.odds(0.5), 1.0)

    def test_never_infinite(self):
        self.assertAlmostEqual(naming.odds(1.0), 19.0)

    def test_sure_detector_outweighs_a_poor_close_up(self):
        name, share = naming.combine({"bicycle": 0.84}, fits(bicycle=0.05))[0]
        self.assertTrue(naming.believed(name, share, None))


class BelieveTests(unittest.TestCase):
    def test_known_name_is_kept_longer(self):
        self.assertFalse(naming.believed("cup", 0.5, None))
        self.assertTrue(naming.believed("cup", 0.5, "cup"))

    def test_other_name_has_to_earn_it(self):
        self.assertFalse(naming.believed("can", 0.5, "cup"))


class ExpectedTests(unittest.TestCase):
    def test_unknown_room_rules_nothing_out(self):
        self.assertEqual(naming.expected("toilet", None), 1.0)

    def test_cup_belongs_anywhere(self):
        self.assertEqual(naming.expected("cup", "garage"), 1.0)

    def test_stove_belongs_in_the_kitchen(self):
        self.assertEqual(naming.expected("stove", "kitchen"), 1.0)
        self.assertLess(naming.expected("stove", "bedroom"), 1.0)

    def test_all_listed_things_are_in_the_vocabulary(self):
        self.assertLessEqual(set(naming.BELONGS), set(vocabulary.PROMPTS.values()))


class AverageTests(unittest.TestCase):
    def test_first_comparison_counts_fully(self):
        self.assertEqual(naming.average({}, {"cup": 0.6}, 1), {"cup": 0.6})

    def test_second_comparison_counts_half(self):
        self.assertAlmostEqual(naming.average({"cup": 0.6}, {"cup": 0.2}, 2)["cup"], 0.4)

    def test_old_comparisons_fade(self):
        fit = {"cup": 1.0}
        for n in range(2, 40):
            fit = naming.average(fit, {"cup": 0.0}, n)
        self.assertLess(fit["cup"], 0.05)


class CloseUpTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((360, 640, 3), np.uint8)
        self.frame[100:220, 100:160] = 255

    def test_is_square(self):
        self.assertEqual(naming.close_up(self.frame, BOX, 0.1).shape, (224, 224, 3))

    def test_does_not_stretch(self):
        white = naming.close_up(self.frame, BOX, 0.1)[:, :, 0] > 127
        self.assertAlmostEqual(white.any(axis=0).sum() / white.any(axis=1).sum(), 0.5, delta=0.03)

    def test_edge_of_the_picture(self):
        self.assertEqual(naming.close_up(self.frame, (0, 0, 40, 200), 0.4).shape, (224, 224, 3))

    def test_too_small(self):
        self.assertIsNone(naming.close_up(self.frame, (10, 10, 18, 60), 0.1))


class FakeClip:
    """Finds that every picture fits the first description."""

    def embed_text(self, prompts):
        self.prompts = prompts
        return np.eye(len(prompts))

    def score(self, image, text):
        return np.array([0.6, 0.3] + [0.1 / (len(text) - 2)] * (len(text) - 2))


class SecondOpinionTests(unittest.TestCase):
    def setUp(self):
        self.clip = FakeClip()
        prompts = {"person": "person", "beer can": "can", "soda can": "can", "cup": "cup", "mug": "cup"}
        self.opinion = naming.SecondOpinion(self.clip, prompts)
        self.frame = np.zeros((360, 640, 3), np.uint8)

    def test_wordings_of_one_name_are_added_up(self):
        fit = self.opinion.compare(self.frame, BOX)
        self.assertAlmostEqual(fit["can"], 0.9)
        self.assertAlmostEqual(fit["cup"], 0.1)

    def test_people_are_left_out(self):
        self.assertNotIn("a photo of a person", self.clip.prompts)

    def test_too_small_gives_nothing(self):
        self.assertIsNone(self.opinion.compare(self.frame, (0, 0, 5, 5)))


class NextToCheckTests(unittest.TestCase):
    def item(self, number, **known):
        return memory.Item(number, BOX, 0.0, 10.0, 0.5, votes={"cup": 0.5}, **{"hits": 3, **known})

    def test_least_compared_goes_first(self):
        a, b = self.item(1, looks=2, looked=1.0), self.item(2)
        self.assertIs(naming.next_to_check([a, b], 10.0), b)

    def test_settled_name_waits(self):
        self.assertIsNone(naming.next_to_check([self.item(1, looks=4, looked=5.0)], 10.0))

    def test_settled_name_is_compared_again_later(self):
        it = self.item(1, looks=4, looked=10.0 - naming.LOOK_AGAIN)
        self.assertIs(naming.next_to_check([it], 10.0), it)

    def test_waits_while_somebody_is_in_front(self):
        self.assertIsNone(naming.next_to_check([self.item(1)], 10.0, [(90, 90, 170, 230)]))

    def test_thing_beside_somebody_does_not_wait(self):
        it = self.item(1)
        self.assertIs(naming.next_to_check([it], 10.0, [(150, 90, 400, 300)]), it)

    def test_covered_share(self):
        self.assertAlmostEqual(naming.covered((0, 0, 10, 10), (5, 0, 20, 20)), 0.5)
        self.assertEqual(naming.covered((0, 0, 10, 10), (20, 0, 30, 10)), 0.0)

    def test_single_glimpse_is_not_compared(self):
        self.assertIsNone(naming.next_to_check([self.item(1, hits=1)], 10.0))

    def test_needs_a_fresh_box(self):
        self.assertIsNone(naming.next_to_check([self.item(1)], 12.0))


class CheckedMemoryTests(unittest.TestCase):
    def setUp(self):
        self.m = memory.ObjectMemory(checked=True)

    def see(self, label, fit, times=4, start=0, conf=0.5):
        names = []
        for i in range(start, start + times):
            names += self.m.update([Detection(label, conf, BOX)], float(i))[0]
            self.m.check(self.m.items[0], fit, float(i))
        return names

    def test_confirmed_thing_is_announced(self):
        self.assertEqual(self.see("can", fits(can=0.7)), ["can"])
        self.assertEqual(self.m.unsure(3.0), [])

    def test_wrong_name_is_never_announced(self):
        self.assertEqual(self.see("bottle", fits(papers=0.7), 8, conf=0.4), [])
        self.assertEqual(self.m.visible(), [])

    def test_wrong_name_is_listed_as_not_sure(self):
        self.see("bottle", fits(papers=0.7), conf=0.4)
        self.assertEqual(len(self.m.unsure(3.0)), 1)

    def test_not_sure_is_not_kept_for_long(self):
        self.see("bottle", fits(papers=0.7), conf=0.4)
        self.assertEqual(self.m.unsure(3.0 + memory.UNSURE_SECONDS + 1), [])

    def test_name_is_withdrawn_when_it_turns_out_wrong(self):
        self.see("cup", fits(cup=0.5))
        self.assertEqual([o.label for o in self.m.visible()], ["cup"])
        self.see("cup", fits(can=0.9), 30, start=4, conf=0.3)
        self.assertEqual(self.m.visible(), [])

    def test_covered_thing_is_named_when_the_detector_is_sure(self):
        names = [n for i in range(10)
                 for n in self.m.update([Detection("whiteboard", 0.6, BOX)], float(i))[0]]
        self.assertEqual(names, ["whiteboard"])

    def test_covered_thing_is_not_named_on_a_guess(self):
        for i in range(12):
            self.assertEqual(self.m.update([Detection("mouse", 0.4, BOX)], float(i))[0], [])

    def test_nothing_is_said_before_the_comparison(self):
        for i in range(6):
            appeared, _ = self.m.update([Detection("can", 0.9, BOX)], float(i))
            self.assertEqual(appeared, [])

    def test_small_thing_keeps_the_detectors_name(self):
        self.assertEqual(self.see("switch", None), ["switch"])

    def test_without_a_second_model_nothing_changes(self):
        m = memory.ObjectMemory()
        names = [n for i in range(4) for n in m.update([Detection("cup", 0.4, BOX)], float(i))[0]]
        self.assertEqual(names, ["cup"])


class OtherNamesTests(unittest.TestCase):
    def test_other_name_of_one_box_is_remembered(self):
        kept = drop_duplicates([Detection("cup", 0.4, BOX), Detection("can", 0.5, (102, 101, 161, 221))])
        self.assertEqual([(d.label, d.also) for d in kept], [("can", {"cup": 0.4})])

    def test_same_name_twice_is_one_thing(self):
        kept = drop_duplicates([Detection("cup", 0.4, BOX), Detection("cup", 0.5, BOX)])
        self.assertEqual(kept[0].also, {})

    def test_other_names_count_in_the_vote(self):
        m = memory.ObjectMemory()
        m.update([Detection("can", 0.5, BOX, also={"cup": 0.4})], 0.0)
        self.assertEqual(m.items[0].seen(), {"can": 0.5, "cup": 0.4})

    def test_seen_is_an_average(self):
        m = memory.ObjectMemory()
        for i in range(20):
            m.update([Detection("can", 0.5, BOX)], float(i))
        self.assertAlmostEqual(m.items[0].seen()["can"], 0.5)


class VocabularyTests(unittest.TestCase):
    def test_can_and_bicycle_have_their_own_names(self):
        self.assertEqual(vocabulary.PROMPTS["beer can"], "can")
        self.assertEqual(vocabulary.PROMPTS["bicycle"], "bicycle")

    def test_rubber_duck_is_gone(self):
        self.assertNotIn("rubber duck", vocabulary.PROMPTS.values())


if __name__ == "__main__":
    unittest.main()
