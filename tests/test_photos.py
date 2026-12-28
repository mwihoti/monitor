"""Tests for the photos of activities."""
import os
import pathlib
import sys
import tempfile
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import photos  # noqa: E402
import retention  # noqa: E402
import storage  # noqa: E402

PICTURE = np.zeros((72, 128, 3), np.uint8)
NOON = time.mktime((2026, 5, 4, 12, 0, 0, 0, 0, -1))
WORK = "washing or tidying up at the sink"


class PhotoTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name)
        self.store = storage.Storage(self.root)
        self.photos = photos.ActivityPhotos(self.store)

    def test_name_tells_what_it_shows(self):
        name = photos.file_name(NOON, 2, WORK)
        self.assertEqual(name, "activity_20260504_120000_p2_washing-or-tidying-up-at-the-sink.jpg")
        self.assertEqual(photos.describe(name), {"name": name, "t": NOON, "person": 2, "activity": WORK})
        self.assertIsNone(photos.describe("../.env"))

    def test_when_a_photo_is_due(self):
        due = photos.ActivityPhotos.due
        self.assertTrue(due(WORK, NOON, None))
        self.assertFalse(due(WORK, NOON + 30, (WORK, NOON)))
        self.assertTrue(due(WORK, NOON + 60, (WORK, NOON)))
        self.assertFalse(due("standing", NOON + 2, (WORK, NOON)))
        self.assertTrue(due("standing", NOON + 6, (WORK, NOON)))

    def test_saved_and_found_again_after_a_restart(self):
        name = self.photos.save(PICTURE, NOON, 1, WORK)
        self.assertTrue((self.root / photos.FOLDER / name).exists())
        again = photos.ActivityPhotos(self.store)
        self.assertEqual([p["name"] for p in again.newest()], [name])

    def test_newest_first(self):
        names = [self.photos.save(PICTURE, NOON + i, 1, WORK) for i in range(3)]
        self.assertEqual([p["name"] for p in self.photos.newest()], names[::-1])

    def test_only_own_photos_are_handed_out(self):
        (self.root / "secret.txt").write_text("x")
        self.photos.save(PICTURE, NOON, 1, WORK)
        for name in ("../secret.txt", "secret.txt", "", "/etc/passwd"):
            self.assertIsNone(self.photos.find(name))

    def test_old_photos_are_deleted_and_other_files_kept(self):
        path = self.photos.find(self.photos.save(PICTURE, NOON, 1, WORK))
        other = path.with_name("holiday.jpg")
        other.write_bytes(b"x")
        for p in (path, other):
            os.utime(p, (NOON, NOON))
        retention.prune(path.parent, 7, NOON + 8 * 86400, photos.GLOB)
        self.assertFalse(path.exists())
        self.assertTrue(other.exists())


if __name__ == "__main__":
    unittest.main()
