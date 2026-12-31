"""Tests for the improved picture on the page."""
import pathlib
import re
import unittest

STATIC = pathlib.Path(__file__).resolve().parent.parent / "static"
PAGE, SCRIPT = ((STATIC / name).read_text(encoding="utf-8") for name in ("index.html", "hd.js"))


class ImprovedPictureTests(unittest.TestCase):
    def test_page_has_what_the_script_needs(self):
        for name in set(re.findall(r"\$\('([a-z]+)'\)", SCRIPT)):
            self.assertIn(f'id="{name}"', PAGE)

    def test_sizes(self):
        for size in ("[1920,1080]", "[2560,1440]", "[3840,2160]"):
            self.assertIn(size, SCRIPT)

