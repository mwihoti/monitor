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

    def test_page_loads_and_starts_it(self):
        self.assertIn('<script src="/hd.js">', PAGE)
        self.assertIn("HD.start()", PAGE)

    def test_it_says_where_the_picture_comes_from(self):
        self.assertIn("Enlarged from the camera's 1280 × 720", SCRIPT)

    def test_shaders_use_what_they_are_given(self):
        for name in ("STEADY", "CLEAN", "EDGES", "ENLARGE"):
            shader = re.search(rf"const {name}=`(.*?)`;", SCRIPT, re.S).group(1)
            given = re.search(rf"program\((?:PASS|SHOW),{name},\[(.*?)\]", SCRIPT).group(1)
            wanted = re.findall(r"uniform \w+ ([\w,]+);", shader)
            self.assertEqual({n for group in wanted for n in group.split(",")}, set(re.findall(r"\w+", given)))

    def test_every_script_is_served(self):
        import dashboard

        for script in re.findall(r'<script src="(/\w+\.js)">', PAGE):
            self.assertIn(script, dashboard.PAGES)
            self.assertTrue((STATIC / dashboard.PAGES[script][0]).exists())


if __name__ == "__main__":
    unittest.main()
