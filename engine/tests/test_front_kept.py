import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.paste_back import front_back, front_pieces  # noqa: E402
import worker  # noqa: E402


def mask(size, draw):
    image = Image.new("L", size, 0)
    draw(ImageDraw.Draw(image))
    return image


class FrontPiecesTest(unittest.TestCase):
    size = (400, 600)

    def test_a_rail_across_the_skirt_is_a_candidate(self):
        # the original's person, cut by a rail from y 300 to 320; the edit drew her whole over it
        was = mask(self.size, lambda d: (d.rectangle((150, 50, 250, 299), 255), d.rectangle((150, 321, 250, 580), 255)))
        now = mask(self.size, lambda d: d.rectangle((150, 50, 250, 580), 255))
        on = np.asarray(front_pieces(was, now)) > 127
        self.assertTrue(on[310, 200])
        self.assertFalse(on[100, 200])

    def test_a_longer_dress_is_none(self):
        was = mask(self.size, lambda d: d.rectangle((150, 50, 250, 400), 255))
        now = mask(self.size, lambda d: d.rectangle((140, 50, 260, 560), 255))
        self.assertIsNone(front_pieces(was, now).getbbox())

    def test_a_wider_sleeve_at_the_edge_is_none(self):
        was = mask(self.size, lambda d: d.rectangle((150, 50, 250, 580), 255))
        now = mask(self.size, lambda d: d.rectangle((150, 50, 280, 580), 255))
        self.assertIsNone(front_pieces(was, now).getbbox())


class FrontBackTest(unittest.TestCase):
    def test_only_the_named_thing_goes_back(self):
        size = (400, 600)
        original = Image.new("RGB", size, (90, 80, 70))
        pasted = Image.new("RGB", size, (250, 250, 250))
        pieces = mask(size, lambda d: d.rectangle((150, 300, 250, 320), 255))
        self.assertEqual(front_back(original, pasted, pieces, Image.new("L", size, 0)).getpixel((200, 310)),
                         (250, 250, 250))
        rail = mask(size, lambda d: d.rectangle((0, 300, 399, 320), 255))
        out = front_back(original, pasted, pieces, rail)
        self.assertEqual(out.getpixel((200, 310)), (90, 80, 70))
        self.assertEqual(out.getpixel((200, 200)), (250, 250, 250))


class FrontNamesTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(worker.front_names("Wooden railing, the fence post."), ["wooden railing", "fence post"])
        self.assertEqual(worker.front_names("None"), [])
        self.assertEqual(worker.front_names("the woman's sleeve, railing"), ["railing"])



class FrontKeptTest(unittest.TestCase):
    size = (200, 300)

    def worker(self, rail_named):
        size = self.size
        rail = mask(size, lambda d: d.rectangle((0, 150, 199, 159), 255))

        class Segmenter:
            def mask(self, image, phrase):
                return rail if phrase == "railing" else Image.new("L", size, 0)

        w = worker.Worker(None, lambda *a, **k: None)
        w.segmenter = Segmenter()
        was = mask(size, lambda d: (d.rectangle((70, 20, 130, 149), 255), d.rectangle((70, 160, 130, 290), 255)))
        now = mask(size, lambda d: d.rectangle((70, 20, 130, 290), 255))
        w.seen_people = (was, now)
        self.asked = []

        def ask(path, question):
            self.asked.append(question)
            return "railing" if rail_named else "none"

        return w, ask

    def pictures(self):
        original = Image.new("RGB", self.size, (90, 80, 70))
        drawn = Image.new("RGB", self.size, (250, 250, 250))
        return original, drawn

    def test_the_named_rail_stays_in_front(self):
        w, ask = self.worker(True)
        original, drawn = self.pictures()
        out = w.front_kept(original, drawn, drawn.copy(), ask=ask)
        self.assertEqual(len(self.asked), 1)
        self.assertEqual(out.getpixel((100, 155)), (90, 80, 70))
        self.assertEqual(out.getpixel((100, 100)), (250, 250, 250))

    def test_nothing_named_keeps_the_edit(self):
        w, ask = self.worker(False)
        original, drawn = self.pictures()
        out = w.front_kept(original, drawn, drawn.copy(), ask=ask)
        self.assertEqual(out.getpixel((100, 155)), (250, 250, 250))

    def test_no_band_asks_nothing(self):
        w, ask = self.worker(True)
        w.seen_people = (mask(self.size, lambda d: d.rectangle((70, 20, 130, 290), 255)),) * 2
        original, drawn = self.pictures()
        w.front_kept(original, drawn, drawn.copy(), ask=ask)
        self.assertEqual(self.asked, [])


if __name__ == "__main__":
    unittest.main()
