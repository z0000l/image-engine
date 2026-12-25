import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine import bust

SIZE = (400, 500)
GROUND, SKIN, CLOTH, BUST, ARM, GUN = (128, 128, 128), (240, 200, 180), (40, 60, 160), (230, 230, 240), (90, 30, 30), (20, 20, 20)
# A person seen half from the side: the face 121 wide, the neck's middle at column 200, the bust reaching out to the
# right of the body as far as column 330, widest in row 260.
FACE, NECK, BODY, CHEST = (140, 20, 260, 120), (190, 120, 210, 150), (140, 150, 260, 460), (200, 200, 330, 320)
ROW = 260


def boxed(box):
    mask = np.zeros(SIZE[::-1], bool)
    mask[box[1]:box[3] + 1, box[0]:box[2] + 1] = True
    return mask


def oval(box):
    mask = Image.new("L", SIZE, 0)
    ImageDraw.Draw(mask).ellipse(box, fill=255)
    return np.asarray(mask) > 0


def scene(chest=CHEST, weapon=None, sleeve=None, behind=False):
    """A picture and what the segmentation part finds in it, as `look`."""
    image = Image.new("RGB", SIZE, GROUND)
    draw = ImageDraw.Draw(image)
    draw.rectangle(FACE, fill=SKIN)
    draw.rectangle(NECK, fill=SKIN)
    draw.rectangle(BODY, fill=CLOTH)
    found = {"face": [(0.9, boxed(FACE))], "neck": [(0.6, boxed(NECK))], "chest": [(0.3, oval(chest))]}
    person = boxed(FACE) | boxed(NECK) | boxed(BODY) | oval(chest)
    if sleeve:
        draw.rectangle(sleeve, fill=ARM)
        found["sleeve"] = [(0.8, boxed(sleeve))]
        person |= boxed(sleeve)
    if weapon and behind:
        draw.rectangle(weapon, fill=GUN)
        found["weapon"] = [(0.9, boxed(weapon) & ~oval(chest))]
    draw.ellipse(chest, fill=BUST)
    for column in range(chest[0] + 10, chest[2], 20):  # something drawn on the bust
        draw.line((column, chest[1] + 30, column, chest[3] - 30), fill=CLOTH, width=4)
    if weapon and not behind:
        draw.rectangle(weapon, fill=GUN)
        found["weapon"] = [(0.9, boxed(weapon))]
    found["person"] = [(0.9, person)]
    return image, lambda phrase, threshold: [item for item in found.get(phrase, []) if item[0] >= threshold]


def smaller(image, look, level):
    return bust.smaller(image, bust.find(look), level)


def edge(image, row=ROW, colour=BUST):
    """The rightmost column of `row` that shows the bust."""
    pixels = np.asarray(image)[row].astype(int)
    return int(np.flatnonzero(np.abs(pixels - colour).sum(axis=1) < 40)[-1])


class BustTest(unittest.TestCase):
    def test_each_level_moves_the_outline_further_in_and_keeps_what_is_drawn_on_the_bust(self):
        image, look = scene()
        parts = bust.find(look)
        self.assertAlmostEqual(parts.axis, 200.5, delta=3)
        self.assertEqual(parts.unit, 121)
        before, edges = edge(image), []
        for level in (1, 2, 3):
            result = smaller(image, look, level)
            share = bust.PULL[level]
            # Narrowed about the body's line as one piece: every place 1 / (1 + share) as far from it as it was.
            self.assertAlmostEqual(edge(result.image), parts.axis + (before - parts.axis) / (1 + share), delta=2.5)
            self.assertAlmostEqual(result.moved, before - edge(result.image), delta=2.5)
            edges.append(edge(result.image))
            stripes = np.flatnonzero(np.asarray(result.image)[ROW, 203:edge(result.image), 0] < 135)
            self.assertEqual(len(np.flatnonzero(np.diff(stripes) > 1)) + 1, 6, "the six stripes are six still")
        self.assertTrue(before > edges[0] > edges[1] > edges[2], edges)

    def test_what_does_not_move_is_returned_as_it_came(self):
        image, look = scene()
        result = smaller(image, look, 3)
        left, top, right, bottom = result.box
        before, after = np.asarray(image), np.asarray(result.image)
        outside = np.ones(before.shape[:2], bool)
        outside[top:bottom, left:right] = False
        self.assertTrue((before[outside] == after[outside]).all())
        self.assertTrue((before != after).any())
        # Nothing on the other side of the body's line, nothing far behind the person and no face.
        self.assertGreaterEqual(left, 195)
        self.assertLess(right, 330 + 3 * bust.BEHIND * 121)
        self.assertGreater(top, FACE[3])
        self.assertTrue((after[150:460, 140:195] == CLOTH).all())

    def test_no_pale_or_dark_line_is_left_along_a_hard_edge(self):
        image, look = scene()
        after = np.asarray(smaller(image, look, 3).image).astype(int)
        ground = after[ROW, edge(Image.fromarray(after.astype(np.uint8))) + 4:399]
        self.assertTrue((ground == GROUND).all(), "the ground beside the bust's new outline is the ground's colour")
        for channel in range(3):  # no value the picture did not have
            self.assertLessEqual(after[..., channel].max(), 240)
            self.assertGreaterEqual(after[..., channel].min(), 20)

    def test_nothing_is_folded_or_drawn_out_thin(self):
        image, look = scene()
        parts = bust.find(look)
        for level in (1, 2, 3):
            _, shift = bust.narrowed(np.asarray(image), parts, level)
            self.assertGreaterEqual(bust.squeeze(shift), bust.SQUEEZE)

    def test_what_is_held_stays_and_the_bust_moves_less_next_to_it(self):
        weapon = (150, 300, 390, 318)  # across the lower bust, in front of it
        image, look = scene(weapon=weapon)
        result = smaller(image, look, 3)
        before, after = np.asarray(image), np.asarray(result.image)
        rows, columns = slice(weapon[1], weapon[3] + 1), slice(weapon[0], weapon[2] + 1)
        self.assertTrue((before[rows, columns] == after[rows, columns]).all())
        self.assertLess(edge(result.image, 240), edge(image, 240) - 5)
        self.assertLess(edge(image, 290) - edge(result.image, 290), edge(image, 240) - edge(result.image, 240))

    def test_a_bust_whose_outline_lies_against_what_is_held_is_left_as_it_is(self):
        image, look = scene(weapon=(262, 150, 360, 400), behind=True)  # all along the bust's far side
        result = smaller(image, look, 3)
        self.assertEqual((result.moved, result.box), (0.0, (0, 0, 0, 0)))
        self.assertEqual(result.image.tobytes(), image.tobytes())

    def test_an_arm_found_over_the_bust_is_no_part_of_it_and_keeps_its_outer_edge(self):
        chest, sleeve = (70, 200, 330, 320), (70, 150, 130, 420)  # the chest is found over the arm at the left too
        image, look = scene(chest=chest, sleeve=sleeve)
        parts = bust.find(look)
        self.assertAlmostEqual(bust._columns(parts.bust)[0], 131, delta=4)
        result = smaller(image, look, 3)
        before, after = np.asarray(image), np.asarray(result.image)
        self.assertTrue((before[:, :76] == after[:, :76]).all(), "the arm's outer edge")
        self.assertGreater(result.moved, 10)
        # Without the arm found, the bust reaches over it and takes its edge along.
        whole = smaller(image, lambda phrase, threshold: [] if phrase == "sleeve" else look(phrase, threshold), 3)
        self.assertFalse((before[:, :76] == np.asarray(whole.image)[:, :76]).all())

    def test_no_face_no_chest_or_a_chest_on_nobody_is_not_found(self):
        image, look = scene()
        for missing in ("face", "chest"):
            self.assertIsNone(smaller(image, lambda phrase, threshold: [] if phrase == missing else look(phrase, threshold), 2))
        elsewhere = oval((300, 380, 390, 470))  # a box on the ground beside the person

        def box(phrase, threshold):
            return [(0.4, elsewhere)] if phrase == "chest" else look(phrase, threshold)

        self.assertIsNone(smaller(image, box, 2))

    def test_chest_and_breasts_of_the_same_place_are_taken_together_and_the_surer_alone_otherwise(self):
        image, look = scene()
        short = oval((200, 200, 300, 320))  # stops short of the outline

        def both(phrase, threshold):
            if phrase == "chest":
                return [(0.5, short)]
            if phrase == "breasts":
                return [(0.2, oval(CHEST))]
            return look(phrase, threshold)

        self.assertAlmostEqual(bust._columns(bust.find(both).bust)[1], 331, delta=4)

        def apart(phrase, threshold):
            if phrase == "breasts":
                return [(0.2, oval((150, 380, 250, 450)))]
            return both(phrase, threshold)

        self.assertAlmostEqual(bust._columns(bust.find(apart).bust)[1], 301, delta=4)


if __name__ == "__main__":
    unittest.main()
