import unittest

import cv2
import numpy as np
from PIL import Image

from aigc_engine import grown_root
from aigc_engine.pose_change import figure_share

GROUND, SKIN, COAT, TAIL = (0, 180, 60), (250, 232, 224), (60, 60, 90), (120, 30, 30)


class GrownRootTests(unittest.TestCase):
    """A tail that comes out from under a coat: in the base, without the coat, it ends in the air."""
    shape = (1000, 750)

    def setUp(self):
        self.body = self.box(330, 420, 100, 900)
        coat = self.box(280, 490, 250, 700)
        tail = np.zeros(self.shape, np.uint8)
        cv2.line(tail, (400, 600), (700, 600), 1, 50)
        self.tail = (tail > 0) & ~coat & ~self.body
        self.still = self.picture((self.body, SKIN), (coat, COAT), (self.tail, TAIL))
        self.drawn = self.picture((self.body, SKIN))
        self.nothing = np.zeros(self.shape, bool)

    def box(self, left, right, top, bottom):
        mask = np.zeros(self.shape, bool)
        mask[top:bottom, left:right] = True
        return mask

    def picture(self, *parts):
        px = np.full((*self.shape, 3), GROUND, np.uint8)
        for mask, colour in parts:
            px[mask] = colour
        return Image.fromarray(px)

    def test_the_tail_is_put_back_and_its_root_laid_up_to_the_body(self):
        root = grown_root.plan(self.still, self.drawn, self.tail, self.nothing, self.nothing)
        px = np.asarray(root.picture)
        self.assertEqual(tuple(px[600, 650]), TAIL)
        self.assertLess(np.abs(px[600, 470].astype(int) - TAIL).max(), 12)  # where the coat was
        self.assertAlmostEqual(root.weights[600, 470], grown_root.HELD, 5)
        self.assertEqual(root.weights[600, 370], 0)   # the body
        self.assertEqual(root.weights[600, 690], 0)   # the tail's end
        self.assertEqual(root.weights[200, 600], 0)   # the ground
        self.assertLessEqual(root.weights.max(), np.float32(grown_root.HELD))

    def test_a_tail_that_reaches_the_body_needs_no_root(self):
        whole = self.box(420, 700, 575, 625)
        root = grown_root.plan(self.picture((self.body, SKIN), (whole, TAIL)), self.drawn, whole, self.nothing, self.nothing)
        self.assertIsNone(root.weights)
        self.assertEqual(tuple(np.asarray(root.picture)[600, 500]), TAIL)

    def test_the_last_drawing_gets_all_it_lacks_and_is_drawn_over_there(self):
        end = self.tail.copy()
        end[:, :620] = False                              # the drawing has the end of the tail alone
        drawn = self.picture((self.body, SKIN), (end, TAIL))
        thin = self.tail & ~end
        first, last = (grown_root.plan(self.still, drawn, self.tail, end, self.nothing, last=last) for last in (False, True))
        self.assertEqual(first.weights[600, 560], 0)
        self.assertAlmostEqual(last.weights[600, 560], grown_root.HELD, 5)
        self.assertGreater(last.weights[600 - 28, 560], 0)     # its edge too, and none of the ground further off
        self.assertEqual((last.weights[600 - 60, 560], last.weights[600, 370], last.weights[600, 720]), (0, 0, 0))
        self.assertTrue(np.abs(np.asarray(last.picture).astype(int)[thin & (np.indices(self.shape)[1] < 600)] - TAIL).max(-1).mean() < 40)
        # A tail that is whole and joined to her is none of its business.
        whole = self.picture((self.body, SKIN), (self.box(420, 700, 575, 625), TAIL))
        self.assertIsNone(grown_root.plan(whole, whole, self.box(420, 700, 575, 625), self.box(420, 700, 575, 625), self.nothing, last=True).weights)

    def bow(self, high, low, thick=50):
        """A tail whose two ends, at these heights, are joined far from the body."""
        tail = np.zeros(self.shape, np.uint8)
        cv2.polylines(tail, [np.int32([(400, high), (680, high), (680, low), (400, low)])], False, 1, thick)
        return tail > 0

    def last(self, tail, coat, body=None, **more):
        """The last drawing over one that has all of the `tail` that shows beside the `coat` in the original."""
        body = self.body if body is None else body
        shown = tail & ~coat & ~body
        return grown_root.plan(self.picture((body, SKIN), (coat, COAT), (shown, TAIL)), self.picture((body, SKIN), (shown, TAIL)),
                               shown, shown, self.nothing, last=True, **more)

    def test_the_last_drawing_joins_a_limb_in_the_one_place_nearest_to_the_body(self):
        def laid(root, *places):
            return [bool(np.abs(np.asarray(root.picture)[place].astype(int) - TAIL).max() < 12) for place in places]

        root = self.last(self.bow(600, 670), self.box(280, 460, 250, 640) | self.box(280, 505, 640, 700))
        self.assertEqual(laid(root, (600, 440), (670, 480)), [True, False])
        self.assertAlmostEqual(root.weights[600, 440], grown_root.HELD, 5)
        # Her hair hangs beside the upper end: it is no place for a root, though it is nearer than the body.
        hair = self.box(420, 510, 100, 500)
        coat = self.box(280, 520, 250, 600) | self.box(280, 480, 600, 700)
        for more, ends in ((dict(hair=hair), [True, False]), (dict(), [False, True])):
            self.assertEqual(laid(self.last(self.bow(400, 660), coat, self.body | hair, **more), (660, 440), (400, 515)), ends)

    def test_the_last_drawing_closes_a_gap_with_no_room_for_a_root(self):
        root = self.last(self.box(400, 700, 575, 625), self.box(280, 426, 250, 700))
        self.assertAlmostEqual(root.weights[600, 423], grown_root.HELD, 5)
        self.assertLess(np.abs(np.asarray(root.picture)[600, 423].astype(int) - TAIL).max(), 12)

    def test_the_last_root_goes_behind_her_and_has_an_outline_against_the_ground(self):
        # What hid the limb had folds: they left it an edge with a hollow, and a speck beside it.
        tail, coat = self.box(400, 700, 560, 640), self.box(280, 440, 250, 700) | self.box(440, 456, 590, 612)
        shown = tail & ~coat & ~self.body
        speck = self.box(446, 450, 645, 649)
        still = self.picture((self.body, SKIN), (coat, COAT), (shown, TAIL))
        drawn = self.picture((self.body, SKIN), (shown, TAIL), (speck, (0, 0, 0)))
        px = np.asarray(grown_root.plan(still, drawn, shown, shown, self.nothing, last=True).picture).astype(np.float32)
        self.assertGreater(figure_share(px, np.float32(GROUND))[600, 400:480].min(), 0.95)
        self.assertLess(px[596:606, 424:470].std(axis=(0, 1)).max(), 12)     # neither a hollow nor a line where they meet
        rim, inside = (px[rows, 442:446].sum(-1).min() for rows in (slice(556, 566), slice(590, 610)))
        self.assertLess(rim, 0.75 * inside)
        self.assertLess(np.abs(px[speck] - GROUND).max(), 2)
        self.assertLess(np.abs(px[600, 330:416] - SKIN).max(), 2)

    def test_the_last_root_begins_in_the_colours_from_inside_the_limb(self):
        rim = self.tail & ~(cv2.erode(np.uint8(self.tail), np.ones((9, 9))) > 0)
        px = [np.asarray(picture).copy() for picture in (self.still, self.picture((self.body, SKIN), (self.tail, TAIL)))]
        for each in px:
            each[rim] = (60, 105, 45)      # half of it is the ground's
        root = grown_root.plan(*(Image.fromarray(each) for each in px), self.tail, self.tail, self.nothing, last=True)
        self.assertAlmostEqual(root.weights[600, 455], grown_root.HELD, 5)
        self.assertLess(np.abs(np.asarray(root.picture)[600, 455].astype(int) - TAIL).max(), 12)

    def test_a_tail_its_name_does_not_find_is_looked_for_by_its_shape(self):
        asked = []

        def find(picture, phrases):
            asked.append(tuple(phrases))
            return {phrase: self.tail if phrase in there else self.nothing for phrase in phrases}

        for there, more in ((("tail",), []), (("long thin tail",), [("long thin tail",)]), ((), [("long thin tail",)])):
            asked.clear()
            found = grown_root.found_on(self.still, ["wings", "tail"], find)
            self.assertEqual((list(found), asked), (["wings", "tail"], [("wings", "tail"), *more]))
            self.assertEqual((found["wings"].any(), found["tail"].any()), (False, bool(there)))

    def test_what_is_held_is_no_wing_and_its_end_is_looked_for_close(self):
        asked, strip, person = [], self.box(440, 470, 720, 880), self.body | self.box(420, 480, 100, 900)
        picture = self.picture((self.body, SKIN), (self.tail | strip, TAIL))
        left, top, right, bottom = grown_root.close_box(person, self.tail)

        def find(part, phrase):
            asked.append((part.size, phrase))
            return strip[top:bottom, left:right]

        held = self.box(650, 700, 560, 640)
        grown, thin = grown_root.grown_in(picture, person, dict(tail=self.tail), held, find)
        self.assertEqual((grown[600, 670], grown[600, 600], thin, asked), (False, True, None, []))   # only a wing has such ends
        grown, thin = grown_root.grown_in(picture, person, dict(wings=self.tail), held, find)
        self.assertEqual(asked, [((right - left, bottom - top), grown_root.CLOSE)])
        self.assertEqual((grown[600, 670], grown[600, 600], grown[800, 455], thin[800, 455], thin[600, 600]), (False, True, True, True, False))

    def test_the_edge_of_a_limb_that_a_change_took_along_is_told(self):
        beside, end = self.box(560, 600, 480, 574), self.box(690, 760, 570, 590)
        still = self.picture((self.body, SKIN), (beside, COAT), (self.tail, TAIL))
        changed = np.asarray(still).copy()
        changed[end | self.box(560, 600, 480, 530)] = GROUND        # the tip of the tail, and some of what was held before it
        found = ~cv2.dilate(np.uint8(~self.tail), np.ones((5, 5), np.uint8)).astype(bool)    # never up to the edge
        gone = grown_root.lost(still, Image.fromarray(changed), found)
        self.assertTrue(gone[self.tail & end].all())
        self.assertFalse(gone[~(self.tail & end)].any())
        self.assertFalse(grown_root.lost(still, still, found).any())

    def test_nothing_found_is_nothing_to_put_back(self):
        self.assertIsNone(grown_root.plan(self.still, self.drawn, self.nothing, self.nothing, self.nothing))

    def test_a_thin_piece_counts_only_in_the_wings_own_colour(self):
        strip, other = self.box(340, 360, 700, 880), self.box(380, 400, 700, 880)
        still = self.picture((self.body, SKIN), (self.tail, TAIL), (strip, TAIL), (other, COAT))
        grown, thin = grown_root.thin_pieces(still, self.tail, strip | other, self.nothing)
        self.assertTrue(thin[800, 350] and grown[800, 350] and grown[600, 650])
        self.assertFalse(thin[800, 390])

    def test_the_close_look_is_at_the_lower_half_of_the_body(self):
        left, top, right, bottom = grown_root.close_box(self.body | self.tail, self.tail)
        self.assertTrue(330 <= left <= 340 and 410 <= right <= 420 and 490 <= top <= 510 and 890 <= bottom <= 900)

    def test_the_prompt_names_the_parts(self):
        self.assertIn("the person's wings and tail", grown_root.prompt(("wings", "tail")))


if __name__ == "__main__":
    unittest.main()
