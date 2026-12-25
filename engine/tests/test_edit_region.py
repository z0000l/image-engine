import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine.edit_region import (below_brow, faces_kept, head_asked, head_held, head_question, in_place,
                                      people_region, person_at, thing_at, worn_on_head)


def picture(*boxes, size=(400, 300)):
    image = Image.new("L", size, 0)
    for box in boxes:
        image.paste(255, box)
    return image


def on(image):
    return np.asarray(image) > 127


class EditRegionTest(unittest.TestCase):
    def test_the_large_people_are_drawn_with_room_around_them_and_a_passer_by_is_kept(self):
        people = [picture((100, 60, 200, 300)), picture((320, 100, 350, 180)), picture((190, 100, 230, 160))]
        region, keep, core = people_region((400, 300), people)
        region, keep, core = on(region), on(keep), on(core)
        self.assertTrue(region[150, 150])
        self.assertTrue(core[150, 150] and not core[200, 212])  # the room around them is not what the edit is of
        self.assertTrue(region[200, 212])  # room for a wider dress
        self.assertFalse(region[200, 240])
        self.assertTrue(keep[140, 335])
        self.assertFalse(region[140, 335])
        # One standing behind: kept where they show, drawn where the one meant covers them.
        self.assertTrue(keep[130, 215])
        self.assertFalse(keep[130, 195])
        self.assertTrue(region[130, 195])
        self.assertFalse((region & keep).any())

    def test_a_person_the_user_picked_is_drawn_and_the_one_standing_against_them_is_kept_to_the_outline(self):
        people = [picture((60, 40, 200, 300)), picture((196, 40, 340, 300))]
        # The picked person as another way of finding people gives it: a few pixels off the first.
        region, keep, core = people_region((400, 300), people, picture((64, 40, 200, 300)))
        region, keep = on(region), on(keep)
        self.assertTrue(region[150, 120])
        self.assertTrue(region[150, 198])  # theirs, though the other one was found there too
        self.assertTrue(keep[150, 201])  # right at the picked one's side
        self.assertTrue(keep[150, 300])
        self.assertFalse(keep[150, 62])  # what the first finding has more of the picked one is not someone else
        self.assertTrue(region[150, 62])
        self.assertTrue(region[150, 51])  # the room on the free side

    def test_partial_given_inside_a_found_person_does_not_keep_them(self):
        person = picture((100, 40, 200, 240))
        given = picture((100, 40, 190, 140))  # 45% of the person, all inside them
        _, keep, _ = people_region((400, 300), [person], given)
        self.assertFalse(on(keep).any())

    def test_the_reply_about_the_head_is_read_and_one_that_cannot_be_read_asks_for_both(self):
        self.assertIn("\u4e0d\u8981\u62ff\u8d70\u53d1\u9970", head_question("\u6362\u6210\u767dT\u6064\uff0c\u4e0d\u8981\u62ff\u8d70\u53d1\u9970"))
        no, smile, hat = ('{"face": false, "hair": false, "whole": false}', '{"face": true, "hair": false, "whole": false}',
                          '{"whole": false, "hair": true, "face": false}')
        self.assertEqual(head_asked(no), (False, False))
        self.assertEqual(head_asked(f"\u597d\u7684\u3002\n```json\n{smile}\n```"), (True, False))
        self.assertEqual(head_asked(hat), (False, True))
        # the pose or the whole picture: the head goes with it
        self.assertEqual(head_asked('{"face": false, "hair": false, "whole": true}'), (True, True))
        for reply in ("", None, "\u4e0d\u9700\u8981", '{"face": false, "hair": false}', '{"face": "no", "hair": false, "whole": false}',
                      '{"face": false, "hair": 0, "whole": false}', "{face: false, hair: false, whole: false}",
                      f"\u53ea\u6539\u8863\u670d\u662f{no}\uff0c\u4f46\u8fd9\u91cc\u8981\u7b11\uff0c\u6240\u4ee5{smile}"):
            self.assertEqual(head_asked(reply), (True, True), reply)
        self.assertEqual(head_asked("{face, hair, whole} → " + hat), (False, True))
        self.assertEqual(head_asked(f"{no} {no}"), (False, False))

    def test_a_part_is_in_place_when_both_pictures_show_it_in_much_the_same_spot(self):
        was = np.zeros((100, 100), bool)
        was[20:60, 20:60] = True
        self.assertTrue(in_place(was, np.roll(was, 4, axis=1)))
        self.assertFalse(in_place(was, np.roll(was, 30, axis=1)))  # another pose
        smaller = np.zeros_like(was)
        smaller[30:50, 30:50] = True
        self.assertFalse(in_place(was, smaller))  # another framing
        self.assertFalse(in_place(was, np.zeros_like(was)))
        self.assertFalse(in_place(np.zeros_like(was), np.zeros_like(was)))

    def test_a_face_kept_while_the_hair_changes_is_kept_below_the_brow(self):
        kept = on(below_brow(picture((170, 40, 230, 100), (300, 100, 340, 150)), (400, 300)))
        self.assertFalse(kept[45, 200] or kept[105, 320])  # the foreheads
        self.assertTrue(kept[70, 200] and kept[99, 200] and kept[130, 320])

    def test_the_head_of_an_edit_of_the_whole_picture_is_held_person_by_person_where_it_still_is(self):
        size = (400, 300)
        left, right = picture((40, 20, 160, 300)), picture((240, 20, 360, 300))
        was = dict(face=picture((80, 50, 120, 100), (280, 50, 320, 100)), glasses=picture((82, 62, 118, 72)),
                   hair=picture((70, 30, 130, 50), (70, 50, 80, 200), (270, 30, 330, 50)),
                   clothes=picture((40, 120, 160, 300), (240, 120, 360, 300)),
                   worn=[picture((126, 22, 140, 44), (90, 150, 110, 170)), picture((60, 104, 140, 130))])
        # The edit: the left one as she stood, the right one sat down (her face lower).
        now = dict(face=picture((80, 50, 120, 100), (280, 150, 320, 200)), hair=picture((70, 30, 130, 50), (270, 130, 330, 150)),
                   clothes=picture((40, 120, 160, 300), (240, 200, 360, 300)))
        held = on(head_held(size, (True, True), [left, right], was, now))
        self.assertTrue(held[75, 100] and held[40, 100] and held[30, 132])  # her face, hair and the pin in it
        self.assertTrue(held[80, 75])  # the strand beside the face
        self.assertFalse(held[180, 75])  # the strand over the clothes
        self.assertFalse(held[160, 100])  # the bow on the dress
        self.assertFalse(held[115, 100])  # the hood down on the shoulders goes with the clothes
        self.assertFalse(held[75, 300] or held[40, 300])  # the one who moved
        # A new cap: its brim covers the forehead, the hair is its to draw; the face below stays.
        capped = dict(now, face=picture((80, 68, 120, 100), (280, 50, 320, 100)), hair=picture())
        held = on(head_held(size, (True, False), [left, right], was, capped))
        self.assertTrue(held[90, 100] and not held[55, 100] and not held[40, 100] and not held[30, 132])
        # The face is to change (sunglasses off): the hair is held by where the hair is, the face not at all.
        held = on(head_held(size, (False, True), [left, right], was, dict(now, face=picture())))
        self.assertTrue(held[40, 100] and held[30, 132] and not held[75, 100])
        self.assertFalse(held[40, 300])
        self.assertIsNone(head_held(size, (False, False), [left, right], was, now))
        self.assertIsNone(head_held(size, (True, True), [left, right], was, dict(now, face=picture(), hair=picture())))
        # Nobody found: the picture is taken as one.
        self.assertTrue(on(head_held(size, (True, False), [], dict(was, face=picture((80, 50, 120, 100))),
                                     dict(now, face=picture((80, 50, 120, 100)))))[75, 100])

    def test_what_is_worn_on_the_head_is_kept_with_the_hair_and_a_thing_found_elsewhere_is_not(self):
        people = [picture((100, 20, 300, 300))]
        faces, hair = picture((170, 40, 230, 100)), picture((150, 20, 250, 40))
        # a pin standing out of the hair, with a flower of the same kind on the dress; a hat found nowhere
        ornaments = picture((240, 8, 262, 30), (180, 200, 200, 220))
        # a bow at the collar touches the strand of hair over the dress: it goes with the clothes
        long_hair = picture((150, 20, 250, 40), (150, 40, 170, 220))
        clothes = picture((100, 130, 300, 300))
        with_bow = worn_on_head((400, 300), [picture((240, 8, 262, 30), (160, 140, 200, 170))], faces, long_hair, clothes)
        self.assertTrue(on(with_bow)[12, 258] and not on(with_bow)[150, 180])
        # a braid found as an ornament is kept beside the face, not down over the dress
        braid = on(worn_on_head((400, 300), [picture((150, 20, 170, 160))], faces, long_hair, clothes))
        self.assertTrue(braid[60, 160] and not braid[150, 160])
        # sunglasses found as headwear on a face that is to change are not kept
        self.assertIsNone(worn_on_head((400, 300), [picture((175, 55, 225, 70))], faces, hair, None, faces))
        worn = worn_on_head((400, 300), [ornaments, picture()], faces, hair)
        self.assertTrue(on(worn)[12, 258] and on(worn)[25, 245])
        self.assertFalse(on(worn)[210, 190])
        self.assertIsNone(worn_on_head((400, 300), [picture((180, 200, 200, 220))], faces, hair))
        self.assertIsNone(worn_on_head((400, 300), [ornaments], None, None))
        region, keep, _ = people_region((400, 300), people, None, None, None, hair, picture((100, 130, 300, 300)),
                                        worn=worn)
        region, keep = on(region), on(keep)
        self.assertTrue(keep[12, 258])  # the pin, also where it stands out of the person
        self.assertTrue(keep[30, 200])  # the hair
        self.assertTrue(region[70, 200])  # the face is drawn: only the hair was to stay
        self.assertTrue(region[210, 190])  # the flower on the dress
        self.assertFalse((region & keep).any())

    def test_faces_glasses_and_hair_are_kept_but_not_the_hair_lying_over_the_clothes(self):
        people = [picture((100, 20, 300, 300))]
        faces, glasses = picture((170, 40, 230, 100)), picture((165, 55, 235, 70))
        hair = picture((150, 20, 250, 40), (150, 40, 170, 220))  # over the head, and a strand down over the shirt
        clothes = picture((100, 130, 300, 300))
        region, keep, core = people_region((400, 300), people, None, faces, glasses, hair, clothes)
        region, keep = on(region), on(keep)
        self.assertTrue(keep[70, 200])  # the face
        self.assertTrue(keep[60, 167])  # the glasses beside it
        self.assertTrue(keep[30, 200])  # the hair over the head
        self.assertTrue(keep[80, 160])  # the strand beside the face
        self.assertFalse(keep[200, 160])  # the strand over the shirt
        self.assertTrue(region[200, 160])
        self.assertTrue(region[115, 200])  # the neck
        self.assertFalse((region & keep).any())
        # Without the parts nothing of the people is kept.
        region, keep, core = people_region((400, 300), people)
        self.assertTrue(on(region)[70, 200])
        self.assertFalse(on(keep).any())
        # The band a person made shorter left bare is drawn with them; a kept face in it stays kept.
        self.assertFalse(on(region)[10, 20])
        region, keep, core = people_region((400, 300), people, faces=faces, also=picture((0, 0, 400, 30), (180, 40, 220, 60)))
        self.assertTrue(on(region)[10, 20])
        self.assertTrue(on(keep)[50, 200])
        self.assertFalse((on(region) & on(keep)).any())

    def test_hair_reaching_beyond_the_grown_region_is_kept(self):
        people = [picture((150, 100, 250, 280))]
        hair = picture((130, 50, 270, 110))
        region, keep, core = people_region((400, 300), people, hair=hair)
        region, keep = on(region), on(keep)
        self.assertTrue(keep[60, 200])
        self.assertFalse(region[60, 200])

    def test_growth_scales_with_the_pictures_shorter_side(self):
        person = picture((1900, 400, 2100, 600), size=(4000, 1000))
        region, _, _ = people_region((4000, 1000), [person])
        region = on(region)
        self.assertTrue(region[500, 2145])
        self.assertFalse(region[500, 2155])

    def test_nobody_to_edit_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "No person"):
            people_region((400, 300), [])
        with self.assertRaisesRegex(ValueError, "No person"):
            people_region((400, 300), [picture()])
        with self.assertRaisesRegex(ValueError, "No person"):
            people_region((400, 300), [picture((10, 10, 100, 100))], picture())
        whole = picture((0, 0, 400, 300))
        with self.assertRaisesRegex(ValueError, "Nothing of the people"):
            people_region((400, 300), [whole], None, whole)
        headshot = picture((120, 60, 280, 240))
        with self.assertRaisesRegex(ValueError, "Nothing of the people"):
            people_region((400, 300), [headshot], None, headshot)

    def test_a_selection_keeps_the_faces_it_does_not_point_at(self):
        # Local edit. Two faces, the left one with glasses.
        left, right = picture((60, 40, 120, 110)), picture((260, 40, 320, 110))
        glasses = picture((52, 60, 128, 75))
        # A T-shirt under the left face: both faces are kept whole, the left one with its glasses.
        keep = on(faces_kept((400, 300), picture((40, 130, 140, 250)), [left, right], glasses))
        self.assertTrue(keep[80, 90] and keep[80, 290] and keep[66, 54])
        self.assertFalse(keep[66, 200])
        self.assertFalse(keep[200, 90])
        # A dab for a necklace that touches the chin: the face is kept whole, including the touched rows.
        keep = on(faces_kept((400, 300), picture((70, 100, 110, 140)), [left, right]))
        self.assertTrue(keep[80, 90] and keep[105, 90] and keep[80, 290])
        # A T-shirt selection overlapping a chin by a few rows keeps the whole face including those rows.
        keep = on(faces_kept((400, 300), picture((40, 105, 140, 250)), [left, right]))
        self.assertTrue(keep[40:110, 60:120].all())
        # A dab on the left cheek points at that face: nothing of it is kept, all of the other one is kept.
        keep = on(faces_kept((400, 300), picture((70, 80, 90, 100)), [left, right], glasses))
        self.assertFalse(keep[40:110, 60:120].any() or keep[66, 54])
        self.assertTrue(keep[40:110, 260:320].all())
        # A loose selection 2.25x a face's area covering the face, or selecting both faces, keeps nothing.
        self.assertIsNone(faces_kept((400, 300), picture((45, 22, 135, 127)), [left]))
        self.assertIsNone(faces_kept((400, 300), picture((50, 30, 330, 120)), [left, right]))
        # The whole person selected: nothing of them is kept. No face in the picture: nothing to keep.
        self.assertIsNone(faces_kept((400, 300), picture((30, 20, 150, 300)), [left]))
        self.assertIsNone(faces_kept((400, 300), picture((70, 100, 110, 140)), []))

    def test_a_pin_means_the_piece_of_the_thing_it_is_on_or_the_person_it_is_on(self):
        # The whole item: the best of the three masks found around the pin, and of it the piece the pin is on (the same skin
        # shows on the neck and on an arm).
        part, thing, whole = picture((90, 90, 110, 110)), picture((60, 60, 140, 140), (300, 60, 340, 140)), \
            picture((20, 20, 380, 280))
        found = on(thing_at((100, 100), [(part, 0.2), (thing, 0.9), (whole, 0.5)]))
        self.assertTrue(found[70, 70])
        self.assertFalse(found[100, 320])
        # A cup, a shoe: the smallest is the thing. A sofa: the largest.
        self.assertTrue((on(thing_at((100, 100), [(part, 0.9), (thing, 0.3), (whole, 0.5)])) == on(part)).all())
        sofa = [(part, 0.2), (thing, 0.5), (whole, 0.9)]
        self.assertTrue((on(thing_at((100, 100), sofa)) == on(whole)).all())
        # But a whole person is "the whole person", however good: then the best of the other two. Not so a dress as large as that
        # when a larger mask is the person.
        self.assertTrue(on(thing_at((100, 100), sofa, [picture((300, 0, 400, 300)), picture((20, 20, 380, 300))]))[70, 70])
        self.assertFalse(on(thing_at((100, 100), sofa, [picture((20, 20, 380, 300))]))[30, 30])
        dress = picture((20, 60, 380, 280))
        self.assertTrue((on(thing_at((100, 100), [(part, 0.2), (dress, 0.8), (whole, 0.9)], [whole])) == on(dress)).all())
        # One of somebody's shoes: with the other, however far apart they stand. Not one of two cushions, not the half
        # of a head with the hair, and not what only stands beside it.
        shoe, other = ((100, 220, 120, 270), (100, 250, 150, 270)), ((330, 220, 350, 270), (300, 250, 350, 270))
        lamp = (300, 180, 380, 200), (330, 200, 350, 270)
        for second, people, together in ((other, [whole], True), (other, [], False), (lamp, [whole], False)):
            found = on(thing_at((110, 260), [(picture(*shoe), 0.9), (picture(*shoe, *second), 0.5)], people))
            self.assertTrue(found[260, 140])
            self.assertEqual(found[260, 340], together)
        hair, head = picture((100, 40, 200, 100)), picture((100, 40, 200, 160))
        self.assertFalse(on(thing_at((150, 60), [(hair, 0.9), (head, 0.5)], [whole]))[130, 150])
        # A piece right beside the pin's one is of the same thing (a sleeve behind a strand of hair).
        parted = picture((120, 120, 280, 280), (310, 120, 350, 280), (600, 120, 680, 280), size=(800, 600))
        found = on(thing_at((200, 200), [(parted, 0.9)]))
        self.assertTrue(found[200, 330])
        self.assertFalse(found[200, 295] or found[200, 640])
        # A notch in its outline is closed.
        notched = picture((120, 120, 280, 280), size=(800, 600))
        notched.paste(0, (190, 270, 200, 280))
        self.assertTrue(on(thing_at((200, 200), [(notched, 0.9)]))[275, 195])
        # The best one misses the pin: the smallest that holds it.
        missing = [(part, 0.2), (picture((300, 60, 340, 140)), 0.9), (whole, 0.5)]
        self.assertTrue((on(thing_at((100, 100), missing)) == on(part)).all())
        self.assertIsNone(thing_at((5, 5), sofa))
        self.assertIsNone(thing_at((500, 5), sofa))
        self.assertIsNone(thing_at((5, 5), []))
        left, right = picture((40, 20, 160, 300)), picture((240, 20, 360, 300))
        self.assertTrue((on(person_at((300, 100), [left, right])) == on(right)).all())
        self.assertIsNone(person_at((200, 100), [left, right]))


if __name__ == "__main__":
    unittest.main()
