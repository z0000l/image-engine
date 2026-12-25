import unittest

import cv2
import numpy as np
from PIL import Image

from aigc_engine import outfit_base, texts
from aigc_engine.moss_reference import ReferenceZones
from aigc_engine.outfit_zones import CARRIED, PHRASES


def _mask(shape, box):
    mask = np.zeros(shape, bool)
    top, bottom, left, right = box
    mask[top:bottom, left:right] = True
    return mask


def _image(mask):
    return Image.fromarray(np.uint8(mask) * 255)


class OutfitBaseTests(unittest.TestCase):
    shape = (200, 160)

    def test_the_instruction_names_build_and_hair(self):
        words = outfit_base.base_instruction("thin", "floor")
        self.assertIn(texts.get("buildThin"), words)
        self.assertIn(texts.get("hairFloor"), words)
        self.assertNotIn("{", words)
        self.assertNotIn(texts.get("hairFloor"), outfit_base.base_instruction("full"))

    def test_a_custom_build_is_said_in_the_users_words(self):
        told = outfit_base.base_instruction("custom", None, " \u5c0f\u4e2a\u5b50\uff0c\u80a9\u7a84\u3002 ")
        self.assertIn("The person's build: \u5c0f\u4e2a\u5b50\uff0c\u80a9\u7a84.", told)
        self.assertFalse(any(sentence in told for sentence in [texts.get("build" + name) for name in ("Auto", "Thin", "Standard", "Full")]))

    def test_the_outfit_instruction_repeats_the_build_and_keeps_the_arms_before_the_clothes(self):
        for build in ("full", "auto"):
            told = outfit_base.outfit_instruction("Change into a swimsuit. ", build)
            self.assertEqual(told, f"Change into a swimsuit. {texts.get("armsBefore")} {texts.get("sameBody")}")
        self.assertIn(texts.get("strapOver"), outfit_base.outfit_instruction("Change into a swimsuit.", "auto", strap=True))

    def test_hair_reach_by_where_the_hair_ends(self):
        figure = _mask(self.shape, (10, 190, 60, 100))
        self.assertIsNone(outfit_base.hair_reach(_mask(self.shape, (10, 60, 60, 100)), figure))
        self.assertEqual(outfit_base.hair_reach(_mask(self.shape, (10, 130, 60, 100)), figure), "knee")
        self.assertEqual(outfit_base.hair_reach(_mask(self.shape, (10, 185, 60, 100)), figure), "floor")
        self.assertIsNone(outfit_base.hair_reach(np.zeros(self.shape, bool), figure))

    def test_the_base_is_drawn_from_the_zones_picture_in_the_three_zones(self):
        still = np.full((*self.shape, 3), (0, 180, 60), np.uint8)
        still[60:150, 50:110] = (200, 30, 30)   # the outfit
        hidden, ground, first = (_mask(self.shape, box) for box in ((60, 120, 60, 100), (120, 150, 50, 110), (60, 120, 100, 110)))
        zones = ReferenceZones(hidden=_image(hidden), ground=_image(ground), first_step=_image(first),
                               picture=Image.fromarray(still))
        picture, region = outfit_base.source(zones)
        self.assertEqual(picture.getpixel((80, 90)), (200, 30, 30))   # the outfit over the body stays to be seen
        self.assertTrue(np.array_equal(np.asarray(region) > 0, hidden | ground | first))
        prop = np.zeros((*self.shape, 4), np.uint8)
        prop[60:150, 104:110, 3] = 255   # a prop behind the outfit beside the body
        drawn = np.asarray(outfit_base.source(zones, Image.fromarray(prop, "RGBA"))[1]) > 0
        self.assertTrue(drawn[90, 80] and drawn[135, 80] and not drawn[90, 106] and not drawn[135, 106])

    def test_what_is_kept_leaves_out_the_hands_and_the_drawn_region(self):
        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["head"] = _mask(self.shape, (10, 50, 60, 100))
        parts["hair"] = _mask(self.shape, (10, 60, 55, 105))
        parts["held object"] = _mask(self.shape, (90, 110, 20, 60))
        parts["hand"] = _mask(self.shape, (92, 108, 60, 66))
        parts["arm"] = _mask(self.shape, (92, 108, 62, 90))
        parts[outfit_base.LONG_HAIR] = _mask(self.shape, (10, 180, 100, 110))
        region = _image(_mask(self.shape, (120, 180, 95, 140)))
        keep = np.asarray(outfit_base.kept(parts, region)) > 0
        self.assertTrue(keep[30, 80] and keep[100, 30])     # the head, the held thing
        self.assertFalse(keep[100, 62])                     # a hand beside it: gloves are outfit
        self.assertTrue(keep[80, 105] and not keep[150, 105])  # long hair, but not inside what is drawn

    def test_the_originals_own_parts_leave_out_what_the_figure_wears(self):
        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["head"] = _mask(self.shape, (10, 50, 60, 100))
        parts["person"] = _mask(self.shape, (10, 190, 60, 100))
        keep = _image(_mask(self.shape, (10, 50, 60, 100)) | _mask(self.shape, (80, 160, 80, 150)))
        own = np.asarray(outfit_base.own_parts(parts, keep)) > 0
        self.assertTrue(own[30, 80] and own[120, 130])  # the head, the prop behind the figure
        self.assertFalse(own[120, 90])                  # the strip of clothes in the prop's layer

    def test_what_the_base_took_off_is_marked_and_hair_never_is(self):
        # a collar (rows 200 to 300) found as part of the head and as hair, and hair beside it that the base draws in
        # another colour
        shape = (1000, 800)
        head, collar, hair = (_mask(shape, box) for box in ((50, 300, 300, 500), (200, 300, 300, 500), (50, 300, 505, 600)))
        parts = {phrase: np.zeros(shape, bool) for phrase in PHRASES}
        parts["head"], parts["hair"] = head, hair | collar
        parts["person"] = head | hair | _mask(shape, (305, 950, 250, 650))
        own = outfit_base.own_parts(parts, _image(head | hair))
        still = np.full((*shape, 3), (0, 177, 64), np.uint8)
        for where, colour in ((parts["person"], (90, 90, 110)), (head, (250, 235, 225)), (collar, (40, 40, 50)),
                              (hair, (80, 90, 120))):
            still[where] = colour
        base = still.copy()
        base[collar] = (225, 180, 165)  # a bare neck
        base[hair] = (200, 205, 230)
        base[100:104, 300:500] = (90, 60, 50)  # a line drawn aside
        small = Image.fromarray(base).resize((400, 500), Image.LANCZOS)
        named = outfit_base.named_parts(parts) & outfit_base.named_parts({**parts, "hair": hair})
        after = np.asarray(outfit_base.own_after(own, named, Image.fromarray(still), small))
        self.assertTrue((after[204:296, 304:496] == outfit_base.TAKEN_OFF).all())
        self.assertTrue((after[54:196, 304:496] == 255).all())
        self.assertTrue((after[54:296, 509:596] == 255).all())

    def test_a_prop_the_base_lost_is_still_the_originals_own(self):
        # a prop's layer runs behind the figure's coat; beside the figure it shows, and the base leaves it out
        size, person = (400, 600), np.zeros((600, 400), bool)
        person[100:500, 150:250] = True
        layer = Image.new("RGBA", size)
        layer.paste((90, 40, 40, 255), (200, 200, 360, 300))
        props = outfit_base.prop_parts({"person": person}, layer)
        self.assertTrue(props[210:290, 265:355].all())
        self.assertFalse(props[:, :250].any())
        still = np.full((600, 400, 3), (0, 171, 64), np.uint8)
        still[person], base = (20, 20, 30), still.copy()
        still[200:300, 250:360] = (90, 40, 40)
        base[person] = (128, 128, 128)
        own = Image.fromarray(np.uint8(props) * 255)
        after = np.asarray(outfit_base.own_after(own, props, Image.fromarray(still), Image.fromarray(base)))
        self.assertTrue((after[210:290, 265:355] == 255).all())
        self.assertTrue((after[210:290, 160:240] == outfit_base.TAKEN_OFF).all())
        self.assertFalse(outfit_base.prop_parts({"person": person}).any())

    def test_what_the_base_still_shows_beside_the_body_is_the_originals_own(self):
        # a tail no find names, a doll taken for a second person, and a cape that the base took off
        shape, ground = (600, 400), (0, 177, 64)
        body, tail, doll, cape = (_mask(shape, box) for box in ((60, 560, 150, 250), (200, 400, 270, 360),
                                                                (430, 470, 280, 310), (150, 350, 60, 140)))
        still = np.full((*shape, 3), ground, np.uint8)
        for where, colour in ((body, (40, 40, 60)), (tail, (235, 250, 228)), (doll, (220, 60, 90)), (cape, (50, 50, 70))):
            still[where] = colour
        still[290:294, 300:330] = (150, 160, 150)  # fur the base leaves out
        base = still.copy()
        base[body], base[cape], base[290:294, 300:330] = (128, 128, 128), (6, 160, 60), (235, 250, 228)
        person = body | doll
        own = _image(np.zeros(shape, bool))
        small = Image.fromarray(base).resize((300, 450), Image.LANCZOS)
        after = np.asarray(outfit_base.own_after(own, np.zeros(shape, bool), Image.fromarray(still), small, person))
        self.assertTrue((after[206:394, 276:354] == 255).all())
        self.assertTrue((after[434:466, 284:306] == 255).all())
        self.assertFalse((after[:, :266] == 255).any())  # neither the body nor the cape
        self.assertFalse((after[20:180, 270:390] == 255).any())  # nor the ground
        without = np.asarray(outfit_base.own_after(own, np.zeros(shape, bool), Image.fromarray(still), small))
        self.assertFalse((without == 255).any())

    def test_a_wing_is_the_originals_own_though_the_find_of_the_person_takes_it_in(self):
        shape, ground = (600, 400), (0, 177, 64)
        body, wing, sleeve = (_mask(shape, box) for box in ((60, 560, 150, 250), (100, 300, 250, 380), (150, 350, 90, 150)))
        base = np.full((*shape, 3), ground, np.uint8)
        base[body], base[wing], base[sleeve] = (128, 128, 128), (238, 232, 245), (245, 225, 205)
        base[100:103, 250:380] = base[297:300, 250:380] = (90, 80, 110)
        still = base.copy()
        still[body], still[sleeve] = (40, 40, 60), (60, 50, 90)
        parts = {"person": body | wing | sleeve, "wings": wing, "tail": np.zeros(shape, bool)}
        nothing = np.zeros(shape, bool)

        def after(person):
            return np.asarray(outfit_base.own_after(_image(nothing), nothing, Image.fromarray(still), Image.fromarray(base), person))

        found = after(outfit_base.body_of(parts))
        self.assertTrue((found[110:290, 260:370] == 255).all())
        self.assertFalse((found[:, :245] == 255).any())
        self.assertFalse((after(parts["person"]) == 255).any())

    def test_an_old_coat_as_white_as_the_gun_behind_it_is_no_part_of_the_gun(self):
        shape, ground = (600, 800), (0, 177, 64)
        body, gun, flap = (_mask(shape, box) for box in ((40, 560, 100, 240), (200, 420, 200, 720),
                                                         (150, 460, 240, 330)))
        base = np.full((*shape, 3), ground, np.uint8)
        base[gun] = (228, 228, 232)
        base[260:264, 200:720] = base[360:364, 200:720] = (30, 30, 34)  # the gun's own lines, in both
        base[body] = (128, 128, 128)
        still = base.copy()
        still[body] = still[flap] = (222, 222, 230)  # the coat, open before the gun
        still[150:460, 327:330] = (20, 20, 24)
        still[300:303, 500:516] = (90, 90, 96)  # print the base leaves out
        named = np.zeros(shape, bool)
        still, base = Image.fromarray(still), Image.fromarray(base)
        after = np.asarray(outfit_base.own_after(_image(named), named, still, base, body))
        self.assertTrue((after[206:414, 336:714] == 255).all())
        self.assertFalse((after[:, 100:330] == 255).any())  # neither the flap nor its outline
        self.assertTrue((after[210:255, 327:330] == outfit_base.TAKEN_OFF).all())

    def test_a_strap_that_reaches_the_held_thing_is_kept_and_another_is_outfit(self):
        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = _mask(self.shape, (10, 190, 60, 100))
        parts["held object"] = _mask(self.shape, (124, 150, 70, 110))
        sling, belt = _mask(self.shape, (40, 125, 75, 80)), _mask(self.shape, (100, 104, 60, 70))
        parts["strap"] = sling | belt
        # what is drawn comes right up to the strap on both sides, nearer than the margin kept from it
        region = _image(_mask(self.shape, (30, 160, 60, 100)) & ~sling)
        keep = np.asarray(outfit_base.kept(parts, region)) > 0
        self.assertTrue(keep[80, 77] and not keep[102, 65])
        carried = np.asarray(outfit_base.carried_zone(parts)) > 0
        self.assertTrue(carried[80, 77] and not carried[102, 65])
        own = np.asarray(outfit_base.own_parts(parts, _image(keep))) > 0
        self.assertTrue(own[80, 77])
        parts["strap"] = belt
        self.assertIsNone(outfit_base.carried_zone(parts))

    def test_with_a_pose_a_sling_starts_by_a_shoulder_and_a_low_coat_strap_stays_outfit(self):
        from aigc_engine.outfit_zones import carried

        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = _mask(self.shape, (10, 190, 40, 120))
        parts["held object"] = _mask(self.shape, (150, 170, 100, 150))
        parts["hand"] = _mask(self.shape, (101, 112, 66, 80))
        sling = _mask(self.shape, (40, 100, 70, 74))    # from the shoulder into the hand, not reaching what is held
        tie = _mask(self.shape, (40, 90, 80, 84))       # by the shoulders too, and hanging free
        coat = _mask(self.shape, (120, 150, 96, 100))   # low on the coat, touching what is held
        cuff = _mask(self.shape, (100, 108, 44, 54))    # by the held thing's hand: short and wide
        parts["strap"] = sling | tie | coat | cuff
        points = np.zeros((17, 2), np.float32)
        scores = np.ones(17, np.float32)
        points[5], points[6], points[11], points[12] = (60, 40), (100, 40), (65, 110), (95, 110)
        found = carried(parts, (points, scores))
        self.assertTrue(found[70, 72] and not found[60, 82] and not found[135, 98] and not found[104, 50])

    def test_a_short_bit_of_strap_beside_the_sling_is_not_carried(self):
        from aigc_engine.outfit_zones import carried

        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = _mask(self.shape, (10, 190, 40, 120))
        parts["held object"] = _mask(self.shape, (124, 150, 60, 150))
        sling = _mask(self.shape, (40, 125, 70, 74))  # 85 long, reaching what is held
        bit = _mask(self.shape, (105, 125, 110, 113))  # 20 long, seen through a gap of the old clothes, also by it
        parts["strap"] = sling | bit
        found = carried(parts)
        self.assertTrue(found[70, 72])
        self.assertFalse(found[110, 111])

    def test_a_ribbon_by_the_shoulder_is_no_strap_of_a_held_thing(self):
        from aigc_engine.outfit_zones import SLING, carried

        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = _mask(self.shape, (10, 190, 40, 120))
        parts["held object"] = _mask(self.shape, (124, 150, 60, 150))
        sling, ribbon = _mask(self.shape, (40, 125, 70, 74)), _mask(self.shape, (45, 125, 100, 104))
        parts["strap"] = sling | ribbon
        self.assertTrue(carried(parts)[70, 102])  # like the sling in every other way
        parts[SLING] = _mask(self.shape, (42, 120, 71, 74))
        found = carried(parts)
        self.assertTrue(found[70, 72] and not found[70, 102])

    def test_a_braid_near_the_held_thing_is_the_clothes_when_a_sling_touches_it(self):
        from aigc_engine.outfit_zones import carried

        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = _mask(self.shape, (10, 190, 40, 120))
        parts["held object"] = _mask(self.shape, (124, 150, 60, 150))
        parts["hand"] = _mask(self.shape, (60, 72, 64, 80))
        sling, braid = _mask(self.shape, (40, 125, 70, 74)), _mask(self.shape, (45, 123, 100, 104))
        parts["strap"] = braid
        self.assertTrue(carried(parts)[70, 102])  # with nothing nearer, it is what the thing hangs from
        parts["strap"] = sling | braid
        found = carried(parts)
        self.assertTrue(found[100, 72] and not found[70, 102])

    def test_the_strap_by_the_hand_is_told_by_the_colours_of_its_far_end(self):
        def band(*points):
            return cv2.polylines(np.zeros(self.shape, np.uint8), [np.int32(points)], False, 1, 5) > 0

        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = _mask(self.shape, (10, 190, 40, 128))
        parts["held object"] = _mask(self.shape, (130, 160, 124, 150))
        parts["hand"] = _mask(self.shape, (60, 76, 56, 72))
        sling, far = band((64, 24), (64, 58)), band((98, 104), (124, 132))
        near, cuff = band((72, 76), (80, 88)), _mask(self.shape, (89, 100, 60, 90))
        picture = np.full((*self.shape, 3), 120, np.uint8)
        picture[sling | near | far], picture[cuff] = (40, 150, 200), (40, 40, 60)
        parts[CARRIED], parts["strap"] = sling, sling | near | cuff | far
        still = Image.fromarray(picture)
        found = np.asarray(outfit_base.near_zone(parts, still)) > 0
        self.assertTrue(found[82, 76] and not found[95, 70])
        self.assertFalse((found & (sling | far)).any())
        # the arm lies before it, in the base and for whoever lays it over the new clothes
        arm = _mask(self.shape, (84, 100, 60, 128))
        shown = np.asarray(outfit_base.strap_shown(None, _image(found), arm)) > 0
        self.assertTrue(shown[78, 74] and not shown[86, 79])
        rest = band((100, 60), (150, 40))
        self.assertTrue((np.asarray(outfit_base.strap_shown(_image(rest), _image(found), arm)) > 0)[rest].all())
        self.assertIsNone(outfit_base.strap_shown(None, None, arm))
        parts["strap"] = sling | near | cuff  # without a far end there is nothing to tell it by
        self.assertIsNone(outfit_base.near_zone(parts, still))

    def test_the_far_end_of_a_strap_points_at_the_hand_that_holds_it(self):
        def band(*points):
            return cv2.polylines(np.zeros(self.shape, np.uint8), [np.int32(points)], False, 1, 3) > 0

        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = _mask(self.shape, (10, 190, 40, 128))
        parts["held object"] = _mask(self.shape, (130, 160, 124, 150))
        parts["hand"] = _mask(self.shape, (60, 76, 56, 72))
        sling, far = band((64, 30), (64, 62)), band((100, 106), (124, 132))  # behind the hand and the arm in between
        coat = band((96, 156), (122, 150))                 # a strap of the coat by the held thing: it points past the hand
        bent = band((94, 100), (112, 100), (124, 132))     # and one with a corner in it
        parts[CARRIED], parts["strap"] = sling, sling | far | coat
        self.assertTrue(((np.asarray(outfit_base.far_zone(parts)) > 0) == far).all())
        parts["strap"] = sling | bent
        self.assertIsNone(outfit_base.far_zone(parts))
        parts["strap"], parts["hand"] = sling | far, _mask(self.shape, (60, 76, 90, 106))
        self.assertIsNone(outfit_base.far_zone(parts))     # no hand holds the strap

    def test_the_rest_of_a_strap_is_read_from_the_base_and_a_strap_of_its_suit_is_not(self):
        def band(*points):
            return cv2.polylines(np.zeros(self.shape, np.uint8), [np.int32(points)], False, 1, 5) > 0

        figure, hand = _mask(self.shape, (10, 190, 40, 120)), _mask(self.shape, (84, 100, 70, 86))
        above, below, suit = band((110, 40), (84, 82)), band((72, 102), (50, 138)), band((70, 30), (76, 80))
        picture, base = np.full((*self.shape, 3), 90, np.uint8), np.full((*self.shape, 3), 150, np.uint8)
        picture[above] = (30, 30, 36)
        base[above | below] = (34, 34, 42)
        zone, was = _image(above), Image.fromarray(picture)
        for size in (self.shape[::-1], (self.shape[1] * 2, self.shape[0] * 2)):
            rest = outfit_base.strap_rest(Image.fromarray(base).resize(size, Image.NEAREST), was, zone, above | below | suit,
                                          hand, figure)
            rest = np.asarray(rest) > 0
            self.assertTrue(rest[below].all())
            self.assertFalse((rest & (above | suit)).any())
        now = Image.fromarray(base)
        self.assertIsNone(outfit_base.strap_rest(now, was, zone, above | suit, hand, figure))  # nothing beyond the hand
        self.assertIsNone(outfit_base.strap_rest(now, was, None, None, hand, figure))          # no strap

    def test_a_strap_the_base_was_drawn_without_is_laid_back(self):
        strap = _mask(self.shape, (40, 125, 70, 78))
        picture, bare = np.full((*self.shape, 3), 90, np.uint8), np.full((*self.shape, 3), 150, np.uint8)
        picture[strap] = (30, 160, 220)
        kept = bare.copy()
        kept[strap] = (40, 150, 215)
        there = Image.fromarray(np.uint8(strap) * 255)
        for size in (self.shape[::-1], (self.shape[1] // 2, self.shape[0] // 2)):  # the base can be drawn smaller
            back = outfit_base.strap_back(Image.fromarray(bare).resize(size), Image.fromarray(picture), there)
            back = np.asarray(back.resize(self.shape[::-1], Image.NEAREST), np.int16)
            self.assertLess(np.abs(back[45:120, 72:76] - (30, 160, 220)).max(), 12)
            self.assertEqual(np.abs(back[:, :60] - 150).max(), 0)  # nothing of the old clothes with it
        hand = _mask(self.shape, (100, 122, 60, 90))
        held = np.asarray(outfit_base.strap_back(Image.fromarray(bare), Image.fromarray(picture), there, hand), np.int16)
        self.assertEqual(np.abs(held[hand] - 150).max(), 0)  # it goes into the hand, never over it
        self.assertLess(np.abs(held[45:95, 72:76] - (30, 160, 220)).max(), 12)
        for base, zone in ((kept, there), (bare, None)):
            base = Image.fromarray(base)
            self.assertIs(outfit_base.strap_back(base, Image.fromarray(picture), zone), base)

    def test_the_instruction_keeps_a_strap_only_when_there_is_one(self):
        self.assertIn(texts.get("strapSentence"), outfit_base.base_instruction("full", strap=True))
        self.assertNotIn(texts.get("strapSentence"), outfit_base.base_instruction("full"))

    def test_the_feet_are_the_low_finds_and_none_when_too_large(self):
        parts = {phrase: np.zeros(self.shape, bool) for phrase in PHRASES}
        parts["person"] = _mask(self.shape, (10, 190, 60, 100))
        self.assertIsNone(outfit_base.feet_zone(parts))
        parts["foot"] = _mask(self.shape, (175, 190, 62, 98)) | _mask(self.shape, (40, 50, 62, 70))
        feet = np.asarray(outfit_base.feet_zone(parts)) > 0
        self.assertTrue(feet[180, 80] and not feet[45, 66])
        parts["foot"] = _mask(self.shape, (110, 190, 20, 140))
        self.assertIsNone(outfit_base.feet_zone(parts))


if __name__ == "__main__":
    unittest.main()
