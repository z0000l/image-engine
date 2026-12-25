"""Whose each pixel of a drawn figure is, on a drawn figure whose finds leave out what a segmenter leaves out."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np
from aigc_engine import figure_parts, hair_clothes
from aigc_engine.figure_parts import Figure, dress_of, hair_of, part_of
from aigc_engine.pose_change import LAST, START, _closed, _grown, _shrunk
from PIL import Image

SIZE = 560, 900
GROUND, SKIN, HAIR, HAIR_DARK = (0, 177, 64), (252, 226, 212), (150, 120, 190), (120, 92, 160)
SHIRT, SCARF, GLOVE, BAG, RIBBON, CAP = (236, 236, 240), (170, 60, 50), (40, 44, 90), (96, 96, 90), (230, 180, 40), (30, 90, 160)


class Drawing:
    """A picture drawn shape by shape, and what a segmenter finds on it: only what each shape is `found` as."""

    def __init__(self):
        self.picture = np.full((SIZE[1], SIZE[0], 3), GROUND, np.uint8)
        self.shapes = {}
        self.finds = {phrase: np.zeros(self.picture.shape[:2], bool) for phrase in figure_parts.PHRASES}

    def add(self, name, colour, points, found=(), line=0):
        """A polygon, or with `line` a stroke that wide; what it covers is no longer found as anything else."""
        mask = np.zeros(self.picture.shape[:2], np.uint8)
        points = [np.int32(points)]
        cv2.polylines(mask, points, False, 1, line) if line else cv2.fillPoly(mask, points, 1)
        mask = mask > 0
        self.picture[mask] = colour
        for shape in (*self.shapes.values(), *self.finds.values()):
            shape &= ~mask
        self.shapes[name] = mask
        for phrase in found:
            self.finds[phrase] |= mask

    def oval(self, name, colour, centre, axes, found=()):
        self.add(name, colour, cv2.ellipse2Poly(centre, axes, 0, 0, 360, 3), found)

    def figure(self):
        grain = np.random.default_rng(1).normal(0, 2, self.picture.shape) * (self.picture != GROUND).any(-1, keepdims=True)
        return Figure(np.clip(self.picture + grain, 0, 255).astype(np.float32), self.finds, 0.6)


def student(gloves=True):
    """Long hair behind a body in shirt and scarf, a bag before the hair with a lock coming out below it."""
    d = Drawing()
    d.oval("back hair", HAIR, (280, 340), (165, 300), ("person", "hair"))
    d.add("strand", HAIR, [(116, 340), (80, 440), (100, 530)], line=4)                     # found as nothing
    d.add("body", SHIRT, [(210, 280), (350, 280), (380, 640), (180, 640)], ("person", "clothes"))
    d.add("legs", SKIN, [(220, 640), (340, 640), (330, 840), (230, 840)], ("person", "skin"))
    d.add("scarf", SCARF, [(200, 280), (360, 280), (400, 420), (330, 330), (215, 330)], ("person", "clothes"))
    d.add("fringe", SCARF, [(400, 421), (424, 470), (388, 440)])                            # found as nothing
    d.add("lock", HAIR, [(405, 500), (440, 500), (436, 640), (420, 600)])                  # found as nothing
    d.add("bag", BAG, [(385, 500), (500, 500), (500, 570), (385, 570)], ("bag", "gun"))
    d.add("loop", HAIR, [(441, 345), (474, 385), (470, 440)], line=4)                       # found as nothing, ends on a flap
    d.add("flap", SHIRT, [(452, 440), (500, 440), (500, 499), (452, 499)])                 # found as nothing
    d.add("cuff", GLOVE, [(362, 505), (384, 505), (384, 532), (362, 532)], ("strap", "gun"))
    d.oval("hand", GLOVE if gloves else SKIN, (372, 552), (16, 18), ("person", "hand", "glove") if gloves else ("person", "hand", "skin"))
    d.oval("face", SKIN, (280, 200), (62, 74), ("person", "face", "skin"))
    d.add("top hair", HAIR, [(200, 210), (205, 130), (280, 90), (355, 130), (360, 210), (330, 150), (230, 150)], ("person", "hair"))
    d.add("front lock", HAIR_DARK, [(270, 150), (290, 150), (282, 215)], ("person", "hair"))
    d.add("tip", HAIR_DARK, [(279, 216), (285, 216), (282, 232)], ("person", "face"))      # taken for the face
    d.add("cap", CAP, [(215, 120), (280, 70), (345, 120), (280, 100)], ("person", "hat"))
    d.oval("ribbon", RIBBON, (204, 236), (12, 9), ("headwear", "hair ribbon"))
    d.add("case", (70, 60, 90), [(470, 640), (545, 640), (545, 860), (470, 860)])           # stands beside her
    return d


class HairTests(unittest.TestCase):
    def setUp(self):
        self.drawing = student()
        self.head = hair_of(self.drawing.figure())

    def share(self, mask, name):
        shape = self.drawing.shapes[name]
        return (mask & shape).sum() / shape.sum()

    def test_locks_and_strands_nothing_is_found_on_are_hair(self):
        for name in ("back hair", "top hair", "front lock", "strand", "loop", "lock", "tip"):
            with self.subTest(name):
                self.assertGreater(self.share(self.head.hair, name), 0.9)
        for name in ("body", "scarf", "bag", "flap", "hand", "case", "cap", "legs"):
            with self.subTest(name):
                self.assertLess(self.share(self.head.hair, name), 0.06)
        self.assertLess(self.share(self.head.hair, "face"), 0.12)   # its edge under the front hair
        self.assertLess(self.share(self.head.hair, "fringe"), 0.3)   # small, its edge on the hair

    def test_a_feather_on_light_hair_keeps_its_points_and_shows_the_hair_behind_it(self):
        def head(light, on_hair=True):
            d, black = Drawing(), (24, 24, 26)
            d.oval("coat", SHIRT if on_hair else light, (280, 600), (250, 250), ("person", "clothes") if on_hair else ("person",))
            d.oval("hair", light, (280, 420 if on_hair else 160), (200, 330 if on_hair else 250), ("person", "hair"))
            d.oval("face", SKIN, (280, 200), (62, 74), ("person", "face", "skin"))
            for angle in range(0, 360, 40):   # found as hair
                along, across = (np.float32((np.cos(np.radians(angle + turn)), np.sin(np.radians(angle + turn)))) for turn in (0, 90))
                d.add(f"point {angle}", black, np.rint([(280, 500) + along * far + across * wide for far, wide in ((30, 9), (30, -9), (95, 0))]),
                      ("person", "hair") if on_hair else ())
            d.oval("feather", black, (280, 500), (46, 42))      # and these as nothing
            d.oval("gap", light, (292, 488), (8, 14))
            return d, hair_of(d.figure())

        d, seen = head((244, 243, 248))
        points = np.any([mask for name, mask in d.shapes.items() if name.startswith("point")], axis=0)
        self.assertGreater((seen.things & points).sum() / points.sum(), 0.85)
        self.assertGreater((seen.things & d.shapes["feather"]).sum() / d.shapes["feather"].sum(), 0.97)
        self.assertGreater((seen.hair & d.shapes["gap"]).sum() / d.shapes["gap"].sum(), 0.9)
        self.assertGreater((seen.hair & d.shapes["hair"]).sum() / d.shapes["hair"].sum(), 0.97)
        self.assertFalse((seen.hair & seen.things).any())
        # Dark hair has lines and shades of any dark colour; and what lies on a coat that nothing found is none of the hair's.
        for made in (head(HAIR_DARK), head((244, 243, 248), on_hair=False), (self.drawing, self.head)):
            self.assertEqual(made[1].things.sum(), 0)

    def test_what_ties_the_hair_is_the_hairs_and_a_cap_is_worn(self):
        self.assertGreater(self.share(self.head.ties, "ribbon"), 0.9)
        self.assertGreater(self.share(self.head.hair, "ribbon"), 0.9)
        self.assertLess(self.share(self.head.worn, "ribbon"), 0.05)
        self.assertGreater(self.share(self.head.worn, "cap"), 0.9)

    def test_a_charm_found_as_a_hairpin_far_from_the_hair_is_no_hair(self):
        d = student()
        d.oval("charm", HAIR, (520, 600), (14, 20), ("hairpin",))
        hair = hair_of(d.figure())
        for mask in (hair.hair, hair.ties):
            self.assertEqual((mask & d.shapes["charm"]).sum(), 0)

    def test_a_headband_found_as_a_ribbon_stays_worn(self):
        self.drawing.finds["hair ribbon"] |= self.drawing.shapes["cap"]
        head = hair_of(self.drawing.figure())
        self.assertGreater(self.share(head.worn, "cap"), 0.9)

    def test_a_dark_line_where_the_face_moves_is_no_hair(self):
        moving = self.drawing.shapes["tip"].copy()
        self.assertLess(self.share(hair_of(self.drawing.figure(), moving).hair, "tip"), 0.6)

    def test_hair_below_the_coat_that_is_found_as_a_cape_is_hair_by_its_other_name(self):
        rows = np.indices(self.drawing.picture.shape[:2])[0]
        hair, long = self.drawing.finds["hair"].copy(), self.drawing.finds["long hair"]
        long |= hair
        self.drawing.finds["hair"][rows > 340] = False
        cape = hair & (rows > 340)
        self.drawing.finds["clothes"] |= cape
        # Its outlines are found as clothes only.
        inner = _shrunk(cape, 3)
        long &= ~(cape & ~inner)
        figure = self.drawing.figure()
        self.assertTrue(figure.long_hair)
        dress = dress_of(figure)
        self.assertGreater((dress.hair & cape).sum() / cape.sum(), 0.97)
        self.assertLess((dress.clothes & cape).sum() / cape.sum(), 0.03)
        # The lining of a coat has that name too: a small piece more is none of hers.
        self.drawing = student()
        lining = self.drawing.shapes["body"] & (rows > 560)
        self.drawing.finds["long hair"] |= self.drawing.finds["hair"] | lining & (rows < 600)
        figure = self.drawing.figure()
        self.assertFalse(figure.long_hair)
        dress = dress_of(figure)
        self.assertGreater((dress.clothes & lining).sum() / lining.sum(), 0.97)

    def test_a_brow_in_the_hairs_colours_is_no_hair(self):
        self.drawing.add("brow", HAIR_DARK, [(300, 188), (326, 180), (327, 187), (300, 196)])     # found as nothing, alone on her face
        head = hair_of(self.drawing.figure())
        self.assertLess(self.share(head.hair, "brow"), 0.1)
        self.assertGreater(self.share(head.hair, "loop"), 0.9)

    def test_what_is_found_as_hair_in_spots_is_wholly_what_most_of_it_is(self):
        tail = [(250, 660), (310, 660), (310, 760), (250, 760)]
        self.drawing.add("tail", (60, 50, 66), tail, ("person", "strap"))
        rows = np.indices(self.drawing.picture.shape[:2])[0]
        for spots, share in (((rows % 40) < 10, 0.0), ((rows % 40) < 28, 1.0)):
            self.drawing.finds["hair"] &= ~self.drawing.shapes["tail"]
            self.drawing.finds["hair"] |= self.drawing.shapes["tail"] & spots
            with self.subTest(share=share):
                self.assertAlmostEqual(self.share(hair_of(self.drawing.figure()).hair, "tail"), share, delta=0.1)

    def test_a_lock_that_stands_up_is_no_horn(self):
        horn, on_head = (90, 50, 60), ("person", "hair", "headwear")
        self.drawing.add("left horn", horn, [(206, 128), (140, 50), (160, 160), (198, 186)], on_head)
        self.drawing.add("right horn", horn, [(354, 128), (420, 50), (400, 160), (362, 186)], on_head)
        self.drawing.add("lock on top", HAIR, [(262, 84), (296, 14), (334, 26), (296, 88)], on_head)
        figure, names = self.drawing.figure(), ("left horn", "right horn", "lock on top")
        figure.has_on_head(np.any([self.drawing.shapes[name] for name in names], 0))
        head = hair_of(figure)
        for name, share in zip(names, (0, 0, 1)):
            with self.subTest(name):
                self.assertAlmostEqual(self.share(figure.found(figure_parts.ON_HEAD), name), 1 - share, delta=0.15)
                self.assertAlmostEqual(self.share(head.hair, name), share, delta=0.1)
        # One horn in the colours of her hair, and one like it at the other side: they stay.
        self.drawing.picture[self.drawing.shapes["left horn"] | self.drawing.shapes["right horn"]] = HAIR
        figure = self.drawing.figure()
        figure.has_on_head(self.drawing.shapes["left horn"] | self.drawing.shapes["right horn"])
        for name in names[:2]:
            self.assertGreater(self.share(figure.found(figure_parts.ON_HEAD), name), 0.85)

    def test_no_hair_found(self):
        self.drawing.finds["hair"][:] = False
        self.assertFalse(hair_of(self.drawing.figure()).hair.any())


class CloseUp:
    """A head drawn with thin lines and soft edges, at the size of a portrait: a strand before the face that takes on the colour
    of the skin and ends in a point, a thin one, two before the neck (one goes on from the hair, a line cuts the other off),
    glasses with hair behind one lens, a collar in the colour of shaded hair."""

    LINE, JAW, FRAME, SHADE, COLLAR = (92, 78, 84), (128, 62, 56), (44, 44, 54), (236, 196, 190), (160, 139, 148)

    def __init__(self, big=4):
        self.big, self.size = big, (520, 560)
        self.canvas = np.full((560 * big, 520 * big, 3), GROUND, np.uint8)
        self.shapes, self.finds = {}, {phrase: np.zeros((560, 520), bool) for phrase in figure_parts.PHRASES}
        dark, light = (150, 128, 140), (206, 192, 186)
        self.put("back hair", dark, self.oval((260, 250), (190, 235)), ("hair",))
        self.put("neck", self.SHADE, [(205, 330), (315, 330), (330, 470), (190, 470)], ("skin",))
        self.put("shirt", (240, 238, 240), [(120, 470), (400, 470), (430, 560), (90, 560)], ("clothes",))
        self.put("collar", self.COLLAR, [(318, 400), (420, 440), (400, 500), (322, 480)], line=self.LINE)
        self.finds["clothes"] |= self.shapes["collar"] & (np.arange(520) > 380)
        self.put("face", SKIN, self.oval((260, 240), (108, 128)), ("face", "skin"), line=self.JAW)
        self.put("top hair", light, [(132, 410), (150, 130), (260, 70), (370, 130), (380, 250), (352, 170), (168, 170), (170, 390)], ("hair",),
                 line=self.LINE)
        self.lens = self.oval((318, 250), (44, 36))
        self.put("behind the lens", dark, [(344, 225), (368, 225), (368, 275), (340, 275)], line=self.LINE)
        self.line("point", [(223, 297), (214, 322)], (170, 140, 138), 2.5, edge=False)
        self.strand([(214, 160), (256, 160), (262, 230), (222, 300)], light, (250, 223, 210))
        self.line("thin strand", [(258, 182), (284, 206), (244, 264)], (166, 152, 150), 3.5, edge=False)
        self.finds["hair"] |= self.box(247, 248, 256, 258)                      # skin, where the two strands meet
        self.shapes["temple"] = self.box(265, 203, 274, 216)
        across = np.clip((np.arange(520 * big) / big - 180) / 60, 0, 1)[None, :, None]
        self.line("neck strand", [(168, 352), (214, 362), (246, 392), (250, 440)],
                  np.broadcast_to(light + across * (np.array((232, 199, 191)) - light), self.canvas.shape), 9, start=(160, 350))
        self.line("cut strand", [(200, 384), (212, 410), (214, 440)], (217, 201, 190), 7)
        self.line("fold", [(225, 408), (227, 440)], self.LINE, 1.8, edge=False)
        self.shapes["between"] = self.box(219, 412, 223, 436)
        for name, way, colour, wide in (("frame", self.lens + self.lens[:1], self.FRAME, 5), ("shine", self.lens[2:9], (150, 150, 164), 1.5)):
            self.line(name, way, colour, wide, edge=False)
        lens = cv2.fillPoly(np.zeros((560, 520), np.uint8), [np.int32(self.lens)], 1) > 0
        self.finds["glasses"] = lens | self.shapes["frame"]
        for phrase in ("face", "skin"):
            self.finds[phrase] &= ~self.finds["glasses"]
        small = cv2.resize(self.canvas, self.size, interpolation=cv2.INTER_AREA).astype(np.float32)
        self.finds["person"] = np.abs(small - GROUND).max(-1) > 30
        self.picture = small + np.random.default_rng(1).normal(0, 1, small.shape) * self.finds["person"][..., None]

    @staticmethod
    def box(left, top, right, bottom):
        mask = np.zeros((560, 520), bool)
        mask[top:bottom, left:right] = True
        return mask

    @staticmethod
    def oval(centre, axes):
        return [tuple(point) for point in cv2.ellipse2Poly(centre, axes, 0, 0, 360, 6)]

    def put(self, name, colour, points, found=(), line=None):
        mask = np.zeros(self.canvas.shape[:2], np.uint8)
        points = np.int32(np.float32(points) * self.big)
        cv2.fillPoly(mask, [points], 1)
        self.canvas[mask > 0] = colour if np.ndim(colour) == 1 else colour[mask > 0]
        if line:
            cv2.polylines(self.canvas, [points], True, line, round(1.8 * self.big))
        self.shapes[name] = small = cv2.resize(mask * 255, self.size, interpolation=cv2.INTER_AREA) > 127
        for shape in (*list(self.shapes.values())[:-1], *self.finds.values()):
            shape &= ~small
        for phrase in found:
            self.finds[phrase] |= small

    def line(self, name, way, colour, wide, edge=True, start=None):
        """A line as wide as that, with a dark one round it; open at its beginning when it comes from `start`."""
        mask, inner = np.zeros(self.canvas.shape[:2], np.uint8), np.zeros(self.canvas.shape[:2], np.uint8)
        way, whole = (np.int32(np.float32(points) * self.big) for points in (way, [start or way[0], *way]))
        if edge:
            cv2.polylines(self.canvas, [way], False, self.LINE, round((wide + 2) * self.big))
        cv2.polylines(inner, [whole], False, 1, round((wide - 2 if edge else wide) * self.big))
        self.canvas[inner > 0] = colour if np.ndim(colour) == 1 else colour[inner > 0]
        cv2.polylines(mask, [way], False, 255, round(wide * self.big))
        self.shapes[name] = small = cv2.resize(mask, self.size, interpolation=cv2.INTER_AREA) > 127
        for shape in (*list(self.shapes.values())[:-1], self.finds["hair"], self.finds["skin"]):
            shape &= ~small

    def strand(self, points, above, below):
        """The strand before the face, from one colour to the other; its point is found as the face, if at all."""
        rows = np.clip((np.arange(self.canvas.shape[0]) / self.big - 225) / 55, 0, 1)[:, None, None]
        colours = np.broadcast_to(np.float32(above) * (1 - rows) + np.float32(below) * rows, self.canvas.shape)
        self.put("strand", colours, points, line=self.LINE)
        strand, rows = self.shapes["strand"], np.arange(560)[:, None]
        self.finds["hair"] |= strand & (rows < 264)
        self.finds["face"] |= strand & (rows > 272)
        self.shapes["tip"] = strand & (rows > 270)

    def figure(self):
        return Figure(self.picture, self.finds, 1.2)


class StrandTests(unittest.TestCase):
    """What the segmenter leaves of the hair round a face."""

    @classmethod
    def setUpClass(cls):
        cls.drawing = CloseUp()
        cls.head = hair_of(cls.drawing.figure())

    def share(self, name, mask=None):
        shape = self.drawing.shapes[name]
        return ((self.head.hair if mask is None else mask) & shape).sum() / shape.sum()

    def test_a_strand_is_hair_to_its_very_tip(self):
        self.assertGreater(self.share("strand"), 0.93)
        self.assertGreater(self.share("tip"), 0.8)
        self.assertGreater(self.share("point"), 0.7)

    def test_thin_ones_are_hair(self):
        self.assertGreater(self.share("thin strand"), 0.85)
        self.assertGreater(self.share("neck strand"), 0.85)
        self.assertGreater(self.share("cut strand"), 0.7)

    def test_what_is_beside_them_is_not(self):
        for name, most in (("face", 0.06), ("neck", 0.06), ("temple", 0.05), ("between", 0.05), ("collar", 0.06), ("shirt", 0.02)):
            with self.subTest(name):
                self.assertLess(self.share(name), most)

    def test_glasses_keep_their_frame_and_the_hair_behind_a_lens_is_hair(self):
        self.assertGreater(self.share("frame", self.head.frame), 0.85)
        self.assertGreater(self.share("shine", self.head.frame), 0.6)
        for name in ("frame", "shine"):
            with self.subTest(name):
                self.assertLess(self.share(name), 0.1)
        self.assertGreater(self.share("behind the lens"), 0.85)
        lab, dark = (cv2.cvtColor(np.uint8(colours), cv2.COLOR_RGB2LAB).astype(float) for colours in (self.drawing.picture, [[(150, 128, 140)]]))
        self.assertFalse((self.head.frame & (np.linalg.norm(lab - dark, axis=-1) < 8)).any())    # none in its corners
        gaps = _closed(self.head.hair, 2) & ~(self.head.hair | self.head.frame) & self.drawing.finds["person"]
        self.assertLess(gaps.sum(), 90)


class RuleTests(unittest.TestCase):
    """Single rules for strands, on hair that no other one has touched."""

    def after(self, rule, hair):
        """What the `rule` adds to the `hair` of the drawn head."""
        figure, out = self.drawing.figure(), hair.copy()
        getattr(figure_parts._Strands(figure, out, figure.on & ~hair & ~figure.found("clothes", "glasses"), np.ones_like(hair)), rule)()
        return out & ~hair

    def share(self, mask, name):
        return (mask & self.drawing.shapes[name]).sum() / self.drawing.shapes[name].sum()

    def setUp(self):
        self.drawing = CloseUp()
        self.strand = self.drawing.shapes["strand"]

    def test_hair_does_not_run_on_into_the_skin_between_two_strands(self):
        meeting = self.drawing.box(247, 246, 256, 256) & ~self.drawing.shapes["thin strand"]    # taken for hair
        self.assertLess(self.share(self.after("by_what_goes_on", self.strand | meeting), "temple"), 0.05)

    def test_only_a_short_line_is_the_point_of_a_strand(self):
        more = self.after("to_their_points", _grown(self.strand | self.drawing.shapes["top hair"] | self.drawing.shapes["back hair"], 2))
        self.assertGreater(self.share(more, "point"), 0.7)
        self.assertLess(self.share(more, "thin strand"), 0.1)

    def test_a_strand_has_the_lines_it_is_drawn_with(self):
        less = _shrunk(self.strand, 2)
        more = self.after("to_their_lines", less)
        self.assertGreater((more & self.strand).sum() / (self.strand & ~less).sum(), 0.5)
        self.assertLess((more & ~_grown(self.strand, 2)).sum(), 30)


    def test_skin_in_the_shade_of_a_strand_is_no_hair(self):
        shade, line, own = (222, 190, 186), (60, 40, 50), (216, 186, 182)
        picture = np.full((200, 200, 3), SKIN, np.float32)
        picture[40:160, 60:98], picture[40:160, 98:102], picture[40:160, 102:112], picture[40:160, 40:60] = HAIR, line, shade, own
        picture[100:160, 112:150], picture[40:100, 20:40] = shade, own      # both colours go on where the skin is found
        finds = {phrase: np.zeros((200, 200), bool) for phrase in figure_parts.PHRASES}
        finds["hair"][40:160, 40:100] = finds["face"][:] = True             # hair in the colour of skin is found as hair
        hair = np.zeros((200, 200), bool)
        hair[40:160, 40:112] = True
        finds["face"] &= ~hair
        taken = figure_parts._shade(Figure(picture, finds, 1.0), hair)
        self.assertGreater(taken[42:158, 103:111].mean(), 0.95)
        self.assertFalse(taken[:, :98].any())
        with patch.object(figure_parts, "_shade", lambda figure, hair: self.drawing.shapes["cut strand"]):
            self.assertLess(self.share(hair_of(self.drawing.figure()).hair, "cut strand"), 0.05)


class PlanTests(unittest.TestCase):
    def test_the_draft_settles_small_pieces_that_nothing_found(self):
        d = student()
        d.add("shade", HAIR_DARK, [(396, 250), (436, 290), (444, 400), (396, 400)], ("person", "hair"))
        d.add("end", HAIR_DARK, [(136, 520), (156, 545), (188, 600), (150, 610)])               # of her hair, far from the like of it
        d.add("stocking", HAIR, [(221, 641), (339, 641), (336, 740), (226, 740)], ("person", "skin"))
        d.add("corner", HAIR, [(221, 641), (245, 641), (245, 650), (221, 650)])                 # of the stocking
        d.add("tress", HAIR, [(372, 660), (396, 660), (392, 800), (376, 800)], ("person", "hair"))
        d.add("gap", HAIR, [(302, 770), (318, 770), (318, 784), (302, 784)])                    # something seen between her legs
        figure = d.figure()
        before = hair_clothes.hair(figure, "short black hair")
        draft = figure.picture.copy()
        draft[before.gone & ~d.shapes["corner"] & ~d.shapes["gap"]] = (30, 28, 34)
        draft[d.shapes["end"]] = GROUND

        def share(plan, name):
            return (plan.gone & d.shapes[name]).sum() / d.shapes[name].sum()

        self.assertLess(share(before, "end"), 0.2)
        for name in ("corner", "gap"):
            self.assertGreater(share(before, name), 0.7)
        self.assertTrue(before.settled(draft))
        after = hair_clothes.hair(figure, "short black hair")
        self.assertGreater(share(after, "end"), 0.9)
        for name in ("corner", "gap"):
            self.assertLess(share(after, name), 0.05)
        for name in ("back hair", "strand", "loop", "lock", "shade"):
            with self.subTest(name):
                self.assertGreater(share(after, name), 0.9)

    def test_what_lies_right_beside_the_old_hair_is_drawn_anew_with_it(self):
        drawing = CloseUp()
        eyes = np.zeros(drawing.shapes["face"].shape, bool)
        eyes[222:244, 190:236] = eyes[238:260, 300:332] = True     # one behind the strand, one behind a lens
        plan = hair_clothes.hair(drawing.figure(), "short black hair", eyes)
        frame, moving = hair_of(drawing.figure()).frame, _grown(eyes, plan.figure.px(8))
        beside = _grown(plan.gone & ~plan.fringe, 2) & ~plan.gone & plan.figure.on
        self.assertTrue((plan.levels[beside & ~_grown(frame, 2) & ~moving] == 1).all())
        self.assertFalse((plan.rim & (frame | moving)).any())
        self.assertLessEqual(plan.levels[eyes & ~plan.gone].max(), LAST)
        # The strand before an eye keeps its shape, as far down as it hangs.
        strand = drawing.shapes["strand"] & (np.arange(560)[:, None] > 224)
        self.assertGreater((plan.fringe & strand).sum() / strand.sum(), 0.95)
        self.assertGreater((plan.fringe & drawing.shapes["tip"]).sum() / drawing.shapes["tip"].sum(), 0.8)
        self.assertLessEqual(plan.levels[plan.fringe].max(), START)

    def test_a_new_colour_leaves_the_frame_of_glasses_and_reaches_up_to_it(self):
        drawing = CloseUp()
        plan = hair_clothes.hair(drawing.figure(), "short black hair")
        plan.table = np.arange(256, dtype=np.float32)[:, None] * (0.25, 0.25, 0.3)
        much, frame = plan._strands(plan.gone), hair_of(drawing.figure()).frame
        self.assertEqual(much[_shrunk(frame, 1)].max(), 0)
        behind = plan.gone & drawing.shapes["behind the lens"]
        self.assertGreater(much[behind & ~_grown(frame, 1)].mean(), 0.95)
        self.assertGreater(much[behind & _grown(frame, 1)].mean(), 0.9)
        self.assertGreater(much[frame & _grown(plan.gone, 1)].max(), 0.3)       # a soft edge takes its part of it

    def test_hair_seen_through_glasses_keeps_its_shape(self):
        drawing = CloseUp()
        plan = hair_clothes.hair(drawing.figure(), "short black hair")
        bald = plan.figure.picture.copy()
        bald[drawing.shapes["back hair"]], bald[drawing.shapes["behind the lens"]] = GROUND, SKIN
        bald = Image.fromarray(np.uint8(np.clip(bald, 0, 255))).crop(plan.box)
        plan.put(bald, {phrase: np.zeros(bald.size[::-1], bool) for phrase in hair_clothes.DRAWN_PHRASES["hair"]})
        glasses = figure_parts.hull([drawing.finds["glasses"]])
        lens = drawing.shapes["behind the lens"] & (plan.levels < 1) & _shrunk(glasses, 1)
        self.assertGreater(lens.sum(), 300)
        self.assertLess(np.abs(plan.picture - plan.base)[lens].max(), 3)
        back = _shrunk(drawing.shapes["back hair"], 4) & ~glasses & ~plan.fringe
        self.assertGreater((np.abs(plan.picture - GROUND).max(-1) < 3)[back].mean(), 0.9)

    def test_how_much_of_a_pixel_on_an_edge_is_whose(self):
        across = np.clip(np.minimum(np.arange(80) + 1 - 30.3, 47.6 - np.arange(80)), 0, 1)[None].repeat(60, 0)
        dark, light = np.float32((90, 70, 110)), np.float32((250, 226, 214))
        picture = np.float32(across[..., None] * dark + (1 - across[..., None]) * light)
        much, ours, theirs = part_of(picture, across > 0.5)
        self.assertLess(np.abs(much - across).max(), 0.1)
        self.assertLess(np.abs(ours[across > 0] - dark).max(), 12)
        self.assertLess(np.abs(theirs[(across > 0) & (across < 1)] - light).max(), 12)


class DressTests(unittest.TestCase):
    def of(self, drawing):
        dress = dress_of(drawing.figure())
        kinds = {name: getattr(dress, name) for name in ("clothes", "worn", "hair", "face", "props", "bare", "beside")}
        return dress, {shape: max(kinds, key=lambda name: (kinds[name] & mask).sum()) for shape, mask in drawing.shapes.items()}, kinds

    def test_every_piece_is_whose_it_is(self):
        drawing = student()
        dress, whose, kinds = self.of(drawing)
        self.assertEqual(whose, {"back hair": "hair", "strand": "hair", "loop": "hair", "flap": "beside", "body": "clothes", "legs": "clothes", "scarf": "clothes", "fringe": "clothes",
                                 "lock": "hair", "bag": "props", "cuff": "clothes", "hand": "clothes", "face": "face", "top hair": "hair",
                                 "front lock": "hair", "tip": "hair", "cap": "worn", "ribbon": "hair", "case": "beside"})
        self.assertTrue(dress.gloved)
        everything = np.sum([mask.astype(int) for name, mask in kinds.items() if name != "face"], axis=0)
        self.assertLessEqual(everything.max(), 1)
        self.assertTrue((everything + kinds["face"])[drawing.figure().on].all())

    def test_a_hand_without_a_glove_is_left_out(self):
        dress, whose, _ = self.of(student(gloves=False))
        self.assertEqual(whose["hand"], "bare")
        self.assertFalse(dress.gloved)


if __name__ == "__main__":
    unittest.main()
