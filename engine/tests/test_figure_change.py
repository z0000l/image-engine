"""Clothes and hair of a drawn figure changed by one request through the worker, on a model that draws what it is given."""

import json
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from aigc_engine import figure_change, hair_clothes, pose_change
from aigc_engine.figure_parts import Figure
from aigc_engine.pose import Pose
from aigc_engine.pose_change import figure_share
from PIL import Image, ImageDraw

from tests.test_figure_parts import BAG, CAP, GLOVE, GROUND, HAIR, HAIR_DARK, RIBBON, SCARF, SHIRT, SKIN, Drawing, student
from worker import Worker

DRESS, BLACK, BLACK_DARK, CASE, SUIT = (60, 150, 170), (52, 50, 62), (34, 32, 42), (70, 60, 90), (128, 128, 130)
WING, COAT = (120, 30, 30), (60, 60, 90)
COLOURS = {"hair": (HAIR, HAIR_DARK, BLACK, BLACK_DARK), "clothes": (SHIRT, SCARF, DRESS), "skin": (SKIN,), "bag": (BAG,), "gun": (BAG,),
           "glove": (GLOVE,), "hand": (GLOVE,), "hat": (CAP,), "hair ribbon": (RIBBON,), "headwear": (RIBBON,),
           "person": (HAIR, HAIR_DARK, BLACK, BLACK_DARK, SHIRT, SCARF, DRESS, SUIT, SKIN, GLOVE, CAP)}


def of_colour(picture, *colours):
    picture = np.asarray(picture.convert("RGB")).astype(int)
    return np.any([np.zeros(picture.shape[:2], bool), *(np.abs(picture - colour).max(-1) < 9 for colour in colours)], axis=0)


class Segmenter:
    """Finds things by their colour, the face as the skin of the picture's upper part, the legs as that of its lowest."""

    def __init__(self, directory=None):
        pass

    def mask(self, image, phrase):
        skin = phrase in ("face", "leg")
        on = of_colour(image, *COLOURS["skin" if skin else phrase]) if skin or phrase in COLOURS else np.zeros(image.size[::-1], bool)
        if phrase == "leg":
            on[:round(0.7 * len(on))] = False
        height, width = student().picture.shape[:2]
        if phrase == "face" and abs(image.width / image.height - width / height) < 0.03:     # all of the picture, at any size
            on[len(on) // 3:] = False
        return Image.fromarray(np.uint8(on) * 255)


class Joints(Pose):
    """No joints are found: how large the figure is, is told by its height."""

    def __init__(self, path):
        pass

    def keypoints(self, image, box):
        return np.zeros((17, 2)), np.zeros(17)


class Model:
    """Draws `pictures` in turn, each where the plan at work wants it."""

    def __init__(self, *pictures):
        self.pictures, self.asked, self.box = list(pictures), [], None

    def load(self, variant):
        pass

    def unload(self):
        pass

    def generate(self, variant, args, seed, progress, check_cancelled):
        with Image.open(args["reference"]["path"]) as shown:
            self.asked.append(dict(args, shown=shown.convert("RGB").copy(), from_seed=seed))
        progress(1, 1, 0.5)
        size, picture = (args["width"], args["height"]), self.pictures.pop(0)
        if "_let_go" in args:
            picture = picture.crop(self.box)
        return SimpleNamespace(image=picture.resize(size, Image.LANCZOS), steps=1, guidance=1.0, negative_prompt="", let_go=None, drawn=None)


def redrawn(colours, *without):
    """The student without the shapes `without`, in other `colours` (old: new)."""
    real = Drawing.add

    def add(self, name, colour, *args, **more):
        if name not in without:
            real(self, name, colours.get(colour, colour), *args, **more)

    with patch.object(Drawing, "add", add):
        return Image.fromarray(student().picture)


def with_a_tail(picture, ground=GROUND):
    """`picture` with hair hanging out from under the clothes at the left, on another `ground`; and where that hair is."""
    tail = Image.new("L", picture.size)
    ImageDraw.Draw(tail).polygon([(188, 560), (216, 560), (210, 700), (178, 790)], fill=255)
    picture.paste(HAIR, mask=tail)
    pixels = np.asarray(picture)
    return Image.fromarray(np.where((pixels == GROUND).all(-1, keepdims=True), np.uint8(ground), pixels)), np.asarray(tail) > 0


def girl(*wings, coated=False):
    """A girl with a wing between each two points; a coat may hang in front of them."""
    picture = Image.new("RGB", (768, 1024), GROUND)
    draw = ImageDraw.Draw(picture)
    for points in wings:
        draw.line(points, fill=WING, width=50)
    draw.rectangle([330, 150, 420, 900], fill=SHIRT)
    draw.rectangle([340, 60, 410, 149], fill=SKIN)
    if coated:
        draw.rectangle([280, 250, 490, 700], fill=COAT)
    return picture


def girls_tools(draw):
    finds = dict(face=[SKIN], wings=[WING], person=[SKIN, SHIRT, COAT])
    return SimpleNamespace(draw=draw, release=lambda: None, joints=lambda picture: None, find=lambda picture, phrases: {
        phrase: of_colour(picture, *finds.get(phrase, [(1, 2, 3)])) for phrase in phrases})


class ChangeTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name in ("sam3", "pose"):
            (self.folder / name).mkdir()
        (self.folder / "sam3/config.json").write_text("{}")
        (self.folder / "pose/joints.onnx").write_bytes(b"")
        for target, new in (("worker.SEGMENT_MODEL", self.folder / "sam3"), ("worker.POSE_MODEL", self.folder / "pose/joints.onnx"),
                            ("aigc_engine.segment.Segmenter", Segmenter), ("aigc_engine.pose.Pose", Joints)):
            self.enterContext(patch(target, new))
        self.enterContext(patch("aigc_engine.upscale.present", return_value=False))
        self.enterContext(patch("worker.qwen_edit.present", return_value=True))
        self.drawing = student()
        self.was = Image.fromarray(self.drawing.picture)
        self.was.save(self.folder / "still.png")

    def change(self, model, **change):
        """The image event of the change, and the picture it names."""
        real = hair_clothes.Plan.start

        def start(plan, draft=False):
            model.box = plan.box
            return real(plan, draft)

        queue, events = Queue(), []
        worker = Worker(model, queue.put)
        thread = Thread(target=worker.run, daemon=True)
        with patch.object(hair_clothes.Plan, "start", start):
            thread.start()
            worker.receive(json.dumps(dict(
                cmd="generate", id="a", model="moss", quality=False, prompt="", width=560, height=896, count=1, seed=7, steps=None,
                output_dir=str(self.folder / "out"), edit_model="qwen", change=change,
                reference=dict(path=str(self.folder / "still.png"), edit_lora="edit"))))
            while not events or events[-1]["event"] not in ("done", "error"):
                events.append(queue.get(timeout=30))
            worker.receive(json.dumps(dict(cmd="shutdown", id="z")))
            thread.join(5)
        self.assertEqual([event for event in events if event["event"] == "error"], [])
        self.progress = [(event.get("part", 1), event.get("parts", 1)) for event in events if event["event"] == "progress"]
        event, = [event for event in events if event["event"] == "image"]
        with Image.open(event["path"]) as image:
            return event["change"], image.convert("RGB")

    def mask(self, name, mask):
        Image.fromarray(np.uint8(mask) * 255).save(self.folder / f"{name}.png")
        return str(self.folder / f"{name}.png")

    def apart(self, picture, other):
        return np.abs(np.asarray(picture).astype(int) - np.asarray(other).astype(int)).max(-1)

    def share(self, mask, name):
        shape = pose_change._shrunk(self.drawing.shapes[name], 1 if name == "strand" else 3)
        return (mask & shape).sum() / shape.sum()

    def test_new_clothes_and_nothing_else(self):
        model = Model(redrawn({SHIRT: DRESS, SCARF: DRESS, GLOVE: SKIN}, "fringe"))
        told, done = self.change(model, clothes="a plain teal dress")
        self.assertEqual(told, dict(clothes=dict(whole=False)))
        self.assertEqual(done.size, self.was.size)
        off = self.apart(done, self.was)
        self.assertGreater(self.share(of_colour(done, DRESS), "body"), 0.97)
        self.assertGreater(self.share(of_colour(done, SKIN), "hand"), 0.9)          # no word of gloves: bare hands
        self.assertGreater(self.share(of_colour(done, GROUND, HAIR), "fringe"), 0.9)
        for name in ("face", "back hair", "top hair", "strand", "lock", "bag", "case", "ribbon"):
            with self.subTest(name):
                self.assertLess(self.share(off > 6, name), 0.03)
        asked, = model.asked
        self.assertIn("a plain teal dress", asked["prompt"])
        self.assertIn("nothing on her head", asked["prompt"])
        self.assertIn("no gloves", asked["prompt"])
        shown = np.asarray(asked["shown"].resize((model.box[2] - model.box[0], model.box[3] - model.box[1]))).astype(int)
        scarf = pose_change._shrunk(self.drawing.shapes["scarf"], 9)[model.box[1]:model.box[3], model.box[0]:model.box[2]]
        self.assertLess(np.ptp(shown[scarf], axis=-1).max(), 40)                    # its red is not shown to the model
        self.assertEqual(self.progress, [(1, 1)])

    def test_new_clothes_leave_her_wing_as_it_is_with_what_hangs_on_it(self):
        def drawn_on(picture, *shapes):
            masks = []
            for points, colour in shapes:
                mask = Image.new("L", picture.size)
                ImageDraw.Draw(mask).polygon(points, fill=255)
                picture.paste(colour, mask=mask)
                masks.append(np.asarray(mask) > 0)
            return masks

        wing, cap, gem, buckle = ([(190, 560), (60, 520), (30, 700), (120, 650), (184, 630)], [(60, 520), (90, 529), (80, 560), (52, 556)],
                                  [(26, 716), (40, 716), (40, 744), (26, 744)], [(250, 560), (290, 560), (290, 590), (250, 590)])
        gold = (200, 160, 60)
        masks = drawn_on(self.was, (wing, WING), (cap, gold), (gem, gold), (buckle, gold))
        masks[0][:, 120:] = False
        self.was.save(self.folder / "still.png")
        grey = (217, 217, 217)
        with patch.dict(COLOURS, wings=(WING,), person=(*COLOURS["person"], WING, gold)):
            for body in ("wings", ""):
                drawn = redrawn({SHIRT: DRESS, SCARF: DRESS, GLOVE: SKIN}, "fringe")
                drawn_on(drawn, (wing, grey), (cap, grey), (gem, grey))
                model = Model(drawn)
                _, done = self.change(model, clothes="a plain teal dress", **({"body": body} if body else {}))
                self.assertGreater(self.share(of_colour(done, DRESS), "body"), 0.97)
                asked, = model.asked
                self.assertEqual("Her wings" in asked["prompt"], bool(body))
                off = self.apart(done, self.was)
                kept = [bool((off[pose_change._shrunk(mask, 4)] < 9).mean() > 0.95) for mask in masks]
                with self.subTest(body=body):     # beside her old clothes it is drawn over; the buckle on them goes with them
                    self.assertEqual(kept, [True, True, True, False] if body else [False] * 4)

    def test_hair_that_comes_out_from_under_the_old_clothes_stays_whole(self):
        drawn, tail = with_a_tail(redrawn({SHIRT: DRESS, SCARF: DRESS, GLOVE: SKIN}, "fringe"))
        _, done = self.change(Model(drawn), clothes="a plain teal dress")
        self.assertGreater(of_colour(done, HAIR)[pose_change._shrunk(tail, 2)].mean(), 0.97)

    def test_clothes_that_hide_how_she_is_built_go_for_a_plain_suit_first(self):
        grey = (128, 128, 130)
        suited, tail = with_a_tail(redrawn({SHIRT: grey, SCARF: grey, GLOVE: SKIN, CAP: HAIR}, "fringe"), ground=(0, 164, 60))
        model = Model(suited, redrawn({SHIRT: DRESS, SCARF: DRESS, GLOVE: SKIN, CAP: HAIR}, "fringe"))
        with (patch("aigc_engine.figure_change._hides_her", return_value=True),
              patch.object(hair_clothes, "clothes", wraps=hair_clothes.clothes) as planned):
            told, done = self.change(model, clothes="a plain teal dress")
        self.assertEqual(told, dict(clothes=dict(whole=False)))
        self.assertGreater(self.share(of_colour(done, DRESS), "body"), 0.97)
        held = planned.call_args.kwargs["body"]      # her legs are not: a long skirt has to hide them
        self.assertGreater(self.share(held, "body"), 0.9)
        self.assertLess(self.share(held, "legs"), 0.05)
        plain, asked = model.asked
        self.assertEqual(plain["prompt"], hair_clothes.plain_instruction())
        self.assertLess(self.apart(plain["shown"], self.was.resize(plain["shown"].size, Image.LANCZOS)).max(), 1)   # all of her as she is
        self.assertEqual(plain["_let_go"].getextrema(), (252, 252))         # all is held to what is shown for the first step
        size = model.box[2] - model.box[0], model.box[3] - model.box[1]
        shown, held = (asked[name].resize(size, Image.NEAREST) for name in ("shown", "_let_go"))
        body = pose_change._shrunk(self.drawing.shapes["body"], 9)[model.box[1]:model.box[3], model.box[0]:model.box[2]]
        beside = of_colour(shown, GROUND) & pose_change._grown(body, 24)
        self.assertEqual((np.median(np.asarray(held)[body]), np.median(np.asarray(held)[beside])), (252, 255))  # then only her body is
        # The model sees nothing of where the old clothes ended: one ground, and the hair whole.
        tail = pose_change._shrunk(tail, 3)[model.box[1]:model.box[3], model.box[0]:model.box[2]]
        self.assertGreater(of_colour(shown, HAIR)[tail].mean(), 0.97)
        under = pose_change._grown(body, 20) & ~pose_change._grown(body, 10) & (self.apart(shown, Image.new("RGB", size, GROUND)) < 30)
        self.assertLess(np.quantile(self.apart(shown, Image.new("RGB", size, GROUND))[under], 0.9), 5)
        self.assertGreater(of_colour(shown, grey)[body & ~pose_change._grown(tail, 6)].mean(), 0.97)
        self.assertIn("drawn over that very body", asked["prompt"])
        self.assertNotIn("sketch", asked["prompt"])
        self.assertEqual(self.progress, [(1, 2), (2, 2)])

    def test_a_plain_suit_that_keeps_some_of_the_skirt_is_drawn_once_more(self):
        plum = (150, 90, 160)
        left, suited = (redrawn({SHIRT: colour, SCARF: colour, GLOVE: SKIN, CAP: HAIR}, "fringe") for colour in (plum, SUIT))
        dressed = redrawn({SHIRT: DRESS, SCARF: DRESS, GLOVE: SKIN, CAP: HAIR}, "fringe")
        with patch("aigc_engine.figure_change._hides_her", return_value=True), patch.dict(COLOURS, skirt=(plum,)):
            for plain, body in ((suited, True), (left, False)):     # when some is left again, the clothes are drawn without one
                with self.subTest(body=body), patch.object(hair_clothes, "clothes", wraps=hair_clothes.clothes) as planned:
                    model = Model(left, plain, dressed)
                    _, done = self.change(model, clothes="a plain teal dress")
                    self.assertGreater(self.share(of_colour(done, DRESS), "body"), 0.97)
                    self.assertEqual("plain" in planned.call_args.kwargs, body)
                    first, second, asked = model.asked
                    self.assertEqual((first["prompt"], first["_let_go"].getextrema()), (second["prompt"], (252, 252)))
                    self.assertEqual(second["_let_go"].getextrema(), (255, 255))    # nothing of the picture is held any more
                    self.assertEqual((second["from_seed"] - first["from_seed"], asked["from_seed"] - first["from_seed"]), (1000, 0))
                    self.assertEqual("drawn over that very body" in asked["prompt"], body)
                    self.assertEqual(self.progress, [(1, 2), (2, 3), (3, 3)])
            for plain, body in ((suited, True), (left, False)):
                with self.subTest(body=body, whole=True):
                    model = Model(left, plain, dressed)
                    self.change(model, clothes="a plain teal dress", whole=True)
                    asked = model.asked[-1]
                    self.assertEqual("The plain grey suit she wears" in asked["prompt"], body)
                    self.assertLess(self.apart(asked["shown"], (plain if body else self.was).resize(asked["shown"].size, Image.LANCZOS)).mean(), 8)
                    self.assertEqual(self.progress, [(1, 2), (2, 3), (3, 3)])

    def test_the_plain_suit_leaves_nothing_on_her_head_nor_a_skirt(self):
        said = hair_clothes.plain_instruction()
        gone, kept = said.split("leave no fabric of the old clothes")
        self.assertIn("hat and head accessories", gone)
        self.assertIn("skirt, apron", gone)
        self.assertIn("Draw in full both legs", kept)
        self.assertIn("expression, hair, pose", kept)
        self.assertNotIn("head accessories", kept)

    def test_when_clothes_hide_how_she_is_built(self):
        points, sure, asked = np.float32([(0, 0)] * 17), np.full(17, 0.9), []
        points[[11, 13, 15, 12, 14, 16]] = (320, 460), (320, 640), (320, 820), (240, 460), (240, 640), (240, 820)
        legs = np.zeros(self.drawing.picture.shape[:2], bool)

        def find(image, phrases):
            asked.append(phrases)
            return {phrase: legs for phrase in phrases}

        def hides(joints=(points, sure)):
            return figure_change._hides_her(self.was, joints, figure_change.Tools(None, find, None, None))

        for top, hidden in ((760, True), (560, False), (500, False)):   # skirts to the ankles, above the knees, and shorter
            legs[:] = False
            legs[top:830, 200:360] = True
            self.assertEqual(hides(), hidden, top)
        self.assertEqual(asked, [("leg",)] * 3)
        legs[:] = False
        unsure, below = sure.copy(), points.copy()
        unsure[15], below[16] = 0.1, (240, 930)
        for joints in (None, (points, unsure), (below, sure)):          # no legs to tell by: nothing is looked for
            self.assertFalse(hides(joints))
        self.assertEqual(len(asked), 3)

    def test_the_tip_of_the_old_clothes_on_a_thing_goes_with_them(self):
        picture, tip, mark, amber = np.asarray(self.was).copy(), np.s_[509:515, 385:425], np.s_[540:556, 470:488], (200, 160, 60)
        picture[tip] = picture[mark] = amber   # nothing is found on either; the mark is the thing's own
        self.was = Image.fromarray(picture)
        self.was.save(self.folder / "still.png")
        _, done = self.change(Model(redrawn({SHIRT: DRESS, SCARF: DRESS, GLOVE: SKIN}, "fringe")), clothes="a plain teal dress")
        self.assertGreater(of_colour(done, BAG)[tip].mean(), 0.85)
        self.assertGreater(of_colour(done, amber)[mark].mean(), 0.9)

    def test_words_of_gloves_and_a_hat_keep_the_places(self):
        model = Model(redrawn({SHIRT: DRESS, SCARF: DRESS}))
        self.change(model, clothes="\u84dd\u8272\u8fde\u8863\u88d9\u3001\u767d\u624b\u5957\u3001\u8349\u5e3d")
        self.assertNotIn("no gloves", model.asked[0]["prompt"])
        self.assertNotIn("on her head", model.asked[0]["prompt"])

    def test_an_arm_before_the_face_stays_one_in_another_sleeve(self):
        done = figure_change.Changed(None)
        figure_change._lay_over(done, np.zeros((1, 4), bool))
        self.assertIsNone(done.over)
        figure_change._lay_over(done, np.array([[True, False, False, False]]))
        self.assertEqual(np.asarray(done.over).tolist(), [[255, 0, 0, 0]])
        done.over = Image.fromarray(np.uint8([[0, pose_change.ARM_OFF, pose_change.ARM_BEFORE, pose_change.ARM_OFF]]))
        figure_change._lay_over(done, np.array([[True, True, True, False]]))
        self.assertEqual(np.asarray(done.over).tolist(), [[255, 160, 224, 128]])

    def new_hair(self):
        colours = {HAIR: BLACK, HAIR_DARK: BLACK_DARK, RIBBON: BLACK}
        return Model(redrawn(colours), redrawn(colours, "strand", "lock"))

    def test_new_hair_and_nothing_else(self):
        eyes = np.zeros(self.drawing.picture.shape[:2], bool)
        eyes[176:206, 236:324] = True
        cover = pose_change._grown(self.drawing.shapes["face"] | self.drawing.shapes["front lock"], 6)
        model = self.new_hair()
        told, done = self.change(model, hair="black hair", cover=self.mask("cover", cover), moves=self.mask("moves", eyes))
        off = self.apart(done, self.was)
        for name in ("back hair", "top hair", "front lock"):
            with self.subTest(name):
                self.assertGreater(self.share(np.asarray(done.convert("L")) < 90, name), 0.95)
        for name in ("strand", "lock"):
            with self.subTest(name):
                self.assertGreater(self.share(of_colour(done, GROUND, SHIRT, SCARF), name), 0.9)
        for name in ("face", "body", "bag", "case", "hand", "legs"):
            with self.subTest(name):
                self.assertLess(self.share(off > 6, name), 0.05)
        # The colour by the old lightness, dark to light
        table = np.array(told["hair"].pop("table"))
        self.assertEqual(table.shape, (256, 3))
        self.assertLess(np.abs(table[round(float(np.dot(HAIR, (0.299, 0.587, 0.114))))] - BLACK).max(), 14)
        with Image.open(told.pop("over")) as image:
            over = np.asarray(image) == 255
            self.assertEqual(set(np.unique(image)), {0, 255})
        with Image.open(told.pop("tint")) as image:
            tint = np.asarray(image) > 127
        self.assertEqual(told, dict(hair=dict(whole=False)))
        self.assertFalse((over & (eyes | ~cover)).any())
        self.assertFalse(((off > 6) & cover & ~eyes & ~over).any())
        lock = self.drawing.shapes["front lock"] & eyes
        self.assertGreater((tint & lock).sum() / lock.sum(), 0.95)
        self.assertLess((tint & self.drawing.shapes["face"]).sum() / self.drawing.shapes["face"].sum(), 0.12)
        draft, drawing = model.asked
        self.assertLess(draft["width"] * draft["height"], drawing["width"] * drawing["height"] + 1)
        self.assertIn("keep their shape", drawing["prompt"])
        self.assertEqual(self.progress, [(1, 2), (2, 2)])

    def test_a_strand_before_the_eyes_keeps_its_own_edge(self):
        eyes = np.zeros(self.drawing.picture.shape[:2], bool)
        eyes[176:206, 236:324] = True
        model, lock = self.new_hair(), self.drawing.shapes["front lock"]
        ImageDraw.Draw(model.pictures[-1]).polygon([(267, 150), (293, 150), (283, 226), (281, 226)], fill=BLACK)      # drawn a little broader
        _, done = self.change(model, hair="black hair", moves=self.mask("moves", eyes))
        dark, rows = np.asarray(done.convert("L")) < 90, np.indices(lock.shape)[0]
        beside = pose_change._grown(lock, 3) & ~pose_change._grown(lock, 1) & (rows > 180) & (rows < 202)
        self.assertGreater(beside.sum(), 60)
        self.assertLess(dark[beside].mean(), 0.05)
        self.assertGreater(self.share(dark, "front lock"), 0.95)

    def test_what_hangs_on_the_new_hair_over_the_ground_comes_with_it(self):
        model, bow = self.new_hair(), (200, 40, 160)                                # nothing is found on the bow
        for picture in model.pictures:
            pen = ImageDraw.Draw(picture)
            pen.polygon([(438, 300), (480, 310), (486, 380), (470, 380)], fill=BLACK)
            pen.ellipse((466, 374, 490, 398), fill=bow)
        drawn = of_colour(model.pictures[-1], bow)
        _, done = self.change(model, hair="a black ponytail with a bow")
        self.assertGreater((of_colour(done, bow) & drawn).sum() / drawn.sum(), 0.7)

    def test_a_strap_seen_from_under_the_old_hair_keeps_its_colour(self):
        model, edge = Model(*(redrawn({HAIR: BLACK, HAIR_DARK: BLACK_DARK, RIBBON: BLACK}, "strand", "lock", "loop", "back hair")
                              for _ in range(2))), (48, 134, 200)                    # nothing is found on the edge of the strap
        for picture in model.pictures:
            pen = ImageDraw.Draw(picture)
            pen.polygon([(330, 130), (372, 130), (408, 290), (372, 300), (345, 200)], fill=BLACK)
            pen.polygon([(372, 300), (408, 290), (408, 301), (372, 311)], fill=edge)
            pen.polygon([(372, 304), (408, 294), (408, 301), (372, 311)], fill=DRESS)
        drawn = of_colour(model.pictures[-1], edge)
        _, done = self.change(model, hair="short black hair")
        self.assertGreater((of_colour(done, edge) & drawn).sum() / drawn.sum(), 0.7)

    def test_what_was_seen_between_the_old_strands_goes_with_them(self):
        pen = ImageDraw.Draw(self.was)
        patch_, scrap, end = np.s_[460:486, 134:160], np.s_[400:417, 134:154], np.s_[561:564, 146:168]    # all on the hair behind her
        pen.rectangle((134, 460, 159, 485), fill=SHIRT)
        pen.rectangle((134, 400, 153, 416), fill=CAP)
        pen.rectangle((146, 561, 190, 563), fill=(200, 150, 60))                   # found as nothing
        self.was.save(self.folder / "still.png")
        colours = {HAIR: BLACK, HAIR_DARK: BLACK_DARK, RIBBON: BLACK}
        model = Model(redrawn(colours), redrawn(colours, "strand", "lock", "loop", "back hair"))
        _, done = self.change(model, hair="short black hair")
        for place in (patch_, scrap, end):
            self.assertGreater(of_colour(done, GROUND)[place].mean(), 0.9)

    def test_an_end_found_as_hair_goes_though_the_plan_has_it_not(self):
        picture = np.full((200, 300, 3), GROUND, np.float32)
        gone, end, other = (np.zeros((200, 300), bool) for _ in range(3))
        gone[20:180, 40:120] = end[90:130, 124:130] = other[20:60, 124:130] = True      # both beside the old hair, and mostly of its lines
        for mask in (end, other):
            picture[mask] = (40, 36, 48)
            picture[mask & (np.arange(300) % 3 == 0)] = HAIR
        was = picture.copy()
        was[gone] = HAIR
        plan = SimpleNamespace(figure=Figure(was, dict(hair=gone | end), 1.0), picture=picture, gone=gone, taken=np.zeros((200, 300), np.float32))
        hair_clothes._without_ends(plan)
        self.assertLess(np.abs(plan.picture - GROUND)[end].max(), 2)
        self.assertGreater(np.abs(plan.picture - GROUND)[other].max(-1).min(), 40)

    def test_fine_strands_of_the_old_hair_go_where_nothing_found_them(self):
        picture = np.full((200, 300, 3), GROUND, np.float32)
        gone, bag, loose, out, string = (np.zeros((200, 300), bool) for _ in range(5))
        gone[20:180, 40:120] = bag[60:150, 124:180] = True
        loose[30:32, 132:170] = True                                      # a little way off the old hair
        out[40:60, 126:128] = string[40:60, 150:152] = True               # both stick out of the bag, one of them faint
        picture[bag] = COAT
        for mask, much in ((loose, 0.25), (out, 0.25), (string, 1)):
            picture[mask] = (1 - much) * np.float32(GROUND) + much * np.float32(HAIR)
        was = picture.copy()
        was[gone] = HAIR
        plan = SimpleNamespace(figure=Figure(was, dict(hair=gone), 1.0), picture=picture, gone=gone, taken=np.zeros((200, 300), np.float32))
        hair_clothes._without_ends(plan)
        off = np.abs(plan.picture - GROUND).max(-1)
        self.assertLess(off[loose].max(), 2)
        self.assertLess(off[out & (np.arange(200) < 56)[:, None]].max(), 2)
        self.assertGreater(off[string].min(), 40)
        self.assertLess(np.abs(plan.picture - COAT)[bag].max(), 2)

    def test_the_draft_tells_hair_from_clothes_of_its_colour(self):
        cloth, both = (tuple(np.add(HAIR, more).tolist()) for more in ((10, 0, 0), (0, 0, 12)))
        wisp, coat, lining = (100, 556, 158, 660), (240, 450, 300, 540), (150, 420, 206, 510)       # found as clothes, as clothes, as both
        colours = {HAIR: BLACK, HAIR_DARK: BLACK_DARK, RIBBON: BLACK}
        model = Model(redrawn(colours), redrawn(colours, "strand", "lock", "loop", "back hair"))
        for picture, shown in ((self.was, (wisp, coat, lining)), *((picture, (coat, lining)) for picture in model.pictures)):
            for place in shown:
                ImageDraw.Draw(picture).rectangle(place, fill=both if place == lining else cloth)
        self.was.save(self.folder / "still.png")
        finds = dict(clothes=(cloth, both), hair=(both,), person=(cloth, both))
        with patch.dict(COLOURS, {phrase: (*COLOURS[phrase], *more) for phrase, more in finds.items()}):
            _, done = self.change(model, hair="short black hair")
        seen, box = self.was.copy(), model.box
        seen.paste(model.asked[1]["shown"].resize((box[2] - box[0], box[3] - box[1])), box[:2])
        inside = {place: np.s_[place[1] + 6:place[3] - 5, place[0] + 6:place[2] - 5] for place in (wisp, coat, lining)}
        self.assertGreater((np.asarray(seen.convert("L")) < 90)[inside[wisp]].mean(), 0.98)           # as black as the rest of her hair
        self.assertGreater(of_colour(done, GROUND)[inside[wisp]].mean(), 0.98)
        for place in (coat, lining):
            for picture in (seen, done):
                self.assertGreater((self.apart(picture, self.was)[inside[place]] < 9).mean(), 0.98)

    def test_an_end_of_the_old_hair_found_as_nothing_goes_with_it(self):
        end = [(94, 534), (108, 534), (110, 600), (90, 648)]
        pen = ImageDraw.Draw(self.was)
        pen.polygon(end, fill=(164, 134, 202))
        pen.rectangle((560, 700, 580, 730), fill=(164, 134, 202))                  # far from her hair: no end of it
        self.was.save(self.folder / "still.png")
        there = Image.new("L", self.was.size)
        ImageDraw.Draw(there).polygon(end, fill=255)
        there = np.asarray(there) > 0
        _, done = self.change(self.new_hair(), hair="black hair")
        self.assertTrue(of_colour(done, GROUND)[there].all())
        self.assertFalse(of_colour(done, GROUND)[702:729, 562:579].any())

    def test_a_tail_in_the_colours_of_her_hair_stays(self):
        end = (166, 132, 206)
        self.was, tail = with_a_tail(self.was)
        pixels = np.asarray(self.was).copy()
        pixels[tail & (np.indices(tail.shape)[0] > 660)] = end                     # only this is found as a tail, and all of it as hair
        self.was = Image.fromarray(pixels)
        self.was.save(self.folder / "still.png")
        with patch.dict(COLOURS, hair=(*COLOURS["hair"], end), person=(*COLOURS["person"], end), tail=(end,)):
            for body in ("demon horns, fox tail", ""):
                model = self.new_hair()
                _, done = self.change(model, hair="black hair", **({"body": body} if body else {}))
                stays = (self.apart(done, self.was)[pose_change._shrunk(tail, 2)] < 9).mean()
                with self.subTest(body=body):
                    self.assertTrue(stays > 0.97 if body else stays < 0.1, stays)
                    self.assertEqual("her demon horns, her fox tail, and" in model.asked[-1]["prompt"], bool(body))
                    self.assertGreater(self.share(np.asarray(done.convert("L")) < 90, "back hair"), 0.95)

    def test_the_ears_on_her_head_stay_and_the_hair_between_them_does_not(self):
        ear, bun, black = (112, 86, 150), (158, 128, 198), (64, 60, 76)
        ears = [[(196, 150), (150, 60), (140, 190), (178, 230)], [(364, 150), (410, 60), (420, 190), (382, 230)]]
        shapes = {}

        def with_ears(picture, colour, tuft):
            for name, points, fill in (("left ear", ears[0], colour), ("right ear", ears[1], colour),
                                       ("bun", [(240, 92), (250, 40), (310, 40), (320, 92), (280, 72)], tuft)):
                ImageDraw.Draw(picture).polygon(points, fill=fill)
                shape = Image.new("L", picture.size)
                ImageDraw.Draw(shape).polygon(points, fill=255)
                shapes[name] = pose_change._shrunk(np.asarray(shape) > 0, 3 if name == "bun" else 11)   # an edge on hair is drawn with it
            return picture

        self.was = with_ears(self.was, ear, bun)
        self.was.save(self.folder / "still.png")
        head = shapes["left ear"] | shapes["right ear"] | shapes["bun"]
        moves, cover = np.zeros(head.shape, bool), np.zeros(head.shape, bool)
        moves[30:150, 130:200] = moves[180:206, 240:320] = True                    # the left ear is up in another picture; and her eyes
        cover[20:260, 120:440] = True
        # All three are found as something worn on her head, and as hair.
        with patch.dict(COLOURS, hair=(*COLOURS["hair"], ear, bun, black), headwear=(RIBBON, ear, bun), person=(*COLOURS["person"], ear, bun, black),
                        **{"animal ears": (ear,)}):
            for body in ("animal ears", ""):
                model = self.new_hair()
                model.pictures = [with_ears(picture, black, BLACK) for picture in model.pictures]
                told, done = self.change(model, hair="black hair", cover=self.mask("cover", cover), moves=self.mask("moves", moves),
                                         **({"body": body} if body else {}))
                off = self.apart(done, self.was)
                with self.subTest(body=body), Image.open(told["over"]) as over:
                    over = np.asarray(over) == 255
                    for name in ("left ear", "right ear"):                             # hair, when nobody says she has them
                        self.assertEqual((off > 6)[shapes[name]].mean() < 0.03, bool(body))
                    self.assertGreater((off > 60)[shapes["bun"]].mean(), 0.95)
                    # The raised ear is covered by the one that stays, what moves at her eyes is not.
                    self.assertEqual(over[40:140, 135:195].mean() > 0.97, bool(body))
                    self.assertFalse(over[180:206, 240:320].any())

    def test_the_drawing_is_put_right_before_it_is_laid_back(self):
        model, lock, back = self.new_hair(), self.drawing.shapes["lock"], self.drawing.shapes["back hair"]
        picture = np.asarray(model.pictures[1]).copy()
        tip, edge = lock & (np.indices(lock.shape)[0] > 585), back & (np.indices(lock.shape)[1] < 126)
        picture[tip], picture[edge] = np.add(BLACK, 11), (75, 40, 85)   # an old tip nothing leads to; an edge in a wrong hue
        model.pictures[1] = Image.fromarray(picture)
        _, done = self.change(model, hair="black hair")
        self.assertGreater(self.share(of_colour(done, GROUND), "lock"), 0.9)
        self.assertLess(np.median(np.ptp(np.asarray(done).astype(int)[edge], axis=-1)), 25)

    def test_the_shade_of_the_old_hair_goes_with_it(self):
        shade = (212, 208, 216)
        ImageDraw.Draw(self.was).line([(207, 330), (186, 590)], fill=shade, width=2)
        self.was.save(self.folder / "still.png")
        there = of_colour(self.was, shade)
        self.assertGreater(there.sum(), 300)
        _, done = self.change(self.new_hair(), hair="black hair")
        self.assertLess((of_colour(done, shade) & there).sum() / there.sum(), 0.1)

    def test_the_drawing_gives_all_that_lies_right_beside_the_old_hair(self):
        real, seen = hair_clothes._finish, []

        def finish(plan, laid, theirs, ours):
            seen.append((plan.rim[laid.at] & laid.let & ~ours).sum() / plan.rim.sum())
            real(plan, laid, theirs, ours)

        with patch.object(hair_clothes, "_finish", finish):
            self.change(self.new_hair(), hair="black hair")
        self.assertEqual(seen, [0])

    def test_a_loose_bit_beside_the_figure_goes_though_a_faint_haze_joins_them(self):
        picture = np.full((200, 200, 3), GROUND, np.float32)
        picture[20:180, 100:160] = HAIR
        at, on = np.s_[0:200, 0:200], np.any(picture != GROUND, axis=-1)
        plan = SimpleNamespace(figure=Figure(picture, {}, 1.0), base=picture, gone=np.zeros_like(on), picture=None, taken=None)
        drawn = picture.copy()
        drawn[60:64, 60:80] = HAIR
        drawn[60:64, 80:100] = 0.88 * np.float32(GROUND) + 0.12 * np.float32(HAIR)
        drawn[150:153, 40:43] = 0.8 * np.float32(GROUND) + 0.2 * np.float32(HAIR)    # a speck, hardly there
        share = figure_share(drawn, np.float32(GROUND))
        laid = SimpleNamespace(at=at, base=picture, d=drawn, share=share, now=share > 0.5, before=on, gone=~on, let=~on)
        hair_clothes._finish(plan, laid, on, ~on)
        self.assertLess(np.abs(plan.picture[58:66, 56:80] - GROUND).max(), 3)
        self.assertLess(np.abs(plan.picture[148:155, 38:45] - GROUND).max(), 3)
        self.assertLess(np.abs(plan.picture[24:176, 104:156] - HAIR).max(), 3)

    def laid(self, base, drawn, gone, **more):
        """A plan and what `hair_clothes._laid` makes of these pictures, all of it let go."""
        figure, share = Figure(base, {}, 1.0), figure_share(drawn, np.float32(GROUND))
        none = np.zeros(gone.shape, bool)
        plan = SimpleNamespace(figure=figure, base=base, gone=gone, fringe=none, tied=none, picture=None, taken=None)
        return plan, SimpleNamespace(**dict(dict(at=np.s_[:, :], base=base, d=drawn.copy(), share=share, now=share > 0.5, before=figure.on,
                                                 gone=gone, let=~none, found=dict(hair=none)), **more))

    def test_an_edge_keeps_its_line_where_the_drawing_ends_before_it(self):
        base, drawn = (np.full((160, 240, 3), GROUND, np.float32) for _ in range(2))
        base[20:140, 98:200], base[20:140, 98:100], base[20:140, 20:60] = SHIRT, (30, 30, 34), HAIR
        drawn[20:140, 100:200] = SHIRT
        gone, x = np.zeros((160, 240), bool), np.indices((160, 240))[1]
        gone[20:140, 20:60] = True
        plan, laid = self.laid(base, drawn, gone)
        hair_clothes._finish(plan, laid, x > 100, x < 99)
        self.assertLess(np.abs(plan.picture[26:134, 96:104] - base[26:134, 96:104]).max(), 40)
        self.assertLess(np.abs(plan.picture[26:134, :90] - GROUND).max(), 3)

    def test_an_old_tip_the_drawing_shows_again_goes(self):
        base = np.full((120, 200, 3), GROUND, np.float32)
        base[10:110, 100:180], base[10:110, 100:102] = SKIN, (60, 30, 30)
        base[40:70, 70:98], base[40:70, 98:100] = HAIR, (60, 40, 70)
        gone = np.zeros((120, 200), bool)
        gone[40:70, 60:100] = True
        plan, laid = self.laid(base, base, gone)
        hair_clothes._without_copies(plan, laid)
        self.assertLess(np.abs(laid.d[36:74, 66:96] - GROUND).max(), 3)
        self.assertEqual(laid.now[42:68, 72:96].max(), 0)
        self.assertLess(np.abs(laid.d[44:66, 100:140] - base[44:66, 100:140]).max(), 60)     # the skin and its line stay
        self.assertLess(np.abs(laid.d[44:66, 103:140] - base[44:66, 103:140]).max(), 3)
        plan, laid = self.laid(base, base, gone, found=dict(hair=gone))                       # found: new hair hangs there too
        hair_clothes._without_copies(plan, laid)
        self.assertLess(np.abs(laid.d - base).max(), 1)

    def test_a_tip_has_the_hues_of_the_hair(self):
        ground, purple, bow = np.float32(GROUND), (70, 10, 80), (90, 130, 210)
        drawn = np.full((300, 300, 3), GROUND, np.float32)
        drawn[20:200, 60:240] = BLACK
        drawn[200:230, 100:112], drawn[60:110, 200:236] = purple, bow
        drawn[120:180, 150:153] = 0.4 * ground + 0.6 * np.float32(BLACK)     # a gap, half open
        hair = (drawn != ground).any(-1)
        plan, laid = self.laid(np.full_like(drawn, GROUND), drawn, hair)
        hair_clothes._in_its_colours(plan, laid, hair)
        self.assertLess(np.ptp(laid.d[204:226, 102:110], axis=-1).max(), 30)
        self.assertLess(np.ptp(laid.d[124:176, 151], axis=-1).max(), 40)
        self.assertGreater(laid.share[124:176, 151].min(), 0.99)
        self.assertLess(np.abs(laid.d[66:104, 206:230] - bow).max(), 3)      # a ribbon is broader than that
        self.assertLess(np.abs(laid.d[~hair] - GROUND).max(), 1)
        plan.figure.ground = np.float32([200, 200, 200])
        laid.d = drawn.copy()
        hair_clothes._in_its_colours(plan, laid, hair)
        self.assertEqual(np.abs(laid.d - drawn).max(), 0)

    def test_a_broad_place_that_fades_into_the_ground_is_the_ground(self):
        key, blue, cyan = np.float32([0, 177, 64]), np.float32([30, 40, 90]), np.float32([40, 215, 220])
        drawn = np.full((200, 200, 3), key, np.float32)
        drawn[:, 20:80], drawn[:, 110:180] = blue, blue
        fade = np.linspace(0, 1, 60, dtype=np.float32)[:, None, None]
        drawn[60:120, 80:110] = (1 - fade) * cyan + fade * (0.7 * key + 0.3 * cyan)   # between the two things, in a wrong colour
        drawn[60:63, 80:110] = 55, 235, 240   # lighter along the line
        drawn[120:124, 80:110], drawn[56:60, 80:110] = 20, 20
        drawn[:, 180] = 0.5 * blue + 0.5 * key   # a soft edge
        figure = Figure(np.full((200, 200, 3), key, np.float32), {}, 1.0)
        share = figure_share(drawn, key)
        done, now = hair_clothes._cleared(figure, drawn, share, np.ones((200, 200), bool))
        self.assertLess(np.abs(done[60:118, 82:108] - key).max(), 3)
        self.assertEqual(now[60:118, 82:108].max(), 0)
        for place in (np.s_[:, 22:78], np.s_[:, 112:180], np.s_[:, 180], np.s_[120:124, 80:110]):
            self.assertLess(np.abs(done[place] - drawn[place]).max(), 3)
        drawn[20:50, 86:92] = 0.7 * key + 0.3 * blue    # a strand not quite left out
        done, now = hair_clothes._cleared(figure, drawn, figure_share(drawn, key), np.ones((200, 200), bool))
        self.assertLess(np.abs(done[18:52, 84:94] - key).max(), 3)
        self.assertEqual(now[18:52, 84:94].max(), 0)
        figure.ground = np.float32([200, 200, 200])   # on a grey ground a pale cloth looks the same
        self.assertIs(hair_clothes._cleared(figure, drawn, share, np.ones((200, 200), bool))[0], drawn)

    def test_a_pale_patch_takes_no_hole_out_of_hair_of_its_colour(self):
        key, hair = np.float32([0, 177, 64]), np.float32([170, 150, 165])
        drawn = np.full((200, 200, 3), key, np.float32)
        drawn[20:180, 20:100] = hair
        drawn[80:120, 100:130] = np.linspace(1, 0.4, 30, dtype=np.float32)[None, :, None] * (hair - key) + key   # fades out from it
        figure = Figure(np.full((200, 200, 3), key, np.float32), {}, 1.0)
        done, now = hair_clothes._cleared(figure, drawn, figure_share(drawn, key), np.ones((200, 200), bool))
        self.assertLess(np.abs(done[20:180, 20:98] - hair).max(), 3)
        self.assertGreater(now[21:179, 21:98].min(), 0.95)
        self.assertLess(np.abs(done[82:118, 112:130] - key).max(), 3)

    def test_the_line_of_a_strand_stays_whole_in_another_colour(self):
        def strand(hair, line, skin, grain=0):
            """A pointed strand with its line, before the skin, each pixel mixed of what it shows."""
            big = Image.new("RGB", (960, 960), skin)
            points = [(200, 0), (720, 0), (560, 420), (400, 800), (330, 420)]
            ImageDraw.Draw(big).polygon(points, fill=hair)
            ImageDraw.Draw(big).line([*points, points[0]], fill=line, width=15, joint="curve")
            small = np.asarray(big.resize((120, 120), Image.BOX)).astype(np.float32)
            return np.clip(small + np.random.default_rng(3).normal(0, grain, small.shape), 0, 255).astype(np.float32) if grain else small

        light = np.arange(256)
        for name, skin, hair, line, grain, steps in (
                ("dark to pale", (255, 241, 230), (104, 92, 92), (8, 6, 8), 0, ((0, 10, 20, 40, 60, 255), (0, 36, 72, 115, 220, 250))),
                ("pale to dark", (255, 241, 230), (250, 250, 252), (150, 146, 150), 0, ((0, 150, 200, 255), (0, 6, 14, 52))),
                ("as pale as the skin", (255, 246, 238), (240, 238, 248), (130, 120, 160), 3, ((0, 100, 170, 215, 255), (0, 8, 20, 34, 52)))):
            table = np.repeat(np.interp(light, *steps).astype(np.float32)[:, None], 3, 1)
            new = [tuple(int(v) for v in table[int(np.float32(colour) @ pose_change.LUMA)]) for colour in (hair, line)]
            picture, wanted = strand(hair, line, skin, grain), strand(*new, skin)
            seen = strand((255, 255, 255), (0, 0, 0), (0, 0, 0))[..., 0] > 200   # the find ends before the line
            none = np.zeros_like(seen)
            figure = Figure(picture, {}, 1.0)
            figure.share, figure.on = np.ones_like(figure.share), ~none          # all of it is hers
            plan = hair_clothes.Plan("hair", figure, seen, seen.astype(np.float32), picture, picture, none, none, none, seen, seen,
                                     tied=none, frame=none, things=none, table=table)
            much = plan._strands(seen)[..., None]
            done = picture + much * (plan._in_new(picture) - picture)
            with self.subTest(name):
                off = np.abs(done - wanted).max(-1)[2:-2]
                self.assertLess(np.quantile(off, 0.995), 40)
                if grain:
                    self.assertLess((off > 55).sum(), 20)   # no row of light and dark dots

    def test_a_thing_on_the_hair_keeps_nothing_of_the_old_colour_round_it(self):
        def ring(hair, own):
            big = Image.new("RGB", (960, 960), hair)
            ImageDraw.Draw(big).ellipse((203, 205, 741, 745), outline=own, width=60)
            return np.asarray(big.resize((120, 120), Image.BOX)).astype(np.float32)

        table = np.repeat(np.interp(np.arange(256), (0, 150, 200, 255), (0, 6, 14, 52)).astype(np.float32)[:, None], 3, 1)
        old = (246, 245, 250)
        new = tuple(int(v) for v in table[int(np.float32(old) @ pose_change.LUMA)])
        for own in ((24, 24, 26), (214, 160, 80)):
            picture, wanted, thing = ring(old, own), ring(new, own), ring((0, 0, 0), (255, 255, 255))[..., 0] > 127
            none = np.zeros_like(thing)
            figure = Figure(picture, {}, 1.0)
            figure.share, figure.on = np.ones_like(figure.share), ~none
            plan = hair_clothes.Plan("hair", figure, ~thing, np.float32(~thing), picture, picture, none, none, none, ~thing, ~thing,
                                     tied=none, frame=thing, things=thing, table=table)
            much = plan._strands(~thing)[..., None]
            with self.subTest(own):
                self.assertLess(np.abs(picture + much * (plan._in_new(picture) - picture) - wanted).max(), 45)

    def test_an_edge_shows_what_is_drawn_behind_it(self):
        share = np.zeros((40, 40), np.float32)
        share[:, 20:] = 1
        share[:, 19] = 0.5
        ground, cloth, new = np.float32(GROUND), np.float32(SHIRT), np.float32(DRESS)
        base = share[..., None] * cloth + (1 - share)[..., None] * ground
        plan = SimpleNamespace(figure=SimpleNamespace(share=share, ground=ground))
        laid = SimpleNamespace(at=np.s_[0:40, 0:40], base=base, d=np.full((40, 40, 3), new), now=np.ones((40, 40), bool),
                               before=share > 0.5, gone=np.zeros((40, 40), bool))
        out = hair_clothes._over(plan, laid, share == 0)
        self.assertLess(np.abs(out[:, 19] - (cloth + new) / 2).max(), 1)
        self.assertLess(np.abs(out[:, 20:] - cloth).max(), 1)

    def test_clothes_come_before_the_hair(self):
        clothes = redrawn({SHIRT: DRESS, SCARF: DRESS}, "fringe")
        hair = [redrawn({SHIRT: DRESS, SCARF: DRESS, HAIR: BLACK, HAIR_DARK: BLACK_DARK}, "fringe", *less) for less in ((), ("strand", "lock"))]
        told, done = self.change(Model(clothes, *hair), hair="black hair", clothes="a teal dress")
        self.assertEqual([part for part in told if part in ("pose", "clothes", "hair")], ["clothes", "hair"])
        self.assertGreater(self.share(of_colour(done, DRESS), "body"), 0.95)
        self.assertGreater(self.share(np.asarray(done.convert("L")) < 90, "back hair"), 0.95)
        self.assertEqual(self.progress, [(1, 3), (2, 3), (3, 3)])

    def test_a_pose_of_the_whole_comes_last_on_the_changed_picture(self):
        clothes, end = redrawn({SHIRT: DRESS, SCARF: DRESS}, "fringe"), redrawn({SHIRT: DRESS, SCARF: DRESS}, "fringe", "bag")
        model = Model(self.was, clothes, end)
        told, done = self.change(model, pose="\u5750\u4e0b", clothes="a teal dress")
        self.assertEqual(told["pose"], dict(whole=True))
        self.assertEqual(told["clothes"], dict(whole=False))
        with Image.open(told["before"]) as image:
            before = image.convert("RGB")
        self.assertGreater(self.share(of_colour(before, DRESS), "body"), 0.95)
        self.assertLess(self.apart(model.asked[2]["shown"], before).max(), 1)
        self.assertGreater(self.share(self.apart(done, before) > 30, "bag"), 0.9)
        self.assertEqual(self.progress, [(1, 3), (2, 3), (3, 3)])

    def test_a_new_picture_is_one_drawing_of_everything(self):
        drawn = redrawn({SHIRT: DRESS, HAIR: BLACK, HAIR_DARK: BLACK_DARK}, "fringe")
        moved = drawn.transform(drawn.size, Image.AFFINE, (1, 0, -30, 0, 1, -44), Image.NEAREST, fillcolor=GROUND)
        model = Model(moved)
        told, done = self.change(model, hair="black hair", clothes="a teal dress.", pose="\u5750\u4e0b\uff0c\u53cc\u624b\u62b1\u819d", whole=True, body="fox tail")
        self.assertEqual({part: told[part] for part in ("pose", "clothes", "hair")}, dict.fromkeys(("pose", "clothes", "hair"), dict(whole=True)))
        self.assertEqual(done.size, self.was.size)
        self.assertGreater((self.apart(done, moved) < 40).mean(), 0.95)              # nothing of the old picture is laid back
        self.assertLess((self.apart(done, self.was) < 40).mean(), 0.8)
        self.assertEqual(told["face"]["scale"], 1.0)
        self.assertLess(abs(told["face"]["x"] + 30), 3)
        self.assertLess(abs(told["face"]["y"] + 44), 8)                             # `Segmenter` cuts the neck at a fixed height
        asked, = model.asked
        for words in ("Her hair: black hair.", "Her clothes: a teal dress.", "Her pose: \u5750\u4e0b\uff0c\u53cc\u624b\u62b1\u819d.", "no headwear and no gloves",
                      "her fox tail, which are parts of her body"):
            self.assertIn(words, asked["prompt"])
        self.assertLess(self.apart(asked["shown"], self.was).max(), 1)
        self.assertEqual(self.progress, [(1, 1)])

    def test_a_new_picture_of_one_whose_clothes_hide_her_is_drawn_from_a_plain_suit(self):
        plain, drawn = redrawn({SHIRT: SUIT}, "fringe"), redrawn({SHIRT: DRESS, HAIR: BLACK}, "fringe")
        model = Model(plain, drawn)
        with patch("aigc_engine.figure_change._hides_her", return_value=True):
            told, done = self.change(model, hair="black hair", clothes="a teal dress", pose="\u6325\u624b", whole=True)
        self.assertEqual(told["pose"], dict(whole=True))
        self.assertGreater((self.apart(done, drawn) < 40).mean(), 0.95)
        first, asked = model.asked
        self.assertEqual(first["prompt"], hair_clothes.plain_instruction())
        for words in ("Her clothes: a teal dress.", "The plain grey suit she wears", "no headwear and no gloves", "the very one that the picture shows"):
            self.assertIn(words, asked["prompt"])
        self.assertEqual(self.progress, [(1, 2), (2, 2)])
        # Her body is as broad as in the plain suit; what the words name is free from the first step on.
        free = np.asarray(asked["_let_go"].resize(plain.size, Image.NEAREST))
        for held, names in ((252, ("body", "face")), (255, ("back hair", "hand", "case", "legs"))):
            for name in names:
                self.assertEqual(np.median(free[self.drawing.shapes[name]]), held, name)
        # What stands beside her would stay with her body: it is taken out, and nothing else.
        shown, case = asked["shown"].resize(plain.size, Image.LANCZOS), self.drawing.shapes["case"]
        self.assertGreater((self.apart(shown, Image.new("RGB", plain.size, GROUND)) < 12)[case].mean(), 0.97)
        self.assertGreater((self.apart(shown, plain) < 40)[~pose_change._grown(case, 6)].mean(), 0.97)

    def test_a_new_picture_from_a_plain_suit_holds_nothing_she_moves(self):
        plain = redrawn({SHIRT: SUIT}, "fringe")
        suited, joints = plain.resize((544, 896), Image.LANCZOS), (np.zeros((17, 2)), np.zeros(17))
        find = lambda image, phrases: {phrase: np.asarray(Segmenter().mask(image, phrase)) > 127 if phrase in (*COLOURS, "face")
                                       else np.zeros(image.size[::-1], bool) for phrase in phrases}
        tools, case = figure_change.Tools(None, find, None, None), (505, 750)
        for pose, stands, held, there in (("\u6325\u624b", True, True, False), ("\u5750\u5728\u6905\u5b50\u4e0a", True, False, False), ("\u4e3e\u67aa", True, True, True),
                                          ("\u6325\u624b", False, False, True)):
            with self.subTest(pose, stands=stands):
                shown, weights = figure_change._over_her(suited, dict(hair="\u9ed1\u53d1", clothes="\u536b\u8863", pose=pose), tools, stands)
                self.assertEqual(weights is not None, held)
                self.assertEqual(max(abs(a - b) for a, b in zip(shown.getpixel(case), CASE)) < 20, there)
        self.assertFalse(figure_change._off_her_feet(joints))
        # Wings are no thing that stands beside her: they stay, held like the rest of her body.
        with patch.dict(COLOURS, wings=(CASE,)):
            shown, weights = figure_change._over_her(suited, dict(clothes="\u536b\u8863", pose="\u6325\u624b"), tools, True, ("horns", "wings"))
        self.assertLess(max(abs(a - b) for a, b in zip(shown.getpixel(case), CASE)), 20)
        self.assertEqual(weights.getpixel(case), 252)
        self.assertEqual(figure_change._grows(dict(clothes="\u536b\u8863"), "demon horns, wings"), ("demon horns", "wings"))
        self.assertEqual(figure_change._grows(dict(clothes="\u536b\u8863\uff0c\u767d\u8272\u7fc5\u8180"), "demon horns, wings"), ("demon horns",))

    def test_a_new_picture_keeps_what_no_words_name(self):
        said = figure_change.portrait_instruction(dict(clothes="\u767d\u624b\u5957\u3001\u8349\u5e3d\u3001\u8fde\u8863\u88d9"))
        self.assertIn("her build, her hair, her pose", said)
        # What she may not have is not named: the model gave ears and horns to students who have none.
        for word in ("ears", "horn", "wing", "tail"):
            self.assertNotIn(word, said)
        self.assertNotIn("she wears no", said)
        self.assertNotIn("She holds only", said)

    def test_a_weapon_is_in_a_new_picture_only_when_asked_for(self):
        gone = "Her weapon is gone"
        for pose, clothes, told in (("\u53cc\u624b\u62b1\u80f8", "\u536b\u8863", True), ("\u53cc\u624b\u4e3e\u67aa\u7784\u51c6", "\u536b\u8863", False), ("aims a rifle", "a hoodie", False),
                                    ("\u53cc\u624b\u62b1\u80f8", "\u536b\u8863\uff0c\u80cc\u7740\u72d9\u51fb\u67aa", False)):
            said = figure_change.portrait_instruction(dict(hair="\u9ed1\u53d1", clothes=clothes, pose=pose))
            self.assertEqual(gone in said, told, pose + clothes)
        self.assertNotIn(gone, figure_change.portrait_instruction(dict(hair="\u9ed1\u53d1", clothes="\u536b\u8863")))   # her pose stays, with what she holds
        for pose, hers in (("\u53cc\u624b\u4e3e\u67aa\u7784\u51c6", True), ("\u6325\u5251", False), ("\u53cc\u624b\u62b1\u80f8", False)):   # a gun is the one she has
            self.assertEqual("The gun is her own, the very one the picture shows" in figure_change.portrait_instruction(dict(pose=pose)), hers, pose)

    def test_without_the_weapon_she_sat_on_she_stands(self):
        for pose, sat, stands in (("\u53cc\u624b\u80cc\u5728\u8eab\u540e", True, True), ("\u53cc\u624b\u80cc\u5728\u8eab\u540e", False, False), ("\u98de\u543b", True, True), ("\u53cc\u624b\u4e3e\u67aa", True, True),
                                  ("\u76d8\u817f\u5750\u4e0b", True, False), ("sits on the floor", True, False), ("\u5ea7\u3063\u3066\u624b\u3092\u632f\u308b", True, False), ("\uc549\uc544\uc11c", True, False)):
            said = figure_change.portrait_instruction(dict(pose=pose), sat=sat)
            self.assertEqual("stands upright on both her feet" in said, stands, pose)

        (height, width), asked = self.drawing.picture.shape[:2], []
        points, sure = np.float32([(0, 0)] * 17), np.full(17, 0.9)
        points[[5, 6, 11, 12, 13, 14]] = (330, 220), (230, 220), (310, 460), (250, 460), (400, 440), (250, 650)
        rifle = np.zeros((height, width), bool)
        rifle[465:490, 100:460] = True

        def find(image, phrases):
            asked.append(phrases)
            return {phrase: rifle & (phrase == "gun") for phrase in phrases}

        tools = figure_change.Tools(None, find, None, None)
        self.assertTrue(figure_change._sits_on_her_weapon(self.was, (points, sure), tools))
        self.assertEqual(asked, [pose_change.WEAPONS])
        points[13] = 310, 650
        self.assertFalse(figure_change._sits_on_her_weapon(self.was, (points, sure), tools))   # on her feet: nothing is looked for
        self.assertFalse(figure_change._sits_on_her_weapon(self.was, None, tools))
        self.assertEqual(len(asked), 1)

    def test_a_new_picture_is_told_what_grows_on_her(self):
        def said(body="demon horns, wings, fox tail, wolf ears", **words):
            words = {"hair": "\u4f4e\u53cc\u9a6c\u5c3e", "clothes": "\u767d\u8272\u8fde\u8863\u88d9", "pose": "\u53cc\u624b\u80cc\u5728\u8eab\u540e", **words}
            return figure_change.portrait_instruction(words, body)

        named = "her demon horns, her wings, her fox tail, her wolf ears, which are parts of her body and not of her clothes, and all else"
        # A corner of her mouth or skirt, a ponytail, what hangs on an ear are none of it.
        for words in ({}, dict(pose="\u5634\u89d2\u4e0a\u626c\uff0c\u6293\u7740\u88d9\u89d2"), dict(hair="a pony tail, twin tails, \u9a6c\u5c3e"), dict(clothes="\u9ed1\u88d9\uff0c\u6234\u8033\u73af\u548c\u8033\u673a"),
                      dict(hair="\u77ed\u53d1\uff0c\u9732\u51fa\u8033\u6735")):
            self.assertIn(named, said(**words), words)
        # What the user has words of their own for is theirs to say.
        for words, gone in ((dict(pose="\u5f20\u5f00\u7fc5\u8180"), "wings"), (dict(hair="\u9ed1\u53d1\uff0c\u53bb\u6389\u89d2"), "horns"), (dict(hair="no horns"), "horns"),
                            (dict(clothes="\u8fde\u8863\u88d9\uff0c\u5c3e\u5df4\u4e0a\u7cfb\u8774\u8776\u7ed3"), "tail"), (dict(hair="\u9ed1\u53d1\uff0c\u732b\u8033"), "ears")):
            kept = [what for what in ("demon horns", "wings", "fox tail", "wolf ears") if gone not in what]
            self.assertIn(f"her {', her '.join(kept)}, which are parts", said(**words), words)
            self.assertNotIn(f"{gone}, which", said(**words))
        self.assertNotIn("parts of her body", said(" , "))
        grows = "Her demon horns and her wolf ears keep the very shape, size and colours they have in the picture and grow straight out of her body"
        self.assertIn(grows, said("demon horns, wolf ears"))
        self.assertNotIn("keep the very shape", said(""))

    def test_where_the_face_of_a_new_picture_goes(self):
        def face(x, y, size, *more):
            mask = np.zeros((400, 400), bool)
            for left, top, side in ((x, y, size), *more):
                mask[top:top + side, left:left + side] = True
            return mask

        def place(*faces):
            return figure_change._face_place(*faces, SimpleNamespace(find=lambda mask, _: dict(face=mask)), [None, None])

        self.assertEqual(place(face(100, 50, 60), face(100, 50, 60)), dict(scale=1.0, x=0.0, y=0.0))
        # Half as large again: its middle comes to the old one's. A small face on a charm is not hers.
        found = place(face(100, 50, 60), face(200, 150, 90, (10, 10, 25)))
        self.assertAlmostEqual(found["scale"], 2 / 3, 3)
        self.assertAlmostEqual(found["scale"] * 244.5 + found["x"], 129.5, 1)
        self.assertAlmostEqual(found["scale"] * 194.5 + found["y"], 79.5, 1)
        self.assertEqual(place(face(100, 50, 60), face(100, 50, 64))["scale"], 1.0)
        for other in (np.zeros((400, 400), bool), face(0, 0, 10), face(0, 0, 200)):
            self.assertIsNone(place(face(100, 50, 60), other))

    def test_another_fringe_does_not_change_how_large_her_head_is(self):
        eye = (60, 60, 200)

        def girl(x, y, by, forehead):
            """A head whose eyes are to both sides of (x, y), with so much of the forehead shown; and its joints."""
            picture, points = Image.new("RGB", (900, 900), GROUND), np.zeros((17, 2))
            draw = ImageDraw.Draw(picture)
            draw.rectangle([x - 60 * by, y - forehead * by, x + 60 * by, y + 70 * by], fill=SKIN)
            for middle in (-33, 33):
                draw.rectangle([x + (middle - 12) * by, y - 10 * by, x + (middle + 12) * by, y + 10 * by], fill=eye)
            points[[1, 2, 5, 6]] = [(x + 33 * by, y), (x - 33 * by, y), (x + 80 * by, y + 140 * by), (x - 80 * by, y + 140 * by)]
            return picture, (points, np.ones(17))

        was, *others = girl(300, 300, 1, 80), girl(400, 350, 1, 15), girl(400, 350, 1.5, 15)
        joints = {id(picture): found for picture, found in (was, *others)}
        tools = SimpleNamespace(joints=lambda picture: joints[id(picture)], find=lambda picture, phrases: {
            phrase: of_colour(picture, eye, *([SKIN] if phrase == "face" else [])) for phrase in phrases})
        for (now, _), by in zip(others, (1, 1.5)):
            told = figure_change._face_place(was[0], now, tools, [figure_change._head(picture, tools) for picture in (was[0], now)])
            self.assertAlmostEqual(told["scale"], 1 / by, 2)
            for at, there in ((told["x"], 300 - 400 / by), (told["y"], 300 - 350 / by)):
                self.assertAlmostEqual(at, there, delta=3)

    def test_a_new_picture_is_as_high_as_she_stands(self):
        def figure(size, points, *lines):
            """A figure on so large a picture: what her joints make of her, a head, and further `lines`."""
            picture = Image.new("RGB", size, GROUND)
            draw = ImageDraw.Draw(picture)
            for line in ([points[[5, 11]].mean(0), points[[6, 12]].mean(0)], points[[11, 13, 15]], points[[12, 14, 16]], *lines):
                draw.line([tuple(at) for at in line], fill=SHIRT, width=40)
            x, y = points[[1, 2]].mean(0)
            draw.ellipse([x - 90, y - 100, x + 90, y + 80], fill=SKIN)
            return picture, (points, np.ones(17))

        def points(x, eyes, knees, ankles):
            out = np.zeros((17, 2))
            out[[1, 2, 5, 6, 11, 12]] = [(x + 35, eyes), (x - 35, eyes), (x + 80, eyes + 150), (x - 80, eyes + 150), (x + 50, eyes + 520), (x - 50, eyes + 520)]
            out[[13, 14]], out[[15, 16]] = knees, ankles
            return out

        stands = points(500, 300, [(550, 1120), (450, 1120)], [(550, 1420), (450, 1420)])
        sits = points(500, 1300, [(850, 1800), (200, 1700)], [(860, 2100), (180, 2000)])
        plain, high = figure((1000, 1380), stands - (0, 130)), figure((1000, 2600), stands + (0, 900), [(800, 100), (800, 2200)])
        seated = figure((1000, 2600), sits, [(500, 40), (500, 2200)])
        frame = figure_change._frame
        self.assertIsNone(frame(*plain))                                          # it is as high as she needs
        left, top, right, bottom = frame(*high)                                   # what stands beside her makes it higher
        self.assertEqual((left, right), (0, 1000))
        self.assertAlmostEqual((bottom - top) * figure_change.FILLS, 1240, delta=30)
        self.assertAlmostEqual(top + (bottom - top) * (1 - figure_change.FILLS) / 2, 1100, delta=10)
        left, top, right, bottom = frame(*seated)
        self.assertAlmostEqual((bottom - top) * figure_change.FILLS / figure_change.TALL, 150 + 370 + 301 + 301, delta=10)
        self.assertIsNone(frame(seated[0], None))
        self.assertIsNone(frame(seated[0], (sits, np.full(17, 0.1))))
        # The picture shown is what the frame has, on more ground where that ends; what is drawn of it comes back as large as she was.
        still, joints = seated
        tools = SimpleNamespace(joints=lambda picture: joints if picture is still else None, release=lambda: None, asked=[],
                                find=lambda picture, phrases: {phrase: np.zeros(picture.size[::-1], bool) for phrase in phrases})

        def draw(number, count, said, shown, held=None, extra=(), size=None):
            tools.asked.append((shown, extra, size, said))
            return Image.new("RGB", size, SHIRT)

        tools.draw = draw
        for pose, framed, extra in (("\u7ad9\u7740\u6325\u624b", True, 0), ("\u7ad9\u7740\u4e3e\u67aa", True, 1), ("\u5750\u7740\u6325\u624b", False, 0), ("\u6325\u624b", False, 0)):
            tools.asked.clear()
            image = figure_change.portrait(still, dict(pose=pose), tools).image
            (shown, more, size, said), = tools.asked
            self.assertEqual(image.size, still.size)
            self.assertEqual((shown.height == bottom - top, len(more)), (framed, extra), pose)
            self.assertAlmostEqual(size[0] / size[1], shown.width / shown.height, delta=0.02)
            self.assertEqual("image 2" in said, bool(extra))
        self.assertTrue(figure_change.SEATED.search("she is sitting"))
        self.assertFalse(figure_change.SEATED.search("a visiting card"))

    def test_wings_that_hang_in_the_air_are_joined_to_her(self):
        def drawings(first, body="wings", still=girl([(420, 600), (700, 600)], coated=True)):
            asked, last = [], girl()

            def draw(number, count, said, shown, held=None, extra=(), size=None):
                asked.append((number, count, said, shown, held))
                return first if number == 1 else last

            done = figure_change.portrait(still, dict(clothes="a white dress"), girls_tools(draw), body)
            np.testing.assert_array_equal(np.asarray(done.image), np.asarray(first if len(asked) == 1 else last))
            return asked

        loose = girl([(491, 600), (700, 600)])
        _, (number, count, said, shown, held) = drawings(loose)
        self.assertEqual((number, count, shown.size, held.size), (2, 2, loose.size, loose.size))
        self.assertIn("there is a gap between the person's wings and the body", said)
        weights = np.asarray(held)
        self.assertEqual((weights[600, 460], weights[600, 380], weights[600, 690], weights[300, 600]), (204, 0, 0, 0))   # the root, she, its end, the ground
        self.assertGreater(np.abs(np.asarray(shown).astype(int)[600, 460] - GROUND).max(), 40)
        # Joined to her, not where they were, or nothing of the kind on her: the first drawing is the picture.
        for first, body in ((girl([(420, 600), (700, 600)]), "wings"), (girl([(491, 300), (700, 300)]), "wings"), (loose, ""), (loose, "demon horns")):
            self.assertEqual(len(drawings(first, body)), 1)
        self.assertEqual(len(drawings(loose, still=loose)), 1)     # it floats beside her in the picture too

    def test_a_change_that_leaves_her_wing_in_the_air_joins_it_and_leaves_the_rest_alone(self):
        still, loose, asked = girl([(420, 600), (700, 600)], coated=True), girl([(491, 600), (700, 600)]), []
        still, loose = (picture.resize((1536, 2048), Image.NEAREST) for picture in (still, loose))

        def draw(number, count, said, shown, held=None, extra=(), size=None):
            asked.append((number, count, said, shown, held))
            drawn = np.asarray(shown).copy()
            drawn[np.abs(drawn.astype(int) - WING).max(-1) < 40] = (90, 90, 200)
            return Image.fromarray(drawn)

        cover = np.ones((2048, 1536), bool)
        for image, body, count in ((loose, "wings", 1), (loose, "", 0), (still, "wings", 0)):
            asked.clear()
            plan = SimpleNamespace(image=image, changed=np.zeros((2048, 1536), bool), steady=None)
            with patch.object(figure_change, "_made_anew", return_value=plan) as anew:
                done = figure_change.change(still, dict(clothes="a white dress"), girls_tools(draw), cover=cover, body=body)
            self.assertEqual((anew.call_args.args[-1], len(asked)), (("wings",) if body else (), count))
            if not count:
                self.assertIs(done.image, image)
        plan.image = loose
        with patch.object(figure_change, "_made_anew", return_value=plan):
            done = figure_change.change(still, dict(clothes="a white dress"), girls_tools(draw), cover=cover, body="wings")
        (number, count, said, shown, held), = asked
        self.assertEqual((number, count, shown.size), (1, 1, held.size))
        self.assertIn("there is a gap between the person's wings and the body", said)
        out, was = np.asarray(done.image).astype(int), np.asarray(loose).astype(int)
        self.assertLess(np.abs(out[1200, 920] - (90, 90, 200)).max(), 3)                       # the root is drawn
        off, over = np.abs(out - was).max(-1) > 0, np.asarray(done.over) > 0
        ys, xs = np.nonzero(off)
        self.assertTrue(820 < xs.min() and xs.max() < 1100 and 950 < ys.min() and ys.max() < 1450, (xs.min(), xs.max(), ys.min(), ys.max()))
        self.assertTrue(over[1200, 920] and not over[1200, 1380] and not over[300, 750])       # and lies over what moves there

    def test_a_drawing_that_joins_no_wing_is_not_kept_and_one_that_cannot_is_not_asked_for(self):
        still, loose = girl([(420, 600), (700, 600)], coated=True), girl([(491, 600), (700, 600)])
        real, asked = figure_change._loose, []

        def draw(number, count, said, shown, held=None, extra=(), size=None):
            asked.append(number)
            return Image.new("RGB", shown.size, GROUND)

        def right_of(least):
            def looked(*args):
                said, _, weights, grown, ends = real(*args)
                return said, args[1], Image.fromarray(np.asarray(weights) * (np.arange(768) > least)), grown, ends
            return looked

        plan = SimpleNamespace(image=loose, changed=np.zeros((1024, 768), bool), steady=None)
        for looked, count in ((real, 1), (right_of(480), 0), (right_of(768), 0)):   # with nothing beside her, and with nothing at all
            asked.clear()
            with patch.object(figure_change, "_made_anew", return_value=plan), patch.object(figure_change, "_loose", looked):
                done = figure_change.change(still, dict(clothes="a white dress"), girls_tools(draw), cover=np.ones((1024, 768), bool), body="wings")
            self.assertIs(done.image, loose)
            self.assertEqual(len(asked), count)

    def test_one_who_sat_stands_with_a_head_as_large_for_her_body(self):
        points = np.zeros((17, 2))
        points[[1, 2, 5, 6, 11, 12, 13, 14, 15, 16]] = [(535, 160), (465, 160), (580, 280), (420, 280), (550, 600), (450, 600), (550, 900), (450, 900),
                                                        (550, 1200), (450, 1200)]
        sure, picture = np.ones(17), Image.new("RGB", (1000, 1300), GROUND)
        draw = ImageDraw.Draw(picture)
        draw.ellipse([420, 60, 580, 220], fill=SKIN)                              # her head, no more than 60 pixels below the edge
        draw.rectangle([470, 200, 530, 300], fill=SKIN)
        draw.rectangle([400, 320, 600, 1250], fill=SHIRT)                         # and all that is not to change
        sat, frame, eyes = (points / 1.2, sure), (0, 700, 1000, 2000), np.array([500.0, 160.0])
        made = figure_change._as_built
        out, place, (at, large) = made(picture, frame, sat, (points, sure), [(eyes, 100.0), (eyes, 100.0)])
        self.assertAlmostEqual(large, 120, 3)                                     # her bones a fifth too long for her head
        beside, above = -place[0], frame[1] - place[1]
        self.assertEqual((out.size, place[2:], beside), ((1000, 1300 + above), (1000, 2000), 0))
        np.testing.assert_array_equal(np.asarray(out)[above + 320:], np.asarray(picture)[320:])
        skin = of_colour(out, SKIN)[:above + 220]
        rows, columns = np.nonzero(skin.any(1))[0], np.nonzero(skin.any(0))[0]
        self.assertGreater(rows[0], 15)
        self.assertAlmostEqual(np.ptp(columns), 160 * 1.2, delta=3)
        self.assertAlmostEqual(at[1], rows[0] + 100 * 1.2, delta=3)
        self.assertAlmostEqual(at[0], 500, delta=1)
        # As large as she is, or where one bone alone is said to be longer, or the joints are unsure, or no head is found: nothing.
        thigh = points / 1.2
        thigh[13:17] = thigh[13:17] + (0, 100)
        thigh[15:17] = thigh[13:15] + (0, 180)
        for was, now, heads in (((points, sure), (points, sure), [(eyes, 100.0)] * 2), ((thigh, sure), (points, sure), [(eyes, 100.0)] * 2),
                                (sat, (points, sure * 0.2), [(eyes, 100.0)] * 2), (sat, (points, sure), [None, (eyes, 100.0)])):
            self.assertIs(made(picture, frame, was, now, heads)[0], picture)
        back, by, corner = figure_change._back(Image.new("RGB", (1000, 2000), GROUND), out, place)
        self.assertEqual((back.size, by, corner), ((1000, 2000), 1.0, (0, 700 - above)))

    def test_a_figure_on_which_no_hair_is_found_is_drawn_whole(self):
        with patch.dict(COLOURS, hair=()):
            told, _ = self.change(Model(redrawn({HAIR: BLACK})), hair="black hair")
        self.assertEqual(told, dict(hair=dict(whole=True)))


if __name__ == "__main__":
    unittest.main()
