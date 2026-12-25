"""Every instruction the engine words by itself, over a broad matrix of its builders' arguments, hashed: with no
override the words stay byte for byte what they were. `python tests/test_instruction_snapshot.py` prints the digests."""
import hashlib
import json
import sys
import unittest
from itertools import combinations, product
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aigc_engine import edit_region, figure_change, grown_root, hair_clothes, outfit_base, pose_change, texts

BOOL = (False, True)
POSES = ("", "wave", "\u62ac\u8d77\u53f3\u624b\u6325\u624b", "Raise her left hand.", "\u53cc\u624b\u4e3e\u67aa\u7784\u51c6\uff01", "\u53cc\u624b\u80cc\u5728\u8eab\u540e", "right hand behind her back",
         "\u5de6\u624b\u63d2\u8fdb\u53e3\u888b", "\u53e6\u4e00\u53ea\u624b\u6325\u624b\uff0c\u5de6\u624b\u53c9\u8170", "hide both hands behind her head", "\u6325\u5251", "\u5750\u4e0b", "hands on hips",
         "Hold the rifle with her left hand", "  \u62ac\u8d77\u624b {arm}  ")
WORDS = ("a red dress", "\u77ed\u53d1\u3002", " white hat and black gloves. ", "{kept} {shown}")


def _joints(left, right, sure=0.9):
    points = np.zeros((17, 2), np.float32)
    points[5], points[6], points[11], points[12] = (left, 200), (right, 200), (left, 500), (right, 500)
    return points, np.full(17, sure, np.float32)


def base():
    for build, hair, text, strap, measured in product(outfit_base.BUILDS, (None, "knee", "floor"),
                                                      ("\u9ad8\u6311\u3002", " tall {hair}. "), BOOL, BOOL):
        yield outfit_base.base_instruction(build, hair, text, strap, measured)


def outfit():
    for prompt, strap in product(("", "\u6362\u6210\u6cf3\u8863\u3002 ", "  wear {x}  "), BOOL):
        yield outfit_base.outfit_instruction(prompt, "auto", strap)


def parts():
    for kind, words in product(("hair", "clothes"), WORDS):
        yield hair_clothes.whole_instruction(kind, words)
    yield hair_clothes.plain_instruction()


def clothes():
    for plain, tied, gloved, grown, long_hair, words in product(
            BOOL, BOOL, BOOL, ((), ("tail",), ("demon horns", "wings")), BOOL, WORDS):
        plan = SimpleNamespace(plain=plain, tied=np.array([tied]), gloved=gloved, grown=grown,
                               figure=SimpleNamespace(long_hair=long_hair))
        yield hair_clothes.clothes_instruction(plan, words)


def hair():
    for fringe, draft, glasses, worn, grown, words in product(
            BOOL, BOOL, BOOL, BOOL, ((), ("tail",), ("demon horns", "wings")), WORDS):
        figure = SimpleNamespace(area=lambda v: v, found=lambda name: np.array([glasses]))
        plan = SimpleNamespace(fringe=np.full(500 if fringe else 1, True), figure=figure, worn=np.array([worn]), grown=grown)
        yield hair_clothes.hair_instruction(plan, words, draft)


def portrait():
    values = dict(hair="black hair.", clothes="a white dress\u3002", pose="stand and wave")
    others = dict(hair="long hair and a hat", clothes="hat, gloves and a sword {bare}", pose="\u5750\u7740\u62ff\u67aa")
    keys = tuple(values)
    for size in range(1, 4):
        for chosen, said in product(combinations(keys, size), (values, others, dict(values, pose="\u53cc\u624b\u4e3e\u67aa"))):
            words = {key: said[key] for key in chosen}
            for body, sat, plain, apart in product(("", "demon horns, wings", "tail"), BOOL, BOOL, BOOL):
                yield figure_change.portrait_instruction(words, body, sat, plain, apart)


def draft():
    for pose, gloved, unseen, joints in product(
            POSES, BOOL, product(BOOL, BOOL),
            (None, _joints(400, 100), _joints(100, 400), _joints(400, 100, 0.0), _joints(200, 210))):
        yield pose_change.draft_instruction(pose, joints, gloved, unseen)


def place():
    for pose, stays, gone, flat, armed, carried, bare, gloved in product(
            POSES, ("", "hand", "gun"), BOOL, BOOL, BOOL, BOOL, BOOL, BOOL):
        yield pose_change.place_instruction(pose, stays, gone, flat, armed, carried, bare, gloved)


def repair():
    for limbs in (("wings",), ("tail",), ("wings", "tail")):
        yield grown_root.prompt(limbs)
    yield texts.get("hairRestore")
    yield texts.get("outpaint")


def ask():
    for words in ("\u6362\u6210\u767dT\u6064\uff0c\u4e0d\u8981\u62ff\u8d70\u53d1\u9970", "{face} {}"):
        yield edit_region.head_question(words)
    yield texts.get("frontQuestion")


DIGESTS = {
    "base": (120, "efa36d79e181b4601839a8a41fe0fff6f35ebe0a79fb87ed9df7781872d3bf5d"),
    "outfit": (6, "e67493245f194f32dd01f2046b027eb677cc9b66d05feb11bf2e2f4894602849"),
    "parts": (9, "c79a68ca5fd896f4ed1ece45d2606789b91732df3d2e315aa6a5c04e4e4d1b5a"),
    "clothes": (192, "ab282844d5f97bad09986d7ecdb329c14472756e940ec7807dd5c65c6188fef8"),
    "hair": (192, "3be40762d5c8e006065f79bf384fbb482d702ece002edf25db40cec7c3e1aeef"),
    "portrait": (504, "ce87d48beb1b785c71783f779caee24db0bedd950f5ea4f1a681591d956c611c"),
    "draft": (600, "28091236fd39cfec8df5da8f6dc3be7f4c054b831e2edfd0b36a009233904e60"),
    "place": (2880, "0ea0be9928ad954b8455a8a3e8d937792c929aa9176b3472ef8ad20ae78bbc67"),
    "repair": (5, "ea61b7b6f98ba54f3f8e79bce834d9dd47a8712e45a0cc725712a3b404e5f59c"),
    "ask": (3, "269e769bbf78d16f147fad088ee9645bbc09a03d3cbca8c5242c5578ff7fa459"),
}
BUILDERS = (base, outfit, parts, clothes, hair, portrait, draft, place, repair, ask)


def digest(builder):
    said = list(builder())
    return len(said), hashlib.sha256(json.dumps(said).encode()).hexdigest()


class InstructionSnapshotTest(unittest.TestCase):
    def test_the_words_are_byte_for_byte_what_they_were(self):
        for builder in BUILDERS:
            with self.subTest(builder.__name__):
                self.assertEqual(digest(builder), DIGESTS[builder.__name__])


if __name__ == "__main__":
    for each in BUILDERS:
        print(f"    {json.dumps(each.__name__)}: {digest(each)},".replace("'", '"'))
