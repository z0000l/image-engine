"""`texts.json` and how a request's `texts` take the place of its sentences (`aigc_engine.texts`)."""
import json
import re
import sys
import unittest
from pathlib import Path
from threading import Thread
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_instruction_snapshot as matrix
from aigc_engine import outfit_base, texts

GROUPS = ["engineBase", "engineParts", "enginePose", "engineRepair", "engineAsk"]


class TextsFileTest(unittest.TestCase):
    def test_the_file_is_what_a_client_expects(self):
        listed = json.loads(texts.FILE.read_text(encoding="utf-8"))
        self.assertEqual(listed["version"], 1)
        ids = [entry["id"] for entry in listed["texts"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(list(dict.fromkeys(entry["group"] for entry in listed["texts"])), GROUPS)
        for entry in listed["texts"]:
            self.assertRegex(entry["id"], r"\A[A-Za-z][A-Za-z0-9]{0,47}\Z")
            self.assertLessEqual(set(entry), {"id", "group", "label", "text", "needed", "word"})
            self.assertTrue(entry["label"].isascii() and entry["label"])
            self.assertTrue(entry["text"] and len(entry["text"]) <= texts.LONGEST)
            for found in re.findall(r"\{[^{}\"]*\}", entry["text"]):
                self.assertRegex(found, r"\A\{[a-z]+\}\Z", entry["id"])

    def test_every_text_is_asked_for_by_some_instruction(self):
        asked, get = set(), texts.get

        def noted(name, /, **values):
            asked.add(name)
            return get(name, **values)

        with patch.object(texts, "get", noted):
            for builder in matrix.BUILDERS:
                list(builder())
        self.assertEqual(asked, set(texts.TEXTS))


class OverrideTest(unittest.TestCase):
    def test_an_override_holds_within_its_block_only(self):
        with texts.overriding({"sameBody": "Same {x} body.", "unknown": "ignored"}):
            self.assertEqual(texts.get("sameBody"), "Same {x} body.")
        self.assertEqual(texts.get("sameBody"), texts.TEXTS["sameBody"]["text"])

    def test_placeholders_are_replaced_once_and_other_braces_stay(self):
        with texts.overriding({"buildCustom": "} {text} { {0} {Text} {other}"}):
            self.assertEqual(texts.get("buildCustom", text="{text} {other}"), "} {text} {other} { {0} {Text} {other}")

    def test_an_override_that_lacks_a_placeholder_is_not_used(self):
        with texts.overriding({"buildCustom": "no words here"}):
            self.assertEqual(texts.get("buildCustom", text="tall"), "The person's build: tall.")

    def test_an_empty_one_leaves_an_optional_sentence_out_and_keeps_a_needed_one(self):
        plain = outfit_base.outfit_instruction("a coat.", "auto")
        with texts.overriding({"sameBody": "", "baseInstruction": ""}):
            self.assertEqual(outfit_base.outfit_instruction("a coat.", "auto"), f"a coat. {texts.TEXTS['armsBefore']['text']}")
            self.assertIn("Change only this", outfit_base.base_instruction("auto"))
        self.assertEqual(outfit_base.outfit_instruction("a coat.", "auto"), plain)

    def test_the_plain_suit_is_made_of_its_own_texts_also_when_the_base_is_edited(self):
        with texts.overriding({"baseInstruction": "A {kept} B {build}{hair} C {removed} D{legs}", "plainLegs": "LEGS"}):
            said = outfit_base.base_instruction("auto", plain=True)
        self.assertIn("A hair B ", said)
        self.assertIn("C skirt, apron, ", said)
        self.assertTrue(said.endswith("D LEGS"))

    def test_what_stands_between_the_bases_sentences_is_a_text_too(self):
        spaced = outfit_base.base_instruction("thin", "knee", measured=True, strap=True, plain=True)
        for name in ("plainLegs", "buildThin", "hairKnee", "clothSentence", "strapSentence"):
            self.assertIn(" " + texts.get(name), spaced)
        with texts.overriding({"sentenceJoin": ""}):
            joined = outfit_base.base_instruction("thin", "knee", measured=True, strap=True, plain=True)
            outfit = outfit_base.outfit_instruction("a coat.", "auto", strap=True)
        self.assertIn(texts.get("hairKnee") + texts.get("clothSentence"), joined)
        self.assertTrue(joined.endswith(texts.get("strapSentence")))
        self.assertIn(texts.get("armsBefore") + texts.get("strapOver"), outfit)

    def test_another_thread_does_not_see_them(self):
        seen = []
        with texts.overriding({"sameBody": "mine"}):
            other = Thread(target=lambda: seen.append(texts.get("sameBody")))
            other.start()
            other.join()
        self.assertEqual(seen, [texts.TEXTS["sameBody"]["text"]])


if __name__ == "__main__":
    unittest.main()
