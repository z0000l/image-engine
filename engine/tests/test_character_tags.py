import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from character_tags import CharacterLookupError, fetch_related, fetch_wiki, lookup_character, main

FIXTURES = Path(__file__).resolve().parent / "fixtures"
CHARACTER = "example_student"


def fixture(category):
    return FIXTURES / f"danbooru_related_{category}_{CHARACTER}.json"


def wiki_fixture(name):
    return FIXTURES / f"danbooru_wiki_{name}.json"


# The escaped names are Chinese and Japanese aliases of the made-up characters; those with kana are left out.
class CharacterTagsTest(unittest.TestCase):
    def setUp(self):
        self.general = json.loads(fixture("general").read_text(encoding="utf-8"))
        self.copyright = json.loads(fixture("copyright").read_text(encoding="utf-8"))
        self.wiki = json.loads(wiki_fixture(CHARACTER).read_text(encoding="utf-8"))
        self.fetch = Mock(side_effect=lambda name, *, category, limit: {
            "general": self.general, "copyright": self.copyright,
        }[category])
        self.wiki_fetch = Mock(return_value=self.wiki)

    def test_cli_matches_example_student_fixture(self):
        stdout = io.StringIO()
        with (patch("character_tags.fetch_related", self.fetch),
              patch("character_tags.fetch_wiki", self.wiki_fetch),
              redirect_stdout(stdout)):
            self.assertEqual(main(["--name", CHARACTER]), 0)
        line, = stdout.getvalue().splitlines()
        result = json.loads(line)
        self.assertEqual(result["event"], "done")
        self.assertEqual(result["character"], CHARACTER)
        self.assertEqual(result["post_count"], 1200)
        self.assertEqual(result["copyright"], "sample_bakery_story")
        self.assertEqual(result["appearance"], ["blue_eyes", "long_hair", "blue_hair", "hair_between_eyes"])
        self.assertEqual(result["outfit"], [
            "x_hair_ornament", "skirt", "long_sleeves", "white_shirt", "hairclip",
            "dress", "bakery_uniform", "hat", "ribbon", "blue_bow",
        ])
        self.assertLessEqual(len(result["appearance"]), 10)
        self.assertLessEqual(len(result["outfit"]), 10)
        combined = set(result["appearance"]) | set(result["outfit"])
        for name in ("blush", "1girl", "hair_ornament", "shirt", "bow", "very_long_hair", "small_breasts", "purple_eyes"):
            self.assertNotIn(name, combined)
        self.assertEqual(result["cjk_names"], ["\u4f8b\u98a8\u5b50", "\u4f8b\u98ce\u5b50", "\u98a8\u5b50"])

    def test_wiki_cjk_names_filters_kana_and_latin_and_handles_another_page(self):
        other_wiki = json.loads(wiki_fixture("example_classmate").read_text(encoding="utf-8"))
        result = lookup_character("example_classmate", fetch=self.fetch, wiki_fetch=Mock(return_value=other_wiki))
        self.assertEqual(result["cjk_names"], ["\u4f8b\u91ce\u5b9f"])

        mixed = [{"title": CHARACTER, "other_names": ["\u4f8b\u98a8\u5b50", "Example Student", "\u30d5\u30a6\u30b3", "\u4f8b\u98a8\u30d5\u30a6\u30b3", "\u4f8b\u98a81", ""]}]
        result = lookup_character(CHARACTER, fetch=self.fetch, wiki_fetch=Mock(return_value=mixed))
        self.assertEqual(result["cjk_names"], ["\u4f8b\u98a8\u5b50"])

        result = lookup_character(CHARACTER, fetch=self.fetch, wiki_fetch=Mock(side_effect=CharacterLookupError("HTTP 500")))
        self.assertEqual(result["cjk_names"], [])

    def test_appearance_and_outfit_caps_at_ten_each(self):
        body = [{"tag": {"name": f"c{i}_hair", "category": 0}, "frequency": 0.5} for i in range(12)]
        clothes = [{"tag": {"name": f"c{i}_dress", "category": 0}, "frequency": 0.4} for i in range(12)]
        self.general["related_tags"] = body + clothes
        result = lookup_character(CHARACTER, fetch=self.fetch, wiki_fetch=self.wiki_fetch)
        self.assertEqual(len(result["appearance"]), 10)
        self.assertEqual(len(result["outfit"]), 10)
        self.assertEqual(result["appearance"][0], "c0_hair")
        self.assertEqual(result["outfit"][0], "c0_dress")

    def test_post_count_and_copyright(self):
        self.general["tag"]["post_count"] = 0
        rows = self.copyright["related_tags"]
        rows[0], rows[1] = rows[1], rows[0]
        result = lookup_character(CHARACTER, fetch=self.fetch, wiki_fetch=self.wiki_fetch)
        self.assertEqual(result["post_count"], 1200)
        self.assertEqual(result["copyright"], "sample_bakery_story")
        self.assertEqual(self.fetch.call_args_list, [call(CHARACTER, category="general", limit=60),
                                                     call(CHARACTER, category="copyright", limit=5)])
        self.assertEqual(self.wiki_fetch.call_args_list, [call(CHARACTER)])

        rows.pop(1)
        self.assertIsNone(lookup_character(CHARACTER, fetch=self.fetch, wiki_fetch=self.wiki_fetch)["copyright"])

    def test_cli_failure_is_one_json_line(self):
        del self.general["related_tags"][0]["frequency"]
        stdout = io.StringIO()
        with (patch("character_tags.fetch_related", self.fetch),
              patch("character_tags.fetch_wiki", self.wiki_fetch),
              redirect_stdout(stdout)):
            self.assertEqual(main(["--name", CHARACTER]), 1)
        self.assertEqual(stdout.getvalue().splitlines(), [
            '{"event": "error", "message": "Danbooru returned an invalid related-tag response."}',
        ])

    def test_http_uses_only_danbooru_and_retries_twice(self):
        def response(status, body=b""):
            result = io.BytesIO(body)
            result.status = status
            result.getheader = Mock(return_value=None)
            return result

        with (patch("character_tags.http.client.HTTPSConnection") as connection,
              patch("character_tags.time.sleep") as sleep):
            connection.return_value.getresponse.side_effect = [
                response(503), response(429), response(200, fixture("general").read_bytes()),
            ]
            self.assertEqual(fetch_related(CHARACTER, category="general", limit=60), self.general)
            self.assertEqual(connection.call_args_list, [call("danbooru.donmai.us", timeout=20)] * 3)
            self.assertEqual(connection.return_value.request.call_args_list, [call(
                "GET", "/related_tag.json?query=example_student&category=general&limit=60",
                headers={"User-Agent": "image-engine/0.1", "Accept": "application/json"},
            )] * 3)
            self.assertEqual(sleep.call_args_list, [call(1), call(2)])

            connection.reset_mock()
            sleep.reset_mock()
            connection.return_value.getresponse.side_effect = [response(200, wiki_fixture(CHARACTER).read_bytes())]
            self.assertEqual(fetch_wiki(CHARACTER), self.wiki)
            self.assertEqual(connection.call_args_list, [call("danbooru.donmai.us", timeout=5)])
            self.assertEqual(connection.return_value.request.call_args_list, [call(
                "GET", "/wiki_pages.json?search%5Btitle%5D=example_student&only=title%2Cother_names",
                headers={"User-Agent": "image-engine/0.1", "Accept": "application/json"},
            )])
            sleep.assert_not_called()

            connection.reset_mock()
            connection.return_value.getresponse.side_effect = [response(302)]
            with self.assertRaisesRegex(CharacterLookupError, "HTTP 302"):
                fetch_related(CHARACTER, category="general", limit=60)
            self.assertEqual(connection.call_count, 1)

    def test_wiki_uses_5s_timeout_without_retry_and_fallback_keeps_appearance_and_outfit(self):
        def response(status, body=b""):
            result = io.BytesIO(body)
            result.status = status
            result.getheader = Mock(return_value=None)
            return result

        with (patch("character_tags.http.client.HTTPSConnection") as connection,
              patch("character_tags.time.sleep") as sleep):
            for side_effect in ([response(503)], [response(429)], TimeoutError("timed out")):
                connection.reset_mock()
                sleep.reset_mock()
                connection.return_value.getresponse.side_effect = side_effect
                with self.assertRaises(CharacterLookupError):
                    fetch_wiki(CHARACTER)
                self.assertEqual(connection.call_args_list, [call("danbooru.donmai.us", timeout=5)])
                sleep.assert_not_called()

        result = lookup_character(CHARACTER, fetch=self.fetch, wiki_fetch=Mock(side_effect=TimeoutError("timed out")))
        self.assertEqual(result["event"], "done")
        self.assertEqual(result["appearance"], ["blue_eyes", "long_hair", "blue_hair", "hair_between_eyes"])
        self.assertEqual(result["outfit"], [
            "x_hair_ornament", "skirt", "long_sleeves", "white_shirt", "hairclip",
            "dress", "bakery_uniform", "hat", "ribbon", "blue_bow",
        ])
        self.assertEqual(result["cjk_names"], [])
