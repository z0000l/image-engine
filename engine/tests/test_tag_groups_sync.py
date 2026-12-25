import json
import socket
import sqlite3
import sys
import tempfile
import unittest
from collections import deque
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tag_groups_sync import (
    TagGroupsSyncError,
    WikiClient,
    extract_group_tags,
    extract_group_titles,
    sync_tag_groups,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def load_fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeWikiHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        self.server.requests.append((url.path, query, self.headers["User-Agent"], self.server.now))
        status, result = self.server.respond(query)
        payload = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if status == 429:
            self.send_header("Retry-After", "2")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_):
        pass


class TagGroupsParsingTest(unittest.TestCase):
    def test_extract_group_titles_from_tag_groups_fixture(self):
        data = load_fixture("danbooru_wiki_tag_groups.json")
        titles = extract_group_titles(data[0]["body"])
        self.assertIn("tag_group:hair_styles", titles)
        self.assertIn("tag_group:hair_color", titles)
        self.assertIn("tag_group:attire", titles)
        self.assertIn("tag_group:eyes_tags", titles)
        self.assertIn("tag_group:posture", titles)
        self.assertIn("tag_group:gestures", titles)
        self.assertIn("tag_group:backgrounds", titles)
        self.assertIn("tag_group:image_composition", titles)
        self.assertIn("tag_group:birds", titles)
        self.assertIn("tag_group:metatags", titles)
        self.assertIn("tag_group:drawing_software", titles)
        # Non-tag_group links (e.g. [[on|Tag group:On (object)]], [[List of ...]], [[Eyebrows]]) are excluded.
        self.assertNotIn("on", titles)
        self.assertTrue(all(t.startswith("tag_group:") for t in titles))
        # Deduplicated (tag_group:eyewear and tag_group:neck_and_neckwear appear twice in the fixture).
        self.assertEqual(len(titles), len(set(titles)))

    def test_extract_group_tags_from_hair_styles_fixture(self):
        data = load_fixture("danbooru_wiki_tag_group_hair_styles.json")
        tags = extract_group_tags(data[0]["body"])
        for expected in [
            "very_short_hair",
            "short_hair",
            "long_hair",
            "very_long_hair",
            "bald",
            "bald_female",
            "inverted_bob",
            "bob_cut",
            "twintails",
            "high_ponytail",
            "feixianji_(hairstyle)",
            "bow_shimada",
            "nihongami",
            "ahoge",
            "hair_over_one_breast",
            "alternate_hairstyle",
        ]:
            self.assertIn(expected, tags)
        # Related tag groups section and meta links are excluded.
        self.assertNotIn("tag_groups", tags)
        self.assertNotIn("tag_group:hair", tags)
        self.assertNotIn("tag_group:hair_color", tags)
        self.assertEqual(len(tags), len(set(tags)))

    def test_extract_group_tags_supports_plain_list_items_and_ignores_prose(self):
        body = """
        [expand=Table of Contents]
        * 1. "Intro":#dtext-intro
        [/expand]
        h4. Items
        * blue_eyes
        * !post #123: red_eyes - bright red
        ** green eyes
        * This is a prose sentence explaining something.
        * [[purple eyes|purple]]
        h4. See also
        * [[unrelated_tag]]
        * plain_see_also
        """
        tags = extract_group_tags(body)
        self.assertEqual(tags, ["blue_eyes", "red_eyes", "green_eyes", "purple_eyes"])

    def test_plain_bullet_with_linked_description_keeps_only_the_item(self):
        body = "* side_ponytail - a variety of [[ponytail]]\n* [[twintails]] - see [[hair_ribbon]]\n"
        self.assertEqual(extract_group_tags(body), ["side_ponytail", "twintails"])

    def test_heading_tag_links_are_kept_and_skip_headings_still_skip(self):
        body = "h5. [[Twintails]]\n* low_twintails\nh4. [[Related tag groups]]\n* [[unrelated]]\nh4. Items\n* [[ahoge]]\n"
        self.assertEqual(extract_group_tags(body), ["twintails", "low_twintails", "ahoge"])


class TagGroupsSyncTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tags.db"
        self.server = HTTPServer(("127.0.0.1", 0), FakeWikiHandler, bind_and_activate=False)
        self.server.requests = []
        self.server.now = 0
        self.server.respond = lambda query: (200, [])
        self.connections = []
        self.addCleanup(self.stop_server)
        self.events = []
        self.sleeps = []
        self.url = "http://127.0.0.1/wiki_pages.json"
        self.enterContext(patch("http.client.HTTPConnection.connect", autospec=True, side_effect=self.connect))
        self.enterContext(patch("urllib.request.proxy_bypass", return_value=True))

    def connect(self, connection):
        connection.sock, server_socket = socket.socketpair()
        connection.sock.settimeout(connection.timeout)

        def serve():
            with server_socket:
                self.server.finish_request(server_socket, ("127.0.0.1", 0))

        thread = Thread(target=serve, daemon=True)
        self.connections.append(thread)
        thread.start()

    def stop_server(self):
        for thread in self.connections:
            thread.join(5)
        self.server.server_close()

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.server.now += seconds

    def read_db(self, sql):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(sql).fetchall()

    def test_sync_fetches_groups_retries_and_preserves_other_tables(self):
        hair_fixture = load_fixture("danbooru_wiki_tag_group_hair_styles.json")
        mini_index = [
            {
                "title": "tag_groups",
                "body": "* [[Tag group:Hair styles]]\n* [[Tag group:Attire]]\n",
            }
        ]
        attire_page = [
            {
                "title": "tag_group:attire",
                "body": "* [[dress]]\n* [[white shirt]]\n* pleated_skirt\n",
            }
        ]
        queued = deque([
            (429, {}),
            (200, mini_index),
            (200, hair_fixture),
            (503, {}),
            (200, attire_page),
        ])
        self.server.respond = lambda _query: queued.popleft()

        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE danbooru_tags(id INTEGER PRIMARY KEY, name TEXT)")
            db.execute("INSERT INTO danbooru_tags VALUES (1, 'long_hair')")
            db.execute("CREATE TABLE danbooru_tag_groups(tag TEXT NOT NULL, grp TEXT NOT NULL, PRIMARY KEY(tag, grp))")
            db.execute("INSERT INTO danbooru_tag_groups VALUES ('stale_tag', 'stale_grp')")

        client = WikiClient(self.url, retries=3, sleep=self.sleep, now=lambda: self.server.now)
        sync_tag_groups(self.path, fetch_page=client.fetch_page, emit=self.events.append)

        # Verify request parameters and User-Agent.
        self.assertTrue(all(path == "/wiki_pages.json" and ua == "image-engine/0.1"
                            for path, _, ua, _ in self.server.requests))
        self.assertTrue(all(q.get("only") == ["title,body"] for _, q, _, _ in self.server.requests))
        requested_titles = [q["search[title]"][0] for _, q, _, _ in self.server.requests]
        self.assertEqual(
            requested_titles,
            ["tag_groups", "tag_groups", "tag_group:hair_styles", "tag_group:attire", "tag_group:attire"],
        )

        # Verify progress + done events.
        self.assertEqual(self.events[:2], [
            dict(event="progress", fetched=1, total=2),
            dict(event="progress", fetched=2, total=2),
        ])
        self.assertEqual(self.events[2]["event"], "done")
        self.assertEqual(self.events[2]["groups"], 2)
        self.assertGreater(self.events[2]["mappings"], 50)

        # Verify DB contents: stale rows replaced, other tables untouched.
        self.assertEqual(self.read_db("SELECT * FROM danbooru_tags"), [(1, "long_hair")])
        self.assertEqual(self.read_db("SELECT grp FROM danbooru_tag_groups WHERE tag = 'stale_tag'"), [])
        self.assertEqual(self.read_db("SELECT grp FROM danbooru_tag_groups WHERE tag = 'long_hair'"), [("hair_styles",)])
        self.assertEqual(self.read_db("SELECT grp FROM danbooru_tag_groups WHERE tag = 'twintails'"), [("hair_styles",)])
        self.assertEqual(self.read_db("SELECT grp FROM danbooru_tag_groups WHERE tag = 'white_shirt'"), [("attire",)])
        self.assertEqual(self.read_db("SELECT grp FROM danbooru_tag_groups WHERE tag = 'pleated_skirt'"), [("attire",)])

    def test_sync_error_keeps_existing_table_untouched(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE danbooru_tag_groups(tag TEXT NOT NULL, grp TEXT NOT NULL, PRIMARY KEY(tag, grp))")
            db.execute("INSERT INTO danbooru_tag_groups VALUES ('long_hair', 'hair_styles')")

        self.server.respond = lambda _query: (500, {})
        client = WikiClient(self.url, retries=0, sleep=self.sleep, now=lambda: self.server.now)
        with self.assertRaisesRegex(TagGroupsSyncError, "HTTP 500"):
            sync_tag_groups(self.path, fetch_page=client.fetch_page, emit=self.events.append)

        self.assertEqual(self.read_db("SELECT tag, grp FROM danbooru_tag_groups"), [("long_hair", "hair_styles")])

    def seed_old_table(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE danbooru_tag_groups(tag TEXT NOT NULL, grp TEXT NOT NULL, PRIMARY KEY(tag, grp))")
            db.execute("INSERT INTO danbooru_tag_groups VALUES ('long_hair', 'hair_styles')")

    def run_with_pages(self, pages):
        def fetch(title):
            return pages.get(title)
        sync_tag_groups(self.path, fetch_page=fetch, emit=self.events.append)

    def test_missing_group_page_fails_and_keeps_old_table(self):
        self.seed_old_table()
        pages = {
            "tag_groups": {"title": "tag_groups", "body": "* [[Tag group:Hair styles]]\n* [[Tag group:Attire]]\n"},
            "tag_group:hair_styles": {"title": "tag_group:hair_styles", "body": "* [[bald]]\n"},
        }
        with self.assertRaises(TagGroupsSyncError):
            self.run_with_pages(pages)
        self.assertEqual(self.read_db("SELECT tag, grp FROM danbooru_tag_groups"), [("long_hair", "hair_styles")])
        self.assertFalse(any(e["event"] == "done" for e in self.events))

    def test_group_page_with_wrong_title_or_no_body_fails(self):
        index = {"title": "tag_groups", "body": "* [[Tag group:Attire]]\n"}
        for page in (
            {"title": "tag_group:attire_2", "body": "* [[dress]]\n"},
            {"title": "tag_group:attire"},
            {"title": "tag_group:attire", "body": "  "},
        ):
            self.seed_old_table() if not self.path.exists() else None
            with self.assertRaises(TagGroupsSyncError):
                self.run_with_pages({"tag_groups": index, "tag_group:attire": page})
            self.assertEqual(self.read_db("SELECT tag, grp FROM danbooru_tag_groups"), [("long_hair", "hair_styles")])

    def test_wiki_client_ignores_non_matching_search_results(self):
        self.server.respond = lambda _query: (200, [{"title": "tag_group:other", "body": "x"}])
        client = WikiClient(self.url, retries=0, sleep=self.sleep, now=lambda: self.server.now)
        self.assertIsNone(client.fetch_page("tag_group:attire"))


if __name__ == "__main__":
    unittest.main()
