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

from tags_sync import SyncError, TagClient, sync_tags


def stamp(day):
    return f"2026-11-{day:02}T20:00:00.000Z"


def tag(tag_id, day, *, name=None, count=10, category=0, deprecated=False):
    return dict(id=tag_id, name=name or f"tag_{tag_id}", post_count=count, category=category,
                is_deprecated=deprecated, updated_at=stamp(day))


class FakeHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        self.server.requests.append((url.path, parse_qs(url.query), self.headers["User-Agent"], self.server.now))
        status, result = self.server.responses.popleft()
        payload = json.dumps(result).encode()
        self.send_response(status if status else 200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        if status == 429:
            self.send_header("Retry-After", "2")
        self.end_headers()
        if status:
            self.wfile.write(payload)
        else:
            self.wfile.write(payload[:2])
            self.connection.shutdown(socket.SHUT_WR)

    def log_message(self, *_):
        pass


class TagSyncTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tags.db"
        # The handler and urllib exchange real HTTP over a local socket pair.
        # No listening port is required in sandboxed environments.
        self.server = HTTPServer(("127.0.0.1", 0), FakeHandler, bind_and_activate=False)
        self.server.responses = deque()
        self.server.requests = []
        self.server.now = 0
        self.connections = []
        self.addCleanup(self.stop_server)
        self.events = []
        self.sleeps = []
        self.url = "http://127.0.0.1/tags.json"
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

    def run_sync(self, *, full=False, retries=5):
        client = TagClient(self.url, retries=retries, sleep=self.sleep, now=lambda: self.server.now)
        sync_tags(self.path, full=full, fetch=client.fetch, emit=self.events.append)

    def read_db(self, sql):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(sql).fetchall()

    def test_full_pagination_retries_and_incremental_update(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE favourites(name TEXT)")
            db.execute("INSERT INTO favourites VALUES ('local')")
        self.server.responses.extend([
            (429, {}), (0, [tag(999, 1)]), (200, [tag(5, 3, deprecated=True), tag(4, 2, count=0)]),
            (503, {}), (200, [tag(3, 4, name="nsfw_tag", category=4), tag(1, 1)]), (200, []),
        ])
        self.run_sync()
        self.assertEqual(self.events, [
            dict(event="progress", fetched=2, total=None), dict(event="progress", fetched=4, total=None),
            dict(event="done", added=3, updated=0, total=3),
        ])
        self.assertEqual(self.read_db("SELECT id, name, is_deprecated FROM danbooru_tags ORDER BY id"),
                         [(1, "tag_1", 0), (3, "nsfw_tag", 0), (5, "tag_5", 1)])
        self.assertEqual(self.read_db("SELECT key, value FROM sync_state"), [("updated_at", stamp(4))])
        self.assertEqual(self.read_db("SELECT * FROM favourites"), [("local",)])
        first_requests = self.server.requests[:]
        self.assertEqual(first_requests[0][1], {"limit": ["1000"], "search[post_count]": [">0"]})
        self.assertEqual([query.get("page") for _, query, _, _ in first_requests],
                         [None, None, None, ["b4"], ["b4"], ["b1"]])
        self.assertEqual(self.sleeps, [2, 2, 0.5, 1, 0.5])
        self.assertTrue(all(path == "/tags.json" and agent == "image-engine/0.1"
                            for path, _, agent, _ in first_requests))
        times = [request[3] for request in first_requests]
        self.assertTrue(all(end - start >= 0.5 for start, end in zip(times, times[1:])))

        self.events.clear()
        self.server.responses.extend([
            (200, [tag(8, 6), tag(5, 7, count=0)]),
            (200, [tag(3, 6, name="renamed_tag", category=5, deprecated=True), tag(1, 4)]),
            (200, []),
        ])
        self.run_sync()
        incremental = self.server.requests[len(first_requests):]
        self.assertTrue(all(query["search[updated_at]"] == [f">{stamp(4)}"]
                            and "search[post_count]" not in query for _, query, _, _ in incremental))
        self.assertEqual([query.get("page") for _, query, _, _ in incremental], [None, ["b5"], ["b1"]])
        self.assertEqual(self.events[-1], dict(event="done", added=1, updated=1, total=3))
        self.assertEqual(self.read_db("SELECT id, name, category, is_deprecated FROM danbooru_tags ORDER BY id"),
                         [(1, "tag_1", 0, 0), (3, "renamed_tag", 5, 1), (8, "tag_8", 0, 0)])
        self.assertEqual(self.read_db("SELECT value FROM sync_state WHERE key='updated_at'"), [(stamp(7),)])

    def test_resume_rebuild_preserves_last_index_until_publish(self):
        self.server.responses.extend([(200, [tag(7, 3)]), (200, [])])
        self.run_sync()
        self.server.responses.extend([(200, [tag(9, 4)]), (500, {})])
        with self.assertRaisesRegex(SyncError, "HTTP 500"):
            self.run_sync(full=True, retries=0)
        self.assertEqual(self.read_db("SELECT id FROM danbooru_tags"), [(7,)])
        self.assertEqual(self.read_db("SELECT value FROM sync_state WHERE key='updated_at'"), [(stamp(3),)])

        self.events.clear()
        self.server.responses.extend([(200, [tag(8, 6), tag(6, 2)]), (200, [])])
        self.run_sync(full=True)
        self.assertEqual(self.server.requests[-2][1]["page"], ["b9"])
        self.assertEqual(self.events, [dict(event="progress", fetched=3, total=None),
                                       dict(event="done", added=3, updated=0, total=3)])
        self.assertEqual(self.read_db("SELECT id FROM danbooru_tags ORDER BY id"), [(6,), (8,), (9,)])
        self.assertEqual(self.read_db("SELECT * FROM sync_state"), [("updated_at", stamp(6))])


if __name__ == "__main__":
    unittest.main()
