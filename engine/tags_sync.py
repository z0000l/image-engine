"""Synchronize the Danbooru tag index into the app's SQLite database."""

import argparse
import http.client
import json
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

URL = "https://danbooru.donmai.us/tags.json"
USER_AGENT = "image-engine/0.1"
LIMIT = 1000
COLUMNS = "id, name, post_count, category, is_deprecated, updated_at"
SCHEMA = """
CREATE TABLE IF NOT EXISTS danbooru_tags(
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    post_count INTEGER NOT NULL,
    category INTEGER NOT NULL,
    is_deprecated INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sync_state(key TEXT PRIMARY KEY, value TEXT);
"""


class SyncError(Exception):
    pass


def retry_delay(value):
    if value is None:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, OverflowError):
            return 0


class TagClient:
    def __init__(self, url=URL, *, limit=LIMIT, retries=5, sleep=time.sleep, now=time.monotonic):
        self.url = url
        self.limit = limit
        self.retries = retries
        self.sleep = sleep
        self.now = now
        self.next_request = 0

    def fetch(self, *, since, before_id):
        params = {"limit": self.limit}
        if since:
            params["search[updated_at]"] = f">{since}"
        else:
            params["search[post_count]"] = ">0"
        if before_id is not None:
            params["page"] = f"b{before_id}"
        request = Request(f"{self.url}?{urlencode(params)}",
                          headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        for attempt in range(self.retries + 1):
            wait = self.next_request - self.now()
            if wait > 0:
                self.sleep(wait)
            self.next_request = self.now() + 0.5
            delay = 2**attempt
            try:
                with urlopen(request, timeout=30) as response:
                    rows = json.load(response)
                if not isinstance(rows, list):
                    raise SyncError("Danbooru returned a non-list response.")
                return rows
            except HTTPError as exc:
                with closing(exc):
                    if exc.code != 429 and not 500 <= exc.code < 600:
                        raise SyncError(f"Danbooru returned HTTP {exc.code}.") from exc
                    error = f"Danbooru returned HTTP {exc.code} after retrying."
                    delay = max(delay, retry_delay(exc.headers.get("Retry-After")))
            except (URLError, OSError, http.client.HTTPException, ValueError):
                error = "Could not read a complete Danbooru response."
            if attempt == self.retries:
                raise SyncError(error)
            self.sleep(delay)


def timestamp(value):
    return datetime.fromisoformat(value).astimezone(UTC).isoformat(timespec="microseconds")


def parse_tag(tag):
    try:
        tag_id, name, post_count, category, deprecated, updated_at = [tag[key] for key in COLUMNS.split(", ")]
        if (any(type(value) is not int for value in (tag_id, post_count, category))
                or tag_id <= 0 or not isinstance(name, str) or not name or type(deprecated) is not bool):
            raise ValueError()
        return tag_id, name, post_count, category, int(deprecated), updated_at, timestamp(updated_at)
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise SyncError("Danbooru returned an invalid tag record.") from exc


def get_state(db, key):
    row = db.execute("SELECT value FROM sync_state WHERE key = ?", (key,)).fetchone()
    return row[0] if row else None


def set_state(db, key, value):
    db.execute("INSERT INTO sync_state(key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
               (key, value))


def begin_sync(db, full):
    with db:
        db.execute("BEGIN IMMEDIATE")
        saved = get_state(db, "active_sync")
        if saved is not None and (not full or json.loads(saved)["since"] is None):
            return saved
        db.execute("DELETE FROM sync_state WHERE key GLOB 'pending_page:*'")
        since = None if full else get_state(db, "updated_at")
        saved = json.dumps(dict(run=uuid.uuid4().hex, since=since, newest=since, before_id=None, fetched=0))
        set_state(db, "active_sync", saved)
        return saved


def lock_checkpoint(db, saved):
    db.execute("BEGIN IMMEDIATE")
    if get_state(db, "active_sync") != saved:
        raise SyncError("The sync checkpoint changed in another process. Run the sync again to resume.")


def checkpoint_page(db, saved, state, tags):
    previous_id = state["before_id"]
    for tag_id, *_ in tags:
        if previous_id is not None and tag_id >= previous_id:
            raise SyncError("Danbooru returned tags outside the descending ID cursor.")
        previous_id = tag_id

    since = timestamp(state["since"]) if state["since"] else ""
    current_tags = [tag for tag in tags if tag[-1] > since]
    if current_tags:
        newest = max(current_tags, key=lambda tag: tag[-1])
        if state["newest"] is None or newest[-1] > timestamp(state["newest"]):
            state["newest"] = newest[-2]
    state["before_id"] = previous_id
    state["fetched"] += len(current_tags)

    with db:
        lock_checkpoint(db, saved)
        set_state(db, f"pending_page:{previous_id}", json.dumps(current_tags, separators=(",", ":")))
        saved = json.dumps(state)
        set_state(db, "active_sync", saved)
    return saved


def publish(db, saved, state):
    with db:
        lock_checkpoint(db, saved)
        db.execute("""CREATE TEMP TABLE incoming(
            id INTEGER PRIMARY KEY, name TEXT, post_count INTEGER, category INTEGER,
            is_deprecated INTEGER, updated_at TEXT, sort_time TEXT
        )""")
        for (page,) in db.execute("SELECT value FROM sync_state WHERE key GLOB 'pending_page:*'"):
            db.executemany("INSERT INTO incoming VALUES (?, ?, ?, ?, ?, ?, ?)", json.loads(page))

        if state["since"] is None:
            db.execute("DELETE FROM danbooru_tags")

        # Keep the newest positive record if a name moved between IDs during pagination.
        db.execute("""CREATE TEMP TABLE incoming_names AS
            SELECT id FROM (
                SELECT id, row_number() OVER (PARTITION BY name ORDER BY sort_time DESC, id DESC) AS rank
                FROM incoming WHERE post_count > 0
            ) WHERE rank = 1""")
        added, updated = db.execute("""SELECT
                count(*) FILTER (WHERE old.id IS NULL),
                count(*) FILTER (WHERE old.id IS NOT NULL AND (
                    old.name != new.name OR old.post_count != new.post_count OR old.category != new.category
                    OR old.is_deprecated != new.is_deprecated OR old.updated_at != new.updated_at
                ))
            FROM incoming_names JOIN incoming AS new USING (id)
            LEFT JOIN danbooru_tags AS old USING (id)""").fetchone()

        # Clearing touched IDs together also supports renames and tags that became empty.
        db.execute("DELETE FROM danbooru_tags WHERE id IN (SELECT id FROM incoming)")
        db.execute(f"""INSERT INTO danbooru_tags ({COLUMNS})
            SELECT {COLUMNS} FROM incoming
            WHERE id IN (SELECT id FROM incoming_names) ORDER BY sort_time, id
            ON CONFLICT(name) DO UPDATE SET id = excluded.id, post_count = excluded.post_count,
                category = excluded.category, is_deprecated = excluded.is_deprecated, updated_at = excluded.updated_at""")
        total = db.execute("SELECT count(*) FROM danbooru_tags").fetchone()[0]

        if state["newest"] is not None:
            set_state(db, "updated_at", state["newest"])
        else:
            db.execute("DELETE FROM sync_state WHERE key = 'updated_at'")
        db.execute("DELETE FROM sync_state WHERE key = 'active_sync' OR key GLOB 'pending_page:*'")
    return dict(event="done", added=added, updated=updated, total=total)


def sync_tags(path, *, full=False, fetch=None, emit):
    if fetch is None:
        fetch = TagClient().fetch
    with closing(sqlite3.connect(path)) as db:
        db.executescript(SCHEMA)
        saved = begin_sync(db, full)
        while True:
            state = json.loads(saved)
            rows = fetch(since=state["since"], before_id=state["before_id"])
            if not rows:
                emit(publish(db, saved, state))
                return
            tags = [parse_tag(row) for row in rows]
            saved = checkpoint_page(db, saved, state, tags)
            emit(dict(event="progress", fetched=state["fetched"], total=None))


def emit_json(event):
    print(json.dumps(event), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    try:
        sync_tags(args.db, full=args.full, emit=emit_json)
    except KeyboardInterrupt:
        emit_json(dict(event="error", message="Sync interrupted. Run it again to resume."))
        return 130
    except (SyncError, sqlite3.Error) as exc:
        emit_json(dict(event="error", message=str(exc)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
