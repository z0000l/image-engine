"""Synchronize Danbooru tag group wiki pages into the app's SQLite database."""

import argparse
import http.client
import json
import re
import sqlite3
import time
from contextlib import closing
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from tags_sync import USER_AGENT, emit_json, retry_delay

URL = "https://danbooru.donmai.us/wiki_pages.json"
TAG_GROUPS_TITLE = "tag_groups"
SCHEMA = """
CREATE TABLE IF NOT EXISTS danbooru_tag_groups(
    tag TEXT NOT NULL,
    grp TEXT NOT NULL,
    PRIMARY KEY(tag, grp)
);
"""

_LINK_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
_TOC_RE = re.compile(r"\[expand=[^\]]*table of contents[^\]]*\].*?\[/expand\]", re.IGNORECASE | re.DOTALL)
_HEADING_RE = re.compile(r"^h[1-6](?:#[^\s.]+)?\.\s*(.+?)\s*$", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\*+\s+(.+?)\s*$")
_MEDIA_PREFIX_RE = re.compile(r"^!(?:post|asset)\s+#\d+:\s*", re.IGNORECASE)
_BARE_TAG_RE = re.compile(r"^[a-z0-9_'\-/()]+(?: [a-z0-9_'\-/()]+){0,4}$")

_META_PREFIXES = (
    "tag_group:",
    "list_of_",
    "help:",
    "howto:",
    "about:",
    "pool_group:",
    "danbooru:",
    "user:",
    "forum:",
    "post:",
    "pool:",
    "artist:",
    "wiki:",
    "bur:",
    "tag_alias:",
    "tag_implication:",
    "search:",
    "http://",
    "https://",
)
_META_EXACT = frozenset({"tag_groups", "pool_groups", "list_of_meta-wikis"})
_SKIP_HEADINGS = frozenset({"see also", "related tag groups", "related", "external links"})


class TagGroupsSyncError(Exception):
    pass


def normalize_wiki_title(raw):
    target = raw.split("|", 1)[0].split("#", 1)[0].strip().lower()
    if not target:
        return ""
    return "_".join(target.split())


def extract_group_titles(body):
    """Return unique `tag_group:*` wiki page titles linked from `tag_groups`, in order."""
    if not isinstance(body, str) or not body:
        return []
    cleaned = _TOC_RE.sub("", body)
    seen = set()
    titles = []
    for match in _LINK_RE.finditer(cleaned):
        title = normalize_wiki_title(match.group(1))
        if title.startswith("tag_group:") and len(title) > len("tag_group:") and title not in seen:
            seen.add(title)
            titles.append(title)
    return titles


def _is_valid_tag(tag):
    if not tag or tag in _META_EXACT:
        return False
    if any(tag.startswith(prefix) for prefix in _META_PREFIXES):
        return False
    if any(ch in tag for ch in "\r\n\t\"<>[]{}"):
        return False
    return True


def _link_label(match):
    inner = match.group(1)
    return inner.split("|", 1)[1] if "|" in inner else inner


def extract_group_tags(body):
    """Extract normalized Danbooru tag names from a `tag_group:*` wiki body."""
    if not isinstance(body, str) or not body:
        return []
    cleaned = _TOC_RE.sub("", body)
    seen = set()
    tags = []
    skip_section = False

    def add(raw_tag):
        tag = normalize_wiki_title(raw_tag)
        if _is_valid_tag(tag) and tag not in seen:
            seen.add(tag)
            tags.append(tag)

    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            heading_text = heading.group(1).strip()
            plain = _LINK_RE.sub(_link_label, heading_text).strip().lower()
            skip_section = plain in _SKIP_HEADINGS
            if not skip_section:
                for link in _LINK_RE.findall(heading_text):
                    add(link)
            continue
        if skip_section:
            continue

        bullet = _BULLET_RE.match(line)
        if not bullet:
            for link in _LINK_RE.findall(line):
                add(link)
            continue

        # Identify the list item body first; DText links inside the description do not name tags.
        text = _MEDIA_PREFIX_RE.sub("", bullet.group(1)).strip()
        for sep in (" - ", " – ", " — "):
            if sep in text:
                text = text.split(sep, 1)[0].strip()
        links = _LINK_RE.findall(text)
        if links:
            for link in links:
                add(link)
            continue
        if not text or ":" in text:
            continue
        if _BARE_TAG_RE.match(text):
            add(text)

    return tags


class WikiClient:
    def __init__(self, url=URL, *, retries=4, timeout=30, sleep=time.sleep, now=time.monotonic):
        self.url = url
        self.retries = retries
        self.timeout = timeout
        self.sleep = sleep
        self.now = now
        self.next_request = 0

    def fetch_page(self, title):
        params = {"search[title]": title, "only": "title,body"}
        request = Request(
            f"{self.url}?{urlencode(params)}",
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        for attempt in range(self.retries + 1):
            wait = self.next_request - self.now()
            if wait > 0:
                self.sleep(wait)
            self.next_request = self.now() + 0.5
            delay = 2**attempt
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    rows = json.load(response)
                if not isinstance(rows, list):
                    raise TagGroupsSyncError("Danbooru returned a non-list wiki response.")
                expected = normalize_wiki_title(title)
                for row in rows:
                    if isinstance(row, dict) and normalize_wiki_title(str(row.get("title", ""))) == expected:
                        return row
                return None
            except HTTPError as exc:
                with closing(exc):
                    if exc.code == 404:
                        return None
                    if exc.code != 429 and not 500 <= exc.code < 600:
                        raise TagGroupsSyncError(f"Danbooru returned HTTP {exc.code}.") from exc
                    error = f"Danbooru returned HTTP {exc.code} after retrying."
                    delay = max(delay, retry_delay(exc.headers.get("Retry-After")))
            except (URLError, OSError, http.client.HTTPException, ValueError):
                error = "Could not read a complete Danbooru wiki response."
            if attempt == self.retries:
                raise TagGroupsSyncError(error)
            self.sleep(delay)


def _checked_page(page, title, what):
    """Return the page body after checking the page is the one requested and has a body."""
    if not isinstance(page, dict):
        raise TagGroupsSyncError(f"Could not read the Danbooru {what} wiki page.")
    if normalize_wiki_title(str(page.get("title", ""))) != normalize_wiki_title(title):
        raise TagGroupsSyncError(f"Danbooru returned a different page for {title}.")
    body = page.get("body")
    if not isinstance(body, str) or not body.strip():
        raise TagGroupsSyncError(f"The Danbooru {what} wiki page has no content.")
    return body


def sync_tag_groups(path, *, fetch_page=None, emit):
    if fetch_page is None:
        fetch_page = WikiClient().fetch_page

    index_body = _checked_page(fetch_page(TAG_GROUPS_TITLE), TAG_GROUPS_TITLE, TAG_GROUPS_TITLE)
    group_titles = extract_group_titles(index_body)
    if not group_titles:
        raise TagGroupsSyncError("The Danbooru tag_groups wiki page lists no tag groups.")
    total = len(group_titles)
    rows = []
    synced_groups = 0

    # Every group page must be valid before the table is touched; any failure keeps the old table.
    for idx, title in enumerate(group_titles, start=1):
        grp = title[len("tag_group:"):]
        body = _checked_page(fetch_page(title), title, title)
        tags = extract_group_tags(body)
        if tags:
            synced_groups += 1
            rows.extend((tag, grp) for tag in tags)
        emit(dict(event="progress", fetched=idx, total=total))

    if not rows:
        raise TagGroupsSyncError("No tags could be read from the Danbooru tag group pages.")

    with closing(sqlite3.connect(path)) as db:
        db.executescript(SCHEMA)
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM danbooru_tag_groups")
            db.executemany("INSERT OR IGNORE INTO danbooru_tag_groups(tag, grp) VALUES (?, ?)", rows)
            mappings = db.execute("SELECT COUNT(*) FROM danbooru_tag_groups").fetchone()[0]

    emit(dict(event="done", groups=synced_groups, mappings=mappings))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    args = parser.parse_args(argv)
    try:
        sync_tag_groups(args.db, emit=emit_json)
    except KeyboardInterrupt:
        emit_json(dict(event="error", message="Tag group sync interrupted."))
        return 130
    except (TagGroupsSyncError, sqlite3.Error) as exc:
        emit_json(dict(event="error", message=str(exc)))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
