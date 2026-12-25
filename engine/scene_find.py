"""Find pictures of a place: Brave image search, MediaWiki wikis and Danbooru. No model is called.

    scene_find.py --source brave --query Q --out DIR [--limit 30]      (key in BRAVE_SEARCH_API_KEY, never in argv)
    scene_find.py --source brave --check                               (one tiny search, no downloads)
    scene_find.py --source wiki|danbooru --place P --work-tag T --work-name N --out DIR [--limit 12]
                  [--wiki-api URL [--wiki-prefix TEXT]]     (the work's wiki, instead of the guess from its name)
    scene_find.py --fetch URL --out DIR                                (the full-size picture of one hit)

One source per run, so the app can run them side by side. A run downloads small pictures into DIR (JPEG, at most
1600 px on the long side), prints one `hit` line per picture, then `done` with counts, or `error`.
"""

import argparse
import http.client
import io
import json
import os
import math
import re
import secrets
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request

from aigc_engine import safe_http, system
from aigc_engine.system import install_sigterm
from tags_sync import USER_AGENT, emit_json, retry_delay

MIN_WIDTH = 600
MAX_DOWNLOAD = 15 * 1024 * 1024
MAX_SIDE = 1600
DEADLINE = 100  # seconds for one run (the app stops the script at 120)
SOURCE_CAP = 25  # seconds one wiki or one Danbooru search may take, its downloads included
DANBOORU = "https://danbooru.donmai.us"
BRAVE_API = "https://api.search.brave.com/res/v1/images/search"
BRAVE_KEY_ENV = "BRAVE_SEARCH_API_KEY"
BRAVE_COUNT = 40  # results asked for
BRAVE_THUMBS = 30  # thumbnails downloaded
BRAVE_WORKERS = 6

MSG_NO_KEY = "Set a Brave Search API key in settings to search for pictures on the web"
MSG_BAD_KEY = "The Brave Search API key is invalid or disabled"
MSG_QUOTA = "Brave Search quota or rate limit reached, try again later"
MSG_NETWORK = "Cannot reach Brave Search, check the network and retry"
MSG_REJECTED = "Brave Search rejected this query, try other words"
MSG_BRAVE_DOWN = "Brave Search is having problems, try again later"


class FindError(Exception):
    """A failure with a Chinese message for the app; `code` names the kinds the app reacts to (`no_key`)."""

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise FindError("Invalid arguments")


# ---------- HTTP ----------

class Http:
    """GETs with the app's User-Agent (never a browser's), retrying 429 and 5xx a few times, through an opener that only
    reaches public https addresses. `deadline` (time.monotonic) bounds every wait and every request."""

    def __init__(self, *, attempts=3, sleep=time.sleep, opener=None, now=time.monotonic):
        self.attempts = attempts
        self.sleep = sleep
        self.opener = opener or safe_http.build_opener().open
        self.now = now

    def get(self, url, *, accept="application/json", limit=4 * 1024 * 1024, timeout=15, deadline=None, headers=None,
            attempts=None, retry_429=True):
        """`headers` go to this one request only (a redirect drops credentials, see safe_http). With retry_429=False a
        429 is raised at once as FetchFailed(status=429)."""
        try:
            safe_http.check_url(url)
        except safe_http.Blocked:
            raise Blocked("blocked url") from None
        error = status = None
        attempts = attempts or self.attempts
        for attempt in range(attempts):
            left = None if deadline is None else deadline - self.now()
            if left is not None and left < 1:
                raise FetchFailed("out of time")
            delay = 2 ** attempt
            request = Request(url, headers={**(headers or {}), "User-Agent": USER_AGENT, "Accept": accept})
            try:
                with self.opener(request, timeout=timeout if left is None else min(timeout, left)) as response:
                    length = response.headers.get("Content-Length")
                    if length and length.isdigit() and int(length) > limit:
                        raise TooLarge("too large")
                    data = response.read(limit + 1)
                    if len(data) > limit:
                        raise TooLarge("too large")
                    return data
            except safe_http.Blocked:
                raise Blocked("blocked redirect") from None
            except HTTPError as exc:
                with exc:
                    if exc.code in (401, 403):
                        raise Refused(f"HTTP {exc.code}", status=exc.code) from None
                    if exc.code == 429 and not retry_429:
                        raise FetchFailed("HTTP 429", status=429) from None
                    if exc.code != 429 and not 500 <= exc.code < 600:
                        raise FetchFailed(f"HTTP {exc.code}", status=exc.code) from None
                    error, status = f"HTTP {exc.code}", exc.code
                    delay = max(delay, min(10, retry_delay(exc.headers.get("Retry-After"))))
            except URLError as exc:
                if isinstance(exc.reason, (safe_http.UnsafeAddress, safe_http.Blocked)):
                    raise Blocked("not a public address") from None
                error = "URLError"
            except (OSError, http.client.HTTPException, ValueError) as exc:
                error = type(exc).__name__
            if attempt < attempts - 1:
                if deadline is not None and self.now() + delay + 1 > deadline:
                    break
                self.sleep(delay)
        raise FetchFailed(error or "failed", status=status)

    def json(self, url, *, deadline=None, **kw):
        try:
            return json.loads(self.get(url, deadline=deadline, **kw))
        except ValueError as exc:
            raise FetchFailed("not JSON") from exc


class FetchFailed(Exception):
    def __init__(self, message="failed", status=None):
        super().__init__(message)
        self.status = status


class Refused(FetchFailed):
    """The server would not hand the file to a script (HTTP 401/403)."""


class TooLarge(FetchFailed):
    pass


class Blocked(FetchFailed):
    """Not https, or not a public address (also after a redirect)."""


def _query_rows(response, key):
    """`query.<key>` of a MediaWiki answer, or [] when the answer has another shape."""
    if not isinstance(response, dict) or not isinstance(response.get("query"), dict):
        return []
    rows = response["query"].get(key)
    if isinstance(rows, dict):
        rows = list(rows.values())
    return rows if isinstance(rows, list) else []


# ---------- MediaWiki ----------

def _query(api, **params):
    params.update(action="query", format="json", formatversion="2")
    return f"{api}?{urlencode(params)}"


def search_titles(response):
    """`list=search` → file titles."""
    rows = _query_rows(response, "search")
    return [r["title"] for r in rows if isinstance(r, dict) and isinstance(r.get("title"), str)]


def allimages_titles(response):
    """`list=allimages` → file titles."""
    rows = _query_rows(response, "allimages")
    titles = []
    for r in rows:
        if isinstance(r, dict):
            t = r.get("title") or (f"File:{r['name']}" if isinstance(r.get("name"), str) else None)
            if isinstance(t, str):
                titles.append(t)
    return titles


def imageinfo(response):
    """`prop=imageinfo` → [{title, url, page, width, height, mime}] for the pages that have one."""
    pages = _query_rows(response, "pages")
    out = []
    for p in pages:
        if not isinstance(p, dict) or not isinstance(p.get("title"), str):
            continue
        infos = p.get("imageinfo")
        if not isinstance(infos, list) or not infos or not isinstance(infos[0], dict):
            continue
        i = infos[0]
        url, w, h = i.get("url"), i.get("width"), i.get("height")
        if not isinstance(url, str) or type(w) is not int or type(h) is not int:
            continue
        out.append(dict(title=p["title"], url=url, page=i.get("descriptionurl") if isinstance(i.get("descriptionurl"), str) else url,
                        width=w, height=h, mime=i.get("mime") if isinstance(i.get("mime"), str) else ""))
    return out


def usable(width, height):
    return width >= MIN_WIDTH and width > height


def file_label(title, prefix=""):
    """`File:Scene_ScienceLab_Night.jpg`, prefix `Scene_` → `Science Lab Night`."""
    name = re.sub(r"^[^:]+:", "", title)
    name = re.sub(r"\.[A-Za-z0-9]{2,5}$", "", name).replace("_", " ")
    name = name.removeprefix(prefix.replace("_", " "))
    name = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=\d)", " ", name)
    return re.sub(r"\s+", " ", name).strip() or title


def source_name(api):
    host = urlsplit(api).hostname or ""
    m = re.match(r"^([a-z0-9-]+)\.fandom\.com$", host)
    return f"{m.group(1)} Fandom" if m else host


_TAG = re.compile(r"^[a-z0-9][a-z0-9_()'.:!?-]{0,79}$")
_PREFIX = re.compile(r"[A-Za-z0-9_ -]{0,20}")


def valid_api(url):
    """An https MediaWiki endpoint: no credentials, no port, no query, the path ends in api.php."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return (parts.scheme == "https" and port is None and bool(parts.hostname) and "." in parts.hostname
            and not parts.username and not parts.password and not parts.query and not parts.fragment
            and parts.path.endswith("/api.php") and ".." not in parts.path)


def valid_wiki(api, prefix):
    """A wiki the caller names: an endpoint as `valid_api` and safe_http take it, and a short file-name prefix."""
    try:
        safe_http.check_url(api)
    except safe_http.Blocked:
        return False
    return valid_api(api) and bool(_PREFIX.fullmatch(prefix))


def ascii_terms(place):
    """The words of the place that can be searched on an English wiki (CJK words are left out: nothing translates them)."""
    out = []
    for w in re.split(r"\s+", place.strip()):
        w = re.sub(r"[^A-Za-z0-9'-]", "", w)
        if w and w.lower() not in out:
            out.append(w.lower())
    return out[:6]


def work_title(work_tag, work_name):
    """The work's English name: the one the app passed, else made from the tag (`someone_(example_quest)` is not one)."""
    if work_name.strip():
        return work_name.strip()
    return re.sub(r"_\(.*\)$", "", work_tag).replace("_", " ").strip()


def wiki_targets(work_tag, work_name, api="", prefix=""):
    """[(api, file-name prefix, guessed)]: the wiki the caller named, else Fandom wikis guessed from the work's name
    (`examplequest` and `example-quest`)."""
    if api:
        return [(api, prefix, False)]
    words = re.sub(r"[^a-z0-9 -]", "", work_title(work_tag, work_name).lower()).split()
    if not words:
        return []
    out = []
    for slug in ("".join(words), "-".join(words)):
        api = f"https://{slug}.fandom.com/api.php"
        if valid_api(api) and not any(a == api for a, _, _ in out):
            out.append((api, "", True))
    return out


def term_score(title, terms):
    """How many of the place's words the file name has (a word of six letters or more also counts by its first three)."""
    compact = re.sub(r"[^a-z0-9]", "", title.lower())
    return sum(1 for t in terms if t in compact or (len(t) >= 6 and t[:3] in compact))


def wiki_searches(prefix, terms, work_name):
    """(file-name prefixes, full-text searches) for the place on a wiki."""
    camel = "".join(t.capitalize() for t in terms)
    prefixes = [f"{prefix}{camel}"] if terms else []
    prefixes += [f"{prefix}{t.capitalize()}" for t in terms]
    if not terms and prefix:
        prefixes = [prefix]
    texts = [" ".join(terms)] if terms else ([work_name] if work_name and not prefix else [])
    if terms and prefix:
        texts.append(f"{prefix.strip('_')} {' '.join(terms)}")
    seen = []
    return ([x for x in prefixes if not (x in seen or seen.append(x))][:4], texts[:2])


def wiki_candidates(api, prefixes, texts, terms, http, deadline, prefix=""):
    """Candidate pictures on one wiki: file-name prefixes and full-text file search, then their sizes. The ones whose
    names have the most of the place's words come first."""
    titles = []
    urls = [_query(api, list="allimages", aiprefix=p.replace(" ", "_"), ailimit="20") for p in prefixes]
    urls += [_query(api, list="search", srnamespace="6", srsearch=t, srlimit="20") for t in texts]
    for url in urls:
        if time.monotonic() > deadline:
            break
        try:
            found = (search_titles if "list=search" in url else allimages_titles)(http.json(url, deadline=deadline))
        except FetchFailed:
            continue
        titles += [t for t in found if t not in titles]
    out = []
    order = {t: n for n, t in enumerate(titles)}
    info = []
    for i in range(0, min(len(titles), 100), 50):
        if time.monotonic() > deadline:
            break
        try:
            info += imageinfo(http.json(_query(api, prop="imageinfo", iiprop="url|size|mime",
                                               titles="|".join(titles[i:i + 50])), deadline=deadline))
        except FetchFailed:
            continue
    for item in sorted(info, key=lambda x: (-term_score(x["title"], terms), order.get(x["title"], 1 << 30))):
        if usable(item["width"], item["height"]) and item["url"].startswith("https://"):
            out.append(dict(url=item["url"], page=item["page"], label=file_label(item["title"], prefix),
                            source=source_name(api)))
    return out


# ---------- Danbooru ----------

def danbooru_posts_url(tags):
    # Danbooru allows two tags per search without an account. Rating and shape are checked here.
    return f"{DANBOORU}/posts.json?{urlencode({'tags': tags, 'limit': '20'})}"


def danbooru_tag_url(terms):
    """A general tag (category 0) whose name has the place's words in this order, the most used first."""
    return f"{DANBOORU}/tags.json?" + urlencode({"search[name_matches]": "*" + "_".join(terms) + "*",
                                                 "search[category]": "0", "search[order]": "count", "limit": "5"})


def pick_general_tag(response):
    """The first tag of a `tags.json` answer that is in use and has a plain name; None otherwise."""
    if not isinstance(response, list):
        return None
    for t in response:
        if (isinstance(t, dict) and isinstance(t.get("name"), str) and _TAG.match(t["name"])
                and type(t.get("post_count")) is int and t["post_count"] > 0 and t.get("category", 0) == 0):
            return t["name"]
    return None


def danbooru_candidates(response, label):
    if not isinstance(response, list):
        return []
    out = []
    for p in response:
        if not isinstance(p, dict) or p.get("rating") != "g":
            continue
        w, h, url, pid = p.get("image_width"), p.get("image_height"), p.get("large_file_url"), p.get("id")
        if type(w) is not int or type(h) is not int or not isinstance(url, str) or type(pid) is not int:
            continue
        if not usable(w, h) or not url.startswith("https://"):
            continue
        out.append(dict(url=url, page=f"{DANBOORU}/posts/{pid}", label=label, source="Danbooru"))
    return out


# ---------- downloads ----------

def sniff(data):
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def save_picture(data, out_dir, index, prefix="hit"):
    """Checks the bytes and writes them as a new `<prefix>-NN-<random>.jpg` in out_dir (≤ 1600 px on the long side).
    The file is created exclusively inside the folder opened once, so nothing that already exists there (a link, a
    hard link to a file elsewhere) is ever written to. Returns the path."""
    if len(data) > MAX_DOWNLOAD:
        raise TooLarge("too large")
    if not sniff(data):
        raise FetchFailed("not a picture")
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 60_000_000
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ("JPEG", "PNG", "WEBP"):
                raise FetchFailed("not a picture")
            im.thumbnail((MAX_SIDE, MAX_SIDE))
            rgb = im.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise FetchFailed("unreadable picture") from exc
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=88)
    with system.Folder(out_dir) as folder:
        for _ in range(8):
            name = f"{prefix}-{index:02d}-{secrets.token_hex(4)}.jpg"
            try:
                fd = folder.new_file(name)
            except FileExistsError:
                continue
            with os.fdopen(fd, "wb") as f:
                f.write(buf.getvalue())
            return os.path.join(os.path.realpath(out_dir), name)
        raise FetchFailed("no free name")


# ---------- Brave ----------

_KEY = re.compile(r"^[\x21-\x7e]{8,256}$")


def brave_key(environ):
    """The key from the environment (never from argv). Raises FindError when it is missing or cannot be a key."""
    key = (environ.get(BRAVE_KEY_ENV) or "").strip()
    if not key:
        raise FindError(MSG_NO_KEY, code="no_key")
    if not _KEY.match(key):
        raise FindError(MSG_BAD_KEY, code="bad_key")
    return key


def brave_url(query, count):
    return f"{BRAVE_API}?{urlencode({'q': query, 'count': str(count), 'safesearch': 'strict'})}"


def brave_results(response):
    """The documented image search answer as [{thumb, full, page, title, site, width, height}]: https thumbnails only,
    the same thumbnail once."""
    rows = response.get("results") if isinstance(response, dict) else None
    if not isinstance(rows, list):
        return []
    out, seen = [], set()
    for r in rows:
        if not isinstance(r, dict):
            continue
        thumb = r["thumbnail"].get("src") if isinstance(r.get("thumbnail"), dict) else None
        if not isinstance(thumb, str) or not thumb.startswith("https://") or thumb in seen:
            continue
        seen.add(thumb)
        props = r["properties"] if isinstance(r.get("properties"), dict) else {}
        meta = r["meta_url"] if isinstance(r.get("meta_url"), dict) else {}
        full = props.get("url") if isinstance(props.get("url"), str) and props["url"].startswith("https://") else ""
        site = next((v for v in (r.get("source"), meta.get("hostname"), meta.get("netloc")) if isinstance(v, str) and v), "")
        size = lambda k: props[k] if type(props.get(k)) is int and props[k] > 0 else 0
        out.append(dict(thumb=thumb, full=full, page=r["url"] if isinstance(r.get("url"), str) else "",
                        title=(r["title"].strip() if isinstance(r.get("title"), str) else "")[:200] or site,
                        site=site, width=size("width"), height=size("height")))
    return out


def brave_search(query, key, http, count, deadline=None):
    """One call of the image search API. Raises FindError with the Chinese message for what went wrong; the key is
    never part of a message."""
    try:
        return brave_results(http.json(brave_url(query, count), headers={"X-Subscription-Token": key}, retry_429=False,
                                       limit=8 * 1024 * 1024, deadline=deadline))
    except Refused:
        raise FindError(MSG_BAD_KEY, code="bad_key") from None
    except Blocked:
        raise FindError(MSG_NETWORK, code="network") from None
    except FetchFailed as exc:
        if exc.status == 429:
            raise FindError(MSG_QUOTA, code="rate_limited") from None
        if exc.status in (400, 422):
            raise FindError(MSG_REJECTED, code="rejected") from None
        if exc.status is None:
            raise FindError(MSG_NETWORK, code="network") from None
        raise FindError(MSG_BRAVE_DOWN, code="unavailable") from None


def brave_find(query, out_dir, *, key, http, emit, limit=BRAVE_THUMBS, now=time.monotonic, deadline=None):
    """Asks for BRAVE_COUNT results, downloads at most `limit` thumbnails (a few at a time, handed out in Brave's
    order) and prints one hit per picture: the thumbnail's path, the page, the site and the full-size URL."""
    deadline = deadline if deadline is not None else now() + DEADLINE
    found = brave_search(query, key, http, BRAVE_COUNT, deadline)
    counts = dict(hits=0, refused=0, failed=0)
    refusing = {}
    lock = threading.Lock()

    def download(index, r):
        host = urlsplit(r["thumb"]).hostname or ""
        with lock:
            if refusing.get(host, 0) >= 3 or now() >= deadline:
                return "refused" if refusing.get(host, 0) >= 3 else "failed"
        try:
            data = http.get(r["thumb"], accept="image/*", limit=MAX_DOWNLOAD, timeout=20, deadline=deadline)
            return save_picture(data, out_dir, index)
        except Refused:
            with lock:
                refusing[host] = refusing.get(host, 0) + 1
            return "refused"
        except FetchFailed:
            return "failed"

    with ThreadPoolExecutor(max_workers=BRAVE_WORKERS) as pool:
        futures = [(r, pool.submit(download, i + 1, r)) for i, r in enumerate(found[:limit])]
        for r, future in futures:
            if counts["hits"] >= limit:
                future.cancel()
                continue
            result = future.result()
            if result in ("refused", "failed"):
                counts[result] += 1
                continue
            counts["hits"] += 1
            emit(dict(event="hit", path=result, label=r["title"], source=r["site"], url=r["page"], full=r["full"],
                      width=r["width"], height=r["height"]))
    return dict(event="done", **counts)


def fetch_full(url, out_dir, *, http, deadline=None):
    """The full-size picture of a hit as a JPEG (≤ 1600 px). When the origin will not give it (a refusal or anything
    else), the result says the thumbnail is to be used: `fallback`. Nothing is faked to get past a refusal."""
    try:
        data = http.get(url, accept="image/*", limit=MAX_DOWNLOAD, timeout=25, deadline=deadline)
        return dict(event="done", path=save_picture(data, out_dir, 0, prefix="full"))
    except Refused:
        return dict(event="done", fallback="thumbnail", reason="refused")
    except FetchFailed:
        return dict(event="done", fallback="thumbnail", reason="failed")


# ---------- the search ----------

def interleave(groups):
    """Round robin over the groups (each wiki, each Danbooru search), so no single source fills every slot."""
    groups = [list(g) for g in groups if g]
    out = []
    while groups:
        for g in groups:
            out.append(g.pop(0))
        groups = [g for g in groups if g]
    return out


def wiki_sources(work_tag, work_name, place, api="", prefix=""):
    return [dict(kind="wiki", api=api, prefix=prefix, guessed=guessed, terms=ascii_terms(place), work=work_title(work_tag, work_name))
            for api, prefix, guessed in wiki_targets(work_tag, work_name, api, prefix)]


def danbooru_sources(work_tag, work_name, place, http, deadline):
    """The work's scenery, and the general tag the place's words name when Danbooru has one."""
    out = []
    if work_tag and _TAG.match(work_tag):
        out.append(dict(kind="danbooru", tags=f"{work_tag} scenery", label=f"{work_title(work_tag, work_name)} scenery"))
    terms = ascii_terms(place)
    if terms:
        try:
            tag = pick_general_tag(http.json(danbooru_tag_url(terms), deadline=deadline))
        except FetchFailed:
            tag = None
        if tag:
            out.insert(0, dict(kind="danbooru", tags=f"{tag} no_humans", label=tag.replace("_", " ")))
    return out


def find(out_dir, *, sources, http, emit, limit=12, now=time.monotonic, deadline=None):
    """Searches source by source (each wiki, each Danbooru search). Each source gets at most SOURCE_CAP seconds,
    listing and downloading included, and downloads its share of the hits right away, so pictures show up early;
    what is left over is downloaded at the end. Nothing starts after `deadline`."""
    deadline = deadline if deadline is not None else now() + DEADLINE
    counts = dict(hits=0, refused=0, failed=0)
    seen = set()
    refusing = {}  # host -> refusals: a host that refused three times is not asked again
    share = max(2, math.ceil(limit / max(1, len(sources))))
    leftovers = []

    def download(c, until):
        if c["url"] in seen:
            return
        seen.add(c["url"])
        host = urlsplit(c["url"]).hostname or ""
        if refusing.get(host, 0) >= 3:
            counts["refused"] += 1
            return
        try:
            data = http.get(c["url"], accept="image/*", limit=MAX_DOWNLOAD, timeout=20, deadline=until)
            path = save_picture(data, out_dir, counts["hits"] + 1)
        except Refused:
            counts["refused"] += 1
            refusing[host] = refusing.get(host, 0) + 1
            return
        except FetchFailed:
            counts["failed"] += 1
            return
        counts["hits"] += 1
        emit(dict(event="hit", path=path, label=c["label"], source=c["source"], url=c["page"]))

    for src in sources:
        if counts["hits"] >= limit or now() >= deadline:
            break
        until = min(deadline, now() + SOURCE_CAP)
        if src["kind"] == "wiki":
            api = src["api"]
            if src["guessed"]:
                try:  # a guessed Fandom wiki may not exist: one request tells
                    http.json(_query(api, meta="siteinfo"), deadline=until, attempts=1)
                except FetchFailed:
                    continue
            prefixes, texts = wiki_searches(src["prefix"], src["terms"], src["work"])
            candidates = wiki_candidates(api, prefixes, texts, src["terms"], http, until, src["prefix"])
        else:
            try:
                candidates = danbooru_candidates(http.json(danbooru_posts_url(src["tags"]), deadline=until), src["label"])
            except FetchFailed:
                continue
        taken = 0
        for i, c in enumerate(candidates):
            if taken >= share or counts["hits"] >= limit or now() >= until:
                leftovers.append(candidates[i:])
                break
            before = counts["hits"]
            download(c, until)
            taken += counts["hits"] - before
    for c in interleave(leftovers):
        if counts["hits"] >= limit or now() >= deadline:
            break
        download(c, deadline)
    return dict(event="done", **counts)


def fixture_find(fixture, source, out_dir, emit, limit):
    """DEV screenshots: pictures and labels from a local JSON file, through the same checks, no network. The file is
    a list, or an object with one list per source."""
    with open(fixture, encoding="utf-8") as f:
        items = json.load(f)
    if isinstance(items, dict):
        items = items.get(source, [])
    hits = 0
    for item in items[:limit]:
        with open(item["file"], "rb") as f:
            data = f.read(MAX_DOWNLOAD + 1)
        path = save_picture(data, out_dir, hits + 1)
        hits += 1
        emit(dict(event="hit", path=path, label=item["label"], source=item["source"], url=item["url"],
                  full=item.get("full", ""), width=item.get("width", 0), height=item.get("height", 0)))
    return dict(event="done", hits=hits, refused=0, failed=0)


def main(argv=None, *, http=None, environ=None, now=time.monotonic):
    deadline = now() + DEADLINE
    environ = os.environ if environ is None else environ
    install_sigterm(environ)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=("brave", "wiki", "danbooru"))
    p.add_argument("--query", default="")
    p.add_argument("--place", default=None)
    p.add_argument("--work-tag", default="")
    p.add_argument("--work-name", default="")
    p.add_argument("--wiki-api", default="")
    p.add_argument("--wiki-prefix", default="")
    p.add_argument("--out")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--check", action="store_true")
    p.add_argument("--fetch")
    p.add_argument("--fixture", help=argparse.SUPPRESS)
    try:
        args = p.parse_args(sys.argv[1:] if argv is None else argv)
        if args.check:
            if args.source != "brave":
                raise FindError("Invalid arguments")
            brave_search("test", brave_key(environ), http or Http(), 1, deadline)
            emit_json(dict(event="done"))
            return 0
        if not args.out or not os.path.isdir(args.out):
            raise FindError("The download folder does not exist")
        if args.fetch:
            emit_json(fetch_full(args.fetch, args.out, http=http or Http(), deadline=deadline))
            return 0
        if not args.source:
            raise FindError("Invalid arguments")
        if (args.wiki_api and not valid_wiki(args.wiki_api, args.wiki_prefix)) or (args.wiki_prefix and not args.wiki_api):
            raise FindError("Invalid arguments")
        query = args.query.strip()
        place = (args.place if args.place is not None else query).strip()
        if not query or len(query) > 200 or len(place) > 200 or len(args.work_tag) > 80 or len(args.work_name) > 120:
            raise FindError("Invalid search query")
        limit = max(1, min(args.limit or (BRAVE_THUMBS if args.source == "brave" else 12), 40))
        if args.fixture:
            result = fixture_find(args.fixture, args.source, args.out, emit_json, limit)
        elif args.source == "brave":
            result = brave_find(query, args.out, key=brave_key(environ), http=http or Http(), emit=emit_json,
                                limit=limit, now=now, deadline=deadline)
        else:
            http = http or Http()
            work_tag = args.work_tag.strip().lower()
            if args.source == "wiki":
                sources = wiki_sources(work_tag, args.work_name, place, args.wiki_api, args.wiki_prefix)
            else:
                sources = danbooru_sources(work_tag, args.work_name, place, http, min(deadline, now() + SOURCE_CAP))
            if not sources:
                emit_json(dict(event="done", hits=0, refused=0, failed=0, reason="no_work"))
                return 0
            result = find(args.out, sources=sources, http=http, emit=emit_json, limit=limit, now=now, deadline=deadline)
    except FindError as exc:
        emit_json(dict(event="error", message=str(exc), **({"code": exc.code} if exc.code else {})))
        return 1
    except KeyboardInterrupt:
        emit_json(dict(event="error", message="Cancelled"))
        return 1
    except Exception:  # never a traceback on stdout
        emit_json(dict(event="error", message="Unexpected error while searching for pictures"))
        return 1
    emit_json(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
