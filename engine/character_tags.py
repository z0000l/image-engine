"""Look up a Danbooru character's typical appearance."""

import argparse
import http.client
import json
import time
from contextlib import closing
from urllib.parse import urlencode

from tags_sync import USER_AGENT, emit_json, retry_delay

DANBOORU_HOST = "danbooru.donmai.us"
BODY_TOKENS = frozenset("""
    hair eyes eye ears tail horns halo wings skin freckles mole ahoge bangs braid twintails ponytail bun sidelocks
""".split())
CLOTHING_TOKENS = frozenset("""
    ornament hairclip hairband ribbon bow bowtie necktie hat beret cap glasses earrings choker gloves uniform dress
    shirt blouse skirt jacket vest coat hoodie sweater apron kimono armor cape scarf thighhighs pantyhose socks
    kneehighs shoes boots sleeves collar sailor serafuku leotard
""".split())
DROP_TAGS = frozenset("""
    1girl 1boy solo multiple_girls multiple_boys looking_at_viewer blush smile open_mouth closed_mouth :d holding
    breasts cleavage simple_background white_background upper_body full_body sitting standing navel collarbone parted_lips
""".split())


class CharacterLookupError(Exception):
    pass


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise CharacterLookupError(message)


WIKI_TIMEOUT = 5


def _fetch_json(path, *, timeout=20, attempts=3):
    for attempt in range(attempts):
        delay = 2**attempt
        try:
            with closing(http.client.HTTPSConnection(DANBOORU_HOST, timeout=timeout)) as connection:
                connection.request("GET", path,
                                   headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
                with connection.getresponse() as response:
                    status = response.status
                    if status == 200:
                        return json.load(response)
                    error = f"Danbooru returned HTTP {status}."
                    if status != 429 and not 500 <= status < 600:
                        raise CharacterLookupError(error)
                    delay = max(delay, retry_delay(response.getheader("Retry-After")))
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            error = "Could not read a complete Danbooru response."
        if attempt < attempts - 1:
            time.sleep(delay)
    raise CharacterLookupError(error)


def fetch_related(name, *, category, limit):
    query = urlencode(dict(query=name, category=category, limit=limit))
    return _fetch_json(f"/related_tag.json?{query}")


def fetch_wiki(name):
    query = urlencode({"search[title]": name, "only": "title,other_names"})
    return _fetch_json(f"/wiki_pages.json?{query}", timeout=WIKI_TIMEOUT, attempts=1)


def _related_tags(response, category):
    try:
        rows = response["related_tags"]
        if not isinstance(rows, list):
            raise ValueError()
        tags = []
        for row in rows:
            tag, frequency = row["tag"], row["frequency"]
            name, tag_category = tag["name"], tag["category"]
            if (not isinstance(name, str) or not name or type(tag_category) is not int
                    or type(frequency) not in (int, float) or not 0 <= frequency <= 1):
                raise ValueError()
            if tag_category == category:
                tags.append((name, frequency))
        return tags
    except (KeyError, TypeError, ValueError) as exc:
        raise CharacterLookupError("Danbooru returned an invalid related-tag response.") from exc


def _dedupe(candidates, limit=10):
    return [name for name in candidates if not any(other.endswith(f"_{name}") for other in candidates)][:limit]


def _split_tags(tags):
    body = {}
    clothing = {}
    for name, frequency in tags:
        if name in DROP_TAGS or name.endswith("_breasts"):
            continue
        tokens = set(name.split("_"))
        if tokens & CLOTHING_TOKENS:
            if frequency >= 0.15:
                clothing.setdefault(name, frequency)
        elif tokens & BODY_TOKENS:
            if frequency >= 0.25:
                body.setdefault(name, frequency)

    # Prefer the more typical hair length when both related lengths qualify.
    if ("long_hair" in body and "very_long_hair" in body
            and body["long_hair"] > body["very_long_hair"]):
        del body["very_long_hair"]

    return _dedupe(body, limit=10), _dedupe(clothing, limit=10)


def _is_cjk_ideograph(ch):
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x323AF
    )


def _cjk_names(response, expected_title):
    if not isinstance(response, list):
        return []
    page = next((row for row in response if isinstance(row, dict) and row.get("title") == expected_title), None)
    if page is None:
        return []
    other_names = page.get("other_names")
    if not isinstance(other_names, list):
        return []
    seen = set()
    names = []
    for item in other_names:
        if isinstance(item, str) and item and all(_is_cjk_ideograph(ch) for ch in item) and item not in seen:
            seen.add(item)
            names.append(item)
    return names


def lookup_character(name, *, fetch=None, wiki_fetch=None):
    if not isinstance(name, str) or not name or any(char.isspace() for char in name):
        raise CharacterLookupError("Expected a Danbooru character tag with underscores instead of spaces.")
    if fetch is None:
        fetch = fetch_related
    if wiki_fetch is None:
        wiki_fetch = fetch_wiki
    general = fetch(name, category="general", limit=60)
    general_tags = _related_tags(general, 0)
    post_count = general.get("post_count")
    if type(post_count) is not int or post_count < 0:
        raise CharacterLookupError("Danbooru returned an invalid character post count.")
    copyright_tags = _related_tags(fetch(name, category="copyright", limit=5), 3)
    copyright_name = next((tag for tag, frequency in copyright_tags if frequency >= 0.5), None)
    appearance, outfit = _split_tags(general_tags)
    try:
        wiki = wiki_fetch(name)
    except (CharacterLookupError, OSError, http.client.HTTPException, ValueError):
        wiki = None
    return dict(event="done", character=name, copyright=copyright_name, post_count=post_count,
                appearance=appearance, outfit=outfit, cjk_names=_cjk_names(wiki, name))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    try:
        result = lookup_character(parser.parse_args(argv).name)
    except CharacterLookupError as exc:
        emit_json(dict(event="error", message=str(exc)))
        return 1
    except KeyboardInterrupt:
        emit_json(dict(event="error", message="Character lookup interrupted."))
        return 1
    emit_json(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
