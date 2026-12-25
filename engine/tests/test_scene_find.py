import io
import json
import os
import socket
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scene_find as sf
from aigc_engine import safe_http
from tags_sync import USER_AGENT

FIXTURES = Path(__file__).resolve().parent / "fixtures"


# The non-ASCII strings below are Chinese search words ("science club lab", "example quest"), as people type them.
def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def picture(fmt="JPEG", size=(2000, 1000)):
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 80, 120)).save(buf, fmt)
    return buf.getvalue()


class FakeHttp:
    """Answers by URL: JSON for the APIs, bytes or a refusal for pictures. Records every URL asked for."""

    def __init__(self, routes):
        self.routes = routes
        self.urls = []

    def _answer(self, url):
        self.urls.append(url)
        for match, answer in self.routes:
            if match(url):
                if isinstance(answer, Exception):
                    raise answer
                return answer
        raise sf.FetchFailed("no route")

    def json(self, url, **kw):
        return self._answer(url)

    def get(self, url, **kw):
        return self._answer(url)


def is_api(url, **want):
    parts = urlsplit(url)
    q = {k: v[0] for k, v in parse_qs(parts.query).items()}
    return parts.path.endswith("api.php") and all(q.get(k) == v for k, v in want.items())


class ParseTest(unittest.TestCase):
    def test_mediawiki_titles(self):
        self.assertEqual(sf.search_titles(fixture("mediawiki_search_example_quest.json"))[0], "File:Scene ScienceLab.jpg")
        self.assertEqual(sf.allimages_titles(fixture("mediawiki_allimages_example_quest.json")),
                         ["File:Scene ScienceLab.jpg", "File:Scene ScienceLab Night.jpg"])

    def test_imageinfo(self):
        info = sf.imageinfo(fixture("mediawiki_imageinfo_example_quest.json"))
        self.assertEqual(len(info), 4)
        self.assertEqual(info[0]["url"], "https://wiki.example.com/images/1/1a/Scene_ScienceLab.jpg")
        self.assertEqual(info[0]["page"], "https://wiki.example.com/wiki/File:Scene_ScienceLab.jpg")
        usable = [i["title"] for i in info if sf.usable(i["width"], i["height"])]
        self.assertEqual(usable, ["File:Scene ScienceLab.jpg", "File:Scene ScienceLab Night.jpg"])

    def test_labels_and_sources(self):
        self.assertEqual(sf.file_label("File:Scene ScienceLab Night.jpg", "Scene_"), "Science Lab Night")
        self.assertEqual(sf.file_label("File:Scene_HarborTerrace.jpg", "Scene_"), "Harbor Terrace")
        self.assertEqual(sf.file_label("File:Scene_HarborTerrace.jpg"), "Scene Harbor Terrace")
        self.assertEqual(sf.source_name("https://gochiusa.fandom.com/api.php"), "gochiusa Fandom")
        self.assertEqual(sf.source_name("https://wiki.example.com/w/api.php"), "wiki.example.com")

    def test_danbooru_keeps_general_landscape_samples(self):
        hits = sf.danbooru_candidates(fixture("danbooru_posts_example_shrine.json"), "example shrine")
        self.assertEqual([h["page"] for h in hits], ["https://danbooru.donmai.us/posts/11757472",
                                                     "https://danbooru.donmai.us/posts/11757477"])
        self.assertEqual(hits[0]["url"], "https://cdn.donmai.us/sample/aa/bb/sample-1.jpg")
        self.assertEqual(hits[0]["label"], "example shrine")
        self.assertEqual(sf.danbooru_candidates({"success": False}, "x"), [])

    def test_danbooru_searches_use_two_tags(self):
        q = parse_qs(urlsplit(sf.danbooru_posts_url("example_shrine no_humans")).query)
        self.assertEqual(q["tags"], ["example_shrine no_humans"])
        q = parse_qs(urlsplit(sf.danbooru_tag_url(["science", "laboratory"])).query)
        self.assertEqual(q["search[name_matches]"], ["*science_laboratory*"])
        self.assertEqual(q["search[category]"], ["0"])

    def test_general_tag_is_the_first_one_in_use(self):
        self.assertEqual(sf.pick_general_tag(fixture("danbooru_tags_science_laboratory.json")), "science_laboratory")
        self.assertIsNone(sf.pick_general_tag({"success": False}))
        self.assertIsNone(sf.pick_general_tag([{"name": "x y", "post_count": 3}]))


class WorkTest(unittest.TestCase):
    def test_terms_keep_only_words_an_english_wiki_can_search(self):
        self.assertEqual(sf.ascii_terms("\u79d1\u5b66\u90e8\u5b9e\u9a8c\u5ba4 Science Laboratory, science"), ["science", "laboratory"])
        self.assertEqual(sf.ascii_terms("\u79d1\u5b66\u90e8\u5b9e\u9a8c\u5ba4"), [])

    def test_named_wiki_and_fandom_guesses(self):
        self.assertEqual(sf.wiki_targets("example_quest", "Example Quest", "https://wiki.example.com/w/api.php", "Scene_"),
                         [("https://wiki.example.com/w/api.php", "Scene_", False)])
        self.assertEqual(sf.wiki_targets("gochuumon_wa_usagi_desu_ka?", "Is the Order a Rabbit?"),
                         [("https://istheorderarabbit.fandom.com/api.php", "", True),
                          ("https://is-the-order-a-rabbit.fandom.com/api.php", "", True)])
        self.assertEqual(sf.wiki_targets("example_quest", "Example Quest"),
                         [("https://examplequest.fandom.com/api.php", "", True),
                          ("https://example-quest.fandom.com/api.php", "", True)])
        self.assertEqual(sf.wiki_targets("frieren", ""), [("https://frieren.fandom.com/api.php", "", True)])
        self.assertEqual(sf.wiki_targets("", ""), [])

    def test_wiki_searches(self):
        self.assertEqual(sf.wiki_searches("Scene_", ["science", "laboratory"], "Example Quest"),
                         (["Scene_ScienceLaboratory", "Scene_Science", "Scene_Laboratory"], ["science laboratory", "Scene science laboratory"]))
        self.assertEqual(sf.wiki_searches("Scene_", [], "Example Quest"), (["Scene_"], []))
        self.assertEqual(sf.wiki_searches("", [], "Frieren"), ([], ["Frieren"]))

    def test_names_with_more_of_the_words_come_first(self):
        self.assertGreater(sf.term_score("File:Scene ScienceLab.jpg", ["science", "laboratory"]), 0)
        self.assertEqual(sf.term_score("File:Scene Rooftop.jpg", ["science", "laboratory"]), 0)


class FindTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = self.tmp.name
        self.lines = []

    def tearDown(self):
        self.tmp.cleanup()

    def wiki(self):
        return [dict(kind="wiki", api="https://wiki.example.com/w/api.php", prefix="Scene_", guessed=False,
                     terms=["science", "laboratory"], work="Example Quest")]

    def test_wiki_end_to_end(self):
        http = FakeHttp([
            (lambda u: is_api(u, list="allimages"), fixture("mediawiki_allimages_example_quest.json")),
            (lambda u: is_api(u, list="search"), fixture("mediawiki_search_example_quest.json")),
            (lambda u: is_api(u, prop="imageinfo"), fixture("mediawiki_imageinfo_example_quest.json")),
            (lambda u: u.endswith("Scene_ScienceLab.jpg"), picture()),
            (lambda u: u.endswith("Scene_ScienceLab_Night.jpg"), picture("PNG")),
        ])
        done = sf.find(self.out, sources=self.wiki(), http=http, emit=self.lines.append)
        self.assertEqual(done, dict(event="done", hits=2, refused=0, failed=0))
        self.assertEqual([l["label"] for l in self.lines], ["Science Lab", "Science Lab Night"])
        self.assertEqual(self.lines[0]["source"], "wiki.example.com")
        for line in self.lines:
            self.assertEqual(os.path.dirname(line["path"]), os.path.realpath(self.out))
            with Image.open(line["path"]) as im:
                self.assertEqual(im.format, "JPEG")
                self.assertLessEqual(max(im.size), sf.MAX_SIDE)

    def test_danbooru_end_to_end_with_refusals_and_bad_files(self):
        http = FakeHttp([
            (lambda u: u.startswith(sf.DANBOORU + "/posts.json"), fixture("danbooru_posts_example_shrine.json")),
            (lambda u: "sample-1" in u, sf.Refused("HTTP 403")),
            (lambda u: "sample-6" in u, picture()),
        ])
        sources = [dict(kind="danbooru", tags="example_shrine no_humans", label="example shrine")]
        done = sf.find(self.out, sources=sources, http=http, emit=self.lines.append)
        self.assertEqual((done["hits"], done["refused"]), (1, 1))
        self.assertEqual({l["source"] for l in self.lines}, {"Danbooru"})
        self.assertIn(sf.danbooru_posts_url("example_shrine no_humans"), http.urls)

    def test_a_guessed_wiki_that_does_not_exist_is_skipped(self):
        http = FakeHttp([(lambda u: "meta=siteinfo" in u, sf.FetchFailed("HTTP 404"))])
        sources = [dict(kind="wiki", api="https://nothere.fandom.com/api.php", prefix="", guessed=True, terms=["cafe"], work="X")]
        done = sf.find(self.out, sources=sources, http=http, emit=self.lines.append)
        self.assertEqual(done["hits"], 0)
        self.assertEqual(len(http.urls), 1)

    def test_a_refusing_host_is_left_after_three(self):
        posts = [{"id": i, "rating": "g", "image_width": 1600, "image_height": 900,
                  "large_file_url": f"https://static.wikia.nocookie.net/x/{i}.jpg"} for i in range(1, 8)]
        http = FakeHttp([(lambda u: "posts.json" in u, posts),
                         (lambda u: "nocookie" in u, sf.Refused("HTTP 403"))])
        sources = [dict(kind="danbooru", tags="cafe no_humans", label="cafe")]
        done = sf.find(self.out, sources=sources, http=http, emit=self.lines.append)
        self.assertEqual(done["refused"], 7)
        self.assertEqual(sum("nocookie" in u for u in http.urls), 3)

    def test_sources_are_interleaved_and_limited(self):
        self.assertEqual(sf.interleave([[1, 2, 3], [], ["a"], ["x", "y"]]), [1, "a", "x", 2, "y", 3])
        posts = [{"id": i, "rating": "g", "image_width": 1600, "image_height": 900,
                  "large_file_url": f"https://cdn.donmai.us/{i}.jpg"} for i in range(1, 6)]
        http = FakeHttp([(lambda u: "posts.json" in u, posts), (lambda u: u.endswith(".jpg"), picture())])
        sources = [dict(kind="danbooru", tags="cafe no_humans", label="cafe")]
        done = sf.find(self.out, sources=sources, http=http, emit=self.lines.append, limit=2)
        self.assertEqual(done["hits"], 2)

    def test_deadline_stops_new_requests(self):
        ticks = iter([0] + [10_000] * 50)
        http = FakeHttp([])
        sources = [dict(kind="danbooru", tags="a no_humans", label="a"), dict(kind="danbooru", tags="b no_humans", label="b")]
        done = sf.find(self.out, sources=sources, http=http, emit=self.lines.append, now=lambda: next(ticks))
        self.assertEqual(done["hits"], 0)
        self.assertEqual(http.urls, [])

    def test_danbooru_sources_use_the_work_and_a_matching_general_tag(self):
        http = FakeHttp([(lambda u: "tags.json" in u, fixture("danbooru_tags_science_laboratory.json"))])
        got = sf.danbooru_sources("example_quest", "Example Quest", "\u79d1\u5b66\u90e8 science laboratory", http, None)
        self.assertEqual([(s["tags"], s["label"]) for s in got],
                         [("science_laboratory no_humans", "science laboratory"), ("example_quest scenery", "Example Quest scenery")])
        http = FakeHttp([(lambda u: "tags.json" in u, sf.FetchFailed("down"))])
        got = sf.danbooru_sources("", "", "science laboratory", http, None)
        self.assertEqual(got, [])
        self.assertEqual(sf.danbooru_sources("", "", "\u79d1\u5b66\u90e8", FakeHttp([]), None), [])


class DownloadGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_sniff(self):
        self.assertEqual(sf.sniff(picture()), "jpeg")
        self.assertEqual(sf.sniff(picture("PNG")), "png")
        self.assertEqual(sf.sniff(picture("WEBP")), "webp")
        self.assertIsNone(sf.sniff(picture("GIF")))
        self.assertIsNone(sf.sniff(b"<svg/>"))

    def test_save_resizes_into_the_folder(self):
        path = sf.save_picture(picture("WEBP", (3200, 1800)), self.out, 3)
        self.assertEqual(os.path.dirname(path), os.path.realpath(self.out))
        self.assertRegex(os.path.basename(path), r"^hit-03-[0-9a-f]{8}\.jpg$")
        with Image.open(path) as im:
            self.assertEqual(im.size, (1600, 900))

    def test_refuses_other_formats_and_too_large(self):
        with self.assertRaises(sf.FetchFailed):
            sf.save_picture(picture("GIF"), self.out, 1)
        with self.assertRaises(sf.FetchFailed):
            sf.save_picture(b"\xff\xd8\xff" + b"0" * 100, self.out, 1)
        with self.assertRaises(sf.TooLarge):
            sf.save_picture(b"\xff\xd8\xff" + b"0" * sf.MAX_DOWNLOAD, self.out, 1)
        self.assertEqual(os.listdir(self.out), [])

    def test_never_writes_to_an_existing_name_link_or_hard_link(self):
        with tempfile.TemporaryDirectory() as other:
            outside = os.path.join(other, "precious.jpg")
            Path(outside).write_bytes(b"keep")
            os.link(outside, os.path.join(self.out, "hit-01-aaaaaaaa.jpg"))
            os.symlink(outside, os.path.join(self.out, "hit-01-bbbbbbbb.jpg"))
            with patch("scene_find.secrets.token_hex", side_effect=["aaaaaaaa", "bbbbbbbb", "cccccccc"]):
                path = sf.save_picture(picture(), self.out, 1)
            self.assertTrue(path.endswith("hit-01-cccccccc.jpg"))
            self.assertEqual(Path(outside).read_bytes(), b"keep")

    def test_two_saves_never_share_a_name(self):
        a = sf.save_picture(picture(), self.out, 1)
        b = sf.save_picture(picture(), self.out, 1)
        self.assertNotEqual(a, b)


class HttpTest(unittest.TestCase):
    def opener(self, answers):
        calls = []

        def open_(request, timeout):
            calls.append(request)
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return a
        return open_, calls

    def error(self, code, retry_after=None):
        headers = Message()
        if retry_after:
            headers["Retry-After"] = retry_after
        return HTTPError("https://x", code, "err", headers, io.BytesIO(b""))

    def response(self, body, length=None):
        class R(io.BytesIO):
            headers = {"Content-Length": str(length if length is not None else len(body))}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return R(body)

    def test_app_user_agent_and_retry(self):
        open_, calls = self.opener([self.error(503), self.response(b"[]")])
        sleeps = []
        http = sf.Http(sleep=sleeps.append, opener=open_)
        self.assertEqual(http.json("https://danbooru.donmai.us/posts.json"), [])
        self.assertEqual(calls[0].get_header("User-agent"), USER_AGENT)
        self.assertNotIn("Referer", calls[0].headers)
        self.assertEqual(sleeps, [1])

    def test_403_is_refused_without_retry(self):
        open_, calls = self.opener([self.error(403)])
        with self.assertRaises(sf.Refused):
            sf.Http(sleep=lambda s: None, opener=open_).get("https://static.wikia.nocookie.net/a.jpg")
        self.assertEqual(len(calls), 1)

    def test_size_cap(self):
        open_, _ = self.opener([self.response(b"x", length=sf.MAX_DOWNLOAD + 1)])
        with self.assertRaises(sf.TooLarge):
            sf.Http(opener=open_).get("https://x/a.jpg", limit=sf.MAX_DOWNLOAD)


class SafeHttpTest(unittest.TestCase):
    def test_public_and_private_addresses(self):
        for a in ("8.8.8.8", "104.16.0.1", "2606:4700::1111"):
            self.assertTrue(safe_http.is_public(a), a)
        for a in ("127.0.0.1", "10.1.2.3", "172.16.5.5", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0",
                  "224.0.0.1", "::1", "fe80::1", "fd00::1", "ff02::1", "::ffff:127.0.0.1", "::ffff:10.0.0.1", "nonsense"):
            self.assertFalse(safe_http.is_public(a), a)

    def test_urls(self):
        safe_http.check_url("https://wiki.example.com/w/api.php?x=1")
        for u in ("http://wiki.example.com/w/api.php", "https://user:pw@x.example/a", "https://x.example:99999/a",
                  "file:///etc/passwd", "https:///nohost"):
            with self.assertRaises(safe_http.Blocked, msg=u):
                safe_http.check_url(u)

    def test_resolution_refuses_any_private_answer(self):
        def gai(answers):
            return lambda host, port, type=None: [(socket.AF_INET6 if ":" in a else socket.AF_INET, socket.SOCK_STREAM, 6, "",
                                                   (a, port)) for a in answers]
        self.assertEqual(len(safe_http.resolve_public("x.example", 443, gai(["93.184.216.34"]))), 1)
        with self.assertRaises(safe_http.UnsafeAddress):
            safe_http.resolve_public("x.example", 443, gai(["93.184.216.34", "127.0.0.1"]))
        with self.assertRaises(safe_http.UnsafeAddress):
            safe_http.resolve_public("evil.example", 443, gai(["169.254.169.254"]))

    def test_connection_checks_the_address_it_connects_to(self):
        conn = safe_http.PublicHTTPSConnection("internal.example", 443, timeout=1)
        conn.resolver = lambda host, port: (_ for _ in ()).throw(safe_http.UnsafeAddress("private"))
        with self.assertRaises(safe_http.UnsafeAddress):
            conn.connect()

    def test_redirects_are_checked_and_capped(self):
        h = safe_http.CheckedRedirectHandler()
        self.assertEqual(h.max_redirections, 3)
        req = sf.Request("https://a.example/x")
        with self.assertRaises(safe_http.Blocked):
            h.redirect_request(req, None, 302, "Found", {}, "http://a.example/y")
        self.assertIsNotNone(h.redirect_request(req, None, 302, "Found", {}, "https://b.example/y"))
        opener = safe_http.build_opener()
        self.assertFalse(any(type(x).__name__ == "ProxyHandler" and x.proxies for x in opener.handlers))

    def test_http_maps_blocks_without_retrying(self):
        calls = []

        def open_(request, timeout):
            calls.append(request.full_url)
            raise URLError(safe_http.UnsafeAddress("private"))
        http = sf.Http(opener=open_, sleep=lambda s: None)
        with self.assertRaises(sf.Blocked):
            http.get("https://rebind.example/a.jpg")
        self.assertEqual(len(calls), 1)
        with self.assertRaises(sf.Blocked):
            http.get("http://plain.example/a.jpg")
        self.assertEqual(len(calls), 1, "a non-https url is never opened")

    def test_redirect_block_inside_the_opener_is_not_retried(self):
        calls = []

        def open_(request, timeout):
            calls.append(1)
            raise safe_http.Blocked("not https")
        with self.assertRaises(sf.Blocked):
            sf.Http(opener=open_, sleep=lambda s: None).get("https://a.example/x")
        self.assertEqual(len(calls), 1)


class DeadlineTest(unittest.TestCase):
    def test_no_request_after_the_deadline_and_no_sleep_past_it(self):
        clock = [0.0]
        calls = []

        def open_(request, timeout):
            calls.append(timeout)
            raise URLError(OSError("down"))
        http = sf.Http(opener=open_, sleep=lambda s: clock.__setitem__(0, clock[0] + s), now=lambda: clock[0])
        with self.assertRaises(sf.FetchFailed):
            http.get("https://a.example/x", deadline=1.8)
        self.assertEqual(len(calls), 1, "the retry would wait past the deadline")
        self.assertLessEqual(calls[0], 1.8)
        clock[0] = 10
        with self.assertRaises(sf.FetchFailed):
            http.get("https://a.example/x", deadline=10.5)
        self.assertEqual(len(calls), 1)

    def test_a_slow_wiki_does_not_starve_danbooru(self):
        clock = [0.0]

        class SlowWikiHttp(FakeHttp):
            def json(self, url, **kw):
                if "api.php" in url:
                    clock[0] += 40  # the wiki eats its whole cap
                    raise sf.FetchFailed("slow")
                return super().json(url)
        posts = [{"id": i, "rating": "g", "image_width": 1600, "image_height": 900,
                  "large_file_url": f"https://cdn.donmai.us/{i}.jpg"} for i in range(1, 4)]
        http = SlowWikiHttp([(lambda u: "posts.json" in u, posts), (lambda u: u.endswith(".jpg"), picture())])
        sources = [dict(kind="wiki", api="https://slow.example/api.php", prefix="", guessed=False, terms=["x"], work="X"),
                   dict(kind="danbooru", tags="cafe no_humans", label="cafe")]
        lines = []
        with tempfile.TemporaryDirectory() as out:
            done = sf.find(out, sources=sources, http=http, emit=lines.append, now=lambda: clock[0], deadline=100)
        self.assertEqual(done["hits"], 3)

    def test_hits_are_emitted_while_searching(self):
        order = []

        class Http(FakeHttp):
            def json(self, url, **kw):
                order.append("list " + ("a" if "tags=a+" in url else "b"))
                return super().json(url)
        posts = lambda t: [{"id": i, "rating": "g", "image_width": 1600, "image_height": 900,
                            "large_file_url": f"https://cdn.donmai.us/{t}{i}.jpg"} for i in range(1, 9)]
        http = Http([(lambda u: "tags=a+no_humans" in u, posts("a")), (lambda u: "tags=b+no_humans" in u, posts("b")),
                     (lambda u: u.endswith(".jpg"), picture())])
        sources = [dict(kind="danbooru", tags="a no_humans", label="a"), dict(kind="danbooru", tags="b no_humans", label="b")]
        with tempfile.TemporaryDirectory() as out:
            sf.find(out, sources=sources, http=http, emit=lambda l: order.append("hit"), limit=4)
        self.assertEqual(order[:4], ["list a", "hit", "hit", "list b"], "source a's hits come before b is asked")


class MalformedTest(unittest.TestCase):
    def test_wrong_shapes_parse_as_empty(self):
        for bad in ([], [1, 2], {"query": []}, {"query": {"search": "x"}}, "text", None):
            self.assertEqual(sf.search_titles(bad), [])
            self.assertEqual(sf.allimages_titles(bad), [])
            self.assertEqual(sf.imageinfo(bad), [])
            self.assertEqual(sf.brave_results(bad), [])
        self.assertEqual(sf.imageinfo({"query": {"pages": [{"title": "File:a.jpg", "imageinfo": "x"}]}}), [])
        self.assertEqual(sf.brave_results({"results": "x"}), [])

    def test_wiki_endpoints_are_checked(self):
        self.assertTrue(sf.valid_api("https://wiki.example.com/w/api.php"))
        for bad in ("http://x.example/api.php", "https://x.example/index.php", "https://u:p@x.example/api.php",
                    "https://x.example/api.php?a=1", "https://x.example:99999/api.php", "https://localhost/api.php"):
            self.assertFalse(sf.valid_api(bad), bad)


KEY = "BSA-test-key-0123456789"


def brave_http(*, answer=None, thumbs=True):
    """Brave's API answers with the fixture, thumbnails with pictures."""
    routes = [(lambda u: u.startswith(sf.BRAVE_API), answer if answer is not None else fixture("brave_images_science_lab.json"))]
    if thumbs:
        routes.append((lambda u: "imgs.search.brave.com" in u, picture(size=(500, 281))))
    return FakeHttp(routes)


class BraveTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = self.tmp.name
        self.lines = []

    def tearDown(self):
        self.tmp.cleanup()

    def test_results_follow_the_documented_shape(self):
        rows = sf.brave_results(fixture("brave_images_science_lab.json"))
        # the repeated thumbnail, the http one and the entries without a thumbnail are dropped
        self.assertEqual([r["site"] for r in rows], ["wiki.example.com", "example.com", "sub.example.jp"])
        self.assertEqual(rows[0], dict(thumb="https://imgs.search.brave.com/aaa/thumb1.jpg",
                                       full="https://wiki.example.com/images/1/1a/Scene_ScienceLab.jpg",
                                       page="https://wiki.example.com/wiki/Science_Club",
                                       title="\u79d1\u5b66\u90e8\u5b9e\u9a8c\u5ba4 - \u793a\u4f8b\u4efb\u52a1", site="wiki.example.com", width=1920, height=1080))
        self.assertEqual((rows[1]["width"], rows[1]["height"]), (0, 0), "size is not always there")
        self.assertEqual(rows[2]["full"], "", "a full-size URL that is not https is not kept")
        self.assertEqual(rows[2]["title"], "sub.example.jp", "an empty title falls back to the site")

    def test_request_is_the_documented_one(self):
        url = sf.brave_url("\u793a\u4f8b\u4efb\u52a1 \u79d1\u5b66\u90e8\u5b9e\u9a8c\u5ba4", 40)
        parts = urlsplit(url)
        self.assertEqual(f"{parts.scheme}://{parts.netloc}{parts.path}", "https://api.search.brave.com/res/v1/images/search")
        q = parse_qs(parts.query)
        self.assertEqual(q, {"q": ["\u793a\u4f8b\u4efb\u52a1 \u79d1\u5b66\u90e8\u5b9e\u9a8c\u5ba4"], "count": ["40"], "safesearch": ["strict"]})

    def test_find_downloads_thumbnails_and_prints_hits_in_order(self):
        http = brave_http()
        done = sf.brave_find("\u793a\u4f8b\u4efb\u52a1 \u79d1\u5b66\u90e8\u5b9e\u9a8c\u5ba4", self.out, key=KEY, http=http, emit=self.lines.append)
        self.assertEqual(done, dict(event="done", hits=3, refused=0, failed=0))
        self.assertEqual([l["source"] for l in self.lines], ["wiki.example.com", "example.com", "sub.example.jp"])
        first = self.lines[0]
        self.assertEqual(first["url"], "https://wiki.example.com/wiki/Science_Club")
        self.assertEqual(first["full"], "https://wiki.example.com/images/1/1a/Scene_ScienceLab.jpg")
        self.assertEqual((first["width"], first["height"]), (1920, 1080))
        self.assertEqual(os.path.dirname(first["path"]), os.path.realpath(self.out))
        # only Brave's thumbnails were downloaded, never the full-size pictures
        self.assertTrue(all("imgs.search.brave.com" in u for u in http.urls[1:]))

    def test_at_most_thirty_thumbnails(self):
        rows = [{"title": f"t{i}", "url": f"https://p.example/{i}", "source": "p.example",
                 "thumbnail": {"src": f"https://imgs.search.brave.com/{i}.jpg"}, "properties": {"url": f"https://p.example/{i}.jpg"}}
                for i in range(40)]
        http = brave_http(answer={"results": rows})
        done = sf.brave_find("q", self.out, key=KEY, http=http, emit=self.lines.append)
        self.assertEqual(done["hits"], 30)
        self.assertEqual(sum("imgs.search.brave.com" in u for u in http.urls), 30)
        self.assertEqual(parse_qs(urlsplit(http.urls[0]).query)["count"], ["40"])

    def test_thumbnails_that_refuse_or_fail_are_counted(self):
        http = FakeHttp([(lambda u: u.startswith(sf.BRAVE_API), fixture("brave_images_science_lab.json")),
                         (lambda u: "thumb1" in u, sf.Refused("HTTP 403")),
                         (lambda u: "thumb2" in u, b"<html></html>"),
                         (lambda u: "thumb4" in u, picture(size=(500, 281)))])
        done = sf.brave_find("q", self.out, key=KEY, http=http, emit=self.lines.append)
        self.assertEqual(done, dict(event="done", hits=1, refused=1, failed=1))

    def test_key_is_sent_as_a_header_to_the_api_only(self):
        seen = []

        class Spy(FakeHttp):
            def get(self, url, **kw):
                seen.append((url, kw.get("headers")))
                return super().get(url, **kw)

            def json(self, url, **kw):
                seen.append((url, kw.get("headers")))
                return super().json(url, **kw)
        http = Spy([(lambda u: u.startswith(sf.BRAVE_API), fixture("brave_images_science_lab.json")),
                    (lambda u: "imgs.search.brave.com" in u, picture(size=(500, 281)))])
        sf.brave_find("q", self.out, key=KEY, http=http, emit=self.lines.append)
        self.assertEqual(seen[0][1], {"X-Subscription-Token": KEY})
        self.assertTrue(all(h is None for _, h in seen[1:]))
        self.assertFalse(any(KEY in u for u, _ in seen), "the key is never in a URL")

    def test_the_http_layer_sends_the_header_and_the_app_user_agent(self):
        calls = []

        def open_(request, timeout):
            calls.append(request)
            return HttpTest.response(None, b"{}")
        sf.Http(opener=open_, sleep=lambda s: None).json(sf.brave_url("q", 1), headers={"X-Subscription-Token": KEY},
                                                         retry_429=False)
        self.assertEqual(calls[0].get_header("X-subscription-token"), KEY)
        self.assertEqual(calls[0].get_header("User-agent"), USER_AGENT)
        self.assertNotIn("Referer", calls[0].headers)

    def test_a_redirect_to_another_host_drops_the_key(self):
        h = safe_http.CheckedRedirectHandler()
        req = sf.Request("https://api.search.brave.com/x", headers={"X-Subscription-Token": KEY, "Accept": "a"})
        other = h.redirect_request(req, None, 302, "Found", {}, "https://elsewhere.example/y")
        self.assertNotIn("X-subscription-token", other.headers)
        self.assertIn("Accept", other.headers)
        same = h.redirect_request(req, None, 302, "Found", {}, "https://api.search.brave.com/y")
        self.assertIn("X-subscription-token", same.headers)

    def test_safe_http_limits_still_apply_to_thumbnails(self):
        http = FakeHttp([(lambda u: u.startswith(sf.BRAVE_API), fixture("brave_images_science_lab.json")),
                         (lambda u: "imgs.search.brave.com" in u, sf.Blocked("not a public address"))])
        done = sf.brave_find("q", self.out, key=KEY, http=http, emit=self.lines.append)
        self.assertEqual((done["hits"], done["failed"]), (0, 3))
        with self.assertRaises(sf.TooLarge):
            sf.save_picture(b"\xff\xd8\xff" + b"0" * sf.MAX_DOWNLOAD, self.out, 1)
        with self.assertRaises(sf.FetchFailed):
            sf.save_picture(b"<svg/>", self.out, 1)

    def test_error_mapping(self):
        def failing(error):
            return FakeHttp([(lambda u: True, error)])

        def code_of(error):
            with self.assertRaises(sf.FindError) as ctx:
                sf.brave_search("q", KEY, failing(error), 40)
            self.assertNotIn(KEY, str(ctx.exception))
            return ctx.exception.code, str(ctx.exception)
        self.assertEqual(code_of(sf.Refused("HTTP 401", status=401)), ("bad_key", "The Brave Search API key is invalid or disabled"))
        self.assertEqual(code_of(sf.Refused("HTTP 403", status=403)), ("bad_key", "The Brave Search API key is invalid or disabled"))
        self.assertEqual(code_of(sf.FetchFailed("HTTP 429", status=429)), ("rate_limited", "Brave Search quota or rate limit reached, try again later"))
        self.assertEqual(code_of(sf.FetchFailed("HTTP 422", status=422))[0], "rejected")
        self.assertEqual(code_of(sf.FetchFailed("HTTP 502", status=502))[0], "unavailable")
        self.assertEqual(code_of(sf.FetchFailed("URLError"))[0], "network")
        self.assertEqual(code_of(sf.Blocked("blocked"))[0], "network")

    def test_the_http_layer_does_not_retry_429_for_the_api(self):
        calls = []

        def open_(request, timeout):
            calls.append(1)
            raise HttpTest.error(None, 429)
        with self.assertRaises(sf.FetchFailed) as ctx:
            sf.Http(opener=open_, sleep=lambda s: None).get("https://api.search.brave.com/x", retry_429=False)
        self.assertEqual((ctx.exception.status, len(calls)), (429, 1))
        calls.clear()
        with self.assertRaises(sf.FetchFailed) as ctx:
            sf.Http(opener=open_, sleep=lambda s: None).get("https://api.search.brave.com/x")
        self.assertEqual(len(calls), 3)

    def test_key_comes_from_the_environment_only(self):
        self.assertEqual(sf.brave_key({"BRAVE_SEARCH_API_KEY": f"  {KEY}\n"}), KEY)
        for env in ({}, {"BRAVE_SEARCH_API_KEY": "   "}):
            with self.assertRaises(sf.FindError) as ctx:
                sf.brave_key(env)
            self.assertEqual((ctx.exception.code, str(ctx.exception)), ("no_key", "Set a Brave Search API key in settings to search for pictures on the web"))
        for env in ({"BRAVE_SEARCH_API_KEY": "has space inside"}, {"BRAVE_SEARCH_API_KEY": "\u77ed"},
                    {"BRAVE_SEARCH_API_KEY": "abc\ndef-0123456789"}):
            with self.assertRaises(sf.FindError) as ctx:
                sf.brave_key(env)
            self.assertEqual(ctx.exception.code, "bad_key")
            self.assertNotIn("space", str(ctx.exception))

    def test_there_is_no_option_that_takes_a_key(self):
        parser = sf.ArgumentParser()
        with self.assertRaises(sf.FindError):
            parser.parse_args(["--api-key", KEY])
        code, lines = CliTest.run_main(self, ["--source", "brave", "--query", "q", "--out", self.out, KEY], environ={})
        self.assertEqual((code, lines[-1]["event"]), (1, "error"))
        self.assertNotIn(KEY, json.dumps(lines))


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_size_is_saved_as_a_jpeg_of_at_most_1600_px(self):
        http = FakeHttp([(lambda u: u == "https://wiki.example.com/full.png", picture("PNG", (3200, 1800)))])
        done = sf.fetch_full("https://wiki.example.com/full.png", self.out, http=http)
        self.assertEqual(set(done), {"event", "path"})
        self.assertRegex(os.path.basename(done["path"]), r"^full-00-[0-9a-f]{8}\.jpg$")
        with Image.open(done["path"]) as im:
            self.assertEqual(im.size, (1600, 900))

    def test_refusal_and_any_other_failure_fall_back_to_the_thumbnail(self):
        for error, reason in ((sf.Refused("HTTP 403", status=403), "refused"), (sf.FetchFailed("HTTP 500", status=500), "failed"),
                              (sf.TooLarge("too large"), "failed"), (sf.Blocked("blocked"), "failed"),
                              (b"<html>not a picture</html>", "failed")):
            done = sf.fetch_full("https://x.example/a.jpg", self.out, http=FakeHttp([(lambda u: True, error)]))
            self.assertEqual(done, dict(event="done", fallback="thumbnail", reason=reason))
        self.assertEqual(os.listdir(self.out), [])

    def test_no_browser_identity_is_sent(self):
        calls = []

        def open_(request, timeout):
            calls.append(request)
            raise HttpTest.error(None, 403)
        done = sf.fetch_full("https://x.example/a.jpg", self.out, http=sf.Http(opener=open_, sleep=lambda s: None))
        self.assertEqual(done["fallback"], "thumbnail")
        self.assertEqual(calls[0].get_header("User-agent"), USER_AGENT)
        self.assertNotIn("Referer", calls[0].headers)
        self.assertEqual(len(calls), 1)

    def test_a_plain_http_url_is_never_opened(self):
        calls = []
        done = sf.fetch_full("http://x.example/a.jpg", self.out, http=sf.Http(opener=lambda r, timeout: calls.append(r)))
        self.assertEqual(done["fallback"], "thumbnail")
        self.assertEqual(calls, [])

    def test_cli_fetch(self):
        code, lines = CliTest.run_main(self, ["--fetch", "https://x.example/a.jpg", "--out", self.out],
                                       http=FakeHttp([(lambda u: True, sf.Refused("HTTP 403", status=403))]))
        self.assertEqual((code, lines), (0, [dict(event="done", fallback="thumbnail", reason="refused")]))


class CliTest(unittest.TestCase):
    def run_main(self, argv, **kw):
        out = io.StringIO()
        with redirect_stdout(out):
            code = sf.main(argv, **kw)
        return code, [json.loads(line) for line in out.getvalue().splitlines()]

    def test_missing_folder_and_bad_arguments(self):
        code, lines = self.run_main(["--source", "wiki", "--query", "x", "--out", "/nonexistent-folder-xyz"])
        self.assertEqual((code, lines[-1]["event"]), (1, "error"))
        with tempfile.TemporaryDirectory() as tmp:
            for argv in (["--out", tmp], ["--source", "bing", "--query", "x", "--out", tmp],
                         ["--source", "wiki", "--query", "  ", "--out", tmp],
                         ["--source", "wiki", "--query", "x" * 201, "--out", tmp]):
                code, lines = self.run_main(argv)
                self.assertEqual((code, lines[-1]["event"]), (1, "error"), argv)

    def test_brave_without_a_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, lines = self.run_main(["--source", "brave", "--query", "x", "--out", tmp], environ={}, http=FakeHttp([]))
        self.assertEqual((code, lines), (1, [{"event": "error", "message": "Set a Brave Search API key in settings to search for pictures on the web",
                                              "code": "no_key"}]))

    def test_brave_runs_with_the_key_from_the_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            http = brave_http()
            code, lines = self.run_main(["--source", "brave", "--query", "\u793a\u4f8b\u4efb\u52a1", "--out", tmp],
                                        environ={"BRAVE_SEARCH_API_KEY": KEY}, http=http)
        self.assertEqual(code, 0)
        self.assertEqual([l["event"] for l in lines], ["hit", "hit", "hit", "done"])
        self.assertNotIn(KEY, json.dumps(lines))

    def test_brave_check_is_one_request_without_downloads(self):
        http = brave_http()
        code, lines = self.run_main(["--source", "brave", "--check"], environ={"BRAVE_SEARCH_API_KEY": KEY}, http=http)
        self.assertEqual((code, lines), (0, [{"event": "done"}]))
        self.assertEqual(len(http.urls), 1)
        self.assertEqual(parse_qs(urlsplit(http.urls[0]).query)["count"], ["1"])
        code, lines = self.run_main(["--source", "brave", "--check"], environ={})
        self.assertEqual(lines[-1]["code"], "no_key")

    def test_brave_api_errors_become_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            for error, message in ((sf.Refused("HTTP 401", status=401), "The Brave Search API key is invalid or disabled"),
                                   (sf.FetchFailed("HTTP 429", status=429), "Brave Search quota or rate limit reached, try again later")):
                code, lines = self.run_main(["--source", "brave", "--query", "x", "--out", tmp],
                                            environ={"BRAVE_SEARCH_API_KEY": KEY}, http=FakeHttp([(lambda u: True, error)]))
                self.assertEqual((code, lines[-1]["message"]), (1, message))
                self.assertNotIn(KEY, json.dumps(lines))

    def test_wiki_and_danbooru_without_a_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            for source, place in (("wiki", "science laboratory"), ("danbooru", "\u79d1\u5b66\u90e8")):
                code, lines = self.run_main(["--source", source, "--query", place, "--out", tmp], http=FakeHttp([]))
                self.assertEqual((code, lines), (0, [dict(event="done", hits=0, refused=0, failed=0, reason="no_work")]))

    def test_danbooru_with_a_work_and_a_place(self):
        http = FakeHttp([(lambda u: "tags.json" in u, fixture("danbooru_tags_science_laboratory.json")),
                         (lambda u: "posts.json" in u, fixture("danbooru_posts_example_shrine.json")),
                         (lambda u: u.endswith(".jpg"), picture())])
        with tempfile.TemporaryDirectory() as tmp:
            code, lines = self.run_main(["--source", "danbooru", "--query", "\u793a\u4f8b\u4efb\u52a1 science laboratory", "--place", "science laboratory",
                                         "--work-tag", "example_quest", "--work-name", "Example Quest", "--out", tmp], http=http)
        self.assertEqual(code, 0)
        self.assertEqual(lines[-1]["event"], "done")
        self.assertTrue(any("tags=science_laboratory+no_humans" in u for u in http.urls))
        self.assertTrue(any("tags=example_quest+scenery" in u for u in http.urls))

    def test_a_named_wiki_is_searched_instead_of_a_guess(self):
        http = FakeHttp([
            (lambda u: is_api(u, list="allimages"), fixture("mediawiki_allimages_example_quest.json")),
            (lambda u: is_api(u, prop="imageinfo"), fixture("mediawiki_imageinfo_example_quest.json")),
            (lambda u: u.endswith(".jpg"), picture()),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            code, lines = self.run_main(["--source", "wiki", "--query", "science laboratory", "--work-tag", "example_quest",
                                         "--wiki-api", "https://wiki.example.com/w/api.php", "--wiki-prefix", "Scene_",
                                         "--out", tmp], http=http)
        self.assertEqual(code, 0)
        self.assertEqual([l.get("label") for l in lines], ["Science Lab", "Science Lab Night", None])
        self.assertTrue(all(u.startswith("https://wiki.example.com/") for u in http.urls))
        self.assertTrue(any("aiprefix=Scene_ScienceLaboratory" in u for u in http.urls))

    def test_a_named_wiki_is_checked(self):
        api = "https://wiki.example.com/w/api.php"
        with tempfile.TemporaryDirectory() as tmp:
            for extra in (["--wiki-api", "http://wiki.example.com/api.php"], ["--wiki-api", "https://u:p@x.example/api.php"],
                          ["--wiki-api", "https://x.example:8443/api.php"], ["--wiki-api", "https://x.example/index.php"],
                          ["--wiki-api", "https://localhost/api.php"], ["--wiki-api", api, "--wiki-prefix", "a" * 21],
                          ["--wiki-api", api, "--wiki-prefix", "a|b"], ["--wiki-api", api, "--wiki-prefix", "a\n"],
                          ["--wiki-prefix", "Scene_"]):
                http = FakeHttp([])
                code, lines = self.run_main(["--source", "wiki", "--query", "x", "--out", tmp, *extra], http=http)
                self.assertEqual((code, lines, http.urls), (1, [dict(event="error", message="Invalid arguments")], []), extra)

    def test_fixture_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "src.png")
            Path(src).write_bytes(picture("PNG"))
            out = os.path.join(tmp, "out")
            os.mkdir(out)
            fx = os.path.join(tmp, "fx.json")
            item = {"file": src, "label": "L", "source": "S", "url": "U", "full": "https://x.example/f.jpg"}
            Path(fx).write_text(json.dumps({"brave": [item], "wiki": [], "danbooru": [item, item]}))
            code, lines = self.run_main(["--source", "brave", "--query", "x", "--out", out, "--fixture", fx], environ={})
            self.assertEqual(code, 0)
            self.assertEqual([l["event"] for l in lines], ["hit", "done"])
            self.assertEqual((lines[0]["label"], lines[0]["full"]), ("L", "https://x.example/f.jpg"))
            code, lines = self.run_main(["--source", "wiki", "--query", "x", "--out", out, "--fixture", fx])
            self.assertEqual(lines, [dict(event="done", hits=0, refused=0, failed=0)])
            code, lines = self.run_main(["--source", "danbooru", "--query", "x", "--out", out, "--fixture", fx])
            self.assertEqual(lines[-1]["hits"], 2)


if __name__ == "__main__":
    unittest.main()
