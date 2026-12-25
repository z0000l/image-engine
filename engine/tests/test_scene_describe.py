import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scene_describe
from aigc_engine import describe_cli as d
from aigc_engine.describe_cli import EngineError

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64


def completed(stdout="", stderr="", returncode=0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def stream(*events):
    return "\n".join(json.dumps(e) for e in events) + "\n"


class FakeRun:
    """Stands in for subprocess.run: records the call, writes codex's answer file, returns a canned result."""

    def __init__(self, result, *, codex_answer=None):
        self.result = result
        self.codex_answer = codex_answer
        self.calls = []

    def __call__(self, args, **kw):
        self.calls.append((args, kw))
        if self.codex_answer is not None and "--output-last-message" in args:
            with open(args[args.index("--output-last-message") + 1], "w", encoding="utf-8") as f:
                f.write(self.codex_answer)
        return self.result


def which(name, path=None):
    return f"/opt/fake/bin/{name}"


class ArgumentTest(unittest.TestCase):
    def test_claude_arguments_isolate_the_call(self):
        args = d.build_args("claude", "/x/claude", "claude-opus-5-5", "medium")
        self.assertEqual(args[:2], ["/x/claude", "-p"])
        for flag in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands", "--verbose"):
            self.assertIn(flag, args)
        self.assertEqual(args[args.index("--tools") + 1], "")
        self.assertEqual(args[args.index("--setting-sources") + 1], "")
        self.assertEqual(args[args.index("--effort") + 1], "medium")
        self.assertEqual(args[args.index("--model") + 1], "claude-opus-5-5")
        self.assertTrue(args[args.index("--system-prompt") + 1].isascii())

    def test_codex_arguments(self):
        args = d.build_args("codex", "/x/codex", "gpt-6.2-sol", "ultra", image="/tmp/p.jpg", out_file="/tmp/o.txt")
        self.assertEqual(args[:3], ["/x/codex", "exec", "--skip-git-repo-check"])
        self.assertEqual(args[args.index("--sandbox") + 1], "read-only")
        self.assertIn("--ephemeral", args)
        self.assertIn("--ignore-user-config", args)
        self.assertEqual(args[args.index("-m") + 1], "gpt-6.2-sol")
        self.assertIn("model_reasoning_effort=ultra", args)
        self.assertEqual(args[args.index("-i") + 1], "/tmp/p.jpg")
        self.assertEqual(args[-3:], ["--output-last-message", "/tmp/o.txt", "-"])

    def test_agy_arguments_never_skip_permissions(self):
        args = d.build_args("agy", "/x/agy", "gemini-4-neon", "high")
        self.assertEqual(args[1], "-p=")
        self.assertNotIn("--dangerously-skip-permissions", args)
        self.assertEqual(args[args.index("--input-format") + 1], "stream-json")
        self.assertEqual(args[args.index("--model") + 1], "gemini-4-neon")
        self.assertEqual(args[args.index("--effort") + 1], "high")

    def test_names_that_look_like_flags_are_refused(self):
        with self.assertRaises(EngineError):
            d.build_args("claude", "/x/claude", "--dangerously-skip-permissions", "low")
        with self.assertRaises(EngineError):
            d.build_args("claude", "/x/claude", "claude-opus-5-5", "ultra")
        with self.assertRaises(EngineError):
            d.build_args("codex", "/x/codex", "gpt", "-c x", out_file="/tmp/o")

    def test_claude_input_puts_the_picture_first(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.jpg")
            Path(path).write_bytes(JPEG)
            msg = json.loads(d.stream_input("describe", path))
        content = msg["message"]["content"]
        self.assertEqual(msg["type"], "user")
        self.assertEqual(content[0]["type"], "image")
        self.assertEqual(content[0]["source"]["media_type"], "image/jpeg")
        self.assertEqual(content[1], {"type": "text", "text": "describe"})

    def test_agy_input_is_text_only_and_names_the_picture(self):
        msg = json.loads(d.agy_input("describe", "picture.jpg"))
        self.assertEqual(msg["event"], "user")
        blocks = msg["message"]["content"]
        self.assertEqual([b["type"] for b in blocks], ["text"])
        self.assertIn("picture.jpg", blocks[0]["text"])
        self.assertTrue(blocks[0]["text"].endswith("describe"))

    def test_unsupported_picture_is_refused(self):
        with self.assertRaises(EngineError):
            d.read_image("/tmp/x.gif")

    def test_search_path_adds_install_folders(self):
        path = d.search_path({"PATH": "/usr/bin"}, home="/Users/u").split(os.pathsep)
        self.assertEqual(path[0], "/usr/bin")
        self.assertIn("/Users/u/.local/bin", path)
        self.assertIn("/opt/homebrew/bin", path)


class OutputTest(unittest.TestCase):
    def test_stream_result_line_wins(self):
        out = stream({"type": "system"},
                     {"type": "assistant", "message": {"content": [{"type": "text", "text": "partial"}]}},
                     {"type": "result", "subtype": "success", "is_error": False, "result": "A quiet room."})
        self.assertEqual(d.read_stream_result("claude", completed(out)), "A quiet room.")

    def test_stream_error_maps_login(self):
        out = stream({"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"})
        with self.assertRaises(EngineError) as e:
            d.read_stream_result("claude", completed(out, returncode=1))
        self.assertTrue(str(e.exception).startswith("Claude Code is not signed in"))

    def test_stream_without_result_reports_stderr(self):
        with self.assertRaises(EngineError) as e:
            d.read_stream_result("claude", completed("", "API Error: 429 rate_limit_error", 1))
        self.assertIn("usage or rate limit", str(e.exception))

    def test_codex_last_message_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "last.txt")
            Path(out).write_text("  A sunlit terrace.\n", encoding="utf-8")
            self.assertEqual(d.read_codex_result(completed(), out), "A sunlit terrace.")
            with self.assertRaises(EngineError) as e:
                d.read_codex_result(completed(stderr="error: model gpt-x not found", returncode=1), os.path.join(tmp, "none"))
            self.assertIn("model is not available", str(e.exception))

    def test_agy_result(self):
        ok = stream({"event": "init"}, {"event": "result", "result": {"status": "SUCCESS",
                    "response": "[picture.jpg](file:///tmp/x/picture.jpg) shows a shrine.\n"}})
        self.assertEqual(d.read_agy_result(completed(ok)), "shows a shrine.")
        bad = stream({"event": "result", "result": {"status": "ERROR", "response": "",
                      "error": "HTTP 403: Please log in again"}})
        with self.assertRaises(EngineError) as e:
            d.read_agy_result(completed(bad, returncode=1))
        self.assertTrue(str(e.exception).startswith("Antigravity is not signed in: run agy in a terminal and sign in again"))

    def test_secrets_are_redacted(self):
        text = d.redact("token sk-abcdefghijklmnopqrstu and Bearer abcdefghijklmnop and s3cretvalue",
                        environ={"MY_API_KEY": "s3cretvalue"})
        self.assertNotIn("sk-abc", text)
        self.assertNotIn("abcdefghijklmnop", text)
        self.assertNotIn("s3cretvalue", text)

    def test_clean_text_drops_fences_and_quotes(self):
        self.assertEqual(d.clean_text('```\n"A room."\n```'), "A room.")


class ModelListTest(unittest.TestCase):
    def test_codex_models_listed_with_images(self):
        text = "warning\n" + json.dumps({"models": [
            {"slug": "gpt-6.2-sol", "display_name": "GPT-6.2-Sol", "visibility": "list", "input_modalities": ["text", "image"],
             "supported_reasoning_levels": [{"effort": "low"}, {"effort": "ultra"}]},
            {"slug": "gpt-hidden", "visibility": "hide", "input_modalities": ["text", "image"]},
            {"slug": "gpt-text", "visibility": "list", "input_modalities": ["text"]},
        ]})
        self.assertEqual(d.parse_codex_models(text),
                         [{"slug": "gpt-6.2-sol", "name": "GPT-6.2-Sol", "efforts": ["low", "ultra"]}])

    def test_agy_families(self):
        text = ("Fetching available models...\n"
                "gemini-4-neon-high\tGemini 4 Neon (High)\ngemini-4-neon-xhigh\tGemini 4 Neon (XHigh)\n"
                "gemini-4-neon-low\tGemini 4 Neon (Low)\ngemini-pro-orchestrator\tOrchestrator (Carbon)\n"
                "gemini-3.8-flash-medium\tGemini 3.8 Flash (Medium)\n")
        self.assertEqual(d.parse_agy_models(text), [
            {"slug": "gemini-4-neon", "name": "Gemini 4 Neon", "efforts": ["low", "high", "xhigh"]},
            {"slug": "gemini-3.8-flash", "name": "Gemini 3.8 Flash", "efforts": ["medium"]},
        ])

    def test_agy_login_error_and_fallback(self):
        def run(args, **kw):
            if "--version" in args:
                return completed("1.5.18\n")
            return completed("", "Error: HTTP 403 Forbidden: please log in again", 1)
        with self.assertRaises(EngineError) as e:
            d.list_models("agy", run=run, which=which)
        self.assertEqual(str(e.exception), "Antigravity is not signed in: run agy in a terminal and sign in again")

        def run_garbled(args, **kw):
            return completed("1.5.18\n") if "--version" in args else completed("nothing useful\n")
        listed = d.list_models("agy", run=run_garbled, which=which)
        self.assertEqual([m["slug"] for m in listed["models"]], ["gemini-4-hydrogen", "gemini-4-neon"])

    def test_claude_static_list_and_version(self):
        listed = d.list_models("claude", run=lambda args, **kw: completed("2.4.1 (Claude Code)\n"), which=which)
        self.assertEqual(listed["version"], "2.4.1")
        self.assertEqual(listed["models"][0]["slug"], "claude-opus-5-5")
        self.assertEqual(listed["models"][0]["efforts"], ["low", "medium", "high", "xhigh", "max"])

    def test_not_installed(self):
        with self.assertRaises(EngineError) as e:
            d.list_models("codex", which=lambda name, path=None: None)
        self.assertEqual(e.exception.code, "not_installed")


class CallTest(unittest.TestCase):
    def test_claude_call_runs_in_an_empty_folder_with_isolation(self):
        run = FakeRun(completed(stream({"type": "result", "subtype": "success", "result": "A hall."})))
        with tempfile.TemporaryDirectory() as tmp:
            img = os.path.join(tmp, "p.jpg")
            Path(img).write_bytes(JPEG)
            text = d.call("claude", "claude-opus-5-5", "medium", "describe", img, run=run, which=which)
        self.assertEqual(text, "A hall.")
        args, kw = run.calls[0]
        self.assertEqual(kw["env"]["CLAUDE_CODE_DISABLE_CLAUDE_MDS"], "1")
        self.assertEqual(kw["env"]["CLAUDE_CODE_DISABLE_AUTO_MEMORY"], "1")
        self.assertTrue(os.path.basename(os.path.dirname(kw["cwd"])).startswith("aigc-describe-"))
        self.assertFalse(os.path.exists(os.path.dirname(kw["cwd"])))

    def test_codex_call_reads_the_answer_file(self):
        run = FakeRun(completed(), codex_answer="A garden.")
        text = d.call("codex", "gpt-6.2-sol", "high", "Reply OK", run=run, which=which)
        self.assertEqual(text, "A garden.")
        args, kw = run.calls[0]
        self.assertEqual(kw["input"], "Reply OK")
        self.assertNotIn("-i", args)
        out_file = args[args.index("--output-last-message") + 1]
        self.assertFalse(out_file.startswith(kw["cwd"]))

    def test_agy_call_copies_the_picture_under_a_fixed_name(self):
        seen = {}

        def run(args, **kw):
            seen["files"] = sorted(os.listdir(kw["cwd"]))
            seen["input"] = kw["input"]
            return completed(stream({"event": "result", "result": {"status": "SUCCESS", "response": "A pier."}}))
        with tempfile.TemporaryDirectory() as tmp:
            img = os.path.join(tmp, "secret name.jpg")
            Path(img).write_bytes(JPEG)
            self.assertEqual(d.call("agy", "gemini-4-neon", "low", "describe", img, run=run, which=which), "A pier.")
        self.assertEqual(seen["files"], ["picture.jpg"])
        self.assertNotIn("secret name", seen["input"])

    def test_timeout(self):
        def run(args, **kw):
            raise subprocess.TimeoutExpired(args, 5)
        with self.assertRaises(EngineError) as e:
            d.call("claude", "claude-opus-5-5", "low", "x", run=run, which=which, timeout=5)
        self.assertIn("timed out", str(e.exception))


class FailureMappingTest(unittest.TestCase):
    def test_model_permission_is_not_reported_as_sign_in(self):
        msg = d.describe_failure("claude", 'API Error: 403 {"type":"error","error":{"type":"permission_error",'
                                           '"message":"Your account does not have access to model claude-opus-5-5"}}')
        self.assertTrue(msg.startswith("The selected Claude model is not available"), msg)
        self.assertTrue(d.describe_failure("claude", "403 Forbidden").startswith("Claude Code refused this request"))

    def test_sign_in_cases(self):
        self.assertTrue(d.describe_failure("claude", '{"type":"authentication_error","message":"invalid x-api-key"}')
                        .startswith("Claude Code is not signed in"))
        self.assertTrue(d.describe_failure("agy", "HTTP 403: Please log in again").startswith("Antigravity is not signed in"))
        self.assertTrue(d.describe_failure("codex", "401 Unauthorized").startswith("Codex is not signed in"))

    def test_rate(self):
        self.assertIn("usage or rate limit", d.describe_failure("codex", "rate_limit_error: slow down"))


class ProcessTest(unittest.TestCase):
    def test_timeout_ends_the_whole_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            pidfile = os.path.join(tmp, "pid")
            with self.assertRaises(subprocess.TimeoutExpired):
                d.run_cli(["/bin/sh", "-c", f"sleep 60 & echo $! > {pidfile}; wait"], timeout=1)
            pid = int(Path(pidfile).read_text())
            for _ in range(50):
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                import time; time.sleep(0.05)
            else:
                self.fail("the grandchild survived")

    def test_started_by_the_app_the_script_leads_its_own_group(self):
        code = ("import os, sys; sys.path.insert(0, %r); from aigc_engine import describe_cli as d; "
                "d.install_sigterm(); print(os.getpgid(0) == os.getpid())") % os.path.dirname(os.path.dirname(__file__))
        for flag, expected in (("1", "True"), ("", "False")):
            env = dict(os.environ, AIGC_OWN_PROCESS_GROUP=flag)
            out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=30,
                                 start_new_session=False)
            self.assertEqual(out.stdout.strip(), expected, out.stderr)

    def test_normal_run(self):
        c = d.run_cli(["/bin/sh", "-c", "cat; echo err >&2"], input="hi", timeout=10)
        self.assertEqual((c.returncode, c.stdout, c.stderr.strip()), (0, "hi", "err"))

    def test_temp_folder_is_removed_on_every_path(self):
        seen = []

        def run(args, **kw):
            seen.append(os.path.dirname(kw["cwd"]))
            raise OSError("cannot start")
        with self.assertRaises(EngineError):
            d.call("codex", "gpt-6.2-sol", "high", "x", run=run, which=which)
        self.assertFalse(os.path.exists(seen[0]))

        def timeout(args, **kw):
            seen.append(os.path.dirname(kw["cwd"]))
            raise subprocess.TimeoutExpired(args, 1)
        with self.assertRaises(EngineError):
            d.call("codex", "gpt-6.2-sol", "high", "x", run=timeout, which=which)
        self.assertFalse(os.path.exists(seen[1]))
        before = set(os.listdir(tempfile.gettempdir()))
        with self.assertRaises(EngineError):
            d.call("codex", "--bad", "high", "x", run=run, which=which)
        self.assertEqual({n for n in set(os.listdir(tempfile.gettempdir())) - before if n.startswith("aigc-describe-")}, set())


class CodexHomeTest(unittest.TestCase):
    def test_codex_gets_an_empty_home_with_only_the_sign_in_link(self):
        with tempfile.TemporaryDirectory() as user_home:
            Path(user_home, "auth.json").write_text("{}")
            Path(user_home, "AGENTS.md").write_text("private instructions")
            Path(user_home, "config.toml").write_text("model = 'x'")
            seen = {}

            def run(args, **kw):
                home = kw["env"]["CODEX_HOME"]
                seen["entries"] = sorted(os.listdir(home))
                seen["link"] = os.readlink(os.path.join(home, "auth.json"))
                seen["home_in_cwd"] = home.startswith(kw["cwd"])
                with open(args[args.index("--output-last-message") + 1], "w") as f:
                    f.write("ok")
                return completed()
            with patch.dict(os.environ, {"CODEX_HOME": user_home}):
                self.assertEqual(d.call("codex", "gpt-6.2-sol", "high", "x", run=run, which=which), "ok")
            self.assertEqual(seen["entries"], ["auth.json"])
            self.assertEqual(seen["link"], os.path.join(user_home, "auth.json"))
            self.assertFalse(seen["home_in_cwd"])
            self.assertEqual(Path(user_home, "auth.json").read_text(), "{}", "the sign-in file is left as it was")

    def test_without_a_sign_in_file_the_home_is_empty(self):
        with tempfile.TemporaryDirectory() as user_home, tempfile.TemporaryDirectory() as tmp:
            home = d.make_codex_home(os.path.join(tmp, "h"), environ={"CODEX_HOME": user_home})
            self.assertEqual(os.listdir(home), [])
            self.assertFalse(d.codex_sign_in_replaced(home))


class OnWindowsTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(d.system, "WINDOWS", True))
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.user, self.home = self.folder / "user", str(self.folder / "home")
        self.user.mkdir()

    def test_only_the_program_itself_is_looked_for(self):
        """npm's .cmd would have the command line read the arguments anew, a picture's name among them."""
        asked = []
        with self.assertRaises(d.EngineError) as error:
            d.find_executable("codex", which=lambda name, path: asked.append(name), path="p")
        self.assertEqual((asked, error.exception.code), (["codex.exe"], "not_installed"))

    def make_home(self, link=os.link):
        with patch.object(os, "symlink", side_effect=OSError(1314, "a right is missing")), patch.object(os, "link", link):
            return d.make_codex_home(self.home, {"CODEX_HOME": str(self.user)})

    def test_a_second_name_for_the_sign_in_file_where_there_are_no_links(self):
        environ = {"CODEX_HOME": str(self.user)}
        self.assertFalse(d.codex_sign_in_replaced(self.make_home(), environ))
        sign_in = self.user / "auth.json"
        sign_in.write_text("{}")
        self.assertTrue(os.path.samefile(os.path.join(self.make_home(), "auth.json"), sign_in))
        self.assertFalse(d.codex_sign_in_replaced(self.home, environ))
        sign_in.unlink()
        self.assertTrue(d.codex_sign_in_replaced(self.home, environ), "the user's own is gone")
        sign_in.write_text("{}")
        self.assertTrue(d.codex_sign_in_replaced(self.home, environ), "and is another file now")

    def test_a_sign_in_file_on_another_drive(self):
        (self.user / "auth.json").write_text("{}")
        with self.assertRaisesRegex(d.EngineError, "different drives"):
            self.make_home(link=Mock(side_effect=OSError(17, "another drive")))


class CliTest(unittest.TestCase):
    def run_main(self, argv, api):
        out = io.StringIO()
        with redirect_stdout(out):
            code = scene_describe.main(argv, api=api)
        return code, [json.loads(line) for line in out.getvalue().splitlines()]

    def test_describe_prints_done(self):
        class Api:
            ENGINES = d.ENGINES
            TEST_PROMPT = d.TEST_PROMPT

            @staticmethod
            def describe(engine, model, effort, image):
                return f"{engine} {model} {effort} {image}"
        code, lines = self.run_main(["--engine", "codex", "--model", "m", "--effort", "low", "--image", "/p.jpg"], Api)
        self.assertEqual(code, 0)
        self.assertEqual(lines, [{"event": "done", "description": "codex m low /p.jpg"}])

    def test_errors_are_one_json_line(self):
        class Api:
            @staticmethod
            def list_models(engine):
                raise EngineError("Codex is not installed (codex command not found)", code="not_installed")
        code, lines = self.run_main(["--engine", "codex", "--list-models"], Api)
        self.assertEqual(code, 1)
        self.assertEqual(lines, [{"event": "error", "message": "Codex is not installed (codex command not found)", "code": "not_installed"}])

        class Boom:
            @staticmethod
            def describe(*a):
                raise RuntimeError("Traceback secret")
        code, lines = self.run_main(["--engine", "claude", "--model", "m", "--effort", "low", "--image", "/p"], Boom)
        self.assertEqual(lines[-1]["event"], "error")
        self.assertNotIn("secret", lines[-1]["message"])

    def test_bad_arguments(self):
        code, lines = self.run_main(["--engine", "gpt"], d)
        self.assertEqual((code, lines[-1]["event"]), (1, "error"))


if __name__ == "__main__":
    unittest.main()
