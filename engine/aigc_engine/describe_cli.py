"""Calls a local agent CLI (Claude Code, Codex, Antigravity) for one answer: a picture described, or a text task.

Every call runs in an empty temporary folder and sends only the fixed instruction (and the picture): no prompt
history, no app settings. Claude Code also loads no CLAUDE.md, memory or settings files; Codex loads no user config
or rules and keeps no session. The CLIs keep their own sign-in; this module never touches credentials.
"""

import base64
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from . import system
from .system import install_sigterm  # noqa: F401

ENGINES = ("claude", "codex", "agy")
LABELS = {"claude": "Claude Code", "codex": "Codex", "agy": "Antigravity"}
EXECUTABLES = {"claude": "claude", "codex": "codex", "agy": "agy"}
EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Fixed ASCII: the real instruction is in the user message.
SYSTEM_PROMPT = ("You are a text-processing engine called by a desktop app. Follow the instructions "
                 "in the user message exactly and output only the requested result, with no preamble "
                 "or explanation.")

DESCRIBE_PROMPT = (
    "Describe the place in this image as an English text-to-image prompt for a photorealistic or illustrated scene.\n"
    "Write one paragraph of 90-140 words, no list, no title. Cover: what kind of place it is, the layout from "
    "foreground to background,\nthe main furniture and objects with their materials and colours, the walls/floor/"
    "ceiling or landscape, the light source, time of day and\ncolour of the light, and the overall mood. Leave out any "
    "people or characters, any text or logos you can read, any art-style words\n(anime, painting, render), and the "
    "name of any game, show or franchise. Describe it so a person could stand in it.")

TEST_PROMPT = "Reply with the single word OK."

CLAUDE_MODELS = (
    ("claude-opus-5-5", "Claude Opus 5.5"),
    ("claude-fable-5-2", "Claude Fable 5.2"),
    ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
    ("claude-haiku-5-5", "Claude Haiku 5.5"),
)
# Antigravity names a model family plus a tier (`gemini-4-neon-high`); a tiered name conflicts with `--effort`, so the
# family name is passed with the tier as the effort.
AGY_TIERS = ("low", "medium", "high", "xhigh")
AGY_FALLBACK_MODELS = (
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
    ("gemini-4-neon", "Gemini 4 Neon"),
)
# Antigravity's stream-json input takes text blocks only: the picture is copied into the empty working folder and the
# agent reads it with its own file tool.
AGY_PICTURE = "picture"
AGY_IMAGE_PREFIX = ("Look at the image file {name} in the current folder (read it with your file tool; use no other "
                    "tool and write no files). Then answer about that image only.\n\n")

IMAGE_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024

# Claude Code: no CLAUDE.md discovery and no auto-memory, so nothing local rides along with the picture.
CLAUDE_ISOLATION_ENV = {"CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")
_EFFORT = re.compile(r"^[a-z]{2,12}$")

_LOGIN = {
    "claude": "Claude Code is not signed in or the login has expired: run claude in a terminal, sign in and retry",
    "codex": "Codex is not signed in or the login has expired: run codex login in a terminal and retry",
    "agy": "Antigravity is not signed in: run agy in a terminal and sign in again",
}
_MODEL = {
    "claude": "The selected Claude model is not available: choose another model in settings",
    "codex": "The selected Codex model is not available: choose another model in settings",
    "agy": "The selected Antigravity model is not available: choose another model in settings",
}
_RATE = {
    "claude": "Claude usage or rate limit reached: retry later or choose another model",
    "codex": "Codex usage or rate limit reached: retry later or choose another model",
    "agy": "Antigravity usage or rate limit reached: retry later or choose another model",
}
# Structured error types first: a model the account may not use answers 403 too, and must not read as "not signed in".
_LOGIN_PATTERN = re.compile(r"authentication_error|not logged in|log ?in again|please (?:run )?/login|codex login"
                            r"|invalid api key|oauth token|unauthori[sz]ed|\b401\b|credentials? (?:expired|invalid)", re.I)
_RELOGIN_PATTERN = re.compile(r"log ?in|sign ?in", re.I)
_DENIED_PATTERN = re.compile(r"permission_error|permission_denied|forbidden|\b403\b", re.I)
_MODEL_PATTERN = re.compile(r"selected model|model.{0,60}(?:not found|not exist|not available|not supported|access to it"
                            r"|not allowed|permission)|not_found_error|invalid model|unknown model", re.I)
_RATE_PATTERN = re.compile(r"rate_limit_error|rate.?limit|usage limit|\b429\b|overloaded|\b529\b|quota|resource_exhausted", re.I)
_SECRET_ENV_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH", re.I)


class EngineError(Exception):
    """A failure with a Chinese message for the app. `code` is `not_installed` when the CLI is missing."""

    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


def check_engine(engine):
    if engine not in ENGINES:
        raise EngineError(f"Unknown engine: {engine}")
    return engine


def check_model(model):
    if not isinstance(model, str) or not _NAME.match(model):
        raise EngineError("Invalid model name")
    return model


def check_effort(engine, effort):
    if not isinstance(effort, str) or not _EFFORT.match(effort):
        raise EngineError("Invalid effort level")
    if engine in ("claude", "agy") and effort not in EFFORTS:
        raise EngineError(f"{LABELS[engine]} does not support this effort level: {effort}")
    return effort


# ---------- finding the CLIs ----------

def search_path(environ=None, home=None):
    """PATH plus the places these CLIs are installed to: an app started from Finder gets only the system PATH."""
    environ = os.environ if environ is None else environ
    home = home or os.path.expanduser("~")
    dirs = [d for d in environ.get("PATH", "").split(os.pathsep) if d]
    extra = [os.path.join(home, ".local/bin"), "/opt/homebrew/bin", "/usr/local/bin",
             os.path.join(home, ".local/share/mise/shims"), os.path.join(home, ".npm-global/bin"),
             os.path.join(home, ".bun/bin"), os.path.join(home, ".volta/bin")]
    if system.WINDOWS:
        extra = [os.path.join(home, ".local", "bin")]
    extra += sorted(glob.glob(os.path.join(home, ".local/share/mise/installs/node/*/bin")), reverse=True)
    extra += sorted(glob.glob(os.path.join(home, ".nvm/versions/node/*/bin")), reverse=True)
    for d in extra:
        if d not in dirs:
            dirs.append(d)
    return os.pathsep.join(dirs)


def find_executable(engine, which=shutil.which, path=None):
    path = path or search_path()
    # On Windows only the program itself: npm puts a .cmd there, and those hand their arguments, a picture's name among
    # them, to the command line to be read anew.
    name = EXECUTABLES[engine] + (".exe" if system.WINDOWS else "")
    exe = which(name, path=path)
    if not exe:
        hint = "; an npm install does not work" if system.WINDOWS else ""
        raise EngineError(f"{LABELS[engine]} is not installed ({name} command not found{hint})", code="not_installed")
    return exe


def child_env(engine, exe, path=None, environ=None, codex_home=None):
    """The CLI's environment: its own folder first on PATH (Codex needs the node next to it). Codex gets its own
    empty home (`codex_home`), so the user's AGENTS.md, config and sessions stay out of the call."""
    env = dict(os.environ if environ is None else environ)
    env["PATH"] = os.pathsep.join([os.path.dirname(exe), path or search_path(environ)])
    if engine == "claude":
        env.update(CLAUDE_ISOLATION_ENV)
    if engine == "codex" and codex_home:
        env["CODEX_HOME"] = codex_home
    return env


def user_codex_home(environ=None):
    environ = os.environ if environ is None else environ
    return environ.get("CODEX_HOME") or os.path.join(os.path.expanduser("~"), ".codex")


def make_codex_home(folder, environ=None):
    """An empty Codex home whose only entry is `auth.json`, a link to the user's sign-in file. The file itself is
    never opened here; Codex reads it through the link."""
    os.makedirs(folder, mode=0o700, exist_ok=True)
    auth = os.path.join(user_codex_home(environ), "auth.json")
    if os.path.lexists(auth):
        link = os.path.join(folder, "auth.json")
        try:
            os.symlink(auth, link)
        except OSError:
            if not system.WINDOWS:
                raise
            try:
                os.link(auth, link)  # a symbolic link takes a right there that few users have
            except OSError as error:
                raise EngineError("Cannot use the Codex login: its folder and the temporary folder are on different drives") from error
    return folder


def codex_sign_in_replaced(folder, environ=None):
    """True when Codex replaced the link with a file of its own (a refreshed sign-in that did not reach the user's
    file). The caller only reports it; the file is not read."""
    p = os.path.join(folder, "auth.json")
    if not os.path.lexists(p) or os.path.islink(p):
        return False
    try:  # the link may be a hard one on Windows, which looks like any file
        return not (system.WINDOWS and os.path.samefile(p, os.path.join(user_codex_home(environ), "auth.json")))
    except OSError:
        return True  # the user has none


# ---------- running a CLI ----------

def run_cli(args, *, input=None, timeout, cwd=None, env=None):
    """Runs a CLI in its own process group and returns a CompletedProcess. On a timeout or an interruption (the app's
    SIGTERM arrives as KeyboardInterrupt) the whole group is ended before the exception goes on."""
    proc = subprocess.Popen(args, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                            errors="replace", cwd=cwd, env=env, **system.APART)
    try:
        out, err = proc.communicate(input, timeout=timeout)
    except BaseException:
        system.end(proc)
        try:
            proc.communicate(timeout=5)
        except (subprocess.TimeoutExpired, ValueError, OSError):
            pass
        raise
    return subprocess.CompletedProcess(args, proc.returncode, out, err)


# ---------- arguments and input ----------

def build_args(engine, exe, model, effort, *, image=None, out_file=None):
    check_model(model)
    check_effort(engine, effort)
    if engine == "claude":
        return [exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--tools", "", "--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands",
                "--setting-sources", "", "--system-prompt", SYSTEM_PROMPT, "--effort", effort, "--model", model]
    if engine == "codex":
        if not out_file:
            raise EngineError("The output file is missing")
        args = [exe, "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
                "--ignore-user-config", "--ignore-rules", "--color", "never",
                "-m", model, "-c", f"model_reasoning_effort={effort}"]
        if image:
            args += ["-i", image]
        return args + ["--output-last-message", out_file, "-"]
    if engine == "agy":
        # `-p` takes the prompt as its value; with stream-json input the prompt comes from stdin, so it is empty.
        return [exe, "-p=", "--input-format", "stream-json", "--output-format", "stream-json",
                "--model", model, "--effort", effort, "--disable-slash-commands"]
    raise EngineError(f"Unknown engine: {engine}")


def read_image(path):
    """The picture's bytes and media type: JPEG, PNG or WebP, at most 15 MB."""
    media_type = IMAGE_MEDIA_TYPES.get(os.path.splitext(path)[1].lower())
    if not media_type:
        raise EngineError("Unsupported image format: use JPEG, PNG or WebP")
    try:
        if os.path.getsize(path) > MAX_IMAGE_BYTES:
            raise EngineError("The image is too large")
        with open(path, "rb") as f:
            return f.read(), media_type
    except OSError as exc:
        raise EngineError("Cannot read the image") from exc


def stream_input(prompt, image=None):
    """Claude Code: one stream-json user message, the picture as a base64 block first, then the text."""
    content = []
    if image:
        data, media_type = read_image(image)
        content.append({"type": "image", "source": {"type": "base64", "media_type": media_type,
                                                    "data": base64.b64encode(data).decode("ascii")}})
    content.append({"type": "text", "text": prompt})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"


def agy_input(prompt, picture_name=None):
    """Antigravity: one stream-json user message with one text block; a picture is named, not attached."""
    text = (AGY_IMAGE_PREFIX.format(name=picture_name) if picture_name else "") + prompt
    return json.dumps({"event": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}) + "\n"


def place_picture(image, folder):
    """Copies the picture into `folder` under a fixed name (the original name is never shown to the model)."""
    data, media_type = read_image(image)
    ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[media_type]
    name = AGY_PICTURE + ext
    with open(os.path.join(folder, name), "wb") as f:
        f.write(data)
    return name


# ---------- output ----------

def parse_stream(stdout):
    """stream-json output: (the result event or None, the text of the assistant messages)."""
    result, texts = None, []
    for line in (stdout or "").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "result":
            result = event
        elif event.get("type") == "assistant" and isinstance(event.get("message"), dict):
            for block in event["message"].get("content") or []:
                if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                    texts.append(block["text"])
    return result, "".join(texts)


def redact(text, environ=None):
    environ = os.environ if environ is None else environ
    values = sorted({v for k, v in environ.items() if _SECRET_ENV_NAME.search(k) and len(v) >= 8},
                    key=len, reverse=True)
    for value in values:
        text = text.replace(value, "[redacted]")
    text = re.sub(r"\bsk-[A-Za-z0-9_-]{16,}", "[redacted]", text)
    text = re.sub(r"\bya29\.[A-Za-z0-9._-]{12,}", "[redacted]", text)
    return re.sub(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}", "Bearer [redacted]", text, flags=re.I)


def classify_failure(engine, reason):
    """`login`, `model`, `rate`, `denied` or None. Antigravity's 403 that asks to sign in again stays `login`."""
    if _LOGIN_PATTERN.search(reason):
        return "login"
    if engine == "agy" and _DENIED_PATTERN.search(reason) and _RELOGIN_PATTERN.search(reason):
        return "login"
    if _MODEL_PATTERN.search(reason):
        return "model"
    if _RATE_PATTERN.search(reason):
        return "rate"
    if _DENIED_PATTERN.search(reason):
        return "model" if re.search(r"model", reason, re.I) else "denied"
    return None


def describe_failure(engine, reason):
    """A plain hint for the common failures, with the CLI's own words (redacted, shortened) after it."""
    reason = redact((reason or "").strip())[-300:]
    kind = classify_failure(engine, reason)
    hint = {"login": _LOGIN, "model": _MODEL, "rate": _RATE}.get(kind, {}).get(engine)
    if kind == "denied":
        hint = f"{LABELS[engine]} refused this request (no permission)"
    if hint:
        return f"{hint} ({reason})" if reason else hint
    return f"{LABELS[engine]} failed: {reason}" if reason else f"{LABELS[engine]} failed"


def _tail(text, lines=6):
    rows = [x.strip() for x in (text or "").splitlines() if x.strip()]
    return "\n".join(rows[-lines:])


def read_stream_result(engine, completed):
    """claude / agy: the result line wins (on failure the exit code is non-zero, but the reason is only there)."""
    result, assistant_text = parse_stream(completed.stdout)
    if result is not None:
        text = result.get("result") if isinstance(result.get("result"), str) else ""
        if result.get("is_error") or result.get("subtype") not in (None, "success"):
            errors = [str(e) for e in result.get("errors") or []]
            reason = text.strip() or "; ".join(errors) or str(result.get("subtype") or "")
            raise EngineError(describe_failure(engine, reason))
        final = text.strip() or assistant_text.strip()
        if final:
            return final
        raise EngineError(f"{LABELS[engine]} returned nothing")
    if completed.returncode != 0:
        raise EngineError(describe_failure(engine, _tail(completed.stderr) or _tail(completed.stdout)))
    if assistant_text.strip():
        return assistant_text.strip()
    raise EngineError(f"{LABELS[engine]} returned nothing")


def read_agy_result(completed):
    """agy: `{"event":"result","result":{"status","response","error"}}`; a missing result line means it failed early."""
    result = None
    for line in (completed.stdout or "").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("event") == "result" and isinstance(event.get("result"), dict):
            result = event["result"]
    if result is None:
        raise EngineError(describe_failure("agy", _tail(completed.stderr) or _tail(completed.stdout)))
    status = str(result.get("status") or "").upper()
    response = result.get("response") if isinstance(result.get("response"), str) else ""
    if status != "SUCCESS":
        reason = str(result.get("error") or "") or _tail(completed.stderr) or status
        raise EngineError(describe_failure("agy", reason))
    text = re.sub(r"\[[^\]]*\]\(file://[^)]*\)", "", response).strip()
    if not text:
        raise EngineError("Antigravity returned nothing")
    return text


def read_codex_result(completed, out_file):
    """codex: the last message is in `out_file`; without it the reason is at the end of stderr."""
    try:
        with open(out_file, encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
    except OSError:
        text = ""
    if completed.returncode != 0 or not text:
        tail = _tail(completed.stderr) or _tail(completed.stdout)
        if completed.returncode == 0 and not tail:
            raise EngineError("Codex returned nothing")
        raise EngineError(describe_failure("codex", tail))
    return text


def clean_text(text):
    """Drops a code fence or quotes the model put around its answer."""
    t = text.strip()
    fence = re.match(r"^```[A-Za-z]*\s*\n(.*?)\n?```$", t, re.S)
    if fence:
        t = fence.group(1).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1].strip()
    return t


# ---------- calls ----------

def call(engine, model, effort, prompt, image=None, *, timeout=170, run=run_cli, which=shutil.which):
    """One answer from the engine's CLI, as text. Raises EngineError. Everything temporary lives in one folder that
    is removed on every path out (bad arguments, a CLI that does not start, a timeout, success)."""
    check_engine(engine)
    path = search_path()
    exe = find_executable(engine, which=which, path=path)
    if image:
        read_image(image)  # the same checks for every engine, before anything starts
    with tempfile.TemporaryDirectory(prefix="aigc-describe-") as root:
        cwd = os.path.join(root, "work")
        os.mkdir(cwd, 0o700)
        out_file = codex_home = None
        if engine == "codex":
            # The answer file and Codex's home sit next to the working folder, not in it.
            os.mkdir(os.path.join(root, "out"), 0o700)
            out_file = os.path.join(root, "out", "last-message.txt")
            codex_home = make_codex_home(os.path.join(root, "home"))
        env = child_env(engine, exe, path=path, codex_home=codex_home)
        args = build_args(engine, exe, model, effort, image=image if engine == "codex" else None, out_file=out_file)
        if engine == "codex":
            payload = prompt
        elif engine == "agy":
            payload = agy_input(prompt, place_picture(image, cwd) if image else None)
        else:
            payload = stream_input(prompt, image)
        try:
            completed = run(args, input=payload, timeout=timeout, cwd=cwd, env=env)
        except subprocess.TimeoutExpired:
            raise EngineError(f"{LABELS[engine]} timed out ({timeout} s)") from None
        except OSError as exc:
            raise EngineError(f"Cannot start {LABELS[engine]}") from exc
        if engine == "codex":
            if codex_sign_in_replaced(codex_home):
                # Codex refreshed its sign-in into the temporary home; the user's own file was left as it was.
                print("codex: sign-in refreshed in the temporary home", file=sys.stderr)
            return read_codex_result(completed, out_file)
        if engine == "agy":
            return read_agy_result(completed)
        return read_stream_result(engine, completed)


def describe(engine, model, effort, image, **kw):
    return clean_text(call(engine, model, effort, DESCRIBE_PROMPT, image, **kw))


def _version(engine, exe, run, env):
    try:
        out = run([exe, "--version"], timeout=20, env=env)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    m = re.search(r"\d+\.\d+(?:\.\d+)?(?:[-+.][0-9A-Za-z.]+)?", out.stdout or "")
    return m.group(0) if m else ""


def _model(slug, name, efforts):
    return {"slug": slug, "name": name, "efforts": list(efforts)}


def parse_codex_models(text):
    """`codex debug models`: listed models that take images, with their reasoning levels."""
    start = (text or "").find("{")
    try:
        data = json.loads(text[start:]) if start >= 0 else None
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise EngineError("Cannot parse the model list from Codex")
    models = []
    for m in data["models"]:
        if not isinstance(m, dict) or m.get("visibility") != "list":
            continue
        if "image" not in (m.get("input_modalities") or []):
            continue
        slug = m.get("slug")
        if not isinstance(slug, str) or not _NAME.match(slug):
            continue
        efforts = [lv.get("effort") for lv in m.get("supported_reasoning_levels") or []
                   if isinstance(lv, dict) and isinstance(lv.get("effort"), str) and _EFFORT.match(lv["effort"])]
        models.append(_model(slug, m.get("display_name") if isinstance(m.get("display_name"), str) else slug,
                             efforts or ["medium"]))
    return models


_TIER_SUFFIX = re.compile(r"^(?P<base>.+?)-(?P<tier>low|medium|high|xhigh)$")
_NAME_SUFFIX = re.compile(r"\s*\((?:low|medium|high|xhigh)\)\s*$", re.I)


def parse_agy_models(text):
    """`agy models`: `slug<TAB>name` lines. Each family offered at tiers (`-low` … `-xhigh`) is listed once, by its
    family name, with its tiers as the efforts. Models without tiers (the orchestrators) are left out."""
    families = {}
    order = []
    for line in (text or "").splitlines():
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        slug, name = parts[0].strip(), parts[1].strip()
        m = _TIER_SUFFIX.match(slug)
        if not m or not _NAME.match(slug) or not name:
            continue
        base = m.group("base")
        if base not in families:
            order.append(base)
            families[base] = (_NAME_SUFFIX.sub("", name), set())
        families[base][1].add(m.group("tier"))
    if not order:
        raise EngineError(describe_failure("agy", _tail(text)))
    return [_model(b, families[b][0], [t for t in AGY_TIERS if t in families[b][1]]) for b in order]


def list_models(engine, *, run=run_cli, which=shutil.which):
    """{"models": [...], "version": "..."} for the settings page."""
    check_engine(engine)
    path = search_path()
    exe = find_executable(engine, which=which, path=path)
    env = child_env(engine, exe, path=path)
    version = _version(engine, exe, run, env)
    if engine == "claude":
        models = [_model(s, n, EFFORTS) for s, n in CLAUDE_MODELS]
    else:
        args = [exe, "debug", "models"] if engine == "codex" else [exe, "models"]
        with tempfile.TemporaryDirectory(prefix="aigc-describe-") as root:
            codex_home = make_codex_home(os.path.join(root, "home")) if engine == "codex" else None
            try:
                out = run(args, timeout=40, cwd=root, env=child_env(engine, exe, path=path, codex_home=codex_home))
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise EngineError(f"Cannot get the model list from {LABELS[engine]}") from exc
        text = (out.stdout or "") + ("\n" + out.stderr if out.stderr else "")
        if engine == "codex":
            if out.returncode != 0:
                raise EngineError(describe_failure(engine, _tail(text)))
            models = parse_codex_models(out.stdout)
        else:
            try:
                models = parse_agy_models(out.stdout)
            except EngineError:
                if _LOGIN_PATTERN.search(text):
                    raise EngineError(_LOGIN["agy"]) from None
                models = [_model(s, n, AGY_TIERS) for s, n in AGY_FALLBACK_MODELS]
    return {"models": models, "version": version}
