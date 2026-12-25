"""Every sentence the engine adds to a client's request, from `texts.json`: clients read that file to list the defaults,
and a request's `texts` overrides them for that request alone (`overriding`)."""
import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

FILE = Path(__file__).with_name("texts.json")
LONGEST = 2000  # characters of one override
PLACEHOLDER = re.compile(r"\{([a-z]+)\}")
TEXTS = {entry["id"]: entry for entry in json.loads(FILE.read_text(encoding="utf-8"))["texts"]}
_OVERRIDES = ContextVar("texts", default={})


@contextmanager
def overriding(overrides):
    """`overrides` ({id: text} or None) in place of the defaults within this block, in this thread alone."""
    token = _OVERRIDES.set(dict(overrides or {}))
    try:
        yield
    finally:
        _OVERRIDES.reset(token)


def get(name, /, **values):
    """The text `name` with `values` in its placeholders. An override that lacks a placeholder of the default is not used;
    an empty one leaves the text out, unless it is `needed`."""
    entry = TEXTS[name]
    said, given = entry["text"], _OVERRIDES.get().get(name)
    if given is not None:
        if not given.strip():
            if not entry.get("needed"):
                return ""
        elif set(PLACEHOLDER.findall(said)) <= set(PLACEHOLDER.findall(given)):
            said = given
    # one pass: braces in a value, or any others in the text, stay as they are
    return PLACEHOLDER.sub(lambda found: str(values[found[1]]) if found[1] in values else found[0], said)


def sentences(*said):
    """English sentences one after another, those left out aside."""
    return " ".join(each for each in said if each)
