"""Describe a scene picture in English through a local agent CLI (Claude Code, Codex or Antigravity).

    scene_describe.py --engine E --model M --effort F --image PATH   -> {"event":"done","description":...}
    scene_describe.py --list-models --engine E                       -> {"event":"models","models":[...],"version":...}
    scene_describe.py --test --engine E --model M --effort F         -> {"event":"done"} or an error

Only the picture and the fixed instruction are sent; the last line is always `done`, `models` or `error`.
"""

import argparse
import sys

from aigc_engine import describe_cli
from aigc_engine.describe_cli import EngineError
from tags_sync import emit_json


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        raise EngineError("Invalid arguments")


def parser():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--engine", required=True, choices=describe_cli.ENGINES)
    p.add_argument("--model")
    p.add_argument("--effort")
    p.add_argument("--image")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--test", action="store_true")
    return p


def run(argv, *, api=describe_cli):
    args = parser().parse_args(argv)
    if args.list_models:
        listed = api.list_models(args.engine)
        return dict(event="models", engine=args.engine, models=listed["models"], version=listed["version"])
    if not args.model or not args.effort:
        raise EngineError("Missing model or effort level")
    if args.test:
        api.call(args.engine, args.model, args.effort, describe_cli.TEST_PROMPT, timeout=90)
        return dict(event="done")
    if not args.image:
        raise EngineError("Missing image")
    description = api.describe(args.engine, args.model, args.effort, args.image)
    return dict(event="done", description=description)


def main(argv=None, *, api=describe_cli):
    describe_cli.install_sigterm()
    try:
        result = run(sys.argv[1:] if argv is None else argv, api=api)
    except EngineError as exc:
        emit_json(dict(event="error", message=str(exc), **({"code": exc.code} if exc.code else {})))
        return 1
    except KeyboardInterrupt:
        emit_json(dict(event="error", message="Cancelled"))
        return 1
    except Exception:  # never a traceback on stdout
        emit_json(dict(event="error", message="Unexpected error while writing the description"))
        return 1
    emit_json(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
