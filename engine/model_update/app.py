"""JSON Lines commands used by the app's engine update screen."""

import argparse
import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from functools import partial
from pathlib import Path

from . import ENGINE_DIR, LOCK_NAME, dump_json, repo_root, slot, verify
from .activate import adopt, discard, recover, rollback, switch
from .activation_journal import JOURNAL, protect_activation
from .app_state import BUSY_COMMANDS, State, UpdateError, directory, display, fingerprint
from .check import app_check
from .net import NetworkError, get_json

ENGINE_BUSY = "A program is drawing with the engine"
PACKAGED = "This engine was installed from a package and cannot be updated here: install the new engine package"


class Cancelled(UpdateError):
    def __init__(self):
        super().__init__("Stopped")


class PrepareRunner:
    """Run cancellable children in their own process groups, including the download helper's children."""

    def __init__(self):
        self.starting = self.cancelled = self.finishing = False

    def stop(self, *_):
        if self.cancelled:
            return
        self.cancelled = True
        if not self.starting and not self.finishing:
            raise Cancelled()

    def finish(self):
        self.finishing = True

    def __call__(self, argv, *, check=False, capture_output=False, timeout=None, on_poll=None, **kwargs):
        output = subprocess.PIPE if capture_output else sys.stderr
        errors = subprocess.PIPE if capture_output else None
        self.starting = True
        try:
            process = subprocess.Popen(argv, stdout=output, stderr=errors, start_new_session=True, **kwargs)
            try:
                self.starting = False
                if self.cancelled:
                    raise Cancelled()
                deadline = time.monotonic() + timeout if timeout is not None else None
                while True:
                    remaining = max(0, deadline - time.monotonic()) if deadline is not None else None
                    interval = remaining
                    if on_poll:
                        interval = 0.5 if remaining is None else min(0.5, remaining)
                    try:
                        stdout, stderr = process.communicate(timeout=interval)
                        break
                    except subprocess.TimeoutExpired:
                        if not on_poll or (deadline is not None and time.monotonic() >= deadline):
                            raise
                        on_poll()
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
            finally:
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()
        finally:
            self.starting = False
        result = subprocess.CompletedProcess(argv, process.returncode, stdout, stderr)
        if check:
            result.check_returncode()
        return result


@contextmanager
def cancel_on_term(runner):
    handler = signal.signal(signal.SIGTERM, runner.stop)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, handler)


def summary(cases):
    memory, seconds = [], []
    for side in ("baseline", "slot"):
        metrics = [case[side] for case in cases]
        peaks = [item["peak_memory_bytes"] for item in metrics if item.get("peak_memory_bytes") is not None]
        times = [item["wall_seconds"] for item in metrics if item.get("wall_seconds") is not None]
        memory.append(max(peaks, default=0))
        seconds.append(statistics.fmean(times) if times else 0)
    return dict(memory_bytes=memory, seconds_per_image=seconds,
                same=sum(case["status"] == verify.PASS for case in cases),
                different=sum(case["flag"] == "details differ" for case in cases),
                failed=sum(case["flag"] == "failed" for case in cases))


def prepare(state, repo, run, fetch, wait, emit, log, cancel):
    if state.read("prepared.json") is not None:
        raise UpdateError("A new version is already prepared")
    checked = state.read("last_check.json")
    if not checked or not checked["update"]:
        raise UpdateError("There is no update to prepare")
    targets = checked["target"]
    engine = targets["engine"]
    mflux = engine["version"] if engine else None
    if engine and (not slot.VERSION.fullmatch(mflux) or engine["spec"] != f"mflux=={mflux}"):
        raise UpdateError("Invalid engine update target")
    weights = {}
    for name, key in (("moss", "moss_weights"), ("moss-dmd8", "dmd8")):
        target = targets.get(key)
        if target:
            revision = target["revision"]
            if not slot.COMMIT.fullmatch(revision) or len(revision) != 40:
                raise UpdateError("Invalid model update target")
            weights[name] = revision
    directory(state.engine, ".venv")
    root = repo / slot.SLOTS_DIR
    candidate = slot.resolve_slot(root, f"app-{uuid.uuid4().hex}")
    if candidate.exists():
        raise UpdateError("The folder for the new version already exists")
    try:
        built = slot.create(candidate.name, mflux=mflux, repo=repo, live_engine=state.engine, run=run, fetch=fetch,
                            log=log, targets=weights, emit=emit, clean_on_error=True, before_cleanup=cancel.finish)
        lock_path = slot.inside(built, LOCK_NAME)
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        current = state.current()
        info_path = slot.inside(built, slot.SLOT_INFO)
        info = json.loads(info_path.read_text(encoding="utf-8"))
        info["baseline"] = fingerprint(current)
        info_path.write_text(dump_json(info), encoding="utf-8")
        for name, key in (("mflux", "engine"), ("moss", "moss_weights"), ("moss-dmd8", "dmd8")):
            entry = lock["components"].get(name)
            if entry is None:
                continue
            target = targets.get(key)
            prior = current["components"].get(name, {})
            entry["date"] = (target or prior).get("date")
            if name != "mflux":
                entry["revision"] = (target or prior).get("revision", entry.get("revision"))
        lock_path.write_text(dump_json(lock), encoding="utf-8")
        out = verify.check_out_dir(slot.inside(built, "verify"))
        report = verify.verify(built, state.engine, out, wait=wait, run=run, log=log, emit=emit)
        result = dict(event="prepared", slot=built.name, passed=report["passed"], summary=summary(report["cases"]),
                      report=str(out / "report.json"))
        if not report["passed"]:
            result["reason"] = "The new version did not pass verification"
        cancel.finish()
        state.save(prepared=result)
    except BaseException:
        cancel.finish()
        if slot.is_slot(candidate):
            try:
                state.save(prepared=None)
            finally:
                slot.remove(root, candidate.name)
        raise
    payload = {key: value for key, value in result.items() if key != "event"}
    emit("prepared", **payload)


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UpdateError("Invalid update command arguments") from ValueError(message)


def require_idle(state, run):
    if verify.busy_processes(run, engines=(state.engine,)):
        raise UpdateError(ENGINE_BUSY)


def repair(state, repo, run):
    pending = state.read(f"{JOURNAL}.json")
    if pending is not None:
        with protect_activation():
            require_idle(state, run)
            if pending["command"] == "switch":
                repo = repo or repo_root(state.engine)
            recover(state, repo)


def public_result(data):
    if data is None:
        return None
    return {key: value for key, value in data.items() if key != "event"}


def status(state, run):
    busy = state.busy()
    pending = state.read(f"{JOURNAL}.json")
    if pending is None:
        current = state.current()
        previous = state.read("previous.json") or state.legacy(run)
        prepared = state.read("prepared.json")
    else:
        snapshot = pending["after" if pending["phase"] == "committed" else "before"]
        current, previous, prepared = (snapshot[key] for key in ("current", "previous", "prepared"))
        if busy is None and pending["command"] in BUSY_COMMANDS:
            busy = pending["command"]
    return dict(current=display(current), previous=display(previous),
                last_check=public_result(state.read("last_check.json")), prepared=public_result(prepared), busy=busy)


def main(command, argv=None, *, engine_dir=ENGINE_DIR, run=None, fetch=None, repo=None):
    def emit(event, **fields):
        print(json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False), flush=True)

    def log(message):
        print(message, file=sys.stderr, flush=True)

    parser = Parser(prog=f"model_update.{command}")
    parser.add_argument("--jsonl", action="store_true")
    if command == "status":
        parser.add_argument("--adopt", action="store_true")
    if command == "prepare":
        parser.add_argument("--wait", type=float, default=60)
    if command == "check":
        parser.add_argument("--engine-dir", type=Path, default=engine_dir)
    try:
        args = parser.parse_args(argv)
        run_command = run or subprocess.run
        # An unpacked package (`tools/pack.py`) has no repository to take a new engine from.
        top = (args.engine_dir if command == "check" else engine_dir).parent
        if (top / "package.json").is_file() and not (top / ".git").exists():
            raise UpdateError(PACKAGED)
        state = State(args.engine_dir if command == "check" else engine_dir)
        if command == "status":
            if args.adopt:
                with state.writer("adopt"), protect_activation():
                    repair(state, repo, run_command)
                    adopt(state, repo, run_command)
            emit("status", **status(state, run_command))
        elif command == "prepare":
            if not math.isfinite(args.wait) or args.wait < 0:
                raise UpdateError("Invalid wait time")
            runner = PrepareRunner()
            with cancel_on_term(runner), state.writer(command):
                repair(state, repo, run or runner)
                prepare(state, repo or repo_root(state.engine), run or runner, fetch or get_json, args.wait, emit,
                        log, runner)
        else:
            with state.writer(command) as lock_fd:
                repair(state, repo, run_command)
                if command == "check":
                    result = app_check(state.current(), fetch or partial(get_json, timeout=4))
                    state.save(last_check=dict(event="check", **result))
                    emit("check", **result)
                elif command in ("switch", "rollback"):
                    with protect_activation():
                        directory(state.engine, ".venv")
                        directory(state.engine, ".venv-prev")
                        require_idle(state, run_command)
                        adopt(state, repo, run_command)
                        if command == "switch":
                            # An abandoned child copy or pip must exit before a new writer can recover.
                            locked_run = partial(run_command, pass_fds=(lock_fd,))
                            emit("switched", **switch(state, repo or repo_root(state.engine), locked_run, emit))
                        else:
                            emit("rolled_back", **rollback(state, repo))
                else:
                    discard(state, repo or repo_root(state.engine), log)
                    emit("discarded")
        return 0
    except (UpdateError, verify.Busy, NetworkError, slot.SlotError, OSError, ValueError, KeyError, TypeError,
            subprocess.SubprocessError, KeyboardInterrupt, SystemExit) as exc:
        if isinstance(exc, SystemExit) and not exc.code:
            return 0
        if exc.__cause__:
            log(str(exc.__cause__))
        if isinstance(exc, UpdateError):
            message = str(exc)
        elif isinstance(exc, KeyboardInterrupt):
            message = "Stopped"
        elif isinstance(exc, verify.Busy):
            message = ENGINE_BUSY
        elif isinstance(exc, NetworkError):
            message = f"Cannot connect to {exc.source}"
        elif isinstance(exc, slot.SlotError):
            message = "Preparing the new version failed" if command == "prepare" else "Invalid update folder"
        else:
            message = "The update operation failed"
        if not isinstance(exc, UpdateError):
            log(str(exc))
        emit("error", message=message)
        return 1
