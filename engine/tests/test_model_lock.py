"""The model lock (fakes only: no model is loaded; every lock file is a temporary one, never /tmp/aigc-model.lock)."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from queue import Queue
from threading import Event, Thread
from unittest.mock import patch

ENGINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aigc_engine import model_lock, system  # noqa: E402
from aigc_engine.model_lock import ENV_HELD, ModelLock  # noqa: E402
from test_worker import CREATED, FakeBackend  # noqa: E402
from worker import COMMANDS, FEATURES, BadRequest, Worker, parse_request  # noqa: E402


class FakeTime:
    """A clock that only moves when `sleep` is called, so waits take no real time."""

    def __init__(self, on_sleep=None):
        self.now, self.sleeps, self.on_sleep = 0.0, 0, on_sleep

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        self.sleeps += 1
        if self.on_sleep:
            self.on_sleep(self.sleeps)


class LockCase(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.directory / "model.lock"

    def lock(self, **options):
        made = ModelLock(self.path, environ={}, **options)
        self.addCleanup(made.release)
        return made


class ModelLockTest(LockCase):
    def test_a_second_holder_is_excluded_until_the_first_lets_go(self):
        first, second = self.lock(), self.lock()
        self.assertTrue(first.try_acquire())
        self.assertTrue(first.held)
        self.assertFalse(second.try_acquire())
        first.release()
        self.assertFalse(first.held)
        self.assertTrue(second.try_acquire())

    def test_acquire_on_a_held_lock_returns_at_once_and_one_release_lets_go(self):
        first, second = self.lock(), self.lock()
        self.assertTrue(first.acquire())
        self.assertTrue(first.acquire())
        first.release()
        self.assertTrue(second.try_acquire())

    def test_waiting_reports_at_once_then_every_notify_interval_and_ends_when_released(self):
        holder = self.lock()
        holder.try_acquire()
        fake = FakeTime(on_sleep=lambda n: holder.release() if n == 12 else None)
        waiter = self.lock(poll=1.0, notify_every=5.0, clock=fake.clock, sleep=fake.sleep)
        notices = []
        self.assertTrue(waiter.acquire(on_wait=notices.append))
        self.assertEqual(notices, [0.0, 5.0, 10.0])
        self.assertTrue(waiter.held)

    def test_a_cancel_ends_the_wait_without_the_lock(self):
        holder = self.lock()
        holder.try_acquire()
        fake = FakeTime()
        waiter = self.lock(poll=1.0, clock=fake.clock, sleep=fake.sleep)
        self.assertFalse(waiter.acquire(cancelled=lambda: fake.sleeps >= 3))
        self.assertFalse(waiter.held)
        self.assertEqual(fake.sleeps, 3)

    def test_a_lock_file_replaced_after_the_lock_was_taken_is_locked_again(self):
        """lockf(1) removes the file it held; the lock on the old inode would exclude nobody."""
        real_flock = system.fcntl.flock
        calls = []

        def flock(fd, how):
            real_flock(fd, how)
            calls.append(os.fstat(fd).st_ino)
            if len(calls) == 1:
                self.path.unlink()

        waiter = self.lock()
        with patch.object(system.fcntl, "flock", flock):
            self.assertTrue(waiter.try_acquire())
        self.assertEqual(len(calls), 2)
        self.assertEqual(os.fstat(waiter._fd).st_ino, self.path.stat().st_ino)
        self.assertFalse(self.lock().try_acquire())

    def test_the_descriptor_is_not_inherited_by_children(self):
        held = self.lock()
        held.try_acquire()
        self.assertFalse(os.get_inheritable(held._fd))

    def test_a_lock_inherited_from_a_running_holder_is_held_and_never_touched(self):
        inherited = ModelLock(self.path, environ={ENV_HELD: str(os.getpid())})
        self.assertTrue(inherited.inherited and inherited.held)
        self.assertTrue(inherited.try_acquire())
        self.assertTrue(inherited.acquire())
        inherited.release()
        self.assertTrue(inherited.held)
        self.assertFalse(self.path.exists())

    def test_an_inherited_lock_is_not_waited_for_even_when_the_file_is_locked(self):
        outer = self.lock()
        outer.try_acquire()
        inherited = ModelLock(self.path, environ={ENV_HELD: str(os.getpid())})
        self.assertTrue(inherited.acquire())

    def test_a_stale_or_bad_holder_value_is_ignored(self):
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        for value in (str(gone.pid), "", "x", "0", "-5", "99999999999999999999"):
            made = ModelLock(self.path, environ={ENV_HELD: value})
            self.assertFalse(made.inherited, value)
        self.assertFalse(model_lock.inherited_from({}))


@unittest.skipUnless(shutil.which("lockf"), "lockf(1) is the BSD tool when-quiet.sh uses")
class LockfTest(LockCase):
    def test_lockf_blocks_the_worker_lock(self):
        holder = subprocess.Popen(["lockf", str(self.path), "sleep", "30"])
        self.addCleanup(holder.wait)
        self.addCleanup(holder.terminate)
        deadline = time.monotonic() + 10
        mine = self.lock()
        while time.monotonic() < deadline and mine.try_acquire():
            mine.release()  # lockf has not started yet
            time.sleep(0.05)
        self.assertFalse(mine.try_acquire())
        holder.terminate()
        holder.wait()
        # lockf removed the file; the next lock is on a new one.
        self.assertTrue(mine.acquire(cancelled=lambda: time.monotonic() > deadline))

    def test_the_worker_lock_blocks_lockf(self):
        mine = self.lock()
        self.assertTrue(mine.try_acquire())
        done = subprocess.run(["lockf", "-t", "0", str(self.path), "true"], capture_output=True)
        self.assertEqual(done.returncode, 75)
        mine.release()
        done = subprocess.run(["lockf", "-t", "0", str(self.path), "true"], capture_output=True)
        self.assertEqual(done.returncode, 0)

    def test_the_command_lockf_runs_would_wait_for_ever_without_the_inherited_rule(self):
        """What when-quiet.sh's AIGC_MODEL_LOCK_HELD is for: lockf's child is blocked by its own parent's lock."""
        script = self.directory / "probe.py"
        script.write_text("import os, sys\n"
                          f"sys.path.insert(0, {str(ENGINE)!r})\n"
                          "from aigc_engine.model_lock import ModelLock\n"
                          f"m = ModelLock({str(self.path)!r}, environ=dict(os.environ))\n"
                          "print(m.inherited, m.try_acquire())\n")
        env = {k: v for k, v in os.environ.items() if k != ENV_HELD}
        plain = subprocess.run(["lockf", str(self.path), sys.executable, str(script)], capture_output=True, text=True,
                               env=env, timeout=60)
        self.assertEqual(plain.stdout.split(), ["False", "False"], plain.stderr)
        told = subprocess.run(["lockf", str(self.path), "sh", "-c", f"{ENV_HELD}=$$ exec {sys.executable} {script}"],
                              capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(told.stdout.split(), ["True", "True"], told.stderr)


@unittest.skipUnless(shutil.which("lockf"), "lockf(1) is the BSD tool when-quiet.sh uses")
class WhenQuietTest(LockCase):
    SCRIPT = ENGINE.parent / "tools/when-quiet.sh"

    def test_the_script_waits_marked_then_runs_with_the_lock_announced(self):
        bin = self.directory / "bin"
        bin.mkdir()
        (bin / "top").write_text("#!/bin/sh\nexit 0\n")  # no big python running
        (bin / "top").chmod(0o755)
        env = dict(os.environ, PATH=f"{bin}:{os.environ['PATH']}", AIGC_MODEL_LOCK=str(self.path))
        env.pop("WHEN_QUIET_LOCKED", None)
        env.pop(ENV_HELD, None)
        holder = self.lock(pid=1)  # another "process", so the marker is not mine
        self.assertTrue(holder.try_acquire())
        job = subprocess.Popen([str(self.SCRIPT), "sh", "-c", "echo held=${%s:+yes} marker=$(test -e %s.wanted && echo yes)" % (ENV_HELD, self.path)],
                               env=env, stdout=subprocess.PIPE, text=True)
        self.addCleanup(job.kill)
        deadline = time.monotonic() + 15
        while not holder.waiter_present() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(holder.waiter_present(), "the waiting script leaves a marker")
        self.assertEqual(Path(holder.wanted_path).read_text().strip(), str(job.pid))
        holder.release()
        out, _ = job.communicate(timeout=30)
        self.assertEqual(job.returncode, 0)
        self.assertEqual(out.split(), ["held=yes", "marker="])  # the command has the lock; the marker is gone
        self.assertFalse(os.path.exists(holder.wanted_path))

    def test_the_exit_code_is_the_commands(self):
        env = dict(os.environ, AIGC_MODEL_LOCK=str(self.path))
        env.pop("WHEN_QUIET_LOCKED", None)
        bin = self.directory / "bin"
        bin.mkdir()
        (bin / "top").write_text("#!/bin/sh\nexit 0\n")
        (bin / "top").chmod(0o755)
        env["PATH"] = f"{bin}:{os.environ['PATH']}"
        done = subprocess.run([str(self.SCRIPT), "sh", "-c", "exit 7"], env=env, timeout=30)
        self.assertEqual(done.returncode, 7)
        self.assertFalse(os.path.exists(f"{self.path}.wanted"))


class WorkerLockTest(LockCase):
    def setUp(self):
        super().setUp()
        self.backend = FakeBackend()
        self.events = Queue()
        self.output = self.directory / "out"

    def start(self, lock):
        self.worker = Worker(self.backend, self.events.put, now=lambda: CREATED, model_lock=lock)
        self.thread = Thread(target=self.worker.run, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop)

    def stop(self):
        self.send("shutdown", "stop")
        self.thread.join(5)
        self.assertFalse(self.thread.is_alive())

    def send(self, cmd, req_id, **fields):
        return self.worker.receive(json.dumps(dict(cmd=cmd, id=req_id, **fields)))

    def generate(self, req_id, **fields):
        return self.send("generate", req_id, model="anima", quality=False, prompt="p", width=16, height=16, count=1,
                         seed=1, steps=None, output_dir=str(self.output), **fields)

    def next(self, name, req_id):
        event = self.events.get(timeout=5)
        self.assertEqual((event["event"], event["id"]), (name, req_id), event)
        return event

    def test_a_job_waits_for_the_lock_says_so_and_runs_when_it_is_free(self):
        other = self.lock()
        other.try_acquire()
        self.start(self.lock(poll=0.02, notify_every=0.1))
        self.generate("a")
        first = self.next("waiting", "a")
        self.assertEqual(first["seconds"], 0.0)
        self.assertGreater(self.next("waiting", "a")["seconds"], 0)
        self.assertEqual(self.backend.calls, [])
        other.release()
        while True:  # more waiting events may already be queued
            event = self.events.get(timeout=5)
            if event["event"] != "waiting":
                break
        self.assertEqual((event["event"], event["id"]), ("resumed", "a"))
        self.next("loading", "a")
        self.next("loaded", "a")
        self.next("started", "a")
        while self.events.get(timeout=5)["event"] != "done":
            pass

    def test_cancel_works_while_waiting_and_nothing_is_loaded(self):
        other = self.lock()
        other.try_acquire()
        self.start(self.lock(poll=0.02, notify_every=30))
        self.generate("a")
        self.next("waiting", "a")
        self.send("cancel", "c", target="a")
        self.next("cancelled", "a")
        self.assertEqual(self.backend.calls, [])
        self.assertTrue(self.events.empty())
        # The worker is free for the next job, and still does not hold the lock.
        other.release()
        self.generate("b")
        self.next("loading", "b")

    def test_the_lock_is_held_while_a_model_is_loaded_and_let_go_on_unload(self):
        other = self.lock()
        self.start(self.lock(poll=0.02))
        self.generate("a")
        for name in ("loading", "loaded", "started"):
            self.next(name, "a")
        while self.events.get(timeout=5)["event"] != "done":
            pass
        self.assertFalse(other.try_acquire())  # the model stays loaded after the job, so does the lock
        self.send("unload", "u")
        self.next("unloaded", "u")
        self.assertTrue(other.try_acquire())

    def test_a_job_that_loaded_nothing_does_not_keep_the_lock(self):
        other = self.lock()
        self.backend.load_error = RuntimeError("boom")
        self.start(self.lock(poll=0.02))
        self.generate("a")
        self.next("loading", "a")
        self.assertEqual(self.next("error", "a")["type"], "internal")
        self.assertTrue(other.try_acquire())

    def test_a_worker_under_when_quiet_does_not_wait_for_its_own_parent(self):
        parent = self.lock()
        parent.try_acquire()
        inherited = ModelLock(self.path, environ={ENV_HELD: str(os.getpid())}, poll=0.02)
        self.start(inherited)
        self.generate("a")
        self.next("loading", "a")
        while self.events.get(timeout=5)["event"] != "done":
            pass
        self.send("unload", "u")
        self.next("unloaded", "u")
        self.assertFalse(self.lock().try_acquire())  # not the worker's to let go

    def test_exit_lets_go(self):
        other = self.lock()
        self.start(self.lock(poll=0.02))
        self.generate("a")
        while self.events.get(timeout=5)["event"] != "done":
            pass
        self.assertFalse(other.try_acquire())
        self.stop()
        self.assertTrue(other.try_acquire())

    def test_a_worker_without_a_lock_works_as_before(self):
        self.start(None)
        self.generate("a")
        while self.events.get(timeout=5)["event"] != "done":
            pass


class WaiterMarkerTest(LockCase):
    def test_a_waiter_keeps_a_marker_while_it_waits_and_removes_it_after(self):
        holder = self.lock()
        holder.try_acquire()
        waiter = self.lock()
        seen = []
        fake = FakeTime(on_sleep=lambda n: holder.release() if n == 3 else None)
        waiter.sleep, waiter.clock = fake.sleep, fake.clock
        self.assertTrue(waiter.acquire(on_wait=lambda seconds: seen.append(Path(waiter.wanted_path).read_text())))
        self.assertEqual(seen, [f"{os.getpid()}\n"])
        self.assertFalse(os.path.exists(waiter.wanted_path))
        holder2 = self.lock()
        self.assertFalse(holder2.try_acquire())

    def test_a_cancelled_waiter_removes_its_marker(self):
        holder = self.lock()
        holder.try_acquire()
        fake = FakeTime()
        waiter = self.lock(clock=fake.clock, sleep=fake.sleep)
        self.assertFalse(waiter.acquire(cancelled=lambda: fake.sleeps >= 2))
        self.assertFalse(os.path.exists(waiter.wanted_path))

    def test_waiter_present_counts_only_a_fresh_marker_of_another_live_process(self):
        holder = self.lock()
        marker = Path(holder.wanted_path)
        self.assertFalse(holder.waiter_present())
        marker.write_text(f"{os.getppid()}\n")
        self.assertTrue(holder.waiter_present())
        marker.write_text(f"{os.getpid()}\n")  # my own marker is not someone else
        self.assertFalse(holder.waiter_present())
        old = time.time() - 60
        marker.write_text(f"{os.getppid()}\n")
        os.utime(marker, (old, old))  # nobody has touched it for a minute
        self.assertFalse(holder.waiter_present())
        self.assertFalse(marker.exists())
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        marker.write_text(f"{gone.pid}\n")
        self.assertFalse(holder.waiter_present())
        self.assertFalse(marker.exists())
        marker.write_text("garbage")
        self.assertFalse(holder.waiter_present())


class Harness:
    """A worker with a fake backend, its events and a thread."""

    def __init__(self, case, lock, output):
        self.backend, self.events, self.output = FakeBackend(), Queue(), output
        self.worker = Worker(self.backend, self.events.put, now=lambda: CREATED, model_lock=lock, yield_interval=0.05)
        self.thread = Thread(target=self.worker.run, daemon=True)
        self.thread.start()
        case.addCleanup(self.stop)

    def stop(self):
        self.send("shutdown", "stop")
        self.thread.join(5)

    def send(self, cmd, req_id, **fields):
        return self.worker.receive(json.dumps(dict(cmd=cmd, id=req_id, **fields)))

    def generate(self, req_id, **fields):
        request = dict(model="anima", quality=False, prompt="p", width=16, height=16, count=1, seed=1, steps=None,
                       output_dir=str(self.output))
        return self.send("generate", req_id, **{**request, **fields})

    def until(self, name, req_id=None, timeout=5):
        """Events up to and including the first `name` (for `req_id` when given); returns the names seen."""
        seen, deadline = [], time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                event = self.events.get(timeout=0.1)
            except Exception:
                continue
            seen.append(event["event"])
            if event["event"] == name and (req_id is None or event.get("id") == req_id):
                return seen, event
        raise AssertionError(f"no {name}: {seen}")

    def quiet(self, seconds):
        """The events that come in `seconds`."""
        time.sleep(seconds)
        out = []
        while not self.events.empty():
            out.append(self.events.get())
        return out


class YieldTest(LockCase):
    def setUp(self):
        super().setUp()
        self.output = self.directory / "out"

    def worker(self, **options):
        return Harness(self, self.lock(poll=0.02, notify_every=30, **options), self.output)

    def stranger(self):
        """A lock of another "process" (pid 1 is alive), for what waits from outside the workers."""
        return self.lock(poll=0.02, pid=1)

    def wait_for_lock(self, lock):
        done = Thread(target=lambda: lock.acquire(), daemon=True)
        done.start()
        return done

    def test_an_idle_holder_unloads_and_lets_a_waiter_in(self):
        a = self.worker()
        a.generate("a")
        a.until("done", "a")
        other = self.stranger()
        self.assertFalse(other.try_acquire())
        waiter = self.wait_for_lock(other)
        seen, event = a.until("unloaded")
        self.assertEqual(event, {"event": "unloaded", "reason": "yielded"})
        waiter.join(5)
        self.assertTrue(other.owned)
        self.assertEqual(a.backend.calls[-1], ("unload", "anima-turbo-q8"))
        self.assertIsNone(a.backend.resident)
        self.assertFalse(a.worker.model_lock.owned)

    def test_a_running_job_is_never_interrupted_and_the_lock_goes_after_it(self):
        a = self.worker()
        gate = a.backend.gates["p", 1] = Event()
        a.generate("a", steps=2)
        a.until("started", "a")
        other = self.stranger()
        waiter = self.wait_for_lock(other)
        self.assertNotIn("unloaded", [e["event"] for e in a.quiet(0.4)])
        self.assertFalse(other.owned)
        gate.set()
        seen, _ = a.until("unloaded")
        self.assertIn("done", seen)
        self.assertLess(seen.index("done"), seen.index("unloaded"))
        waiter.join(5)
        self.assertTrue(other.owned)

    def test_a_queued_job_runs_before_the_holder_yields(self):
        a = self.worker()
        gate = a.backend.gates["p", 1] = Event()
        a.generate("a", steps=2)
        a.until("started", "a")
        a.generate("b", prompt="q", seed=2)
        a.until("queued", "b")
        other = self.stranger()
        waiter = self.wait_for_lock(other)
        time.sleep(0.3)
        gate.set()
        seen, _ = a.until("unloaded")
        self.assertEqual([n for n in seen if n == "done"], ["done", "done"])
        waiter.join(5)

    def test_an_inherited_lock_is_never_yielded(self):
        held = self.lock()
        held.try_acquire()
        inherited = ModelLock(self.path, environ={ENV_HELD: str(os.getpid())}, poll=0.02)
        a = Harness(self, inherited, self.output)
        a.generate("a")
        a.until("done", "a")
        Path(inherited.wanted_path).write_text(f"{os.getppid()}\n")
        self.assertEqual([e for e in a.quiet(0.4) if e["event"] == "unloaded"], [])
        self.assertIsNotNone(a.backend.resident)

    def test_a_stale_marker_is_ignored_and_cleaned(self):
        a = self.worker()
        a.generate("a")
        a.until("done", "a")
        gone = subprocess.Popen([sys.executable, "-c", "pass"])
        gone.wait()
        marker = Path(a.worker.model_lock.wanted_path)
        marker.write_text(f"{gone.pid}\n")
        self.assertEqual([e for e in a.quiet(0.4) if e["event"] == "unloaded"], [])
        self.assertFalse(marker.exists())
        self.assertTrue(a.worker.model_lock.owned)

    def test_two_idle_workers_do_not_ping_pong(self):
        a, b = self.worker(), self.worker(pid=os.getppid())
        a.generate("a")
        a.until("done", "a")
        b.generate("b")
        b.until("waiting", "b")  # a holds the lock, idle
        a.until("unloaded")
        b.until("done", "b")
        # Both are idle now. a yielded and has no job, so it does not ask for the lock back.
        self.assertEqual([e for e in a.quiet(0.5) + b.quiet(0.1) if e["event"] in ("unloaded", "waiting")], [])
        self.assertTrue(b.worker.model_lock.owned)
        self.assertFalse(a.worker.model_lock.owned)
        self.assertFalse(os.path.exists(a.worker.model_lock.wanted_path))
        # A later job of a takes its turn: b, idle, yields.
        a.generate("a2", seed=5)
        a.until("waiting", "a2")
        b.until("unloaded")
        a.until("done", "a2")


class HandshakeTest(unittest.TestCase):
    def test_every_capability_is_a_command_the_parser_knows(self):
        for command in COMMANDS:
            try:
                parse_request(dict(cmd=command, id="x"))
            except BadRequest as error:
                self.assertNotEqual(str(error), "Unknown command.", command)
        with self.assertRaises(BadRequest) as unknown:
            parse_request(dict(cmd="matte", id="x"))
        self.assertEqual(str(unknown.exception), "Unknown command.")

    def test_ready_carries_version_capabilities_and_backend(self):
        import io

        from worker import serve

        output = io.StringIO()
        serve(['{"cmd":"shutdown","id":"stop"}'], output, FakeBackend())
        ready = json.loads(output.getvalue().splitlines()[0])
        self.assertIs(type(ready["protocol_version"]), int)
        self.assertEqual(ready["protocol_version"], 1)
        self.assertEqual(ready["capabilities"], [*COMMANDS, *FEATURES])
        self.assertEqual(ready["backend"], "mlx")


if __name__ == "__main__":
    unittest.main()
