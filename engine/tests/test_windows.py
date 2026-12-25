"""What the engine asks of Windows, with a stand-in for Windows."""

import ctypes
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import model_presence  # noqa: E402
from aigc_engine import memory, model_lock, paths, system, windows  # noqa: E402

GB = 2**30


class Kernel32:
    """Processes 7 (alive), 8 (ended, a handle still open somewhere) and 9 (someone else's)."""

    def __init__(self):
        self.error, self.open, self.assigns = 0, [], 1

    def GetCurrentProcess(self):
        return -1

    def K32GetProcessMemoryInfo(self, process, counters, size):
        assert process == -1 and size == 72
        counters._obj.WorkingSetSize, counters._obj.PeakWorkingSetSize = 3 * GB, 5 * GB
        return 1

    def GlobalMemoryStatusEx(self, status):
        assert status._obj.dwLength == 64
        status._obj.ullTotalPhys, status._obj.ullAvailPhys = 32 * GB, 20 * GB
        return 1

    def OpenProcess(self, access, inherit, pid):
        self.error = {9: windows.ERROR_ACCESS_DENIED}.get(pid, 87)
        if pid not in (7, 8):
            return None
        self.open.append(pid)
        return pid

    def WaitForSingleObject(self, process, milliseconds):
        assert milliseconds == 0
        return windows.WAIT_TIMEOUT if process == 7 else 0

    def CloseHandle(self, process):
        self.open.remove(process)

    def CreateJobObjectW(self, security, name):
        self.open.append("job")
        return "job"

    def SetInformationJobObject(self, job, kind, limits, size):
        assert (kind, size, limits._obj.LimitFlags) == (9, 144, 0x2000)
        return 1

    def AssignProcessToJobObject(self, job, process):
        assert (job, process) == ("job", -1)
        return self.assigns


def as_on_windows(module):
    """The module as Windows would load it."""
    spec = importlib.util.spec_from_file_location(module.__name__, module.__file__)
    made = importlib.util.module_from_spec(spec)
    with patch.object(sys, "platform", "win32"), patch.dict(sys.modules, msvcrt=Msvcrt()):
        spec.loader.exec_module(made)
    return made


class Msvcrt:
    LK_NBLCK, LK_UNLCK = 2, 0

    def __init__(self):
        self.locked = {}

    def locking(self, fd, mode, length):
        assert length == 1 and os.lseek(fd, 0, os.SEEK_CUR) == 0
        file = os.fstat(fd).st_ino
        if mode == self.LK_UNLCK:
            if self.locked.get(file) != fd:
                raise PermissionError(13, "not locked")
            del self.locked[file]
        elif file in self.locked:
            raise PermissionError(13, "Permission denied")
        else:
            self.locked[file] = fd


class WindowsTest(unittest.TestCase):
    def setUp(self):
        self.kernel32 = Kernel32()
        for change in (patch.object(windows, "_kernel32", lambda: self.kernel32),
                       patch.object(ctypes, "get_last_error", lambda: self.kernel32.error, create=True)):
            change.start()
            self.addCleanup(change.stop)
        memory.unified_memory_bytes.cache_clear()
        self.addCleanup(memory.unified_memory_bytes.cache_clear)

    def test_the_memory_of_the_computer_and_of_the_process(self):
        with patch.object(sys, "platform", "win32"):
            self.assertEqual(memory.unified_memory_bytes(), 32 * GB)
            self.assertEqual(memory.process_memory(), dict(rss_bytes=3 * GB, peak_rss_bytes=5 * GB))

    def test_windows_may_not_say(self):
        self.kernel32.K32GetProcessMemoryInfo = self.kernel32.GlobalMemoryStatusEx = Mock(return_value=0)
        with patch.object(sys, "platform", "win32"):
            self.assertIsNone(memory.unified_memory_bytes())
            self.assertEqual(memory.process_memory(), dict(rss_bytes=0, peak_rss_bytes=0))

    def test_which_processes_are_alive(self):
        self.assertEqual([windows.alive(pid) for pid in (7, 8, 9, 10)], [True, False, True, False])
        self.assertEqual(self.kernel32.open, [])

    def test_children_end_with_the_process(self):
        self.addCleanup(windows.take_children_along.cache_clear)
        for assigns, job, left in ((0, None, []), (1, "job", ["job"])):
            windows.take_children_along.cache_clear()
            self.kernel32.assigns = assigns
            self.assertEqual(windows.take_children_along(), job)
            self.assertEqual(self.kernel32.open, left)
        windows.take_children_along()
        self.assertEqual(self.kernel32.open, ["job"], "one job is enough")


class SystemTest(unittest.TestCase):
    """`system.py` and `paths.py` as Windows loads them."""

    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.system = as_on_windows(system)

    def test_the_model_lock(self):
        lives = {4: True, 5: False}
        with patch.object(model_lock, "system", self.system), patch.object(
                model_lock, "alive", self.system.alive), patch.object(windows, "alive", lives.get):
            first, second = (model_lock.ModelLock(str(self.folder / "lock"), environ={}, pid=pid) for pid in (4, 5))
            self.assertTrue(first.try_acquire())
            self.assertFalse(second.try_acquire())
            second._want()
            self.assertFalse(first.waiter_present(), "the waiter is dead")
            first.release()
            self.assertTrue(second.try_acquire())
            first._want()
            self.assertTrue(second.waiter_present())
            second.release()
            self.assertTrue(model_lock.inherited_from({model_lock.ENV_HELD: "4"}))
            for held in ("5", "0", "-4", str(4 + 2**32), "x"):
                self.assertFalse(model_lock.inherited_from({model_lock.ENV_HELD: held}))

    def test_ending_a_command(self):
        self.assertEqual(self.system.APART, dict(creationflags=0x08000000))
        process = Mock(pid=77)
        with patch.object(subprocess, "run") as run, patch.dict(os.environ, SystemRoot="W"):
            self.system.end(process)
            command = run.call_args.args[0]
            self.assertEqual(command, [os.path.join("W", "System32", "taskkill.exe"), "/T", "/F", "/PID", "77"])
            process.kill.assert_not_called()
            run.side_effect = subprocess.TimeoutExpired(command, 10)
            self.system.end(process)
            process.kill.assert_called_once()

    def test_a_download_that_is_stopped_ends_what_hf_started(self):
        child = Mock(pid=77)
        child.poll.return_value = None
        with patch.object(model_presence, "system", self.system), patch.object(self.system, "end") as end:
            model_presence.stop_child(child)
        end.assert_called_once_with(child)
        child.terminate.assert_not_called()

    def test_no_folders_are_swapped(self):
        with patch.object(sys, "platform", "win32"), patch.object(ctypes, "CDLL", side_effect=TypeError):
            self.assertFalse(model_presence.swap_directories(self.folder / "a", self.folder / "b"))

    def test_new_files_only(self):
        with patch.object(os, "O_BINARY", 0, create=True):
            with self.system.Folder(str(self.folder)) as folder:
                with os.fdopen(folder.new_file("a"), "wb") as file:
                    file.write(b"1")
                with self.assertRaises(FileExistsError):
                    folder.new_file("a")
            (self.folder / "link").symlink_to(self.folder)
            for other in ("link", "a", "none"):
                with self.assertRaises(NotADirectoryError), self.system.Folder(str(self.folder / other)):
                    pass

    def test_text_is_utf8(self):
        out = io.BytesIO()
        streams = dict(stdin=None, stdout=io.TextIOWrapper(out, encoding="cp1252", newline="\r\n"), stderr=io.StringIO())
        with patch.multiple(sys, **streams):
            self.system.speak_utf8()
            # A Chinese character ("cat"): output must be UTF-8.
            print("\u732b", flush=True)
        self.assertEqual(out.getvalue(), "\u732b\n".encode())

    def test_the_interpreter_and_the_lock_file(self):
        made = as_on_windows(paths)
        self.assertEqual(Path(made.DEFAULT_MODEL_LOCK), Path(tempfile.gettempdir(), "aigc-model.lock"))
        python = made.engine_python({})
        self.assertEqual(python, made.ENGINE_ROOT / ".venv/Scripts/python.exe")
        there = self.folder / "python.exe"
        there.touch()
        with patch.object(made.subprocess, "call", return_value=3) as call:
            with self.assertRaises(SystemExit) as ended:
                made.use_engine_python(["gen.py", "a cat"], {made.ENV_PYTHON: str(there)})
            self.assertEqual(ended.exception.code, 3)
            call.assert_called_once_with([str(there), "gen.py", "a cat"])
            with patch.object(sys, "executable", str(there)):
                made.use_engine_python(["gen.py"], {made.ENV_PYTHON: str(there)})
            call.assert_called_once()


if __name__ == "__main__":
    unittest.main()
