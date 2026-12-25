"""What the engine asks of Windows itself: there is no `resource`, `fcntl` or harmless `os.kill` there."""

from __future__ import annotations

import ctypes
import functools
from ctypes import wintypes

SYNCHRONIZE = 0x00100000
WAIT_TIMEOUT = 0x102
ERROR_ACCESS_DENIED = 5
EXTENDED_LIMITS = 9  # JobObjectExtendedLimitInformation
KILL_ON_JOB_CLOSE = 0x2000


class ProcessMemory(ctypes.Structure):  # PROCESS_MEMORY_COUNTERS
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                *((name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                    "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage"))]


class SystemMemory(ctypes.Structure):  # MEMORYSTATUSEX
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                *((name, ctypes.c_uint64) for name in (
                    "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile", "ullTotalVirtual",
                    "ullAvailVirtual", "ullAvailExtendedVirtual"))]


class JobLimits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, its parts written out
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", ctypes.c_uint32), ("SchedulingClass", ctypes.c_uint32),
                ("IoInfo", ctypes.c_uint64 * 6),
                *((name, ctypes.c_size_t) for name in (
                    "ProcessMemoryLimit", "JobMemoryLimit", "PeakProcessMemoryUsed", "PeakJobMemoryUsed"))]


@functools.lru_cache(maxsize=1)
def _kernel32():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    for name, result, *arguments in (
            ("GetCurrentProcess", wintypes.HANDLE),
            ("OpenProcess", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.DWORD),
            ("WaitForSingleObject", wintypes.DWORD, wintypes.HANDLE, wintypes.DWORD),
            ("CloseHandle", wintypes.BOOL, wintypes.HANDLE),
            ("K32GetProcessMemoryInfo", wintypes.BOOL, wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD),
            ("GlobalMemoryStatusEx", wintypes.BOOL, ctypes.POINTER(SystemMemory)),
            ("CreateJobObjectW", wintypes.HANDLE, ctypes.c_void_p, wintypes.LPCWSTR),
            ("SetInformationJobObject", wintypes.BOOL, wintypes.HANDLE, ctypes.c_int, ctypes.POINTER(JobLimits),
             wintypes.DWORD),
            ("AssignProcessToJobObject", wintypes.BOOL, wintypes.HANDLE, wintypes.HANDLE)):
        function = getattr(kernel32, name)
        function.restype, function.argtypes = result, arguments
    return kernel32


def process_memory():
    """(now, at most) bytes of this process in the computer's memory; None when Windows does not say."""
    kernel32, counters = _kernel32(), ProcessMemory()
    counters.cb = ctypes.sizeof(counters)
    if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)


def system_memory():
    """(all, free) bytes of the computer's memory; None when Windows does not say."""
    status = SystemMemory()
    status.dwLength = ctypes.sizeof(status)
    if not _kernel32().GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def alive(pid) -> bool:
    kernel32 = _kernel32()
    process = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not process:
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED  # alive, owned by someone else
    try:
        return kernel32.WaitForSingleObject(process, 0) == WAIT_TIMEOUT  # an ended process no longer lets one wait
    finally:
        kernel32.CloseHandle(process)


@functools.lru_cache(maxsize=1)  # the job lives as long as its handle, and its handle as long as this process
def take_children_along():
    """Puts this process in a job that Windows ends with it. The job, or None when Windows refuses."""
    kernel32, limits = _kernel32(), JobLimits(LimitFlags=KILL_ON_JOB_CLOSE)
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None
    if (kernel32.SetInformationJobObject(job, EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel32.AssignProcessToJobObject(job, kernel32.GetCurrentProcess())):
        return job
    kernel32.CloseHandle(job)
    return None
