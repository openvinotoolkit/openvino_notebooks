"""Peak and current RSS of the running process, on Linux, macOS and Windows.

``resource.getrusage`` is POSIX-only, and the exporters here imported it at module level just to say
how much memory a step peaked at - which made every one of them die on `import` under Windows.  The
unit returned by :func:`peak_rss_kib` is the one those call sites already divide: **KiB**, exactly what
``ru_maxrss`` reports on Linux, so no caller had to change what it means.

    Linux    ``ru_maxrss``, already KiB
    macOS    ``ru_maxrss`` in bytes - the one BSD that reports bytes, hence the ``sys.platform`` test
    Windows  ``PROCESS_MEMORY_COUNTERS`` from ``K32GetProcessMemoryInfo``.  Its two peak fields each
             miss half of what RSS counts: ``PeakWorkingSetSize`` is what was resident (an exporter's
             transient tens of GB of private tensors is committed long before it is all resident),
             ``PeakPagefileUsage`` is what was committed (and leaves out the file-mapped pages RSS does
             count).  The larger of the two is the closest Windows gets to peak RSS.
"""

from __future__ import annotations

import ctypes
import os
import sys

try:
    import resource  # POSIX only; Windows reads the same two numbers from the kernel API below
except ImportError:  # pragma: no cover
    resource = None

KIB = 1024.0
_get_memory_info = None  # resolved once: the callable, or False when this OS has no such API


class _MemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_counters():
    """This process's ``PROCESS_MEMORY_COUNTERS`` on Windows, or None where that API is not available."""
    global _get_memory_info
    if _get_memory_info is None:
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # AttributeError: no WinDLL off Windows
            fn = getattr(kernel32, "K32GetProcessMemoryInfo", None) or getattr(kernel32, "GetProcessMemoryInfo", None)
            if fn is not None:
                # The signatures are not optional: left to ctypes' defaults the 64-bit sizes truncate
                # to int and the call reports a silent, plausible-looking zero.
                fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MemoryCounters), ctypes.c_uint32]
                fn.restype = ctypes.c_int
        except (AttributeError, OSError):
            fn = None
        _get_memory_info = fn or False
    if not _get_memory_info:
        return None
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    this_process = ctypes.c_void_p(-1)  # the GetCurrentProcess() pseudo-handle
    return counters if _get_memory_info(this_process, ctypes.byref(counters), counters.cb) else None


def peak_rss_kib() -> float:
    """Peak RSS of this process in KiB (the unit of ``ru_maxrss`` on Linux); 0.0 when unknowable."""
    if resource is not None:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return float(peak) if sys.platform != "darwin" else peak / KIB  # macOS reports bytes
    counters = _windows_counters()
    return max(counters.PeakWorkingSetSize, counters.PeakPagefileUsage) / KIB if counters else 0.0


def rss_now_mb() -> float:
    """Current RSS in MB - the exporter `rss_mb` convention, resident pages * 4096 / 1e6.

    Linux reads resident pages from ``/proc/self/statm`` and multiplies by the page size the kernel
    reports (4 KiB on x86, 16 KiB on arm64 - do not assume); Windows has no procfs, so it takes
    ``WorkingSetSize``, the same set of pages under another name.  macOS offers neither without
    another API, so this returns 0.0 there and only :func:`peak_rss_kib` is meaningful.
    """
    try:
        with open("/proc/self/statm") as fh:
            pages = int(fh.read().split()[1])
        page_size = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        return pages * page_size / 1e6
    except Exception:  # noqa: BLE001  (no procfs, or an unreadable page count)
        pass
    counters = _windows_counters()
    return counters.WorkingSetSize / 1e6 if counters else 0.0
