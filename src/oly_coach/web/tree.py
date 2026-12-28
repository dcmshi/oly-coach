"""A program together with everything it starts, so that all of it can be ended at once.

An analysis starts programs of its own: the optional passes, and on Windows the interpreter itself, which
in a virtual environment is started by a launcher. Ending them one by one misses a child born while that goes on. It would
run on, and hold the output open that the queue is reading, so that no later clip got its turn.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from collections.abc import Sequence
from typing import Any


class Tree:
    """Started like a `Popen`, in a group of its own: Ctrl+C in the server's window reaches the server and not the program."""

    def __init__(self, command: Sequence[str], **popen: Any) -> None:
        self._lock = threading.Lock()
        self._group: int | None = None
        if sys.platform == "win32":
            self._group = _new_group()
            # Held before its first instruction, so that it cannot start anything before it is in the group.
            held = CREATE_SUSPENDED if self._group else 0
            try:
                self.process = subprocess.Popen(command, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | held, **popen)
            except OSError:
                self.close()
                raise
            if self._group and not _join_and_go(self._group, self.process.pid):
                self.process.kill()
                self.close()
                raise OSError("Windows would not let it run in a group of its own")
        else:
            self.process = subprocess.Popen(command, start_new_session=True, **popen)

    def end(self) -> None:
        """End the program and all it started. Nothing happens if that is over already."""
        if sys.platform == "win32":
            with self._lock:
                if self._group:
                    _kernel32().TerminateJobObject(self._group, 1)
                elif self.process.poll() is None:  # no group to be had: the next best thing, which can miss a child
                    subprocess.run(["taskkill", "/PID", str(self.process.pid), "/T", "/F"], capture_output=True, check=False)
        elif self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def close(self) -> None:
        """Call when the program is over. Whatever it left running on Windows ends with this."""
        if sys.platform == "win32":
            with self._lock:
                if self._group:
                    _kernel32().CloseHandle(self._group)
                    self._group = None


if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    CREATE_SUSPENDED = 0x4
    _KILL_ON_CLOSE = 0x2000  # the group ends with its last handle, so also if the server itself is killed
    _EXTENDED_LIMITS = 9
    _QUOTA_TERMINATE_RESUME = 0x0100 | 0x0001 | 0x0800

    class _Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", wintypes.DWORD), ("least", ctypes.c_size_t),
                    ("most", ctypes.c_size_t), ("processes", wintypes.DWORD), ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD),
                    ("scheduling", wintypes.DWORD)]  # fmt: skip

    class _Extended(ctypes.Structure):
        _fields_ = [("basic", _Basic), ("io", ctypes.c_uint64 * 6), ("process_memory", ctypes.c_size_t), ("job_memory", ctypes.c_size_t),
                    ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]  # fmt: skip

    def _kernel32() -> Any:
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.CreateJobObjectW.restype = k.OpenProcess.restype = wintypes.HANDLE
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        return k

    def _new_group() -> int | None:
        k = _kernel32()
        group = k.CreateJobObjectW(None, None)
        limits = _Extended()
        limits.basic.flags = _KILL_ON_CLOSE
        if group and not k.SetInformationJobObject(group, _EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)):
            k.CloseHandle(group)
            return None
        return group

    def _join_and_go(group: int, pid: int) -> bool:
        k, nt = _kernel32(), ctypes.WinDLL("ntdll")
        nt.NtResumeProcess.argtypes = [wintypes.HANDLE]
        process = k.OpenProcess(_QUOTA_TERMINATE_RESUME, False, pid)
        if not process:
            return False
        try:
            return bool(k.AssignProcessToJobObject(group, process)) and nt.NtResumeProcess(process) >= 0
        finally:
            k.CloseHandle(process)
