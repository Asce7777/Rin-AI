"""Launch only owned workers and reap their descendants on app exit/crash."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import subprocess
import sys
import threading

from .settings import ROOT


class WindowsJob:
    """Kernel-owned cleanup for this one worker tree, never a process-name kill."""
    def __init__(self, *, include_descendants=True):
        self.handle = None
        if os.name != "nt":
            return
        from ctypes import wintypes as w
        class BasicLimits(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
            "SetInformationJobObject": ([w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
            "AssignProcessToJobObject": ([w.HANDLE, w.HANDLE], w.BOOL),
            "CloseHandle": ([w.HANDLE], w.BOOL),
        }
        for name, (args, result) in signatures.items():
            method = getattr(kernel, name)
            method.argtypes, method.restype = args, result
        self.kernel = kernel
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        info = ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not include_descendants:
            # User applications opened by assistant tools must outlive Rin.
            # Her avatar instead follows its exact parent-lifetime handle.
            info.BasicLimitInformation.LimitFlags |= 0x1000  # SILENT_BREAKAWAY_OK
        if not kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(info), ctypes.sizeof(info)):
            error = ctypes.WinError(ctypes.get_last_error())
            self.close()
            raise error

    def assign(self, process):
        if self.handle and not self.kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        handle, self.handle = self.handle, None
        if handle:
            self.kernel.CloseHandle(handle)


class ManagedProcess:
    def __init__(self, mode: str, *, env: dict, on_line, root: Path = ROOT, extra_args=(), interactive: bool = False):
        """``interactive`` keeps the worker's input pipe open so ``send`` can pass it lines (typed chat)."""
        self.mode, self.on_line = mode, on_line
        # Programs Rin opens for the user from a voice or chat turn must outlive her. So must a job
        # application queued from Discord: the Discord worker starts the applier as its child, and
        # stopping Discord (or its crash) must never end an application mid-form or mid-Submit.
        # The worker's own automations stay owned by the job it creates for each (autonomy.process).
        self.job = WindowsJob(include_descendants=mode not in {"assistant", "chat", "tasks"})
        self.process = None
        self.reader = None
        self._write_lock = threading.Lock()
        try:
            from runtime.python_process import interpreter_launch
            python, env = interpreter_launch(env)
            self.process = subprocess.Popen(
                [str(python), "-u", "-m", "rin_app.worker", mode, *extra_args], cwd=root, env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=os.name != "nt",
            )
            self.job.assign(self.process)
            # The worker cannot import/start Rin before it belongs to our job.
            self.process.stdin.write(b"START\n")
            self.process.stdin.flush()
            if not interactive:
                self.process.stdin.close()
            self.reader = threading.Thread(target=self._read, name=f"rin-{mode}-log", daemon=True)
            self.reader.start()
        except Exception:
            self.terminate()
            raise

    def send(self, line: str) -> bool:
        """Write one line to an interactive worker. False when it is gone or not interactive."""
        stream = self.process.stdin if self.process else None
        if stream is None or stream.closed or self.process.poll() is not None:
            return False
        try:
            with self._write_lock:
                stream.write(line.replace("\n", " ").encode("utf-8") + b"\n")
                stream.flush()
            return True
        except (OSError, ValueError):
            return False

    def _read(self):
        stream = self.process.stdout
        try:
            # Bounded line reads also split progress streams without newlines.
            while True:
                raw = stream.readline(262144)
                if not raw:
                    return
                self.on_line(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        finally:
            stream.close()

    @property
    def pid(self):
        return self.process.pid if self.process else None

    def poll(self):
        return self.process.poll() if self.process else 1

    def terminate(self):
        self.job.close()  # Windows kills all owned descendants, including Qt GPU helpers.
        if self.process and self.process.poll() is None:
            if os.name != "nt":
                import signal
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                self.process.kill()
        if self.process:
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
            if self.reader is None and self.process.stdout:
                self.process.stdout.close()

    def release(self):
        """Retire a finished worker and any accidental remaining descendants."""
        self.job.close()

