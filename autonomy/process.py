"""Own only the process tree started for a recipe, including on worker crash."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def child_environment() -> dict[str, str]:
    # Explicit baseline, never inherit API tokens or user Python startup hooks.
    names = {"systemroot", "windir", "comspec", "path", "pathext", "temp", "tmp",
             "userprofile", "homedrive", "homepath", "home", "appdata", "localappdata",
             "programfiles", "programfiles(x86)", "programdata", "number_of_processors",
             "processor_architecture", "lang", "lc_all", "tz"}
    env = {key: value for key, value in os.environ.items() if key.lower() in names}
    env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHON_DOTENV_DISABLED="1")
    return env


class WindowsJob:
    def __init__(self):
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
            _fields_ = [(name, ctypes.c_uint64) for name in
                        ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                         "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", IO),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        for name, args, result in (
            ("CreateJobObjectW", [ctypes.c_void_p, w.LPCWSTR], w.HANDLE),
            ("SetInformationJobObject", [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD], w.BOOL),
            ("AssignProcessToJobObject", [w.HANDLE, w.HANDLE], w.BOOL),
            ("CloseHandle", [w.HANDLE], w.BOOL),
        ):
            method = getattr(self.kernel, name)
            method.argtypes, method.restype = args, result
        self.handle = self.kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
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


class RecipeProcess:
    def __init__(self, recipe):
        self.process = None
        self.job = WindowsJob()
        try:
            # Avoid the Windows virtualenv redirector before ownership is established.
            launcher_python = getattr(sys, "_base_executable", sys.executable)
            self.process = subprocess.Popen(
                [launcher_python, "-I", "-u", str(Path(__file__).with_name("_launcher.py"))],
                cwd=recipe["cwd"], env=child_environment(), stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, shell=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=os.name != "nt",
            )
            self.job.assign(self.process)
            self.process.stdin.write((json.dumps(recipe["argv"], ensure_ascii=False) + "\n").encode("utf-8"))
            self.process.stdin.flush()
            self.process.stdin.close()
        except BaseException:
            self.close()
            if self.process and self.process.stdout:
                self.process.stdout.close()
            raise

    def close(self):
        self.job.close()
        process = self.process
        if process is None:
            return
        if os.name != "nt":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        elif process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
