"""Cooperative application shutdown and exact parent-process lifetime watches.

The controller passes a unique RIN_CONTROL_STOP_FILE and its parent PID.
No microphone, GUI, process termination, or thread starts at import time.
"""
from __future__ import annotations

from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager
import os
import json
from pathlib import Path
import queue
import threading


class RuntimeStopping(KeyboardInterrupt):
    """Unwind a runtime turn without treating shutdown as a provider failure."""


class ProcessLifetime:
    """Retain a Windows process handle so PID reuse cannot change the owner."""

    def __init__(self, pid: int, *, inherited_handle=None):
        self.pid = int(pid)
        if self.pid <= 0:
            raise ValueError("Owner PID must be positive")
        self.handle = None
        self.dead = False
        self.api = None
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            self.api = ctypes.WinDLL("kernel32", use_last_error=True)
            self.api.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            self.api.OpenProcess.restype = wintypes.HANDLE
            self.api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            self.api.WaitForSingleObject.restype = wintypes.DWORD
            self.api.CloseHandle.argtypes = [wintypes.HANDLE]
            self.api.CloseHandle.restype = wintypes.BOOL
            self.handle = (int(inherited_handle) if inherited_handle is not None else
                           self.api.OpenProcess(0x00100000, False, self.pid))  # SYNCHRONIZE
            if inherited_handle is not None:
                if not self.handle or self.handle <= 0:
                    raise ValueError("Invalid inherited owner process handle")
                try:
                    os.set_handle_inheritable(self.handle, False)
                    self.exited()  # Validate the transferred handle before accepting ownership.
                except BaseException:
                    self.close()
                    raise
            if not self.handle:
                if ctypes.get_last_error() == 87:
                    self.dead = True
                else:
                    raise OSError("Cannot establish process owner lifetime")
        elif inherited_handle is not None:
            raise ValueError("Inherited Windows process handle on another platform")

    def exited(self) -> bool:
        if self.dead:
            return True
        if self.api is not None:
            result = self.api.WaitForSingleObject(self.handle, 0)
            if result == 0:
                self.dead = True
            elif result != 258:  # WAIT_TIMEOUT
                raise OSError("Cannot query process owner lifetime")
            return self.dead
        # Windows is the supported app platform. Conservative POSIX fallback.
        from runtime.audio_cleanup import _pid_is_alive
        return not _pid_is_alive(self.pid)

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


class OwnerWatch:
    def __init__(self, pid, on_exit, *, interval=0.2, inherited_handle=None):
        self.lifetime = ProcessLifetime(pid, inherited_handle=inherited_handle)
        self.done = threading.Event()
        self.on_exit = on_exit
        self.interval = interval
        self.thread = threading.Thread(target=self._run, name="rin-owner-watch", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def _run(self):
        try:
            while not self.done.wait(self.interval):
                try:
                    exited = self.lifetime.exited()
                except OSError:
                    continue
                if exited:
                    self.on_exit()
                    return
        finally:
            self.lifetime.close()

    def close(self):
        self.done.set()
        if self.thread.ident is not None and self.thread is not threading.current_thread():
            self.thread.join(timeout=1)
        elif self.thread.ident is None:
            self.lifetime.close()


@contextmanager
def inherited_process_owner():
    """Transfer this process's exact lifetime to one Windows child at spawn.

    Using a handle also covers a parent crash before the child initializes.
    Only this handle and the explicit standard streams are inherited.
    """
    if os.name != "nt":
        yield {}, {}
        return
    import subprocess
    lifetime = ProcessLifetime(os.getpid())
    try:
        os.set_handle_inheritable(lifetime.handle, True)
        startup = subprocess.STARTUPINFO()
        startup.lpAttributeList = {"handle_list": [lifetime.handle]}
        yield {"RIN_AVATAR_PARENT_HANDLE": str(lifetime.handle)}, {"startupinfo": startup, "close_fds": True}
    finally:
        lifetime.close()


_active = None


def stop_event():
    return _active.event if _active is not None else None


def check_stop():
    event = stop_event()
    if event is not None and event.is_set():
        raise RuntimeStopping("Rin shutdown requested")


def report_capture_ready():
    if os.environ.get("RIN_CONTROL_STOP_FILE"):
        print("[CONTROL] capture_ready", flush=True)


def report_stt_backend(stt, mode):
    if os.environ.get("RIN_CONTROL_STOP_FILE"):
        data = {"mode": mode, "model": str(getattr(stt, "model_size", getattr(stt, "model", ""))),
                "device": str(getattr(stt, "_active_device", "cloud" if mode != "local" else "unknown"))}
        print("[CONTROL] stt=" + json.dumps(data), flush=True)


def wait_future(future):
    while True:
        check_stop()
        try:
            return future.result(timeout=0.1)
        except FutureTimeout:
            if future.done():
                raise


def read_console(prompt):
    if _active is None:
        return input(prompt)
    result = queue.Queue(maxsize=1)
    def read():
        try:
            result.put((True, input(prompt)))
        except BaseException as exc:
            result.put((False, exc))
    threading.Thread(target=read, name="rin-console-input", daemon=True).start()
    while True:
        check_stop()
        try:
            ok, value = result.get(timeout=0.1)
        except queue.Empty:
            continue
        if not ok:
            raise value
        return value


class RuntimeLifecycle:
    def __init__(self, on_stop):
        raw = os.environ.get("RIN_CONTROL_STOP_FILE", "").strip()
        self.stop_file = Path(raw) if raw else None
        if self.stop_file is not None and not self.stop_file.is_absolute():
            raise ValueError("RIN_CONTROL_STOP_FILE must be an absolute session path")
        self.event = threading.Event()
        self.done = threading.Event()
        self.on_stop = on_stop
        self.lock = threading.Lock()
        self.owner = None
        self.thread = None

    def request_stop(self):
        with self.lock:
            if self.event.is_set():
                return
            self.event.set()
        self.on_stop()

    def __enter__(self):
        global _active
        if _active is not None:
            raise RuntimeError("A Rin runtime is already active in this process")
        _active = self
        try:
            raw_pid = os.environ.get("RIN_CONTROL_PARENT_PID", "").strip()
            if raw_pid:
                self.owner = OwnerWatch(int(raw_pid), self.request_stop).start()
            if self.stop_file is not None:
                if self.stop_file.exists():
                    self.request_stop()
                def watch():
                    while not self.done.wait(0.1):
                        if self.stop_file.exists():
                            self.request_stop()
                            return
                self.thread = threading.Thread(target=watch, name="rin-app-stop", daemon=True)
                self.thread.start()
            return self
        except BaseException:
            _active = None
            if self.owner is not None:
                self.owner.close()
            raise

    def __exit__(self, *_):
        global _active
        try:
            self.request_stop()
        finally:
            self.done.set()
            if self.owner is not None:
                self.owner.close()
            if self.thread is not None:
                self.thread.join(timeout=1)
            _active = None
