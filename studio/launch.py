"""The studio's single background worker: start it when there is work, stop it on shutdown.

Same shape as the job applier's worker: at most one runs (an OS file lock), it exits
by itself when nothing is left to do, and everything it was doing is saved, so
stopping it at any moment loses nothing that was paid for or half-posted.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import time

from studio.store import studio_dir


@contextmanager
def worker_lock(root):
    """Hold the single-worker lock. Yields False when another worker already has it."""
    stream = (studio_dir(root) / "worker.lock").open("a+b")
    held = False
    try:
        try:
            stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = True
        except OSError:
            held = False
        yield held
    finally:
        if held:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        stream.close()


def worker_running(root) -> bool:
    with worker_lock(root) as free:
        return not free


def _stop_path(root) -> Path:
    return studio_dir(root) / "stop"


def request_stop(root) -> None:
    _stop_path(root).touch()


def stop_requested(root, *, clear: bool = False) -> bool:
    path = _stop_path(root)
    if not path.exists():
        return False
    if clear:
        path.unlink(missing_ok=True)
    return True


CODE = Path(__file__).resolve().parents[1]         # where the ``studio`` package lives


def command(root, name: str) -> list[str]:
    """``python -m studio <name>`` for this studio's data. Run it with ``cwd=CODE``."""
    python = Path(sys.executable)
    console = python.with_name("python.exe")       # a windowless interpreter keeps the worker out of the taskbar
    return [str(console if console.is_file() else python), "-u", "-m", "studio", name, "--root", str(Path(root).resolve())]


def ensure_worker(root) -> bool:
    """Start the worker unless one is running. Returns True if started."""
    root = Path(root).resolve()
    if worker_running(root):
        return False
    stop_requested(root, clear=True)
    logs = root / ".rin" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    with (logs / "studio-worker.out").open("ab") as output:
        subprocess.Popen(command(root, "worker"), cwd=str(CODE), stdin=subprocess.DEVNULL,
                         stdout=output, stderr=subprocess.STDOUT, creationflags=flags, close_fds=True,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return True


def record_pid(root) -> None:
    try:
        (studio_dir(root) / "worker.pid").write_text(str(os.getpid()), encoding="ascii")
    except OSError:
        pass


def stop_now(root) -> bool:
    """End the worker and anything it started (ffmpeg). Only a process that really is the
    studio worker (``python -m studio worker``) is touched."""
    request_stop(root)
    path = studio_dir(root) / "worker.pid"
    stopped = False
    try:
        pid = int(path.read_text(encoding="ascii").strip())
        import psutil
        process = psutil.Process(pid)
        command = process.cmdline()
        if "studio" in command and "worker" in command:
            family = process.children(recursive=True) + [process]
            for member in family:
                try:
                    member.terminate()
                except psutil.Error:
                    pass
            _, alive = psutil.wait_procs(family, timeout=4)
            for member in alive:
                try:
                    member.kill()
                except psutil.Error:
                    pass
            stopped = True
    except Exception:  # noqa: BLE001 - no worker, already gone, or not ours
        pass
    path.unlink(missing_ok=True)
    for _ in range(20):
        if not worker_running(root):
            break
        time.sleep(0.25)
    stop_requested(root, clear=True)
    return stopped
