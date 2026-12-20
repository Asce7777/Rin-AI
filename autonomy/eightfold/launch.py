"""Start the application worker when there is work, from anywhere in Rin.

The Control Center, a Discord command and a voice/chat tool all queue jobs the
same way and then call ``ensure_worker``. At most one worker runs; it exits by
itself when the queue is empty.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import time
import sys

from autonomy.eightfold.facts import apply_dir


def _lock_path(root) -> Path:
    return apply_dir(root) / "worker.lock"


@contextmanager
def worker_lock(root):
    """Hold the single-worker lock. Yields False when another worker already has it."""
    stream = _lock_path(root).open("a+b")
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
    """True while a worker process holds the lock (the OS releases it if the process dies)."""
    with worker_lock(root) as free:
        return not free


def _stop_path(root) -> Path:
    return apply_dir(root) / "stop"


def request_stop(root) -> None:
    """Ask the running worker to stop after the application it is on."""
    _stop_path(root).touch()


def stop_requested(root, *, clear: bool = False) -> bool:
    path = _stop_path(root)
    if not path.exists():
        return False
    if clear:
        path.unlink(missing_ok=True)
    return True


def worker_command(root) -> list[str]:
    python = Path(sys.executable)
    # A windowless interpreter keeps the worker out of the taskbar.
    console = python.with_name("python.exe")
    return [str(console if console.is_file() else python), "-u", "-m", "autonomy.eightfold", "worker"]


def ensure_worker(root) -> bool:
    """Start a background worker unless one is already running. Returns True if started."""
    root = Path(root).resolve()
    if worker_running(root):
        return False
    logs = root / ".rin" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    with (logs / "apply-worker.out").open("ab") as output:
        subprocess.Popen(worker_command(root), cwd=str(root), stdin=subprocess.DEVNULL, stdout=output,
                         stderr=subprocess.STDOUT, creationflags=flags, close_fds=True,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return True


# ---- stopping everything ------------------------------------------------------------------

def record_pid(root, name: str) -> None:
    """Remember which process is the worker / the auto-apply check, so it can be stopped."""
    try:
        (apply_dir(root) / f"{name}.pid").write_text(str(os.getpid()), encoding="ascii")
    except OSError:
        pass


def _stop_process(root, name: str) -> bool:
    """End one of Rin's own background processes and everything it started (its browser).
    Only a process that really is one of Rin's (``python -m autonomy.eightfold ...``) is touched."""
    path = apply_dir(root) / f"{name}.pid"
    try:
        pid = int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return False
    stopped = False
    try:
        import psutil
        process = psutil.Process(pid)
        command = " ".join(process.cmdline())
        if "autonomy.eightfold" in command:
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
    except ImportError:
        if os.name == "nt":      # without psutil: Windows can end a process tree by itself
            stopped = subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True,
                                     creationflags=subprocess.CREATE_NO_WINDOW).returncode == 0
    except Exception:  # noqa: BLE001 - already gone, or not ours
        pass
    path.unlink(missing_ok=True)
    return stopped


def stop_checks(root) -> bool:
    """End a running auto-apply check. Nothing external is in flight during one."""
    return _stop_process(root, "scout")


def stop_now(root) -> dict:
    """Stop Rin's application work immediately: the worker, its browser window and any
    auto-apply check. A job that was mid-form goes back in the queue; one that was on
    the Submit step is marked for you to check on the employer's site."""
    from autonomy.eightfold.store import ApplyStore
    result = {"worker": _stop_process(root, "worker"), "checks": _stop_process(root, "scout")}
    for _ in range(20):                      # the lock is released when the process is gone
        if not worker_running(root):
            break
        time.sleep(0.25)
    result["recovered"] = ApplyStore(root).recover_interrupted()
    stop_requested(root, clear=True)
    return result
