"""Observe an existing worker lock without starting a worker or writing files.

A held automation lock establishes an active owner of that lock, not a verified
Discord connection. Saved configuration and stale lock files do not establish
that the phone runtime is running.
"""
from __future__ import annotations

from datetime import datetime, timezone
import errno
import os
from pathlib import Path
import stat
import time


def _probe_lock(stream):
    """Return held/available, immediately releasing a successfully acquired lock."""
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK} or getattr(exc, "winerror", None) == 33:
                return "held"
            raise
        try:
            return "available"
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    import fcntl
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EAGAIN}:
            return "held"
        raise
    try:
        return "available"
    finally:
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def runtime_status(root, *, clock=time.time):
    """Report live worker-lock evidence; unknown is distinct from not running.

    Opens only an existing guarded lock path and never creates, truncates,
    rewrites, or removes it. No process launch, process inventory, credentials,
    saved browser data, or application databases are involved.
    """
    result = {"checked_at": datetime.fromtimestamp(clock(), timezone.utc).isoformat(),
              "worker_running": None, "worker_status": "unknown", "worker_lock_exists": None,
              "worker_evidence": "status_unavailable", "phone_process_running": None,
              "discord_connection": "unverified",
              "note": "Worker lock ownership does not verify the phone process or Discord connection."}
    try:
        project = Path(root).resolve()
        directory = project / ".rin"
        target = directory / "worker.lock"
        if directory.resolve() != directory or target.resolve() != target:
            return {**result, "worker_evidence": "storage_redirected"}
        try:
            metadata = target.stat()
        except FileNotFoundError:
            return {**result, "worker_running": False, "worker_status": "stopped",
                    "worker_lock_exists": False, "worker_evidence": "lock_absent"}
        result["worker_lock_exists"] = True
        if not stat.S_ISREG(metadata.st_mode):
            return {**result, "worker_evidence": "invalid_lock_path"}
        # r+b never creates/truncates. Write access is needed by Windows' lock
        # implementation, but no read or write of lock contents takes place.
        with target.open("r+b") as stream:
            if directory.resolve() != directory or target.resolve() != target:
                return {**result, "worker_evidence": "storage_redirected"}
            state = _probe_lock(stream)
        held = state == "held"
        observed = {**result, "worker_running": held, "worker_status": "running" if held else "stopped",
                    "worker_evidence": "lock_held" if held else "lock_available"}
        if held:
            from .runtime_telemetry import read_telemetry
            telemetry = read_telemetry(root, clock=clock)
            observed.update(telemetry)
            if telemetry:
                observed["note"] = "Worker lock and fresh phone-runtime heartbeat observed; connectivity reflects the last heartbeat."
        return observed
    except (OSError, ValueError, RuntimeError):
        return result
