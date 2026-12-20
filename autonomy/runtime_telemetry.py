"""Small, credential-free heartbeat for an explicitly owned phone runtime.

The extra lease distinguishes a current instrumented runtime from old launchers
and abandoned JSON. These observations are health evidence, never authorization.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
import time
import uuid


HEARTBEAT_SECONDS = 5.0
MAX_HEARTBEAT_AGE = 20.0
ACTIVITIES = {"starting", "idle", "workflow", "stopping"}
CONNECTIONS = {"connecting", "connected", "disconnected", "unverified", "stopped"}


def _iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def _directory(root):
    project = Path(root).resolve()
    directory = project / ".rin"
    if directory.resolve() != directory:
        raise ValueError("Runtime status storage must stay in .rin")
    return directory


class RuntimeTelemetry:
    """Keep one lease and publish bounded, atomic status every few seconds."""

    def __init__(self, root, *, clock=time.time):
        self.directory = _directory(root)
        self.clock = clock
        self.session = uuid.uuid4().hex
        self.stream = None
        self._mutex = threading.Lock()
        self._state = {"current_activity": "starting", "activity_since": clock()}

    def __enter__(self):
        self.directory.mkdir(exist_ok=True)
        path = self.directory / "phone-runtime.lock"
        if path.resolve() != path:
            raise ValueError("Runtime status lock must stay in .rin")
        self.stream = path.open("a+b")
        try:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            # Bind the JSON to this exact lease, including during fast restarts.
            self.stream.seek(1)
            self.stream.truncate()
            self.stream.write(self.session.encode("ascii"))
            self.stream.flush()
            return self
        except BaseException:
            self.stream.close()
            self.stream = None
            raise

    def __exit__(self, *_args):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def activity(self, activity):
        if activity not in ACTIVITIES:
            raise ValueError("Unknown runtime activity")
        with self._mutex:
            if self._state["current_activity"] != activity:
                self._state.update(current_activity=activity, activity_since=self.clock())

    def publish(self, connection):
        if self.stream is None or connection not in CONNECTIONS:
            return
        with self._mutex:
            state = dict(self._state)
        payload = {"version": 1, "session": self.session, "pid": os.getpid(),
                   "updated_at": self.clock(), "discord_connection": connection, **state}
        target = self.directory / "phone-runtime.json"
        temporary = self.directory / ("phone-runtime-" + self.session + ".tmp")
        if target.resolve() != target or temporary.resolve() != temporary:
            raise ValueError("Runtime status must stay in .rin")
        try:
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(payload, stream, separators=(",", ":"))
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


def read_telemetry(root, *, clock=time.time):
    """Read only live, fresh telemetry; a stale file never proves connectivity."""
    from .runtime_status import _probe_lock
    try:
        directory = _directory(root)
        lease = directory / "phone-runtime.lock"
        target = directory / "phone-runtime.json"
        if lease.resolve() != lease or target.resolve() != target:
            return {}
        with lease.open("r+b") as stream:
            if _probe_lock(stream) != "held":
                return {}
            stream.seek(1)
            session = stream.read(64).decode("ascii")
            if target.stat().st_size > 4096:
                return {}
            payload = json.loads(target.read_text(encoding="utf-8"))
            # Check the lease again after reading, so exit during the read is unknown.
            if _probe_lock(stream) != "held":
                return {}
        if not isinstance(payload, dict) or payload.get("version") != 1 or payload.get("session") != session:
            return {}
        updated = payload.get("updated_at")
        if type(updated) not in (int, float) or not 0 <= clock() - updated <= MAX_HEARTBEAT_AGE:
            return {}
        connection = payload.get("discord_connection")
        activity = payload.get("current_activity")
        if connection not in CONNECTIONS or activity not in ACTIVITIES or type(payload.get("pid")) is not int:
            return {}
        result = {"phone_process_running": True, "phone_pid": payload["pid"],
                  "discord_connection": connection, "heartbeat_at": _iso(updated),
                  "heartbeat_age_seconds": round(clock() - updated, 1), "current_activity": activity}
        since = payload.get("activity_since")
        result["activity_since"] = _iso(since) if type(since) in (int, float) else None
        return result
    except (OSError, ValueError, TypeError, OverflowError):
        return {}
