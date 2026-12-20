"""SQLite-backed job queue with one explicitly owned worker per project."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
import uuid

from .config import load_recipes, validate_recipe, writable_roots
from .process import RecipeProcess


OUTPUT_BYTES = 32768
TERMINAL_STATES = {"succeeded", "failed", "cancelled", "timed_out", "interrupted"}
CONTROL_POLL_SECONDS = 0.25
OUTPUT_UPDATE_SECONDS = 0.5


class JobService:
    def __init__(self, root: Path, *, additional_writable_roots=()):
        self.root = Path(root).resolve()
        self._forbidden_roots = writable_roots(self.root, additional_writable_roots)
        self.directory = self.root / ".rin"
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.directory.resolve() != self.root / ".rin":
            raise ValueError("Automation storage must stay in the project .rin directory")
        self.database = self.directory / "jobs.sqlite3"
        if self.database.resolve() != self.directory / "jobs.sqlite3":
            raise ValueError("Automation database must stay in .rin")
        self._stop = threading.Event()
        self._worker_lock = None
        self._run_lock = threading.Lock()
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, recipe TEXT NOT NULL,
                specification TEXT NOT NULL, request_key TEXT, state TEXT NOT NULL,
                created_at REAL NOT NULL, started_at REAL, finished_at REAL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                exit_code INTEGER, output TEXT NOT NULL DEFAULT '', error TEXT,
                UNIQUE(owner, request_key))""")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_owner_created ON jobs(owner, created_at DESC)")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_state_created ON jobs(state, created_at)")

    @contextmanager
    def _connect(self, *, autocommit=False):
        db = sqlite3.connect(self.database, timeout=10, isolation_level=None if autocommit else "")
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _owner(owner):
        if not isinstance(owner, str) or not owner.strip() or len(owner) > 256:
            raise ValueError("A nonempty owner identity is required")
        return owner

    @staticmethod
    def _public(row):
        if row is None:
            raise ValueError("Job not found for this owner")
        result = dict(row)
        result.pop("specification", None)
        result.pop("request_key", None)
        result["cancel_requested"] = bool(result["cancel_requested"])
        return result

    def recipes(self):
        return [{"name": name, "description": recipe["description"],
                 "timeout_seconds": recipe["timeout_seconds"]}
                for name, recipe in load_recipes(self.directory / "automation.json",
                                                forbidden_roots=self._forbidden_roots).items()]

    def submit(self, recipe, owner, request_key=None):
        owner = self._owner(owner)
        if request_key is not None and (not isinstance(request_key, str) or not 1 <= len(request_key) <= 256):
            raise ValueError("request_key must contain 1-256 characters")
        recipes = load_recipes(self.directory / "automation.json", forbidden_roots=self._forbidden_roots)
        if not isinstance(recipe, str) or recipe not in recipes:
            raise ValueError("Unknown configured recipe; list available recipes first")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if request_key is not None:
                previous = db.execute("SELECT * FROM jobs WHERE owner=? AND request_key=?", (owner, request_key)).fetchone()
                if previous:
                    if previous["recipe"] != recipe:
                        raise ValueError("request_key was already used for a different recipe")
                    return self._public(previous)
            count = db.execute("SELECT count(*) FROM jobs WHERE state IN ('queued','running')").fetchone()[0]
            if count >= 100:
                raise ValueError("The queue is full (100 unfinished jobs)")
            job_id = uuid.uuid4().hex
            db.execute("INSERT INTO jobs(id,owner,recipe,specification,request_key,state,created_at) VALUES(?,?,?,?,?,'queued',?)",
                       (job_id, owner, recipe, json.dumps(recipes[recipe]), request_key, time.time()))
            return self._public(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def list_jobs(self, owner, limit=10):
        owner = self._owner(owner)
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        with self._connect() as db:
            return [self._public(row) for row in db.execute(
                "SELECT * FROM jobs WHERE owner=? ORDER BY created_at DESC LIMIT ?", (owner, limit))]

    def get(self, job_id, owner):
        owner = self._owner(owner)
        with self._connect() as db:
            return self._public(db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone())

    def cancel(self, job_id, owner):
        owner = self._owner(owner)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
            self._public(row)
            if row["state"] == "queued":
                db.execute("UPDATE jobs SET state='cancelled',cancel_requested=1,finished_at=? WHERE id=?", (time.time(), job_id))
            elif row["state"] == "running":
                db.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (job_id,))
            return self._public(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    @contextmanager
    def worker(self):
        """Acquire exclusive process lock, then recover abandoned running jobs."""
        if self._worker_lock is not None:
            raise RuntimeError("This service already owns a worker")
        path = self.directory / "worker.lock"
        if path.resolve() != self.directory / "worker.lock":
            raise ValueError("Worker lock must stay in .rin")
        stream = path.open("a+b")
        try:
            stream.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Another automation worker is already running") from error
            if not stream.read(1):
                stream.write(b"0")
                stream.flush()
            self._worker_lock = stream
            self._stop.clear()
            try:
                with self._connect() as db:
                    db.execute("UPDATE jobs SET state='interrupted',finished_at=?,error=? WHERE state='running'",
                               (time.time(), "Worker stopped before recording completion; not automatically retried."))
                yield self
            finally:
                self._stop.set()
                # Do not release ownership while an execution thread is still active.
                with self._run_lock:
                    self._worker_lock = None
        finally:
            stream.close()

    def stop(self):
        self._stop.set()

    def run_once(self):
        if self._worker_lock is None:
            raise RuntimeError("run_once requires the service.worker() context")
        if not self._run_lock.acquire(blocking=False):
            raise RuntimeError("This worker is already executing a job")
        try:
            if self._stop.is_set() or self._worker_lock is None:
                return False
            with self._connect() as db:
                # An idle worker should not contend for the database's write lock.
                if db.execute("SELECT 1 FROM jobs WHERE state='queued' LIMIT 1").fetchone() is None:
                    return False
                db.execute("BEGIN IMMEDIATE")
                row = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY created_at LIMIT 1").fetchone()
                if row is None:
                    return False
                job = dict(row)
                db.execute("UPDATE jobs SET state='running',started_at=? WHERE id=?", (time.time(), job["id"]))
            self._execute(job)
            return True
        finally:
            self._run_lock.release()

    def _execute(self, job):
        process = None
        reader = None
        output = bytearray()
        output_lock = threading.Lock()
        truncated = False
        output_version = 0

        def read_output():
            nonlocal truncated, output_version
            stream = process.process.stdout
            try:
                while True:
                    chunk = stream.read1(4096)
                    if not chunk:
                        break
                    with output_lock:
                        output.extend(chunk)
                        if len(output) > OUTPUT_BYTES:
                            del output[:-OUTPUT_BYTES]
                            truncated = True
                        output_version += 1
            finally:
                stream.close()

        def output_text():
            with output_lock:
                return ("[Earlier output truncated]\n" if truncated else "") + output.decode("utf-8", errors="replace")

        def changed_output(previous_version):
            with output_lock:
                if output_version == previous_version:
                    return previous_version, None
                return output_version, (("[Earlier output truncated]\n" if truncated else "")
                                        + output.decode("utf-8", errors="replace"))

        state, error, code = "failed", None, None
        try:
            recipe = validate_recipe(json.loads(job["specification"]), forbidden_roots=self._forbidden_roots)
            # Keep one connection, but never a transaction, across process waits.
            # Other clients must be able to cancel and inspect this running job.
            with self._connect(autocommit=True) as db:
                cancelled = db.execute("SELECT cancel_requested FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
                if cancelled:
                    state = "cancelled"
                    return
                if self._stop.is_set():
                    state = "interrupted"
                    return
                process = RecipeProcess(recipe)
                reader = threading.Thread(target=read_output, name="rin-task-output", daemon=True)
                reader.start()
                now = time.monotonic()
                deadline = now + recipe["timeout_seconds"]
                next_control = now
                next_output = now + OUTPUT_UPDATE_SECONDS
                saved_version = 0
                while True:
                    # A cancellation arriving after exit cannot undo completion.
                    code = process.process.poll()
                    if code is not None:
                        state = "succeeded" if code == 0 else "failed"
                        break
                    if self._stop.is_set():
                        state, error = "interrupted", "Worker stopped; job was not automatically retried."
                        break
                    now = time.monotonic()
                    if now >= deadline:
                        state, error = "timed_out", "Configured execution time limit exceeded."
                        break
                    if now >= next_control:
                        cancelled = db.execute("SELECT cancel_requested FROM jobs WHERE id=?", (job["id"],)).fetchone()[0]
                        if cancelled:
                            state = "cancelled"
                            break
                        next_control = now + CONTROL_POLL_SECONDS
                    if now >= next_output:
                        saved_version, changed = changed_output(saved_version)
                        if changed is not None:
                            db.execute("UPDATE jobs SET output=? WHERE id=?", (changed, job["id"]))
                        next_output = now + OUTPUT_UPDATE_SECONDS
                    self._stop.wait(max(0, min(0.1, deadline - now, next_control - now, next_output - now)))
        except Exception as exc:
            # These are local configuration/OS diagnostics, not model or network text.
            error = f"{type(exc).__name__}: {exc}"[:1000]
        except BaseException:
            state, error = "interrupted", "Worker execution interrupted; job was not automatically retried."
            self.stop()
            raise
        finally:
            cleanup_error = None
            try:
                if process:
                    process.close()
                    if code is None:
                        code = process.process.poll()
            except Exception as exc:
                cleanup_error = exc
            if reader:
                reader.join(timeout=5)
                if reader.is_alive() and cleanup_error is None:
                    cleanup_error = RuntimeError("Task output stream remained open after process cleanup")
            if cleanup_error is not None:
                # Record uncertainty, and do not start another process tree while
                # cleanup of this one could not be confirmed.
                self.stop()
                state = "interrupted"
                error = f"Process cleanup could not be confirmed; worker stopped: {type(cleanup_error).__name__}: {cleanup_error}"[:1000]
            with self._connect() as db:
                db.execute("UPDATE jobs SET state=?,finished_at=?,exit_code=?,output=?,error=? WHERE id=?",
                           (state, time.time(), code, output_text(), error, job["id"]))
            if cleanup_error is not None:
                raise RuntimeError("Task cleanup could not be confirmed; worker stopped.") from cleanup_error
