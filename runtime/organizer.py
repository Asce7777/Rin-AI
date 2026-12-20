"""Explicitly saved personal notes and tasks, separate from inferred memories."""
from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Optional


class OrganizerStore:
    def __init__(self, db_path: str) -> None:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS saved_items (
                    id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                    kind TEXT NOT NULL CHECK(kind IN ('note','task')),
                    title TEXT NOT NULL, body TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    created_ts REAL NOT NULL, updated_ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_saved_items_owner
                ON saved_items(user_id, kind, updated_ts);
            """)

    @staticmethod
    def _scope(user_id: str, kind: str) -> None:
        if not user_id or not user_id.strip():
            raise ValueError("A known user is required for personal notes and tasks.")
        if kind not in {"note", "task"}:
            raise ValueError("Item kind must be note or task.")

    def save(self, *, user_id: str, kind: str, title: str, text: Optional[str] = None, item_id: str = "") -> dict:
        self._scope(user_id, kind)
        # Saved text may be code or a deliberately formatted note. Only titles
        # are normalized; keep the body exactly as the user supplied it.
        title = title.strip()
        if not title or len(title) > 200 or len(text or "") > 8000:
            raise ValueError("Use a title of 1-200 characters and text of at most 8000 characters.")
        now = time.time()
        with self._lock, self._conn:
            if item_id:
                changed = self._conn.execute(
                    "UPDATE saved_items SET title=?, body=COALESCE(?, body), updated_ts=? WHERE id=? AND user_id=? AND kind=?",
                    (title, text, now, item_id, user_id, kind),
                ).rowcount
                if not changed:
                    raise ValueError("Saved item not found for this user.")
            else:
                item_id = f"{kind}_{uuid.uuid4().hex}"
                self._conn.execute(
                    "INSERT INTO saved_items (id,user_id,kind,title,body,created_ts,updated_ts) VALUES (?,?,?,?,?,?,?)",
                    (item_id, user_id, kind, title, text or "", now, now),
                )
            return self.get(user_id=user_id, kind=kind, item_id=item_id)

    def get(self, *, user_id: str, kind: str, item_id: str) -> dict:
        self._scope(user_id, kind)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM saved_items WHERE id=? AND user_id=? AND kind=?", (item_id, user_id, kind),
            ).fetchone()
        if row is None:
            raise ValueError("Saved item not found for this user.")
        return dict(row)

    def find(self, *, user_id: str, kind: str, query: str = "", status: str = "all", limit: int = 10, offset: int = 0) -> list[dict]:
        self._scope(user_id, kind)
        if status not in {"all", "open", "completed"}:
            raise ValueError("Status must be open, completed, or all.")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
            raise ValueError("Limit must be an integer between 1 and 50.")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("Offset must be a nonnegative integer.")
        sql = "SELECT * FROM saved_items WHERE user_id=? AND kind=?"
        args = [user_id, kind]
        if query.strip():
            sql += " AND (instr(lower(title), lower(?))>0 OR instr(lower(body), lower(?))>0)"
            args.extend([query.strip(), query.strip()])
        if status != "all":
            sql += " AND status=?"
            args.append(status)
        sql += " ORDER BY updated_ts DESC, id ASC LIMIT ? OFFSET ?"
        args.extend([limit + 1, offset])
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(row) for row in rows]

    def set_task_status(self, *, user_id: str, item_id: str, status: str) -> dict:
        self._scope(user_id, "task")
        if status not in {"open", "completed"}:
            raise ValueError("Task status must be open or completed.")
        with self._lock, self._conn:
            changed = self._conn.execute(
                "UPDATE saved_items SET status=?, updated_ts=? WHERE id=? AND user_id=? AND kind='task'",
                (status, time.time(), item_id, user_id),
            ).rowcount
            if not changed:
                raise ValueError("Saved item not found for this user.")
            return self.get(user_id=user_id, kind="task", item_id=item_id)

    def delete(self, *, user_id: str, kind: str, item_id: str) -> None:
        self._scope(user_id, kind)
        with self._lock, self._conn:
            changed = self._conn.execute(
                "DELETE FROM saved_items WHERE id=? AND user_id=? AND kind=?", (item_id, user_id, kind),
            ).rowcount
            if not changed:
                raise ValueError("Saved item not found for this user.")

    def close(self) -> None:
        with self._lock:
            self._conn.close()


_store: Optional[OrganizerStore] = None
_store_lock = threading.Lock()


def get_organizer_store() -> OrganizerStore:
    global _store
    with _store_lock:
        if _store is None:
            from config import MEMORY_SQLITE_PATH
            _store = OrganizerStore(str(MEMORY_SQLITE_PATH))
        return _store
