# runtime/agenda.py
"""Persistent reminders, Rin's inner thoughts, and the background agenda loop.

This is the "Jarvis backbone": a small SQLite-backed store (sharing the main
memory DB file) plus one daemon loop that:

  * announces due reminders ("Reminder: take the pizza out") — even mid-lull,
  * occasionally follows up on stored commitments ("you said you'd..."),
  * voices proactive screen-help offers queued by the screen-awareness thread.

The reminder store is a module-level singleton (`get_reminder_store()`) so
the tool handlers in `tools/assistant_tools.py` can reach it without the
ToolExecutor having to plumb state through every call.
"""
from __future__ import annotations

import random
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    due_ts REAL NOT NULL,
    created_ts REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders(status, due_ts);

CREATE TABLE IF NOT EXISTS rin_thoughts (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    created_ts REAL NOT NULL,
    spoken INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS agenda_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL DEFAULT ''
);
"""


class ReminderStore:
    """Thread-safe SQLite store for reminders + Rin's idle thoughts."""

    def __init__(self, db_path: str) -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    # -- reminders ----------------------------------------------------------

    def add_reminder(self, *, user_id: str, text: str, due_ts: float) -> Dict[str, Any]:
        rid = f"rem_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO reminders (id, user_id, text, due_ts, created_ts, status) "
                "VALUES (?, ?, ?, ?, ?, 'pending')",
                (rid, user_id, text.strip(), float(due_ts), now),
            )
            self._conn.commit()
        return {"id": rid, "text": text.strip(), "due_ts": due_ts}

    def list_pending(self, *, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM reminders WHERE status='pending'"
        args: tuple = ()
        if user_id:
            sql += " AND user_id=?"
            args = (user_id,)
        sql += " ORDER BY due_ts ASC"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def cancel(self, *, reminder_id: str = "", match_text: str = "",
               user_id: Optional[str] = None) -> int:
        """Cancel by exact id, or by substring match on the reminder text."""
        with self._lock:
            if reminder_id:
                cur = self._conn.execute(
                    "UPDATE reminders SET status='cancelled' WHERE id=? AND status='pending'",
                    (reminder_id,),
                )
            elif match_text:
                pat = f"%{match_text.strip()}%"
                if user_id:
                    cur = self._conn.execute(
                        "UPDATE reminders SET status='cancelled' "
                        "WHERE status='pending' AND user_id=? AND text LIKE ?",
                        (user_id, pat),
                    )
                else:
                    cur = self._conn.execute(
                        "UPDATE reminders SET status='cancelled' "
                        "WHERE status='pending' AND text LIKE ?",
                        (pat,),
                    )
            else:
                return 0
            self._conn.commit()
            return cur.rowcount or 0

    def pop_due(self, *, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """Return due pending reminders and mark them announced atomically."""
        t = now if now is not None else time.time()
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM reminders WHERE status='pending' AND due_ts<=? ORDER BY due_ts ASC",
                (t,),
            ).fetchall()
            if rows:
                ids = [r["id"] for r in rows]
                self._conn.execute(
                    f"UPDATE reminders SET status='announced' "
                    f"WHERE id IN ({','.join('?' * len(ids))})",
                    ids,
                )
                self._conn.commit()
        return [dict(r) for r in rows]

    # -- inner thoughts -----------------------------------------------------

    def add_thought(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            self._conn.execute(
                "INSERT INTO rin_thoughts (id, text, created_ts, spoken) VALUES (?, ?, ?, 0)",
                (f"th_{uuid.uuid4().hex[:8]}", text, time.time()),
            )
            # Keep only the most recent few unspoken thoughts; old idle
            # musings shouldn't pile up for weeks.
            self._conn.execute(
                "DELETE FROM rin_thoughts WHERE spoken=0 AND id NOT IN "
                "(SELECT id FROM rin_thoughts WHERE spoken=0 ORDER BY created_ts DESC LIMIT 3)"
            )
            self._conn.commit()

    def pop_unspoken_thought(self, *, max_age_hours: float = 48.0) -> Optional[str]:
        cutoff = time.time() - max_age_hours * 3600.0
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM rin_thoughts WHERE spoken=0 AND created_ts>=? "
                "ORDER BY created_ts DESC LIMIT 1",
                (cutoff,),
            ).fetchone()
            if not row:
                return None
            self._conn.execute("UPDATE rin_thoughts SET spoken=1 WHERE id=?", (row["id"],))
            self._conn.commit()
        return str(row["text"])

    # -- key/value metadata (briefing dates, follow-up bookkeeping) ----------

    def get_meta(self, key: str) -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM agenda_meta WHERE key=?", (key,)
            ).fetchone()
        return str(row["value"]) if row else ""

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO agenda_meta (key, value) VALUES (?, ?)",
                (key, str(value)),
            )
            self._conn.commit()


# ---------------------------------------------------------------------------
# Singleton accessor (used by tool handlers)
# ---------------------------------------------------------------------------

_store: Optional[ReminderStore] = None
_store_lock = threading.Lock()


def get_reminder_store() -> ReminderStore:
    global _store
    with _store_lock:
        if _store is None:
            from config import MEMORY_SQLITE_PATH
            _store = ReminderStore(str(MEMORY_SQLITE_PATH))
        return _store


# ---------------------------------------------------------------------------
# Due-time parsing for the set_reminder tool
# ---------------------------------------------------------------------------

_HHMM_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


def compute_due_ts(*, in_minutes: Optional[float] = None, at: str = "") -> float:
    """Compute an absolute due timestamp from tool args.

    Either ``in_minutes`` (relative) or ``at`` ("HH:MM" 24h local time,
    rolled to tomorrow if already past). Raises ValueError when neither is
    usable so the tool surfaces a clean error to the model.
    """
    if in_minutes is not None:
        m = float(in_minutes)
        if m <= 0 or m > 60 * 24 * 30:
            raise ValueError("in_minutes out of range")
        return time.time() + m * 60.0

    match = _HHMM_RE.match(at or "")
    if not match:
        raise ValueError("provide in_minutes or at='HH:MM'")
    hh, mm = int(match.group(1)), int(match.group(2))
    if hh > 23 or mm > 59:
        raise ValueError("invalid time")
    now = datetime.now()
    due = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if due <= now:
        due += timedelta(days=1)
    return due.timestamp()


def format_due(due_ts: float) -> str:
    """Human/voice-friendly rendering of a due timestamp."""
    delta = due_ts - time.time()
    dt = datetime.fromtimestamp(due_ts)
    if delta < 90 * 60:
        return f"in {max(1, int(round(delta / 60.0)))} minutes"
    if dt.date() == datetime.now().date():
        return f"at {dt.strftime('%H:%M')}"
    return f"tomorrow at {dt.strftime('%H:%M')}" if delta < 48 * 3600 else dt.strftime("%b %d at %H:%M")


# ---------------------------------------------------------------------------
# Background agenda loop
# ---------------------------------------------------------------------------

CHECK_INTERVAL_SEC = 15.0
# How often Rin may follow up on an old commitment, at most.
COMMITMENT_FOLLOWUP_MIN_GAP_SEC = 4 * 3600.0
# A commitment must be at least this old before she brings it back up.
COMMITMENT_MIN_AGE_SEC = 6 * 3600.0


def agenda_loop(
    *,
    reminder_store: ReminderStore,
    mem_store=None,
    get_user_id_fn: Optional[Callable[[], str]] = None,
    speak_fn: Callable[[str], None],
    is_sleeping_fn: Callable[[], bool],
    is_speaking_fn: Callable[[], bool],
    stop_event: threading.Event,
    screen_offer_fn: Optional[Callable[[], Optional[str]]] = None,
) -> None:
    """Background loop for time-driven proactive behavior. Daemon thread.

    Priority order per tick: due reminders (always announced, even while
    "sleeping" — an alarm that respects sleep mode is useless), then screen
    help offers, then commitment follow-ups (both suppressed while asleep).
    """
    while not stop_event.is_set():
        stop_event.wait(CHECK_INTERVAL_SEC)
        if stop_event.is_set():
            break
        if is_speaking_fn():
            continue  # don't talk over anyone; due items survive to next tick

        try:
            due = reminder_store.pop_due()
        except Exception as e:
            print(f"[AGENDA] reminder check failed: {e}")
            due = []
        for rem in due:
            try:
                speak_fn(f"Hey, reminder: {rem['text']}")
                print(f"[AGENDA] announced reminder: {rem['text']}")
            except Exception as e:
                print(f"[AGENDA] reminder announce failed: {e}")

        if is_sleeping_fn():
            continue

        # Proactive screen help (queued by the screen-awareness thread).
        if screen_offer_fn is not None:
            try:
                offer = screen_offer_fn()
            except Exception:
                offer = None
            if offer:
                try:
                    speak_fn(offer)
                    print(f"[AGENDA] screen help offer: {offer}")
                except Exception as e:
                    print(f"[AGENDA] screen offer failed: {e}")
                continue  # one proactive line per tick is plenty

        if mem_store is not None and get_user_id_fn is not None:
            try:
                _maybe_commitment_followup(
                    reminder_store=reminder_store,
                    mem_store=mem_store,
                    user_id=get_user_id_fn(),
                    speak_fn=speak_fn,
                )
            except Exception as e:
                print(f"[AGENDA] commitment follow-up failed: {e}")


def _maybe_commitment_followup(
    *,
    reminder_store: ReminderStore,
    mem_store,
    user_id: str,
    speak_fn: Callable[[str], None],
) -> None:
    """Occasionally resurface an old, never-followed-up commitment memory."""
    if not user_id:
        return
    now = time.time()
    last = float(reminder_store.get_meta("last_commitment_followup") or 0.0)
    if (now - last) < COMMITMENT_FOLLOWUP_MIN_GAP_SEC:
        return
    # Probability gate so follow-ups don't fire like clockwork the second
    # the gap elapses.
    if random.random() > 0.25:
        return

    rows = mem_store.query_recent(user_id, 200)
    candidates = [
        r for r in rows
        if (r.get("mtype") == "commitment")
        and (now - float(r.get("created_at", now))) >= COMMITMENT_MIN_AGE_SEC
        and not reminder_store.get_meta(f"commitment_fu_{r.get('memory_id', r.get('id', ''))}")
    ]
    if not candidates:
        return
    pick = candidates[0]
    value = str(pick.get("value", "")).strip()
    if not value:
        return
    mem_id = str(pick.get("memory_id", pick.get("id", "")))
    reminder_store.set_meta(f"commitment_fu_{mem_id}", str(int(now)))
    reminder_store.set_meta("last_commitment_followup", str(now))
    snippet = value if len(value) <= 120 else value[:117] + "..."
    speak_fn(f"By the way — earlier you mentioned {snippet}. How'd that go?")
    print(f"[AGENDA] commitment follow-up: {snippet}")
