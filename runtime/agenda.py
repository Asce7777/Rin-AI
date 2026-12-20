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

import math
import random
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reminders (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    due_ts REAL NOT NULL,
    created_ts REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    surface TEXT NOT NULL DEFAULT 'local',
    claim_token TEXT NOT NULL DEFAULT '',
    claim_until REAL NOT NULL DEFAULT 0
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
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            with self._conn:
                self._conn.execute("BEGIN IMMEDIATE")
                columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(reminders)")}
                for name, declaration in (
                    ("surface", "TEXT NOT NULL DEFAULT 'local'"),
                    ("claim_token", "TEXT NOT NULL DEFAULT ''"),
                    ("claim_until", "REAL NOT NULL DEFAULT 0"),
                ):
                    if name not in columns:
                        self._conn.execute(f"ALTER TABLE reminders ADD COLUMN {name} {declaration}")
                self._conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_reminders_delivery "
                    "ON reminders(user_id, surface, status, due_ts)"
                )

    # -- reminders ----------------------------------------------------------

    def add_reminder(self, *, user_id: str, text: str, due_ts: float,
                     surface: str = "local") -> Dict[str, Any]:
        text = text.strip()
        due_ts = float(due_ts)
        user_id, surface = user_id.strip(), surface.strip()
        if not user_id or not surface or not text or not math.isfinite(due_ts):
            raise ValueError("reminders require a user, surface, text, and finite due timestamp")
        rid = f"rem_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO reminders (id, user_id, text, due_ts, created_ts, status, surface) "
                "VALUES (?, ?, ?, ?, ?, 'pending', ?)",
                (rid, user_id, text, due_ts, now, surface),
            )
            self._conn.commit()
        return {"id": rid, "text": text, "due_ts": due_ts, "surface": surface}

    def list_pending(self, *, user_id: Optional[str] = None,
                     surface: Optional[str] = None) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM reminders WHERE status IN ('pending', 'claimed')"
        args = []
        if user_id is not None:
            sql += " AND user_id=?"
            args.append(user_id)
        if surface is not None:
            sql += " AND surface=?"
            args.append(surface)
        sql += " ORDER BY due_ts ASC"
        with self._lock:
            rows = self._conn.execute(sql, args).fetchall()
        return [dict(r) for r in rows]

    def cancel(self, *, reminder_id: str = "", match_text: str = "",
               user_id: Optional[str] = None, surface: Optional[str] = None) -> int:
        """Cancel by exact id, or by substring match on the reminder text."""
        reminder_id = reminder_id.strip()
        match_text = match_text.strip()
        if not reminder_id and not match_text:
            return 0
        sql = ("UPDATE reminders SET status='cancelled', claim_token='', claim_until=0 "
               "WHERE status IN ('pending', 'claimed')")
        args = []
        if user_id is not None:
            sql += " AND user_id=?"
            args.append(user_id)
        if surface is not None:
            sql += " AND surface=?"
            args.append(surface)
        if reminder_id:
            sql += " AND id=?"
            args.append(reminder_id)
        else:
            # This is a literal substring, not a SQL LIKE pattern: a request
            # containing '%' or '_' must not cancel unrelated reminders.
            sql += " AND instr(lower(text), lower(?)) > 0"
            args.append(match_text)
        with self._lock:
            cur = self._conn.execute(sql, args)
            self._conn.commit()
            return cur.rowcount or 0

    def claim_due(self, *, user_id: str, surface: str = "local",
                  now: Optional[float] = None, lease_seconds: float = 120.0,
                  limit: int = 1) -> List[Dict[str, Any]]:
        """Lease due reminders to one delivery worker for this user and surface.

        Expired leases are reclaimed after a crash. Delivery is at least once:
        acknowledge only after output succeeds, and release failed deliveries.
        """
        if not user_id or not surface or limit <= 0:
            return []
        t = now if now is not None else time.time()
        if not math.isfinite(t) or not math.isfinite(lease_seconds) or lease_seconds <= 0:
            raise ValueError("claim time and lease must be finite, with a positive lease")
        claimed = []
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            rows = self._conn.execute(
                "SELECT * FROM reminders WHERE user_id=? AND surface=? AND due_ts<=? "
                "AND (status='pending' OR (status='claimed' AND claim_until<=?)) "
                "ORDER BY due_ts ASC, created_ts ASC LIMIT ?",
                (user_id, surface, t, t, int(limit)),
            ).fetchall()
            for row in rows:
                token = uuid.uuid4().hex
                self._conn.execute(
                    "UPDATE reminders SET status='claimed', claim_token=?, claim_until=? WHERE id=?",
                    (token, t + lease_seconds, row["id"]),
                )
                claimed.append({**dict(row), "status": "claimed", "claim_token": token,
                                "claim_until": t + lease_seconds})
        return claimed

    def acknowledge(self, reminder_id: str, claim_token: str) -> bool:
        """Mark a successfully delivered reminder complete if we still own it."""
        return self._finish_claim(reminder_id, claim_token, status="announced")

    def release(self, reminder_id: str, claim_token: str) -> bool:
        """Release a failed delivery for retry; stale workers cannot change it."""
        return self._finish_claim(reminder_id, claim_token, status="pending")

    def _finish_claim(self, reminder_id: str, claim_token: str, *, status: str) -> bool:
        if not claim_token:
            return False
        with self._lock, self._conn:
            result = self._conn.execute(
                "UPDATE reminders SET status=?, claim_token='', claim_until=0 "
                "WHERE id=? AND status='claimed' AND claim_token=?",
                (status, reminder_id, claim_token),
            )
            return result.rowcount == 1

    def next_due_ts(self, *, user_id: str, surface: str = "local") -> Optional[float]:
        """Earliest due time or expired-lease recovery time for a delivery scope."""
        with self._lock:
            row = self._conn.execute(
                "SELECT MIN(CASE WHEN status='claimed' THEN MAX(due_ts, claim_until) ELSE due_ts END) "
                "FROM reminders WHERE user_id=? AND surface=? AND status IN ('pending', 'claimed')",
                (user_id, surface),
            ).fetchone()
        return float(row[0]) if row and row[0] is not None else None

    def list_delivery_targets(self, *, surface_prefix: str,
                              now: Optional[float] = None) -> List[tuple[str, str]]:
        """Discover due delivery destinations without taking their leases."""
        if not surface_prefix:
            return []
        t = time.time() if now is None else now
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT user_id, surface FROM reminders WHERE instr(surface, ?)=1 "
                "AND due_ts<=? AND (status='pending' OR (status='claimed' AND claim_until<=?)) "
                "ORDER BY user_id, surface",
                (surface_prefix, t, t),
            ).fetchall()
        return [(str(row["user_id"]), str(row["surface"])) for row in rows]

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


def compute_due_ts(*, in_minutes: Optional[float] = None,
                   in_seconds: Optional[float] = None, at: str = "") -> float:
    """Compute an absolute due timestamp from tool args.

    Supply one of relative minutes/seconds, local HH:MM (next occurrence),
    or an ISO datetime (local unless it includes a UTC offset).
    """
    at = (at or "").strip()
    if sum((in_minutes is not None, in_seconds is not None, bool(at))) != 1:
        raise ValueError("provide exactly one of in_minutes, in_seconds, or at")
    now_ts = time.time()
    if in_minutes is not None or in_seconds is not None:
        value = in_minutes if in_minutes is not None else in_seconds
        seconds = float(value) * (60.0 if in_minutes is not None else 1.0)
        if isinstance(value, bool) or not math.isfinite(seconds) or not 0 < seconds <= 86400 * 30:
            raise ValueError("reminder delay must be positive and no more than 30 days")
        return now_ts + seconds

    match = _HHMM_RE.match(at)
    if match:
        hh, mm = int(match.group(1)), int(match.group(2))
        if hh > 23 or mm > 59:
            raise ValueError("invalid time")
        now = datetime.fromtimestamp(now_ts)
        due = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if due <= now:
            due += timedelta(days=1)
        return due.timestamp()
    if not re.match(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", at):
        raise ValueError("at must be HH:MM or an ISO datetime such as 2026-10-20T14:30")
    try:
        due_ts = datetime.fromisoformat(at.replace("Z", "+00:00")).timestamp()
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError("invalid reminder date or time") from exc
    if due_ts <= now_ts:
        raise ValueError("reminder date and time must be in the future")
    return due_ts


def format_due(due_ts: float) -> str:
    """Human/voice-friendly rendering of a due timestamp."""
    now_ts = time.time()
    delta = due_ts - now_ts
    dt = datetime.fromtimestamp(due_ts)
    now = datetime.fromtimestamp(now_ts)
    if delta <= 0:
        return "overdue"
    if delta < 60:
        seconds = max(1, round(delta))
        return f"in {seconds} second{'s' if seconds != 1 else ''}"
    if delta < 90 * 60:
        minutes = max(1, round(delta / 60.0))
        return f"in {minutes} minute{'s' if minutes != 1 else ''}"
    if dt.date() == now.date():
        return f"at {dt.strftime('%H:%M')}"
    if dt.date() == (now + timedelta(days=1)).date():
        return f"tomorrow at {dt.strftime('%H:%M')}"
    return dt.strftime("%b %d, %Y at %H:%M")


# ---------------------------------------------------------------------------
# Background agenda loop
# ---------------------------------------------------------------------------

CHECK_INTERVAL_SEC = 1.0
PROACTIVE_INTERVAL_SEC = 15.0
ACK_RETRY_SEC = 5.0
# How often Rin may follow up on an old commitment, at most.
COMMITMENT_FOLLOWUP_MIN_GAP_SEC = 4 * 3600.0
# A commitment must be at least this old before she brings it back up.
COMMITMENT_MIN_AGE_SEC = 6 * 3600.0


def agenda_loop(
    *,
    reminder_store: ReminderStore,
    mem_store=None,
    get_user_id_fn: Optional[Callable[[], str]] = None,
    speak_fn: Callable[[str], Optional[bool]],
    is_sleeping_fn: Callable[[], bool],
    is_speaking_fn: Callable[[], bool],
    stop_event: threading.Event,
    screen_offer_fn: Optional[Callable[[], Optional[str]]] = None,
    surface: str = "local",
    check_interval_sec: Optional[float] = None,
    sentinel=None,
) -> None:
    """Background loop for time-driven proactive behavior. Daemon thread.

    Priority order per tick: due reminders (always announced, even while
    "sleeping" — an alarm that respects sleep mode is useless), then the
    sentinel's notices (hardware trouble is voiced even while asleep; job
    news waits until she is awake), then screen help offers, then commitment
    follow-ups (both suppressed while asleep).
    """
    interval = CHECK_INTERVAL_SEC if check_interval_sec is None else float(check_interval_sec)
    if not math.isfinite(interval) or interval < 0:
        raise ValueError("check interval must be finite and nonnegative")
    next_proactive_at = 0.0
    pending_acks: Dict[str, Dict[str, Any]] = {}

    def acknowledge_deliveries() -> None:
        for reminder_id, pending in list(pending_acks.items()):
            if time.monotonic() < pending["retry_at"]:
                continue
            try:
                reminder_store.acknowledge(reminder_id, pending["claim_token"])
            except Exception as error:
                # Audio already played. Retry the database operation, never
                # release this reminder for another spoken announcement.
                pending["retry_at"] = time.monotonic() + ACK_RETRY_SEC
                print(f"[AGENDA] acknowledgment failed: {type(error).__name__}")
            else:
                pending_acks.pop(reminder_id, None)

    while not stop_event.is_set():
        user_id = get_user_id_fn() if get_user_id_fn else ""
        wait_seconds = interval
        try:
            next_due = reminder_store.next_due_ts(user_id=user_id, surface=surface) if user_id else None
            if next_due is not None and next_due > time.time():
                wait_seconds = min(wait_seconds, next_due - time.time())
        except Exception as e:
            print(f"[AGENDA] next reminder check failed: {e}")
        stop_event.wait(max(0.0, wait_seconds))
        if stop_event.is_set():
            break
        acknowledge_deliveries()
        if is_speaking_fn():
            continue  # don't talk over anyone; due items survive to next tick

        try:
            # Re-read identity after waiting: another person may now be using
            # this surface. Never claim all users' reminders for one speaker.
            user_id = get_user_id_fn() if get_user_id_fn else ""
            awaiting_ack = any(p["user_id"] == user_id for p in pending_acks.values())
            due = reminder_store.claim_due(user_id=user_id, surface=surface) if user_id and not awaiting_ack else []
        except Exception as e:
            print(f"[AGENDA] reminder check failed: {e}")
            due = []
        for rem in due:
            try:
                if speak_fn(f"Hey, reminder: {rem['text']}") is False:
                    raise RuntimeError("delivery unavailable")
            except Exception as e:
                print(f"[AGENDA] reminder announce failed: {e}")
                try:
                    reminder_store.release(rem["id"], rem["claim_token"])
                except Exception as retry_error:
                    print(f"[AGENDA] reminder retry failed: {retry_error}")
            else:
                pending_acks[rem["id"]] = {
                    "user_id": user_id, "claim_token": rem["claim_token"], "retry_at": 0.0,
                }
                acknowledge_deliveries()
                print(f"[AGENDA] announced reminder: {rem['text']}")

        if due:
            continue
        proactive_now = time.monotonic()
        if proactive_now < next_proactive_at:
            continue
        next_proactive_at = proactive_now + PROACTIVE_INTERVAL_SEC
        sleeping = is_sleeping_fn()

        # The sentinel's watch: a hot GPU or dying battery is said even while
        # asleep; everything else it noticed waits for her to be awake.
        if sentinel is not None:
            notice = None
            try:
                notice = sentinel.pop_notice(urgent_only=sleeping)
                if notice and speak_fn(notice) is False:
                    sentinel.requeue(notice)
                    notice = None
            except Exception as e:
                print(f"[AGENDA] sentinel notice failed: {e}")
                notice = None
            if notice:
                print(f"[AGENDA] sentinel: {notice}")
                continue  # one proactive line per tick is plenty
        if sleeping:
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
    last_key = f"last_commitment_followup:{user_id}"
    last = float(reminder_store.get_meta(last_key) or 0.0)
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
        and r.get("status", (r.get("meta") or {}).get("status", "confirmed")) == "confirmed"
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
    snippet = value if len(value) <= 120 else value[:117] + "..."
    if speak_fn(f"By the way — earlier you mentioned {snippet}. How'd that go?") is False:
        return
    reminder_store.set_meta(f"commitment_fu_{mem_id}", str(int(now)))
    reminder_store.set_meta(last_key, str(now))
    print(f"[AGENDA] commitment follow-up: {snippet}")
