from __future__ import annotations

import sqlite3
import threading
import re
import time
from typing import Dict, List, Optional, Tuple
from config import SESSION_HISTORY_PAIRS

# =========================
# Session history (RAM, mirrored to SQLite) - per user
# =========================
_session_history: Dict[str, List[Tuple[str, str]]] = {}
# Summary jobs may run long after a private turn. Keep their source history
# separate so a later public turn cannot persist private conversation text.
_session_persistable_history: Dict[str, List[Tuple[str, str]]] = {}
_session_history_lock = threading.RLock()

_SESSION_TURNS_SQL = """
CREATE TABLE IF NOT EXISTS session_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_session_turns_user ON session_turns(user_id, id);
"""
_RESUME_MAX_LINES = SESSION_HISTORY_PAIRS * 2
_KEEP_ROWS_PER_USER = max(200, _RESUME_MAX_LINES)

_persist_lock = threading.Lock()
_persist_conn: Optional[sqlite3.Connection] = None
_persist_path_override: Optional[str] = None
_persist_configured = False
_loaded_users: set = set()


def _user_key(user_id: str) -> str:
    key = (user_id or "").strip()
    return key or "default"


def set_persistence_path(path: Optional[str]) -> None:
    """Point history persistence at ``path``; ``None`` turns it off."""
    global _persist_conn, _persist_path_override, _persist_configured
    with _persist_lock:
        if _persist_conn is not None:
            _persist_conn.close()
        _persist_conn = None
        _persist_path_override = path
        _persist_configured = True
    with _session_history_lock:
        _loaded_users.clear()


def _get_persist_conn() -> Optional[sqlite3.Connection]:
    """Open the history DB on first use. Caller must hold ``_persist_lock``."""
    global _persist_conn
    if _persist_conn is not None:
        return _persist_conn
    if _persist_configured:
        path = _persist_path_override
    else:
        from config import MEMORY_SQLITE_PATH, SESSION_PERSIST
        path = MEMORY_SQLITE_PATH if SESSION_PERSIST else None
    if not path:
        return None
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript(_SESSION_TURNS_SQL)
    conn.commit()
    _persist_conn = conn
    return conn


def _ensure_loaded(key: str) -> None:
    """Restore a user's recent turns from disk the first time they're seen.

    Caller must hold ``_session_history_lock``.
    """
    if key in _loaded_users:
        return
    _loaded_users.add(key)
    try:
        from config import SESSION_RESUME_HOURS
        cutoff = time.time() - SESSION_RESUME_HOURS * 3600.0
        with _persist_lock:
            conn = _get_persist_conn()
            if conn is None:
                return
            rows = conn.execute(
                "SELECT role, text FROM session_turns WHERE user_id=? AND ts>=? ORDER BY id DESC LIMIT ?",
                (key, cutoff, _RESUME_MAX_LINES),
            ).fetchall()
    except Exception as e:
        print(f"[SESSION] history restore failed: {e}")
        return
    if rows:
        restored = [(str(role), str(text)) for role, text in reversed(rows)]
        if key not in _session_history:
            _session_persistable_history[key] = []
        _session_history[key] = restored + _session_history.get(key, [])
        _session_persistable_history[key] = restored + _session_persistable_history.get(key, [])


def _persist_turn(key: str, user_text: str, assistant_text: str) -> None:
    now = time.time()
    try:
        with _persist_lock:
            conn = _get_persist_conn()
            if conn is None:
                return
            conn.executemany(
                "INSERT INTO session_turns (user_id, role, text, ts) VALUES (?, ?, ?, ?)",
                [(key, "USER", user_text, now), (key, "ASSISTANT", assistant_text, now)],
            )
            conn.execute(
                "DELETE FROM session_turns WHERE user_id=? AND id NOT IN "
                "(SELECT id FROM session_turns WHERE user_id=? ORDER BY id DESC LIMIT ?)",
                (key, key, _KEEP_ROWS_PER_USER),
            )
            conn.commit()
    except Exception as e:
        print(f"[SESSION] history persist failed: {e}")


def add_turn_to_history(
    user_id: str,
    user_text: str,
    assistant_text: str,
    *,
    max_pairs: Optional[int] = None,
    persist: bool = True,
) -> None:
    key = _user_key(user_id)
    user_text = (user_text or "").strip()
    assistant_text = (assistant_text or "").strip()
    with _session_history_lock:
        _ensure_loaded(key)
        history = _session_history.setdefault(key, [])
        history.append(("USER", user_text))
        history.append(("ASSISTANT", assistant_text))

        max_lines = (SESSION_HISTORY_PAIRS if max_pairs is None else max_pairs) * 2
        if max_lines > 0 and len(history) > max_lines:
            _dropped_pairs[key] = _dropped_pairs.get(key, 0) + (len(history) - max_lines) // 2
            del history[:-max_lines]
        if persist:
            safe_history = _session_persistable_history.setdefault(key, [])
            safe_history.extend((("USER", user_text), ("ASSISTANT", assistant_text)))
            if max_lines > 0 and len(safe_history) > max_lines:
                del safe_history[:-max_lines]
    if persist:
        _persist_turn(key, user_text, assistant_text)


def get_recent_turns(user_id: str, max_pairs: int = 8) -> List[Tuple[str, str]]:
    """Return recent (user_text, assistant_text) pairs, most recent last.

    Used by the anti-repetition guard in ``process_text_turn`` to detect
    "same question asked again" and steer the model away from re-serving
    its previous answer verbatim.
    """
    key = _user_key(user_id)
    pairs: List[Tuple[str, str]] = []
    with _session_history_lock:
        _ensure_loaded(key)
        history = _session_history.get(key, [])
        pending_user: str = ""
        for role, txt in history:
            if role == "USER":
                pending_user = txt
            elif role == "ASSISTANT" and pending_user:
                pairs.append((pending_user, txt))
                pending_user = ""
    return pairs[-max_pairs:] if max_pairs > 0 else pairs


# Pairs trimmed off the front of each user's history so far: the position of the oldest
# stored pair in the whole conversation.
_dropped_pairs: Dict[str, int] = {}


def get_prompt_turns(user_id: str, max_pairs: int, *, step: Optional[int] = None) -> List[Tuple[str, str]]:
    """The recent turns to put in the model's prompt, at most ``max_pairs``.

    Unlike ``get_recent_turns`` the first turn shown only moves forward every
    ``step`` turns (a quarter of the window by default). A window that slides by
    one each turn changes the start of the prompt each turn, so the model server
    cannot reuse what it has already read and re-reads the entire history before
    every reply; moving in steps keeps the prompt's beginning identical for most
    turns of a long conversation.
    """
    pairs = get_recent_turns(user_id, max_pairs=0)
    if max_pairs <= 0:
        return pairs
    step = max(1, max_pairs // 4) if step is None else max(1, step)
    with _session_history_lock:
        dropped = _dropped_pairs.get(_user_key(user_id), 0)
    total = dropped + len(pairs)
    overflow = max(0, total - max_pairs)
    start = -(-overflow // step) * step                 # rounded up to a whole step
    return pairs[max(0, start - dropped):]


def render_history_block(user_id: str, max_lines: int = 48, *, include_private: bool = True) -> str:
    """Render live context, or only persistable turns for background summaries."""
    key = _user_key(user_id)
    with _session_history_lock:
        _ensure_loaded(key)
        histories = _session_history if include_private else _session_persistable_history
        history = histories.get(key, [])
        if not history:
            return ""
        recent = history[-max_lines:] if max_lines > 0 else list(history)
    lines = ["RECENT CONVERSATION (authoritative, most recent last):"]
    for role, txt in recent:
        if txt:
            lines.append(f"{role}: {txt}")
    return "\n".join(lines)


def clear_session_ram_history(user_id: str, keep_last_lines: int = 0) -> None:
    key = _user_key(user_id)
    with _session_history_lock:
        for histories in (_session_history, _session_persistable_history):
            history = histories.get(key, [])
            histories[key] = history[-keep_last_lines:] if keep_last_lines > 0 else []
        _dropped_pairs.pop(key, None)


# =========================
# Session summary (RAM)
# =========================
from config import SESSION_SUMMARY_MAX_CHARS

_session_summary_lock = threading.RLock()
_session_summary_update_locks: Dict[str, threading.Lock] = {}
_session_summary: Dict[str, str] = {}


def _get_summary_update_lock(user_id: str) -> threading.Lock:
    key = _user_key(user_id)
    with _session_summary_lock:
        lock = _session_summary_update_locks.get(key)
        if lock is None:
            lock = threading.Lock()
            _session_summary_update_locks[key] = lock
        return lock


def render_summary_block(user_id: str) -> str:
    key = _user_key(user_id)
    with _session_summary_lock:
        s = (_session_summary.get(key) or "").strip()
    if not s:
        return ""
    return "SESSION SUMMARY (rolling, authoritative):\n" + s


def _clip(s: str, n: int) -> str:
    s = s.strip()
    return s if len(s) <= n else s[:n].strip()


def _strip_role_artifacts(s: str, *, user_label: str, assistant_label: str) -> str:
    out = []
    for line in (s or "").splitlines():
        stripped = line.strip()
        if re.search(r"none of the previous topics.*need updating", stripped, re.IGNORECASE):
            continue
        m = re.match(r"^(USER|ASSISTANT)\b[:\s\-]*", stripped, re.IGNORECASE)
        if m:
            role = m.group(1).lower()
            rest = stripped[m.end():].strip()
            label = user_label if role == "user" else assistant_label
            if rest:
                out.append(f"{label} {rest}".strip())
            else:
                out.append(f"{label}:")
            continue
        out.append(line)
    cleaned = "\n".join(out).strip()
    if cleaned:
        cleaned = cleaned.replace("’", "'")
        cleaned = re.sub(r"\bUSER\b[:\s\-]*", f"{user_label} ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bASSISTANT\b[:\s\-]*", f"{assistant_label} ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(rf"\bthe\s+{re.escape(assistant_label)}\b", assistant_label, cleaned, flags=re.IGNORECASE)
        if user_label and user_label.lower() != user_label:
            cleaned = re.sub(rf"\b{re.escape(user_label.lower())}\b", user_label, cleaned)
        cleaned = re.sub(r"\s+'s\b", "'s", cleaned)
        cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
        # Collapse horizontal spacing without destroying the bullet structure.
        cleaned = "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in cleaned.splitlines())
    return cleaned.strip()


SESSION_SUMMARY_PROMPT = """You are a session summarizer for a voice assistant.
Maintain a compact rolling summary of the session so far. Be as brief as possible.

Rules:
- Output 3-5 concise bullet points, each starting with "- ".
- Capture user goals, decisions, configurations, TODOs, and any resolved outcomes.
- IMPORTANT: Include specific topics discussed (e.g., "Kalman filters", "STT switching").
- Do NOT include verbatim transcripts except for critical exact values.
- If referencing roles, use "{user_label}" for the user and "{assistant_label}" for the assistant.
- Use the assistant name exactly as "{assistant_label}" (do NOT say "the {assistant_label}").
- Do NOT include meta statements like "none of the previous topics need updating."
- Avoid quoting user messages; summarize instead.
- Keep each bullet under ~18 words.
- End with a complete sentence and punctuation.
- Output ONLY the updated summary text (no JSON, no extra commentary).
"""


def update_session_summary(
    *,
    decider_call,
    previous_summary: str,
    user_text: str,
    assistant_text: str,
    recent_history: str = "",
    user_label: str = "You",
    assistant_label: str = "Rin",
) -> str:
    convo = (
        "PREVIOUS SUMMARY:\n"
        f"{previous_summary.strip()}\n\n"
        "RECENT CONVERSATION (authoritative, most recent last):\n"
        f"{recent_history.strip()}\n\n"
        "NEW TURN:\n"
        f"USER: {user_text}\n"
        f"ASSISTANT: {assistant_text}\n"
    )
    prompt = SESSION_SUMMARY_PROMPT.format(
        user_label=user_label,
        assistant_label=assistant_label,
    )
    new_sum = (decider_call(convo, prompt) or "").strip()
    if not new_sum:
        return previous_summary
    cleaned = _strip_role_artifacts(
        new_sum,
        user_label=user_label,
        assistant_label=assistant_label,
    )
    def _is_dirty_summary(text: str) -> bool:
        if re.search(r"\b(USER|ASSISTANT)\b", text, re.IGNORECASE):
            return True
        if text and text[-1] not in ".!?":
            return True
        if text.count('"') % 2 == 1:
            return True
        return False
    if _is_dirty_summary(cleaned):
        try:
            rewritten = (decider_call(convo, prompt) or "").strip()
            if rewritten:
                cleaned = _strip_role_artifacts(
                    rewritten,
                    user_label=user_label,
                    assistant_label=assistant_label,
                )
        except Exception:
            pass
    # Enforce bullet format
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines and not all(ln.startswith("- ") for ln in lines):
        # Convert sentences to bullets
        sentences = re.split(r"(?<=[.!?])\s+", " ".join(lines))
        lines = [f"- {s.strip()}" for s in sentences if s.strip()]
    cleaned = "\n".join(lines).strip()
    def _needs_brevity(text: str) -> bool:
        bullets = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("- ")]
        if len(bullets) > 5:
            return True
        for b in bullets:
            word_count = len(b[2:].split())
            if word_count > 18:
                return True
        return False
    needs_rewrite = bool(
        re.search(r"\b(USER|ASSISTANT)\b", cleaned, re.IGNORECASE)
        or (cleaned and cleaned[-1] not in ".!?")
        or (cleaned.count('"') % 2 == 1)
        or _needs_brevity(cleaned)
    )
    if needs_rewrite:
        rewrite_prompt = (
            "You are a session summarizer.\n"
            "Rewrite the summary below into concise, complete bullet points.\n"
            f"Use '{user_label}' for the user and '{assistant_label}' for the assistant.\n"
            "Do not include role labels like USER/ASSISTANT. End with punctuation.\n"
            "Keep 3-5 bullets, each under ~18 words.\n"
            "Output only the revised summary.\n\n"
            "SUMMARY:\n"
            f"{cleaned}"
        )
        try:
            rewritten = (decider_call("", rewrite_prompt) or "").strip()
            if rewritten:
                cleaned = _strip_role_artifacts(
                    rewritten,
                    user_label=user_label,
                    assistant_label=assistant_label,
                )
        except Exception:
            pass
    return _clip(cleaned, SESSION_SUMMARY_MAX_CHARS)


def get_session_summary(user_id: str) -> str:
    key = _user_key(user_id)
    with _session_summary_lock:
        return _session_summary.get(key, "")


def set_session_summary(user_id: str, value: str) -> None:
    key = _user_key(user_id)
    with _session_summary_lock:
        _session_summary[key] = value or ""


def try_acquire_summary_update_lock(user_id: str) -> bool:
    return _get_summary_update_lock(user_id).acquire(blocking=False)


def release_summary_update_lock(user_id: str) -> None:
    try:
        _get_summary_update_lock(user_id).release()
    except Exception:
        pass
