"""What Rin said without being asked, so she knows what a reply to it is about.

Reminders, alerts, the morning briefing, nudges and idle remarks are spoken outside
a turn, so they never enter the conversation history. Without this, "fine, it got
approved" - said in answer to her own "how did that go?" - reaches the model with
nothing before it. The last few such lines are kept for a short while and shown to
the model with the next turns.
"""
from __future__ import annotations

from collections import deque
import threading
import time

KEEP_SECONDS = 600.0
_lines: deque[tuple[float, str]] = deque(maxlen=4)
_lock = threading.Lock()


def note(text: str) -> None:
    """Record a line Rin has just said (or shown) unprompted."""
    text = " ".join(str(text or "").split())
    if text:
        with _lock:
            _lines.append((time.time(), text[:400]))


def recent(now: float | None = None) -> list[tuple[float, str]]:
    """[(seconds ago, line)] for lines still fresh enough to be what the user is answering."""
    now = time.time() if now is None else now
    with _lock:
        return [(max(0.0, now - at), text) for at, text in _lines if now - at <= KEEP_SECONDS]


def clear() -> None:
    with _lock:
        _lines.clear()


def context_lines() -> list[str]:
    """Lines for the model's runtime context; empty when she has said nothing unprompted lately."""
    items = recent()
    if not items:
        return []
    lines = ["- You said these unprompted (not in the conversation history; the user may be answering one):"]
    for ago, text in items:
        when = "just now" if ago < 45 else f"{round(ago / 60) or 1} min ago"
        lines.append(f'    ({when}) "{text}"')
    return lines
