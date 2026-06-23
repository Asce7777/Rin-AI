# runtime/briefing.py
"""Daily briefing assembly.

On the first wake of the day Rin greets the user with a compact spoken
briefing: yesterday's episodic summary, today's reminders, pending
commitments, and (if she had one) an idle thought from while the user was
away. All pieces already exist in the memory / agenda stores — this module
just assembles them into one natural paragraph.

Deliberately template-based rather than LLM-generated: the briefing reports
facts (times, reminder texts) and a hallucinated briefing is worse than a
slightly stiff one.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Optional

from runtime.agenda import ReminderStore, format_due


def _greeting(now: datetime) -> str:
    h = now.hour
    if h < 5:
        return "You're up late."
    if h < 12:
        return "Morning!"
    if h < 18:
        return "Hey, afternoon!"
    return "Evening!"


def build_daily_briefing(
    *,
    mem_store,
    reminder_store: ReminderStore,
    user_id: str,
    force: bool = False,
) -> Optional[str]:
    """Return the day's briefing text, or None if already briefed today
    (or there's genuinely nothing to say).

    ``force=True`` skips the once-a-day check — used for explicit requests
    ("Rin, give me my briefing"), which should always deliver.
    """
    now = datetime.now()
    today_key = now.strftime("%Y-%m-%d")
    # Keyed per user so one person's briefing doesn't consume the
    # once-a-day flag for everyone else (group voice channels).
    meta_key = f"last_briefing_date:{user_id}"
    if not force and reminder_store.get_meta(meta_key) == today_key:
        return None

    parts: list[str] = []

    # Yesterday's episodic summary (written by the session-summary thread).
    try:
        ykey = f"daily_{(now - timedelta(days=1)).strftime('%Y-%m-%d')}"
        yobj = mem_store.peek(user_id, "episodic_summary", ykey)
        yval = str(yobj.get("value", "")).strip() if yobj else ""
        if yval:
            first_line = yval.lstrip("-• ").splitlines()[0].strip()
            if first_line:
                parts.append(f"Yesterday we were on: {first_line}")
    except Exception:
        pass

    # Today's reminders (due within the next ~18 hours).
    try:
        horizon = time.time() + 18 * 3600.0
        pending = [
            r for r in reminder_store.list_pending(user_id=user_id)
            if r["due_ts"] <= horizon
        ]
        if len(pending) == 1:
            r = pending[0]
            parts.append(f"You've got one reminder today — {r['text']}, {format_due(r['due_ts'])}")
        elif len(pending) > 1:
            head = ", ".join(r["text"] for r in pending[:3])
            parts.append(f"You've got {len(pending)} reminders today: {head}")
    except Exception:
        pass

    # An idle thought from while the user was away.
    try:
        thought = reminder_store.pop_unspoken_thought()
        if thought:
            parts.append(f"Oh, and while you were away I was thinking — {thought}")
    except Exception:
        pass

    if not parts:
        # Nothing substantive: skip rather than greet emptily, and don't
        # burn the once-per-day flag so a later wake can still brief.
        return None

    reminder_store.set_meta(meta_key, today_key)
    return _greeting(now) + " " + " ".join(p.rstrip(".") + "." for p in parts)
