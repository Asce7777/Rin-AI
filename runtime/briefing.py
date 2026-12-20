# runtime/briefing.py
"""Daily briefing assembly.

On the first wake of the day (or whenever asked) Rin gives a compact spoken
briefing: the time, the weather at home, today's reminders, open tasks, where
the job applications stand, yesterday's thread, and an idle thought from
while the user was away. Every piece already exists in a store — this module
assembles them into one natural paragraph.

Deliberately template-based rather than LLM-generated: the briefing reports
facts (times, reminder texts, application counts) and a hallucinated briefing
is worse than a slightly stiff one.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from runtime.agenda import ReminderStore, format_due

ROOT = Path(__file__).resolve().parents[1]
# The wake path waits on the briefing, so the forecast gets a strict deadline.
WEATHER_DEADLINE_SEC = 3.5
JOB_NEWS_MAX_LOOKBACK_SEC = 7 * 86400.0
_weather_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="briefing-weather")
# Entry points register their memory store so the on-request tool can read yesterday's summary.
_sources: Dict[str, Any] = {}


def set_briefing_sources(*, mem_store=None) -> None:
    _sources["mem_store"] = mem_store


def _greeting(now: datetime) -> str:
    h = now.hour
    if h < 5:
        return "You're up late."
    if h < 12:
        return "Morning!"
    if h < 18:
        return "Hey, afternoon!"
    return "Evening!"


def _clock_line(now: datetime) -> str:
    hour = now.hour % 12 or 12
    return f"It's {hour}:{now.minute:02d} {'AM' if now.hour < 12 else 'PM'} on {now.strftime('%A')}"


def _weather_line(root: Path, deadline: float) -> str:
    """Home weather, or nothing when no home is saved or the forecast is slow."""
    try:
        from tools.weather import home_location, spoken_weather, weather_for
        if home_location(root) is None:
            return ""
        future = _weather_pool.submit(weather_for, "", root=root)
        return spoken_weather(future.result(timeout=deadline)).rstrip(".")
    except FutureTimeout:
        print("[BRIEFING] weather skipped (no answer in time)")
    except Exception as error:
        print(f"[BRIEFING] weather skipped ({type(error).__name__})")
    return ""


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def job_lines(root: Path, since: float) -> list[str]:
    """Where the job applications stand and what moved since the last briefing."""
    database = Path(root) / ".rin" / "apply" / "apply.sqlite3"
    if not database.is_file():
        return []
    from autonomy.eightfold.store import ApplyStore
    store = ApplyStore(root)
    counts = store.counts()
    if not (counts["sent"] or counts["needs_you"] or counts["active"]):
        return []
    lines = []
    news = store.news_since(since)
    if news["sent"]:
        first = news["sent"][0]
        extra = len(news["sent"]) - 1
        lines.append(
            f"I sent your application for {first['title'] or 'a role'} at {first['employer']}"
            + (f", plus {_plural(extra, 'other')}" if extra else "")
        )
    for row in news["status_changed"][:2]:
        lines.append(f"{row['employer']} updated your {row['title'] or 'application'} application to: {row['status']}")
    summary = f"Job hunt: {_plural(counts['sent'], 'application')} sent"
    if counts["active"]:
        summary += f", {counts['active']} in progress"
    if counts["needs_you"]:
        summary += f", and {counts['needs_you']} waiting on you on the Jobs page"
    lines.append(summary)
    return lines


def build_daily_briefing(
    *,
    mem_store,
    reminder_store: ReminderStore,
    user_id: str,
    force: bool = False,
    root: Optional[Path] = None,
    include_personal: Optional[bool] = None,
    weather_fn: Optional[Callable[[Path, float], str]] = None,
) -> Optional[str]:
    """Return the day's briefing text, or None if already briefed today
    (or there's genuinely nothing to say).

    ``force=True`` skips the once-a-day check — used for explicit requests
    ("Rin, give me my briefing"), which should always deliver.
    ``include_personal`` adds the owner-only sections (job applications);
    by default they are included only when ``user_id`` is the owner.
    """
    now = datetime.now()
    root = Path(root) if root is not None else ROOT
    today_key = now.strftime("%Y-%m-%d")
    # Keyed per user so one person's briefing doesn't consume the
    # once-a-day flag for everyone else (group voice channels).
    meta_key = f"last_briefing_date:{user_id}"
    if not force and reminder_store.get_meta(meta_key) == today_key:
        return None
    if include_personal is None:
        from runtime.identity import is_protected_user
        include_personal = is_protected_user(user_id)

    parts: list[str] = []

    weather = (weather_fn or _weather_line)(root, WEATHER_DEADLINE_SEC)
    if weather:
        parts.append(weather)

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

    # Open to-do items (explicitly saved tasks, newest first).
    try:
        from runtime.organizer import get_organizer_store
        tasks = get_organizer_store().find(user_id=user_id, kind="task", status="open", limit=50)
        if tasks:
            # find() returns one row past the limit to signal that more exist.
            count = _plural(len(tasks), "open task") if len(tasks) <= 50 else "more than 50 open tasks"
            parts.append(f"{count} on your list, most recently {tasks[0]['title']}")
    except Exception:
        pass

    # Job applications: only for the owner, and only read from an existing queue.
    last_ts_key = f"last_briefing_ts:{user_id}"
    if include_personal:
        try:
            last = float(reminder_store.get_meta(last_ts_key) or 0.0)
            since = max(last, time.time() - JOB_NEWS_MAX_LOOKBACK_SEC) if last else time.time() - 86400.0
            parts.extend(job_lines(root, since))
        except Exception as error:
            print(f"[BRIEFING] job status skipped ({type(error).__name__})")

    # Yesterday's episodic summary (written by the session-summary thread).
    try:
        ykey = f"daily_{(now - timedelta(days=1)).strftime('%Y-%m-%d')}"
        yobj = mem_store.peek(user_id, "episodic_summary", ykey) if mem_store is not None else None
        yval = str(yobj.get("value", "")).strip() if yobj else ""
        if yval:
            first_line = yval.lstrip("-• ").splitlines()[0].strip()
            if first_line:
                parts.append(f"Yesterday we were on: {first_line}")
    except Exception:
        pass

    # An idle thought from while the user was away.
    try:
        thought = reminder_store.pop_unspoken_thought()
        if thought:
            parts.append(f"Oh, and while you were away I was thinking — {thought}")
    except Exception:
        pass

    if not parts and not force:
        # Nothing substantive: skip rather than greet emptily, and don't
        # burn the once-per-day flag so a later wake can still brief.
        return None

    reminder_store.set_meta(meta_key, today_key)
    reminder_store.set_meta(last_ts_key, str(time.time()))
    body = " ".join(p.rstrip(".") + "." for p in [_clock_line(now), *parts])
    if not parts:
        body += " Nothing on your plate that I know of."
    return _greeting(now) + " " + body


def briefing_for_tool(user_id: str, *, private: bool = True) -> str:
    """The on-request briefing ("brief me"), using whichever stores this process registered.

    ``private=False`` (a shared channel) leaves out the owner-only sections.
    """
    from runtime.agenda import get_reminder_store
    from runtime.identity import is_protected_user
    return build_daily_briefing(
        mem_store=_sources.get("mem_store"), reminder_store=get_reminder_store(),
        user_id=user_id, force=True, include_personal=private and is_protected_user(user_id),
    ) or "Nothing to brief you on right now."
