"""Sleep-mode transcript logger for the Discord bot (audit REF-1).

When the bot is in "sleep" mode it doesn't reply to anyone, but if
``DISCORD_SLEEP_LOG`` is set it still transcribes whatever was said and
appends each utterance to ``sleep_transcripts.jsonl`` so we can audit
later why a wake-word didn't fire.

Pulled out of ``discord_bot.py`` so the voice router can import a small,
focused module instead of pulling the whole bot.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import (
    DISCORD_SLEEP_LOG_DIR,
    LOG_ARCHIVE_DIR,
    LOG_ARCHIVE_ENABLED,
    LOG_MAX_FILES,
    LOG_RETENTION_DAYS,
)
from runtime import session_log


# Track the last day we rotated/cleaned so we don't redo the work on every
# log line. Sleep transcripts can fire on every utterance during a long
# voice session.
_rotation_lock = threading.Lock()
_last_cleanup_day: Optional[str] = None


def _current_day_key(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y%m%d")


def _maybe_run_daily_cleanup(day_key: str) -> None:
    """Run the age/count sweep at most once per UTC-local day per process."""
    global _last_cleanup_day
    with _rotation_lock:
        if _last_cleanup_day == day_key:
            return
        _last_cleanup_day = day_key
    try:
        session_log._cleanup_logs(
            DISCORD_SLEEP_LOG_DIR,
            prefix="sleep_",
            max_age_days=LOG_RETENTION_DAYS,
            max_files=LOG_MAX_FILES,
            archive_enabled=LOG_ARCHIVE_ENABLED,
            archive_dir=LOG_ARCHIVE_DIR,
        )
    except Exception:
        pass


def log_sleep_transcript(
    *,
    guild_id: Optional[int],
    channel_id: Optional[int],
    user_id: str,
    user_label: str,
    text: str,
    ts: float,
) -> None:
    """Append one sleep-mode transcript record to the JSONL log.

    Files are rotated daily (``sleep_YYYYMMDD.jsonl``) so the existing
    age-based cleanup in ``session_log._cleanup_logs`` picks them up after
    ``LOG_RETENTION_DAYS``. Silently swallows IO errors — losing a sleep-log
    line is preferable to disturbing the live voice loop.
    """
    try:
        day_key = _current_day_key(ts)
        _maybe_run_daily_cleanup(day_key)
        Path(DISCORD_SLEEP_LOG_DIR).mkdir(parents=True, exist_ok=True)
        p = Path(DISCORD_SLEEP_LOG_DIR) / f"sleep_{day_key}.jsonl"
        obj = {
            "ts": ts,
            "guild_id": guild_id,
            "channel_id": channel_id,
            "user_id": user_id,
            "user_label": user_label,
            "text": text,
        }
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


__all__ = ("log_sleep_transcript",)
