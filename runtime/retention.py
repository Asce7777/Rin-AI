"""Unified disk-retention sweeps for screenshots, training conversations, and the log archive.

The existing ``runtime.session_log._cleanup_logs`` helper already age-caps and
count-caps the JSONL streams that match a known ``prefix_*.jsonl`` pattern
(session logs, sleep transcripts after the per-day rotation, tool audit logs).
This module owns the artifacts that don't fit that mold:

* ``screenshots/screen_*.png`` and ``screenshots/screenshot_*.png`` — age-capped at ``SCREENSHOT_RETENTION_DAYS``
  (default 7 days) with ``SCREENSHOT_DIR_MAX_FILES`` as a secondary count cap.
* ``training_data/conversations/*.jsonl`` — age-capped at
  ``TRAINING_CONVERSATIONS_RETENTION_DAYS`` (default 30 days). Other training
  artifacts (``feedback.jsonl``, ``dpo_pairs.jsonl``, ``style_references/``,
  ``style_chroma/``) are explicitly preserved because they're curated training
  signal, not raw history.
* ``log_archive/`` — files moved here by ``_cleanup_logs`` are age-capped at
  ``LOG_ARCHIVE_RETENTION_DAYS`` (default 180 days) with true deletion.

Sweeps are best-effort and silent on failure: losing a stale file is never
worth crashing the runtime.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterable, Optional

from config import (
    LOG_ARCHIVE_DIR,
    LOG_ARCHIVE_RETENTION_DAYS,
    RETENTION_SWEEP_INTERVAL_HOURS,
    SCREENSHOT_DIR,
    SCREENSHOT_DIR_MAX_FILES,
    SCREENSHOT_RETENTION_DAYS,
    TRAINING_CONVERSATIONS_RETENTION_DAYS,
)


_SECONDS_PER_DAY = 86400.0
# Screen awareness saves screen_<ms>.png; analyze_screenshot saves screenshot_<utc>.png.
_SCREENSHOT_PATTERNS = ("screen_*.png", "screenshot_*.png")
_PRESERVED_TRAINING_FILES = frozenset({
    "feedback.jsonl",
    "dpo_pairs.jsonl",
    "prompt_ab_log.jsonl",
})
_PRESERVED_TRAINING_DIRS = frozenset({
    "style_references",
    "style_chroma",
})


def _delete_files_older_than(
    paths: Iterable[Path],
    *,
    max_age_days: int,
    now: Optional[float] = None,
) -> int:
    """Unlink files whose mtime is older than ``max_age_days``. Returns count deleted."""
    if max_age_days <= 0:
        return 0
    if now is None:
        now = time.time()
    cutoff = now - (max_age_days * _SECONDS_PER_DAY)
    deleted = 0
    for p in paths:
        try:
            if not p.is_file():
                continue
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
                deleted += 1
        except Exception:
            continue
    return deleted


def _trim_to_count(paths: Iterable[Path], *, max_files: int) -> int:
    """Keep only the ``max_files`` most-recently-modified files. Returns count deleted."""
    if max_files <= 0:
        return 0
    files = sorted(
        (p for p in paths if p.is_file()),
        key=lambda p: p.stat().st_mtime,
    )
    excess = max(0, len(files) - max_files)
    deleted = 0
    for p in files[:excess]:
        try:
            p.unlink(missing_ok=True)
            deleted += 1
        except Exception:
            continue
    return deleted


def sweep_screenshots(
    *,
    directory: Optional[str] = None,
    max_age_days: Optional[int] = None,
    max_files: Optional[int] = None,
    now: Optional[float] = None,
) -> int:
    """Delete old screen_*.png (screen awareness) and screenshot_*.png (on-demand) files.

    Returns the number of files deleted across both age and count passes.
    """
    d = Path(directory or SCREENSHOT_DIR)
    if not d.exists():
        return 0
    age_days = SCREENSHOT_RETENTION_DAYS if max_age_days is None else max_age_days
    count_cap = SCREENSHOT_DIR_MAX_FILES if max_files is None else max_files
    deleted = 0
    try:
        files = [p for pattern in _SCREENSHOT_PATTERNS for p in d.glob(pattern)]
        deleted += _delete_files_older_than(files, max_age_days=age_days, now=now)
        survivors = [p for pattern in _SCREENSHOT_PATTERNS for p in d.glob(pattern)]
        deleted += _trim_to_count(survivors, max_files=count_cap)
    except Exception:
        return deleted
    return deleted


def sweep_training_conversations(
    *,
    directory: Optional[str] = None,
    max_age_days: Optional[int] = None,
    now: Optional[float] = None,
) -> int:
    """Delete old training_data/conversations/*.jsonl snapshots.

    DPO pairs, feedback, style references, and style_chroma/ are *never*
    touched by this sweep — they're explicitly curated training signal.
    """
    if directory is None:
        # Resolve lazily so tests can override RIN_TRAINING_DATA_DIR.
        from training.data_collector import TRAINING_DATA_DIR
        base = Path(TRAINING_DATA_DIR)
    else:
        base = Path(directory)
    convo_dir = base / "conversations"
    if not convo_dir.exists():
        return 0
    age_days = (
        TRAINING_CONVERSATIONS_RETENTION_DAYS if max_age_days is None else max_age_days
    )
    try:
        files = list(convo_dir.glob("*.jsonl"))
    except Exception:
        return 0
    return _delete_files_older_than(files, max_age_days=age_days, now=now)


def sweep_log_archive(
    *,
    directory: Optional[str] = None,
    max_age_days: Optional[int] = None,
    now: Optional[float] = None,
) -> int:
    """True-delete archive files older than ``LOG_ARCHIVE_RETENTION_DAYS``.

    Walks ``log_archive/<YYYY-MM>/*`` and removes individual files past the
    cutoff. Empty month folders are removed afterwards. Sibling files at the
    archive root are also swept.
    """
    base = Path(directory or LOG_ARCHIVE_DIR)
    if not base.exists():
        return 0
    age_days = LOG_ARCHIVE_RETENTION_DAYS if max_age_days is None else max_age_days
    if age_days <= 0:
        return 0
    deleted = 0
    try:
        for entry in base.iterdir():
            if entry.is_dir():
                children = list(entry.glob("*"))
                deleted += _delete_files_older_than(
                    children, max_age_days=age_days, now=now
                )
                # Remove the month folder if it's now empty.
                try:
                    next(entry.iterdir())
                except StopIteration:
                    try:
                        entry.rmdir()
                    except Exception:
                        pass
                except Exception:
                    pass
            elif entry.is_file():
                deleted += _delete_files_older_than(
                    [entry], max_age_days=age_days, now=now
                )
    except Exception:
        return deleted
    return deleted


def run_all_sweeps() -> dict:
    """Run every retention sweep once. Returns per-sweep deletion counts."""
    results: dict = {}
    try:
        results["screenshots"] = sweep_screenshots()
    except Exception:
        results["screenshots"] = 0
    try:
        results["training_conversations"] = sweep_training_conversations()
    except Exception:
        results["training_conversations"] = 0
    try:
        results["log_archive"] = sweep_log_archive()
    except Exception:
        results["log_archive"] = 0
    return results


# ---------------------------------------------------------------------------
# Background daily sweep
# ---------------------------------------------------------------------------

_sweep_thread: Optional[threading.Thread] = None
_sweep_stop = threading.Event()


def _sweep_loop(interval_hours: float) -> None:
    interval_seconds = max(1.0, interval_hours * 3600.0)
    while not _sweep_stop.is_set():
        # Wait first; the caller is expected to have already done the startup
        # sweep, so the loop only handles the *daily* cadence.
        if _sweep_stop.wait(timeout=interval_seconds):
            return
        try:
            run_all_sweeps()
        except Exception:
            pass


def start_daily_sweep_thread(
    *,
    interval_hours: Optional[float] = None,
    run_initial_sweep: bool = True,
) -> Optional[threading.Thread]:
    """Spawn the daily retention sweep thread (idempotent).

    If ``run_initial_sweep`` is true, runs ``run_all_sweeps()`` synchronously
    once before returning so callers see deletions before the first turn.
    Subsequent sweeps run on a low-priority background thread every
    ``RETENTION_SWEEP_INTERVAL_HOURS``.
    """
    global _sweep_thread
    if run_initial_sweep:
        try:
            run_all_sweeps()
        except Exception:
            pass
    if _sweep_thread is not None and _sweep_thread.is_alive():
        return _sweep_thread
    hours = (
        RETENTION_SWEEP_INTERVAL_HOURS if interval_hours is None else interval_hours
    )
    if hours <= 0:
        # Background sweep disabled — startup pass only.
        return None
    _sweep_stop.clear()
    t = threading.Thread(
        target=_sweep_loop,
        args=(hours,),
        name="retention-sweep",
        daemon=True,
    )
    t.start()
    _sweep_thread = t
    return t


def stop_daily_sweep_thread(timeout: float = 2.0) -> None:
    """Signal the background sweep thread to exit and join it."""
    global _sweep_thread
    _sweep_stop.set()
    t = _sweep_thread
    if t is not None and t.is_alive():
        try:
            t.join(timeout=timeout)
        except Exception:
            pass
    _sweep_thread = None


__all__ = (
    "run_all_sweeps",
    "start_daily_sweep_thread",
    "stop_daily_sweep_thread",
    "sweep_log_archive",
    "sweep_screenshots",
    "sweep_training_conversations",
)
