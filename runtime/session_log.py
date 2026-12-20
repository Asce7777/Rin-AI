from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import threading

from config import (
    START_MODE,
    DEFAULT_USER_ID,
    LOG_RETENTION_DAYS,
    LOG_MAX_FILES,
    LOG_ARCHIVE_ENABLED,
    LOG_ARCHIVE_DIR,
)

# =========================
# Session file logging
# =========================
SESSION_LOG_ENABLED = True
SESSION_LOG_DIR = "logs"
SESSION_LOG_FLUSH_EVERY = 1

_session_log_path: Optional[Path] = None
_session_log_lock = threading.RLock()
_session_log_buffer: List[Dict[str, Any]] = []
_session_turn_counter = 0


def _init_session_log() -> Optional[Path]:
    global _session_log_path
    if not SESSION_LOG_ENABLED:
        return None
    try:
        _cleanup_logs(
            SESSION_LOG_DIR,
            prefix="session_",
            max_age_days=LOG_RETENTION_DAYS,
            max_files=LOG_MAX_FILES,
            archive_enabled=LOG_ARCHIVE_ENABLED,
            archive_dir=LOG_ARCHIVE_DIR,
        )
        Path(SESSION_LOG_DIR).mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        p = Path(SESSION_LOG_DIR) / f"session_{ts}.jsonl"
        _session_log_path = p
        header = {
            "type": "session_start",
            "ts": time.time(),
            "start_mode": START_MODE,
            "user_id": DEFAULT_USER_ID,
            "pid": os.getpid(),
        }
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(header, ensure_ascii=False) + "\n")
        return p
    except Exception:
        _session_log_path = None
        return None


def _flush_session_log_locked() -> None:
    global _session_log_buffer
    if not _session_log_path or not _session_log_buffer:
        return
    try:
        with _session_log_path.open("a", encoding="utf-8") as f:
            for obj in _session_log_buffer:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        _session_log_buffer = []
    except Exception:
        return


def log_session_turn(
    *,
    trace_id: str,
    stt_mode: str,
    user_text: str,
    assistant_text: str,
    brain_source: str,
    intent: Dict[str, Any],
    actions_executed: List[Dict[str, Any]],
    user_id: str,
    memory_write_enabled: bool,
    memory_read_enabled: bool,
    generation: Optional[Dict[str, Any]] = None,
) -> None:
    global _session_turn_counter
    if not SESSION_LOG_ENABLED or not _session_log_path:
        return

    obj = {
        "type": "turn",
        "ts": time.time(),
        "trace_id": trace_id,
        "user_id": user_id,
        "stt_mode": stt_mode,
        "memory_write_enabled": bool(memory_write_enabled),
        "memory_read_enabled": bool(memory_read_enabled),
        "brain_source": brain_source,
        "intent": intent,
        "actions_executed": actions_executed,
        "user_text": user_text,
        "assistant_text": assistant_text,
        "generation": generation or {},
    }

    with _session_log_lock:
        _session_log_buffer.append(obj)
        _session_turn_counter += 1
        if SESSION_LOG_FLUSH_EVERY <= 1 or (_session_turn_counter % SESSION_LOG_FLUSH_EVERY == 0):
            _flush_session_log_locked()


def flush_session_log() -> None:
    with _session_log_lock:
        _flush_session_log_locked()


def _cleanup_logs(
    dir_path: str,
    *,
    prefix: str,
    max_age_days: int,
    max_files: int,
    archive_enabled: bool,
    archive_dir: str,
) -> None:
    try:
        base = Path(dir_path)
        if not base.exists():
            return
        archive_base = Path(archive_dir) if archive_enabled else None
        if archive_base is not None:
            archive_base.mkdir(parents=True, exist_ok=True)
        now = time.time()
        cutoff = now - (max_age_days * 86400.0)
        files = sorted(base.glob(f"{prefix}*.jsonl"), key=lambda p: p.stat().st_mtime)
        for p in files:
            if max_age_days > 0 and p.stat().st_mtime < cutoff:
                try:
                    _archive_or_delete(p, archive_base)
                except Exception:
                    pass
        if max_files > 0:
            files = sorted(base.glob(f"{prefix}*.jsonl"), key=lambda p: p.stat().st_mtime)
            excess = max(0, len(files) - max_files)
            for p in files[:excess]:
                try:
                    _archive_or_delete(p, archive_base)
                except Exception:
                    pass
    except Exception:
        return


def _archive_or_delete(p: Path, archive_base: Optional[Path]) -> None:
    if archive_base is None:
        p.unlink()
        return
    ts = p.stat().st_mtime
    month_dir = datetime.fromtimestamp(ts).strftime("%Y-%m")
    dest_dir = archive_base / month_dir
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / p.name
    try:
        p.replace(dest)
    except Exception:
        p.unlink()
