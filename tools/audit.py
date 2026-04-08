from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class ToolAuditLogger:
    log_dir: Path
    session_id: Optional[str] = None
    _path: Optional[Path] = None

    def _ensure_path(self) -> Path:
        if self._path is not None:
            return self._path
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y-%m-%d_%H%M%S")
        sid = self.session_id or ts
        self._path = self.log_dir / f"tool_calls_{sid}.jsonl"
        header = {"type": "tool_session_start", "ts": time.time(), "session_id": sid}
        self._append_line(header)
        return self._path

    def _append_line(self, obj: Dict[str, Any]) -> None:
        path = self._ensure_path()
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def log(self, entry: Dict[str, Any]) -> None:
        safe_entry = dict(entry)
        safe_entry.setdefault("ts", time.time())
        self._append_line(safe_entry)
