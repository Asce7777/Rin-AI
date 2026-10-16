from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Set


@dataclass(frozen=True)
class ToolPermissions:
    allowed_read_roots: Set[Path]
    allowed_write_roots: Set[Path]
    allow_delete: bool = False
    max_total_arg_bytes: int = 20_000
    # Relative paths given to file tools resolve here (Rin's sandbox folder).
    workspace_dir: Optional[Path] = None
    # Internal outputs (screenshots, generated images) — not exposed to write_file.
    media_write_roots: Set[Path] = field(default_factory=set)


# Secrets, keys and raw databases are never readable or writable by tools,
# even inside an allowed root: a confused model or text injected via the
# screen/web could otherwise read .env aloud or overwrite the memory DB.
_DENIED_NAME_RE = re.compile(
    r"^(?:\.env(?:\..*)?|id_rsa.*|credentials.*\.json|token.*\.json"
    r"|.*\.(?:db|db-wal|db-shm|db-journal|sqlite|sqlite3|pem|key|pfx|p12))$",
    re.IGNORECASE,
)
_DENIED_DIRS = {".git", ".venv", "memory_db", "memory_chroma", "voice_db"}


def default_permissions(workspace_root: Path) -> ToolPermissions:
    from config import IMAGE_OUTPUT_DIR, SCREENSHOT_DIR, TOOLS_WORKSPACE_DIR

    root = workspace_root.resolve()
    sandbox = (root / TOOLS_WORKSPACE_DIR).resolve()
    sandbox.mkdir(parents=True, exist_ok=True)
    return ToolPermissions(
        allowed_read_roots={root},
        allowed_write_roots={sandbox},
        allow_delete=False,
        max_total_arg_bytes=20_000,
        workspace_dir=sandbox,
        media_write_roots={(root / SCREENSHOT_DIR).resolve(), (root / IMAGE_OUTPUT_DIR).resolve()},
    )


def is_path_denied(path: Path) -> bool:
    try:
        p = path.resolve()
    except Exception:
        return True
    if _DENIED_NAME_RE.match(p.name):
        return True
    return any(part.lower() in _DENIED_DIRS for part in p.parts)


def is_path_allowed(path: Path, allowed_roots: Iterable[Path]) -> bool:
    try:
        p = path.resolve()
    except Exception:
        return False
    if is_path_denied(p):
        return False
    for root in allowed_roots:
        try:
            r = root.resolve()
        except Exception:
            continue
        if r == p or r in p.parents:
            return True
    return False


def total_arg_bytes(args: object) -> int:
    if isinstance(args, str):
        return len(args.encode("utf-8", errors="ignore"))
    if isinstance(args, bytes):
        return len(args)
    if isinstance(args, dict):
        return sum(total_arg_bytes(k) + total_arg_bytes(v) for k, v in args.items())
    if isinstance(args, (list, tuple)):
        return sum(total_arg_bytes(v) for v in args)
    return 0
