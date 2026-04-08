from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Set


@dataclass(frozen=True)
class ToolPermissions:
    allowed_read_roots: Set[Path]
    allowed_write_roots: Set[Path]
    allow_delete: bool = False
    max_total_arg_bytes: int = 20_000


def default_permissions(workspace_root: Path) -> ToolPermissions:
    root = workspace_root.resolve()
    return ToolPermissions(
        allowed_read_roots={root},
        allowed_write_roots={root},
        allow_delete=False,
        max_total_arg_bytes=20_000,
    )


def is_path_allowed(path: Path, allowed_roots: Iterable[Path]) -> bool:
    try:
        p = path.resolve()
    except Exception:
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
