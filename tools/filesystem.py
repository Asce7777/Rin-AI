"""Bounded file discovery using the same permissions as file reads."""
from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Any, Dict

from tools.permissions import is_path_allowed
from tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolSchema

_MAX_SCANNED = 5000
_MAX_DEPTH = 6
_SKIP_DIRS = {"__pycache__", "node_modules", "venv"}


def _list_files(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    from tools.builtins import _tool_path

    if not ctx.permissions:
        raise ValueError("permissions_missing")
    roots = ctx.permissions.allowed_read_roots
    raw = str(args.get("path") or ".").strip()
    if raw == ".":
        root = Path.cwd().resolve()
        if not is_path_allowed(root, roots):
            allowed = sorted(roots, key=str)
            if not allowed:
                raise ValueError("path_not_allowed")
            root = allowed[0].resolve()
    else:
        root = _tool_path(raw, ctx, write=False).resolve()
    if not is_path_allowed(root, roots):
        raise ValueError("path_not_allowed")
    if not root.is_dir():
        raise ValueError("not_a_directory" if root.exists() else "not_found")

    pattern = str(args.get("pattern") or "*").lower()
    recursive = bool(args.get("recursive", False))
    limit = max(1, min(int(args.get("max_results") or 80), 200))
    entries = []
    pending = [(root, 0)]
    scanned = 0
    truncated = False
    while pending:
        directory, depth = pending.pop()
        try:
            with os.scandir(directory) as children:
                for child in children:
                    scanned += 1
                    if scanned > _MAX_SCANNED:
                        truncated = True
                        break
                    path = Path(child.path)
                    # Never traverse links/junctions: cycles and outside-root
                    # targets must not turn a directory listing into a crawl.
                    if child.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                        continue
                    if not is_path_allowed(path, roots):
                        continue
                    is_dir = child.is_dir(follow_symlinks=False)
                    if is_dir and (child.name.startswith(".") or child.name.lower() in _SKIP_DIRS):
                        continue
                    relative = path.relative_to(root).as_posix()
                    if fnmatch.fnmatchcase(child.name.lower(), pattern) or fnmatch.fnmatchcase(relative.lower(), pattern):
                        if len(entries) >= limit:
                            truncated = True
                            break
                        entries.append({"path": str(path), "name": relative, "type": "directory" if is_dir else "file"})
                    if recursive and is_dir:
                        if depth < _MAX_DEPTH:
                            pending.append((path, depth + 1))
                        else:
                            truncated = True
        except OSError:
            truncated = True
        if (len(entries) >= limit and truncated) or scanned > _MAX_SCANNED:
            break
    return {"path": str(root), "entries": entries, "truncated": truncated}


def register_filesystem_tools(registry: ToolRegistry) -> None:
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="list_files",
            description=(
                "Discover permitted project files and folders before reading them. "
                "Use pattern='*.py' with recursive=true to locate source files. "
                "Returns paths usable with read_file; secrets and internal databases are excluded."
                " Hidden subfolders and dependency caches are skipped; name a permitted hidden folder explicitly to inspect it."
            ),
            args_schema={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Folder; '.' defaults to the project root."},
                    "pattern": {"type": "string", "description": "Filename or relative-path glob, default '*'."},
                    "recursive": {"type": "boolean", "description": "Search subfolders, default false; bounded to six levels."},
                    "max_results": {"type": "integer", "description": "Maximum results, 1-200 (default 80)."},
                },
            },
        ),
        handler=_list_files,
        summarize=lambda data: f"Found {len(data['entries'])} entries." + (" Results truncated; narrow the folder or pattern." if data["truncated"] else ""),
    ))
