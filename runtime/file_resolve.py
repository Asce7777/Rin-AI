# runtime/file_resolve.py
"""Workspace file path resolution and fuzzy matching.

Resolves user-spoken file paths to actual files on disk, with folder
alias mapping and fuzzy matching via difflib.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple


def workspace_root() -> Path:
    return Path(__file__).resolve().parent.parent


def normalize_folder_name(folder: str) -> Optional[str]:
    raw = re.sub(r"[.?!]+$", "", (folder or "").strip()).strip()
    if not raw:
        return None
    aliases = {
        "archive": "Archive",
        "archives": "Archive",
        "script": "scripts",
        "scripts": "scripts",
        "test": "tests",
        "tests": "tests",
        "tool": "tools",
        "tools": "tools",
        "brain": "brains",
        "brains": "brains",
        "voice": "voice",
        "voices": "voice",
    }
    key = raw.lower()
    if key in aliases:
        return aliases[key]

    root = workspace_root()
    for child in root.iterdir():
        if child.is_dir() and child.name.lower() == key:
            return child.name
    return raw


def suggest_folders_for_file(filename: str) -> List[str]:
    root = workspace_root()
    suggestions: List[str] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        candidate = child / filename
        if candidate.exists() and candidate.is_file():
            suggestions.append(f"{child.name}/")
    return suggestions


def suggest_fuzzy_paths(requested: str, max_files: int = 2000, limit: int = 3) -> List[str]:
    root = workspace_root()
    target = (requested or "").lower().strip()
    if not target:
        return []
    candidates: List[str] = []
    filenames: List[str] = []
    count = 0
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        try:
            rel = str(p.relative_to(root))
        except Exception:
            continue
        candidates.append(rel)
        filenames.append(p.name.lower())
        count += 1
        if count >= max_files:
            break
    if not candidates:
        return []

    base = Path(requested).name.lower()
    pool = filenames if base else [c.lower() for c in candidates]
    needle = base or target
    import difflib
    matches = difflib.get_close_matches(needle, pool, n=limit, cutoff=0.72)
    if not matches:
        return []
    results: List[str] = []
    for idx, fname in enumerate(filenames):
        if fname in matches:
            results.append(candidates[idx])
    return results[:limit]


def resolve_read_path(path: str) -> Tuple[Optional[str], List[str], List[str]]:
    root = workspace_root()
    p = Path(path)
    if not p.is_absolute():
        candidate = root / p
        if candidate.exists() and candidate.is_file():
            return str(candidate.relative_to(root)), [], []
    if p.exists() and p.is_file():
        return str(p), [], []
    filename = p.name
    if filename:
        suggestions = suggest_folders_for_file(filename)
        if len(suggestions) == 1:
            return f"{suggestions[0]}{filename}", [], []
        fuzzy = suggest_fuzzy_paths(path)
        return None, suggestions, fuzzy
    return None, [], []
