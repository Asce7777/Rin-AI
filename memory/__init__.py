"""Memory package.

SQLite is the only live backend. `MemoryStore` is kept as an alias of
`MemoryStoreSQLite` purely so callers can keep their existing type hints
(`mem_store: MemoryStore`) without churn.

The factory `get_memory_store` still supports a one-time migration from
the legacy JSONL directory: if the SQLite DB is missing but a
`memory_db/*.jsonl` directory exists, it will migrate on first boot.
"""
from __future__ import annotations

from pathlib import Path

from .db import MemoryStoreSQLite
from .decider import decide_and_write_memory

# Back-compat alias: existing runtime modules use `MemoryStore` as a type
# annotation. There is no separate JSONL class anymore.
MemoryStore = MemoryStoreSQLite


def get_memory_store(
    *,
    backend: str = "sqlite",
    root_dir: str = "memory_db",
    sqlite_path: str = "memory_db/rin_memory.db",
) -> MemoryStoreSQLite:
    """Return the SQLite memory store, migrating from JSONL on first boot."""
    if backend != "sqlite":
        # JSONL backend has been retired. Fall through to SQLite rather than
        # failing, so stale env settings don't break startup.
        print(
            f"[MEMORY] backend={backend!r} is no longer supported; "
            "using sqlite (JSONL was retired)."
        )

    db = Path(sqlite_path)
    if not db.exists():
        jsonl_dir = Path(root_dir)
        if jsonl_dir.exists() and any(jsonl_dir.glob("*.jsonl")):
            print(f"[MEMORY] SQLite DB not found, migrating from JSONL ({jsonl_dir})...")
            return MemoryStoreSQLite.migrate_from_jsonl(str(jsonl_dir), sqlite_path)
    return MemoryStoreSQLite(sqlite_path)


__all__ = [
    "MemoryStore",
    "MemoryStoreSQLite",
    "decide_and_write_memory",
    "get_memory_store",
]
