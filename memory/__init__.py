from .store import MemoryStore
from .db import MemoryStoreSQLite
from .decider import decide_and_write_memory


def get_memory_store(*, backend: str = "sqlite", root_dir: str = "memory_db", sqlite_path: str = "memory_db/rin_memory.db"):
    """Factory that returns the appropriate memory store backend."""
    if backend == "sqlite":
        from pathlib import Path
        db = Path(sqlite_path)
        if not db.exists():
            jsonl_dir = root_dir
            if Path(jsonl_dir).exists() and any(Path(jsonl_dir).glob("*.jsonl")):
                print(f"[MEMORY] SQLite DB not found, migrating from JSONL ({jsonl_dir})...")
                return MemoryStoreSQLite.migrate_from_jsonl(jsonl_dir, sqlite_path)
        return MemoryStoreSQLite(sqlite_path)
    return MemoryStore(root_dir)
