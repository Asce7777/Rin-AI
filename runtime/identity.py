from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, Optional


def is_protected_user(
    user_id: Optional[str],
    *,
    protected_ids: Optional[Iterable[str]] = None,
) -> bool:
    """Return True iff ``user_id`` is in the configured protected set.

    Used by every "is this person allowed to do an admin/tool action" check.
    Centralized here so we don't sprinkle hardcoded usernames (e.g. "nathan")
    across the codebase — see audit BUG-4.

    ``protected_ids`` defaults to ``config.IDENTITY_PROTECTED_IDS`` (lazy
    import to avoid a circular dep at module load).
    """
    if protected_ids is None:
        from config import IDENTITY_PROTECTED_IDS  # local to avoid cycles
        protected_ids = IDENTITY_PROTECTED_IDS or []
    norm = (user_id or "").strip().lower()
    if not norm:
        return False
    for pid in protected_ids:
        if (str(pid) or "").strip().lower() == norm:
            return True
    return False


class IdentityMap:
    """SQLite-backed map from transport aliases to canonical user IDs.

    On first init, auto-migrates from the legacy identity_map.json if present.
    """

    def __init__(self, db_path: str, *, legacy_json_path: str = "identity_map.json") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.row_factory = sqlite3.Row
        self._ensure_tables()

        self._maybe_migrate_json(legacy_json_path)

    def _ensure_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS identity_aliases (
                alias TEXT PRIMARY KEY,
                canonical_id TEXT NOT NULL,
                created_at REAL NOT NULL DEFAULT 0.0
            );
            CREATE INDEX IF NOT EXISTS idx_identity_canonical ON identity_aliases(canonical_id);
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Legacy migration
    # ------------------------------------------------------------------

    def _maybe_migrate_json(self, legacy_path: str) -> None:
        json_path = Path(legacy_path)
        if not json_path.exists():
            return
        row = self._conn.execute("SELECT COUNT(*) FROM identity_aliases").fetchone()
        if row[0] > 0:
            return
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            aliases = data.get("aliases", {})
            if not isinstance(aliases, dict) or not aliases:
                return
            now = time.time()
            for alias, canonical in aliases.items():
                self._conn.execute(
                    "INSERT OR IGNORE INTO identity_aliases (alias, canonical_id, created_at) VALUES (?, ?, ?)",
                    (str(alias), str(canonical), now),
                )
            self._conn.commit()
            print(f"[IDENTITY] migrated {len(aliases)} alias(es) from JSON to SQLite")
            backup = json_path.with_suffix(".json.bak")
            try:
                json_path.rename(backup)
                print(f"[IDENTITY] old JSON renamed to {backup.name}")
            except Exception:
                pass
        except Exception:
            return

    # ------------------------------------------------------------------
    # Public API (same signatures as the old JSON-backed store)
    # ------------------------------------------------------------------

    def resolve(
        self,
        *,
        transport: str,
        discord_user_id: Optional[str] = None,
        local_voice_id: Optional[str] = None,
    ) -> str:
        aliases = []
        if discord_user_id:
            aliases.append(f"discord:{discord_user_id}")
        if local_voice_id:
            aliases.append(f"local:{local_voice_id}")

        with self._lock:
            for alias in aliases:
                row = self._conn.execute(
                    "SELECT canonical_id FROM identity_aliases WHERE alias = ?", (alias,)
                ).fetchone()
                if row:
                    return row["canonical_id"]

        if transport == "discord" and discord_user_id:
            return f"discord:{discord_user_id}"
        if local_voice_id:
            return local_voice_id
        return "user:unknown"

    def link_alias(self, alias: str, canonical_id: str) -> None:
        if not alias or not canonical_id:
            raise ValueError("alias_or_canonical_empty")
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO identity_aliases (alias, canonical_id, created_at) VALUES (?, ?, ?)",
                (str(alias), str(canonical_id), time.time()),
            )
            self._conn.commit()

    def link_discord_to_canonical(self, discord_user_id: str, canonical_id: str) -> None:
        self.link_alias(f"discord:{discord_user_id}", canonical_id)

    def link_local_to_canonical(self, local_voice_id: str, canonical_id: str) -> None:
        self.link_alias(f"local:{local_voice_id}", canonical_id)

    def unlink_discord(self, discord_user_id: str) -> None:
        alias = f"discord:{discord_user_id}"
        with self._lock:
            self._conn.execute("DELETE FROM identity_aliases WHERE alias = ?", (alias,))
            self._conn.commit()

    def describe(
        self,
        *,
        discord_user_id: Optional[str] = None,
        local_voice_id: Optional[str] = None,
    ) -> Dict[str, str]:
        info: Dict[str, str] = {}
        with self._lock:
            if discord_user_id:
                alias = f"discord:{discord_user_id}"
                row = self._conn.execute(
                    "SELECT canonical_id FROM identity_aliases WHERE alias = ?", (alias,)
                ).fetchone()
                info["discord"] = row["canonical_id"] if row else ""
            if local_voice_id:
                alias = f"local:{local_voice_id}"
                row = self._conn.execute(
                    "SELECT canonical_id FROM identity_aliases WHERE alias = ?", (alias,)
                ).fetchone()
                info["local"] = row["canonical_id"] if row else ""
        return info

    def get_alias(self, alias: str) -> Optional[str]:
        if not alias:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT canonical_id FROM identity_aliases WHERE alias = ?", (alias,)
            ).fetchone()
            return row["canonical_id"] if row else None

    def rename_canonical(self, old_canonical: str, new_canonical: str) -> int:
        old_id = (old_canonical or "").strip()
        new_id = (new_canonical or "").strip()
        if not old_id or not new_id or old_id == new_id:
            return 0
        with self._lock:
            cur = self._conn.execute(
                "UPDATE identity_aliases SET canonical_id = ? WHERE canonical_id = ?",
                (new_id, old_id),
            )
            self._conn.commit()
            return cur.rowcount
