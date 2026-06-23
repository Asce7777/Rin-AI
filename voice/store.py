from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class VoiceProfile:
    user_id: str
    name: str
    embedding: np.ndarray
    embeddings: list[np.ndarray]
    created_at: float
    last_seen_at: float
    calib_mean: Optional[float] = None
    calib_std: Optional[float] = None
    calib_count: int = 0


def _emb_to_blob(arr: np.ndarray) -> bytes:
    return arr.astype(np.float32).tobytes()


def _blob_to_emb(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class VoiceProfileStore:
    """SQLite-backed voice profile store.

    On first init, auto-migrates from the legacy voices.jsonl if present.
    Embeddings are stored as compact BLOBs instead of JSON text arrays.
    """

    def __init__(self, db_path: str, *, legacy_dir: str = "voice_db") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.row_factory = sqlite3.Row
        self._ensure_tables()

        self._maybe_migrate_jsonl(legacy_dir)

    def _ensure_tables(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS voice_profiles (
                user_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at REAL NOT NULL,
                last_seen_at REAL NOT NULL,
                calib_mean REAL,
                calib_std REAL,
                calib_count INTEGER DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS voice_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL REFERENCES voice_profiles(user_id) ON DELETE CASCADE,
                embedding BLOB NOT NULL,
                added_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_voice_emb_user ON voice_embeddings(user_id);
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Legacy migration
    # ------------------------------------------------------------------

    def _maybe_migrate_jsonl(self, legacy_dir: str) -> None:
        """Auto-migrate from legacy voices.jsonl if it exists and DB is empty."""
        jsonl_path = Path(legacy_dir) / "voices.jsonl"
        if not jsonl_path.exists():
            return
        row = self._conn.execute("SELECT COUNT(*) FROM voice_profiles").fetchone()
        if row[0] > 0:
            return
        profiles: Dict[str, dict] = {}
        try:
            with jsonl_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    uid = str(obj.get("user_id", "")).strip()
                    if uid:
                        profiles[uid] = obj
        except Exception:
            return
        if not profiles:
            return
        migrated = 0
        for uid, obj in profiles.items():
            try:
                name = str(obj.get("name", "")).strip() or uid
                emb = obj.get("embedding") or []
                if not emb:
                    continue
                emb_arr = np.array(emb, dtype=np.float32)
                emb_list_raw = obj.get("embeddings") or []
                embeddings = []
                if isinstance(emb_list_raw, list):
                    for item in emb_list_raw:
                        try:
                            arr = np.array(item, dtype=np.float32)
                            if arr.size > 0:
                                embeddings.append(arr)
                        except Exception:
                            continue
                if not embeddings:
                    embeddings = [emb_arr]
                calib_mean, calib_std, calib_count = _compute_calibration(embeddings)
                now = time.time()
                self._conn.execute(
                    "INSERT OR REPLACE INTO voice_profiles "
                    "(user_id, name, embedding, created_at, last_seen_at, calib_mean, calib_std, calib_count) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (uid, name, _emb_to_blob(emb_arr),
                     float(obj.get("created_at", now)),
                     float(obj.get("last_seen_at", now)),
                     calib_mean, calib_std, calib_count),
                )
                for e in embeddings:
                    self._conn.execute(
                        "INSERT INTO voice_embeddings (user_id, embedding, added_at) VALUES (?, ?, ?)",
                        (uid, _emb_to_blob(e), now),
                    )
                migrated += 1
            except Exception:
                continue
        self._conn.commit()
        if migrated:
            print(f"[VOICE_DB] migrated {migrated} profile(s) from JSONL to SQLite")
            backup = jsonl_path.with_suffix(".jsonl.bak")
            try:
                jsonl_path.rename(backup)
                print(f"[VOICE_DB] old JSONL renamed to {backup.name}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_profile(self, user_id: str) -> Optional[VoiceProfile]:
        row = self._conn.execute(
            "SELECT * FROM voice_profiles WHERE user_id = ?", (user_id,)
        ).fetchone()
        if not row:
            return None
        emb_rows = self._conn.execute(
            "SELECT embedding FROM voice_embeddings WHERE user_id = ? ORDER BY added_at",
            (user_id,),
        ).fetchall()
        embeddings = [_blob_to_emb(r["embedding"]) for r in emb_rows] if emb_rows else []
        main_emb = _blob_to_emb(row["embedding"])
        if not embeddings:
            embeddings = [main_emb]
        return VoiceProfile(
            user_id=row["user_id"],
            name=row["name"],
            embedding=main_emb,
            embeddings=embeddings,
            created_at=float(row["created_at"]),
            last_seen_at=float(row["last_seen_at"]),
            calib_mean=float(row["calib_mean"]) if row["calib_mean"] is not None else None,
            calib_std=float(row["calib_std"]) if row["calib_std"] is not None else None,
            calib_count=int(row["calib_count"] or 0),
        )

    def _save_profile(self, prof: VoiceProfile) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO voice_profiles "
            "(user_id, name, embedding, created_at, last_seen_at, calib_mean, calib_std, calib_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (prof.user_id, prof.name, _emb_to_blob(prof.embedding),
             prof.created_at, prof.last_seen_at,
             prof.calib_mean, prof.calib_std, prof.calib_count),
        )
        self._conn.execute("DELETE FROM voice_embeddings WHERE user_id = ?", (prof.user_id,))
        now = time.time()
        for e in prof.embeddings:
            self._conn.execute(
                "INSERT INTO voice_embeddings (user_id, embedding, added_at) VALUES (?, ?, ?)",
                (prof.user_id, _emb_to_blob(e), now),
            )
        self._conn.commit()

    def _normalize_user_id(self, name: str) -> str:
        base = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower())
        base = base.strip("_") or "user"
        user_id = base
        i = 2
        while self._conn.execute(
            "SELECT 1 FROM voice_profiles WHERE user_id = ?", (user_id,)
        ).fetchone():
            user_id = f"{base}_{i}"
            i += 1
        return user_id

    def _canon_name(self, name: str) -> str:
        s = re.sub(r"[^a-z0-9 ]+", "", name.strip().lower())
        return re.sub(r"\s+", " ", s).strip()

    # ------------------------------------------------------------------
    # Public API (same signatures as the old JSONL store)
    # ------------------------------------------------------------------

    def add_profile(self, name: str, embedding: np.ndarray) -> VoiceProfile:
        clean = " ".join(name.strip().split())
        if not clean:
            raise ValueError("name_empty")
        with self._lock:
            user_id = self._normalize_user_id(clean)
            now = time.time()
            emb = embedding.astype(np.float32)
            mean, std, count = _compute_calibration([emb])
            prof = VoiceProfile(
                user_id=user_id, name=clean, embedding=emb,
                embeddings=[emb], created_at=now, last_seen_at=now,
                calib_mean=mean, calib_std=std, calib_count=count,
            )
            self._save_profile(prof)
            return prof

    def upsert_profile_with_id(self, user_id: str, name: str, embeddings: List[np.ndarray]) -> VoiceProfile:
        clean_name = " ".join(name.strip().split()) if name else user_id
        if not user_id:
            raise ValueError("user_id_empty")
        emb_list = [e.astype(np.float32) for e in embeddings if isinstance(e, np.ndarray) and e.size > 0]
        if not emb_list:
            raise ValueError("embeddings_empty")
        with self._lock:
            prof = self._load_profile(user_id)
            now = time.time()
            if prof is None:
                emb_avg = np.mean(np.stack(emb_list), axis=0).astype(np.float32)
                mean, std, count = _compute_calibration(emb_list)
                prof = VoiceProfile(
                    user_id=user_id, name=clean_name, embedding=emb_avg,
                    embeddings=emb_list, created_at=now, last_seen_at=now,
                    calib_mean=mean, calib_std=std, calib_count=count,
                )
            else:
                prof.embeddings.extend(emb_list)
                prof.embedding = np.mean(np.stack(prof.embeddings), axis=0).astype(np.float32)
                mean, std, count = _compute_calibration(prof.embeddings)
                prof.calib_mean = mean
                prof.calib_std = std
                prof.calib_count = count
                prof.last_seen_at = now
                prof.name = clean_name or prof.name
            self._save_profile(prof)
            return prof

    # Audit §4: clone_profile_to_id() was defined but had zero call sites.
    # Removed in favor of the existing ``upsert_profile_with_id`` flow,
    # which is what every admin command actually uses to relabel a
    # profile. Reintroduce here if/when an explicit "duplicate this voice
    # under a new id" UX shows up.

    def find_by_name(self, name: str) -> Optional[VoiceProfile]:
        key = self._canon_name(name)
        if not key:
            return None
        with self._lock:
            rows = self._conn.execute("SELECT user_id, name FROM voice_profiles").fetchall()
            for r in rows:
                if self._canon_name(r["name"]) == key:
                    return self._load_profile(r["user_id"])
        return None

    def merge_embedding(self, user_id: str, embedding: np.ndarray, *, max_history: int = 5) -> None:
        if embedding is None or embedding.size == 0:
            return
        with self._lock:
            prof = self._load_profile(user_id)
            if not prof:
                return
            prof.embeddings.append(embedding.astype(np.float32))
            if max_history > 0 and len(prof.embeddings) > max_history:
                prof.embeddings = prof.embeddings[-max_history:]
            prof.embedding = np.mean(np.stack(prof.embeddings), axis=0).astype(np.float32)
            mean, std, count = _compute_calibration(prof.embeddings)
            prof.calib_mean = mean
            prof.calib_std = std
            prof.calib_count = count
            prof.last_seen_at = time.time()
            self._save_profile(prof)

    def update_last_seen(self, user_id: str) -> None:
        with self._lock:
            row = self._conn.execute(
                "SELECT last_seen_at FROM voice_profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
            if not row:
                return
            now = time.time()
            if (now - float(row["last_seen_at"])) < 300.0:
                return
            self._conn.execute(
                "UPDATE voice_profiles SET last_seen_at = ? WHERE user_id = ?",
                (now, user_id),
            )
            self._conn.commit()

    def match(self, embedding: np.ndarray) -> Optional[Tuple[VoiceProfile, float, float]]:
        with self._lock:
            rows = self._conn.execute("SELECT user_id FROM voice_profiles").fetchall()
            if not rows:
                return None
            best_prof = None
            best_score = -1.0
            best_avg = -1.0
            for r in rows:
                prof = self._load_profile(r["user_id"])
                if not prof:
                    continue
                emb_list = prof.embeddings if prof.embeddings else [prof.embedding]
                score = max(_cosine_sim(embedding, e) for e in emb_list)
                avg_score = _cosine_sim(embedding, prof.embedding)
                if score > best_score:
                    best_score = score
                    best_prof = prof
                    best_avg = avg_score
            if best_prof is None:
                return None
            return best_prof, float(best_score), float(best_avg)

    def compact(self) -> int:
        """No-op for SQLite (data is always compact). Returns profile count."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM voice_profiles").fetchone()
            return row[0] if row else 0

    def get_profile(self, user_id: str) -> Optional[VoiceProfile]:
        """Public lookup by canonical ``user_id``.

        The legacy in-memory store exposed ``_profiles`` as a public-ish dict
        and downstream code (``commands_link``, ``tool_dispatch``, status
        renderers) read it directly. This method preserves that ergonomic
        without leaking the SQLite row layout.
        """
        return self._load_profile(user_id)

    def count(self) -> int:
        """Number of enrolled voice profiles (cheap COUNT(*) wrapper)."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM voice_profiles").fetchone()
            return int(row[0]) if row else 0

    def has_any(self) -> bool:
        """True iff at least one voice profile is enrolled."""
        return self.count() > 0

    def clear_all(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM voice_embeddings")
            self._conn.execute("DELETE FROM voice_profiles")
            self._conn.commit()


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return -1.0
    a_n = a / (np.linalg.norm(a) + 1e-8)
    b_n = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a_n, b_n))


def _compute_calibration(embeddings: List[np.ndarray]) -> Tuple[Optional[float], Optional[float], int]:
    if not embeddings or len(embeddings) < 2:
        return None, None, len(embeddings)
    sims: List[float] = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sims.append(_cosine_sim(embeddings[i], embeddings[j]))
    if not sims:
        return None, None, len(embeddings)
    mean = float(np.mean(sims))
    std = float(np.std(sims))
    return mean, std, len(embeddings)
