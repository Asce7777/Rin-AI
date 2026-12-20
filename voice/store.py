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

from voice.ops import average_embeddings, normalize_embedding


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
    try:
        return np.frombuffer(blob, dtype=np.float32).copy()
    except (ValueError, TypeError):
        return np.array([], dtype=np.float32)


def _validated_embeddings(embeddings: List[np.ndarray]) -> List[np.ndarray]:
    if not embeddings:
        raise ValueError("embeddings_empty")
    result = []
    for embedding in embeddings:
        vector = normalize_embedding(embedding)
        if vector is None:
            raise ValueError("embedding_invalid")
        if result and vector.shape != result[0].shape:
            raise ValueError("embedding_dimension_mismatch: re-enroll using one voice backend")
        result.append(vector)
    return result


class VoiceProfileStore:
    """SQLite-backed voice profile store.

    When a legacy directory is provided, migrates voices.jsonl into an empty DB.
    Embeddings are stored as compact BLOBs instead of JSON text arrays.
    """

    def __init__(self, db_path: str, *, legacy_dir: Optional[str] = None) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.row_factory = sqlite3.Row
        self._ensure_tables()

        if legacy_dir is not None:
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
                emb_arr = normalize_embedding(np.array(emb, dtype=np.float32))
                if emb_arr is None:
                    continue
                emb_list_raw = obj.get("embeddings") or []
                embeddings = []
                if isinstance(emb_list_raw, list):
                    for item in emb_list_raw:
                        try:
                            arr = normalize_embedding(np.array(item, dtype=np.float32))
                            if arr is not None and arr.shape == emb_arr.shape:
                                embeddings.append(arr)
                        except Exception:
                            continue
                if not embeddings:
                    embeddings = [emb_arr]
                emb_arr = average_embeddings(embeddings)
                if emb_arr is None:
                    continue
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
        embeddings = [e for r in emb_rows if (e := normalize_embedding(_blob_to_emb(r["embedding"]))) is not None]
        main_emb = normalize_embedding(_blob_to_emb(row["embedding"]))
        if main_emb is None and not embeddings:
            return None
        shape = main_emb.shape if main_emb is not None else embeddings[0].shape
        embeddings = [e for e in embeddings if e.shape == shape]
        if not embeddings:
            embeddings = [main_emb]
        main_emb = average_embeddings(embeddings)
        if main_emb is None:
            return None
        mean, std, count = _compute_calibration(embeddings)
        return VoiceProfile(
            user_id=row["user_id"],
            name=row["name"],
            embedding=main_emb,
            embeddings=embeddings,
            created_at=float(row["created_at"]),
            last_seen_at=float(row["last_seen_at"]),
            calib_mean=mean,
            calib_std=std,
            calib_count=count,
        )

    def _save_profile(self, prof: VoiceProfile) -> None:
        with self._conn:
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

    def add_profile(self, name: str, embedding: np.ndarray, *, embeddings: Optional[List[np.ndarray]] = None) -> VoiceProfile:
        clean = " ".join(name.strip().split())
        if not clean:
            raise ValueError("name_empty")
        samples = _validated_embeddings(embeddings if embeddings is not None else [embedding])
        emb = average_embeddings(samples)
        if emb is None:
            raise ValueError("embeddings_inconsistent")
        with self._lock:
            user_id = self._normalize_user_id(clean)
            now = time.time()
            mean, std, count = _compute_calibration(samples)
            prof = VoiceProfile(
                user_id=user_id, name=clean, embedding=emb,
                embeddings=samples, created_at=now, last_seen_at=now,
                calib_mean=mean, calib_std=std, calib_count=count,
            )
            self._save_profile(prof)
            return prof

    def upsert_profile_with_id(
        self, user_id: str, name: str, embeddings: List[np.ndarray], *, replace_existing: bool = False,
    ) -> VoiceProfile:
        clean_name = " ".join(name.strip().split()) if name else user_id
        if not user_id:
            raise ValueError("user_id_empty")
        emb_list = _validated_embeddings(embeddings)
        with self._lock:
            prof = self._load_profile(user_id)
            now = time.time()
            if prof is None or replace_existing:
                emb_avg = average_embeddings(emb_list)
                if emb_avg is None:
                    raise ValueError("embeddings_inconsistent")
                mean, std, count = _compute_calibration(emb_list)
                prof = VoiceProfile(
                    user_id=user_id, name=clean_name, embedding=emb_avg,
                    embeddings=emb_list, created_at=prof.created_at if prof is not None else now, last_seen_at=now,
                    calib_mean=mean, calib_std=std, calib_count=count,
                )
            else:
                if prof.embedding.shape != emb_list[0].shape:
                    raise ValueError("embedding_dimension_mismatch: re-enroll using one voice backend")
                prof.embeddings.extend(emb_list)
                prof.embedding = average_embeddings(prof.embeddings)
                if prof.embedding is None:
                    raise ValueError("embeddings_inconsistent")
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
        vector = normalize_embedding(embedding)
        if vector is None:
            return
        with self._lock:
            prof = self._load_profile(user_id)
            if not prof:
                return
            if prof.embedding.shape != vector.shape:
                return
            prof.embeddings.append(vector)
            if max_history > 0 and len(prof.embeddings) > max_history:
                prof.embeddings = prof.embeddings[-max_history:]
            prof.embedding = average_embeddings(prof.embeddings)
            if prof.embedding is None:
                return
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

    def match(self, embedding: np.ndarray, *, min_margin: float = 0.04) -> Optional[Tuple[VoiceProfile, float, float]]:
        """Return an unambiguous candidate; callers still enforce thresholds.

        Rank by the normalized profile centroid, not a single historical
        spike. Incompatible or corrupt profiles never participate.
        """
        vector = normalize_embedding(embedding)
        if vector is None:
            return None
        if not np.isfinite(min_margin) or min_margin < 0:
            raise ValueError("invalid_match_margin")
        with self._lock:
            rows = self._conn.execute("SELECT user_id FROM voice_profiles").fetchall()
            if not rows:
                return None
            candidates = []
            for r in rows:
                prof = self._load_profile(r["user_id"])
                if not prof or prof.embedding.shape != vector.shape:
                    continue
                emb_list = prof.embeddings if prof.embeddings else [prof.embedding]
                score = max(_cosine_sim(vector, e) for e in emb_list)
                avg_score = _cosine_sim(vector, prof.embedding)
                candidates.append((prof, float(score), float(avg_score)))
            if not candidates:
                return None
            candidates.sort(key=lambda candidate: (candidate[2], candidate[1]), reverse=True)
            best = candidates[0]
            if len(candidates) > 1 and best[2] - candidates[1][2] <= min_margin:
                return None
            return best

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
        with self._lock:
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
    a_n = normalize_embedding(a)
    b_n = normalize_embedding(b)
    if a_n is None or b_n is None or a_n.shape != b_n.shape:
        return -1.0
    return float(np.clip(np.dot(a_n, b_n), -1.0, 1.0))


def _compute_calibration(embeddings: List[np.ndarray]) -> Tuple[Optional[float], Optional[float], int]:
    unique = []
    for embedding in embeddings:
        vector = normalize_embedding(embedding)
        if vector is None or (unique and vector.shape != unique[0].shape):
            continue
        if not any(_cosine_sim(vector, other) > 0.9995 for other in unique):
            unique.append(vector)
    embeddings = unique
    if len(embeddings) < 3:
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
