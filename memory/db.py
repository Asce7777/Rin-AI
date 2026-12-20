"""SQLite-backed memory store for Rin.

Drop-in replacement for the JSONL-based MemoryStore with the same public API.
Uses WAL mode for concurrent reads and UPSERT for atomic writes.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schemas import MemoryItem
from .utils import normalize_key, normalize_value, clamp, default_ttl, fuzzy_value_match
from .embeddings import MemoryEmbedder, build_embedding_text
from config import (
    MEMORY_PROVISIONAL_PROMOTE_DAYS,
    RAG_ENABLED,
    RAG_CHROMA_DIR,
    RAG_EMBED_MODEL,
    RAG_DEBUG,
    RAG_MIN_SCORE,
    RAG_RECENCY_DAYS,
    RAG_RECENCY_WEIGHT,
    RAG_TOP_K,
    RAG_ASYNC_UPSERT,
    RAG_RECENT_FALLBACK,
    IDENTITY_MAP_PATH,
)

_SCHEMA_SQL = """\
CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    mtype TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    evidence TEXT DEFAULT '',
    created_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    ttl_days INTEGER NOT NULL DEFAULT 365,
    source TEXT DEFAULT '',
    status TEXT DEFAULT 'confirmed',
    meta_json TEXT DEFAULT '{}',
    UNIQUE(user_id, mtype, key)
);
CREATE INDEX IF NOT EXISTS idx_mem_user ON memories(user_id);
CREATE INDEX IF NOT EXISTS idx_mem_user_mtype ON memories(user_id, mtype);
CREATE INDEX IF NOT EXISTS idx_mem_status ON memories(user_id, status);
CREATE INDEX IF NOT EXISTS idx_mem_last_seen ON memories(last_seen_at);

CREATE TABLE IF NOT EXISTS mood_state (
    id TEXT PRIMARY KEY DEFAULT '__rin__',
    valence REAL DEFAULT 0.0,
    energy REAL DEFAULT 0.5,
    last_updated REAL DEFAULT 0.0,
    interaction_count INTEGER DEFAULT 0,
    reason TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS relationships (
    user_id TEXT PRIMARY KEY,
    familiarity REAL DEFAULT 0.0,
    banter_level REAL DEFAULT 0.0,
    trust_level REAL DEFAULT 0.0,
    last_interaction REAL DEFAULT 0.0,
    total_interactions INTEGER DEFAULT 0,
    dominant_tone TEXT DEFAULT 'neutral'
);

-- NOTE (audit REF-5): voice_profiles + voice_embeddings are owned by
-- ``voice/store.py`` (VoiceProfileStore._ensure_tables), and
-- identity_aliases is owned by ``runtime/identity.py``
-- (IdentityMap._ensure_tables). They share this SQLite file but their
-- DDL lives with the module that reads/writes them, so the duplicate
-- declarations were deleted from this schema.
"""


def _is_contained_duplicate(a: str, b: str) -> bool:
    """Substring duplicates only count for multi-word values.

    A bare containment check let a short existing value ("sushi") block every
    new fact that mentions it ("doesn't like sushi with mayo").
    """
    shorter, longer = sorted((a, b), key=len)
    return len(shorter.split()) >= 3 and shorter in longer


class MemoryStoreSQLite:
    """SQLite-backed memory store implementing the same API as MemoryStore."""

    def __init__(self, db_path: str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

        # RAG embedder is loaded lazily. Instantiating it pulls in
        # sentence-transformers + chromadb which takes ~15-20s on cold start;
        # doing that eagerly here would block main.py / discord_bot.py startup.
        # Instead we defer until first use (query or upsert), and prewarm it in
        # a background thread so it's usually ready by the time the first turn
        # happens.
        self._embedder: Optional[MemoryEmbedder] = None
        self._embed_executor: Optional[ThreadPoolExecutor] = None
        self._embed_lock: Optional[threading.Lock] = None
        self._embedder_init_lock = threading.Lock()
        self._embedder_init_failed = False
        if RAG_ENABLED:
            if RAG_ASYNC_UPSERT:
                self._embed_executor = ThreadPoolExecutor(max_workers=1)
            threading.Thread(
                target=self._ensure_embedder,
                kwargs={"warmup": True},
                daemon=True,
                name="memory-embedder-prewarm",
            ).start()
        if MEMORY_PROVISIONAL_PROMOTE_DAYS > 0:
            threading.Thread(
                target=self._promote_on_start,
                daemon=True,
                name="memory-promote-provisional",
            ).start()

    def _promote_on_start(self) -> None:
        try:
            n = self.promote_provisional(older_than_days=MEMORY_PROVISIONAL_PROMOTE_DAYS)
            if n:
                print(f"[MEMORY] auto-confirmed {n} provisional memories")
        except Exception as e:
            print(f"[MEMORY] provisional promotion failed: {e}")

    def promote_provisional(self, *, older_than_days: float) -> int:
        """Confirm provisional memories that went ``older_than_days`` without being rejected."""
        if older_than_days <= 0:
            return 0
        now = time.time()
        rows = self._exec(
            "SELECT * FROM memories WHERE status='provisional' AND created_at<=?",
            (now - older_than_days * 86400.0,),
        ).fetchall()
        promoted = 0
        for row in rows:
            d = self._row_to_dict(row)
            if self._is_expired(d, now):
                continue
            ttl = max(int(d.get("ttl_days") or 0), default_ttl(d.get("mtype", "")))
            with self._lock:
                self._conn.execute(
                    "UPDATE memories SET ttl_days=? WHERE memory_id=?", (ttl, d["memory_id"]),
                )
                self._conn.commit()
            if self.set_status(d["user_id"], d["mtype"], d["key"], status="confirmed", reason="auto_promoted"):
                promoted += 1
        return promoted

    def _ensure_embedder(self, *, warmup: bool = False) -> Optional[MemoryEmbedder]:
        """Load the RAG embedder on first use (or prewarm in the background).

        Returns None if RAG is disabled or the load has previously failed, so
        call sites can early-return without additional guards.
        """
        if not RAG_ENABLED or self._embedder_init_failed:
            return None
        if self._embedder is not None:
            return self._embedder
        with self._embedder_init_lock:
            if self._embedder is not None:
                return self._embedder
            if self._embedder_init_failed:
                return None
            try:
                emb = MemoryEmbedder(
                    model_name=RAG_EMBED_MODEL,
                    chroma_dir=RAG_CHROMA_DIR,
                )
            except Exception as e:
                self._embedder_init_failed = True
                if not warmup:
                    print(f"[MEMORY] RAG embedder unavailable: {e}")
                return None
            self._embed_lock = threading.Lock()
            self._embedder = emb
            if warmup:
                print("[MEMORY] RAG embedder ready (prewarmed).")
            return self._embedder

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _memory_id(user_id: str, mtype: str, key: str) -> str:
        raw = f"{user_id}|{mtype}|{normalize_key(key)}".encode("utf-8", errors="ignore")
        return "mem_" + hashlib.sha1(raw).hexdigest()[:16]

    @staticmethod
    def _is_expired(row: dict, now: float) -> bool:
        ttl = int(row.get("ttl_days", 0) or 0)
        if ttl <= 0:
            return False
        last_seen = float(row.get("last_seen_at", row.get("created_at", 0.0)) or 0.0)
        return (now - last_seen) > (ttl * 86400.0)

    def _row_to_dict(self, row) -> Dict[str, Any]:
        if row is None:
            return {}
        d = dict(row)
        d["meta"] = json.loads(d.pop("meta_json", "{}") or "{}")
        return d

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def _rag_upsert(self, obj: Dict[str, Any], user_id: str, mtype: str, key: str) -> None:
        if not RAG_ENABLED or self._embedder_init_failed:
            return
        meta = obj.get("meta") or {}
        status = meta.get("status") if isinstance(meta, dict) else None
        if status == "provisional":
            return
        mid = obj.get("memory_id") or self._memory_id(user_id, mtype, key)
        text = build_embedding_text(obj)

        def task():
            emb = self._ensure_embedder()
            if emb is None:
                return
            try:
                if self._embed_lock:
                    with self._embed_lock:
                        emb.upsert(memory_id=mid, text=text, metadata={"user_id": user_id, "mtype": mtype, "key": key})
                else:
                    emb.upsert(memory_id=mid, text=text, metadata={"user_id": user_id, "mtype": mtype, "key": key})
            except Exception as e:
                print(f"[RAG] upsert failed user={user_id} mtype={mtype} key={key}: {e}")

        self._run_rag_task(task)

    def _run_rag_task(self, task) -> None:
        if self._embed_executor:
            try:
                self._embed_executor.submit(task)
                return
            except RuntimeError:
                # Interpreter shutting down (exit-time flush): index inline,
                # but only if the embedder is loaded — loading it now would
                # stall exit for ~15s.
                if self._embedder is None:
                    return
        task()

    def _rag_delete(self, memory_id: str) -> None:
        if not RAG_ENABLED or self._embedder_init_failed:
            return

        def task():
            emb = self._ensure_embedder()
            if emb is None:
                return
            try:
                if self._embed_lock:
                    with self._embed_lock:
                        emb.delete(memory_id=memory_id)
                else:
                    emb.delete(memory_id=memory_id)
            except Exception as e:
                print(f"[RAG] delete failed memory_id={memory_id}: {e}")

        self._run_rag_task(task)

    # ------------------------------------------------------------------
    # Core CRUD
    # ------------------------------------------------------------------

    def upsert(self, item: MemoryItem) -> None:
        user_id = item.user_id
        key = normalize_key(item.key)
        mtype = (item.mtype or "").strip().lower()
        item.confidence = clamp(item.confidence, 0.0, 1.0)
        memory_id = self._memory_id(user_id, mtype, key)
        now = time.time()

        new_val = item.value if mtype == "episodic_summary" else item.value[:200]
        evidence = item.evidence[:500]
        meta_json = json.dumps(item.meta or {}, ensure_ascii=False)

        with self._lock:
            existing = self._conn.execute(
                "SELECT * FROM memories WHERE user_id=? AND mtype=? AND key=?",
                (user_id, mtype, key),
            ).fetchone()

            if existing:
                ex = dict(existing)
                old_val = ex.get("value", "")
                old_conf = float(ex.get("confidence", 0.0))
                old_meta = ex.get("meta_json", "{}")
                material = (
                    old_val != new_val
                    or item.confidence > old_conf
                    or int(ex.get("ttl_days", 0) or 0) != int(item.ttl_days)
                    or ex.get("source", "") != item.source
                    or old_meta != meta_json
                )
                if not material:
                    self._conn.execute(
                        "UPDATE memories SET last_seen_at=? WHERE memory_id=?",
                        (now, ex["memory_id"]),
                    )
                    self._conn.commit()
                    return

                self._conn.execute(
                    """UPDATE memories SET value=?, confidence=?, evidence=?,
                       last_seen_at=?, ttl_days=?, source=?, meta_json=?, status=?
                       WHERE memory_id=?""",
                    (new_val, item.confidence, evidence, now, int(item.ttl_days),
                     item.source, meta_json,
                     (item.meta or {}).get("status", "confirmed"),
                     ex["memory_id"]),
                )
                self._conn.commit()
                obj = self._row_to_dict(
                    self._conn.execute("SELECT * FROM memories WHERE memory_id=?", (ex["memory_id"],)).fetchone()
                )
            else:
                self._conn.execute(
                    """INSERT INTO memories
                       (memory_id, user_id, mtype, key, value, confidence, evidence,
                        created_at, last_seen_at, ttl_days, source, status, meta_json)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (memory_id, user_id, mtype, key, new_val, item.confidence,
                     evidence, item.created_at, item.last_seen_at,
                     int(item.ttl_days), item.source,
                     (item.meta or {}).get("status", "confirmed"), meta_json),
                )
                self._conn.commit()
                obj = self._row_to_dict(
                    self._conn.execute("SELECT * FROM memories WHERE memory_id=?", (memory_id,)).fetchone()
                )

        self._rag_upsert(obj, user_id, mtype, key)

    def peek(self, user_id: str, mtype: str, key: str) -> Optional[Dict[str, Any]]:
        k = normalize_key(key)
        mt = (mtype or "").strip().lower()
        row = self._exec(
            "SELECT * FROM memories WHERE user_id=? AND mtype=? AND key=?",
            (user_id, mt, k),
        ).fetchone()
        return self._row_to_dict(row) if row else None

    def has_same_value(self, user_id: str, mtype: str, key: str, value: str) -> bool:
        obj = self.peek(user_id, mtype, key)
        if not obj:
            return False
        existing = str(obj.get("value", "")).strip()
        candidate = (value or "").strip()
        if existing == candidate:
            return True
        return fuzzy_value_match(existing, candidate)

    def has_same_value_any_key(self, user_id: str, mtype: str, value: str) -> bool:
        mt = (mtype or "").strip().lower()
        v_norm = normalize_value(value)
        if not mt or not v_norm:
            return False
        rows = self._exec(
            "SELECT value FROM memories WHERE user_id=? AND mtype=? AND status!='deleted'",
            (user_id, mt),
        ).fetchall()
        for row in rows:
            existing_val = normalize_value(str(row["value"]))
            if not existing_val:
                continue
            if existing_val == v_norm:
                return True
            if _is_contained_duplicate(existing_val, v_norm):
                return True
            if fuzzy_value_match(existing_val, v_norm):
                return True
        return False

    def has_same_value_any_type(
        self, user_id: str, value: str, *,
        types: Optional[List[str]] = None,
        exclude_mtype: Optional[str] = None,
    ) -> bool:
        v_norm = normalize_value(value)
        if not v_norm:
            return False
        sql = "SELECT mtype, value FROM memories WHERE user_id=? AND status!='deleted'"
        params: list = [user_id]
        if types:
            placeholders = ",".join("?" * len(types))
            sql += f" AND mtype IN ({placeholders})"
            params.extend(t.strip().lower() for t in types)
        if exclude_mtype:
            sql += " AND mtype!=?"
            params.append(exclude_mtype.strip().lower())
        rows = self._exec(sql, tuple(params)).fetchall()
        for row in rows:
            existing_val = normalize_value(str(row["value"]))
            if not existing_val:
                continue
            if existing_val == v_norm:
                return True
            if _is_contained_duplicate(existing_val, v_norm):
                return True
            if fuzzy_value_match(existing_val, v_norm):
                return True
        return False

    def mark_deleted(self, user_id: str, mtype: str, key: str, *, reason: str = "user_request") -> bool:
        mt = (mtype or "").strip().lower()
        k = normalize_key(key)
        if not mt or not k:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE user_id=? AND mtype=? AND key=?",
                (user_id, mt, k),
            ).fetchone()
            if not row:
                return False
            d = dict(row)
            meta = json.loads(d.get("meta_json", "{}") or "{}")
            if meta.get("status") == "deleted":
                return True
            now = time.time()
            meta.update({"status": "deleted", "delete_reason": reason, "deleted_at": now})
            self._conn.execute(
                "UPDATE memories SET status='deleted', meta_json=?, last_seen_at=?, evidence=? WHERE memory_id=?",
                (json.dumps(meta, ensure_ascii=False), now,
                 f"Deleted by user request ({reason})", d["memory_id"]),
            )
            self._conn.commit()
        self._rag_delete(d["memory_id"])
        return True

    def set_status(self, user_id: str, mtype: str, key: str, *, status: str, reason: str = "manual") -> bool:
        mt = (mtype or "").strip().lower()
        k = normalize_key(key)
        if not mt or not k:
            return False
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE user_id=? AND mtype=? AND key=?",
                (user_id, mt, k),
            ).fetchone()
            if not row:
                return False
            d = dict(row)
            meta = json.loads(d.get("meta_json", "{}") or "{}")
            now = time.time()
            meta.update({"status": status, "status_reason": reason, "status_at": now})
            self._conn.execute(
                "UPDATE memories SET status=?, meta_json=?, last_seen_at=? WHERE memory_id=?",
                (status, json.dumps(meta, ensure_ascii=False), now, d["memory_id"]),
            )
            self._conn.commit()

        mid = d["memory_id"]
        if RAG_ENABLED and not self._embedder_init_failed:
            if status == "confirmed":
                obj = self._row_to_dict(
                    self._exec("SELECT * FROM memories WHERE memory_id=?", (mid,)).fetchone()
                )
                self._rag_upsert(obj, user_id, mt, k)
            elif status in {"deleted", "provisional"}:
                self._rag_delete(mid)
        return True

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def query_recent(self, user_id: str, max_items: int) -> List[Dict[str, Any]]:
        now = time.time()
        rows = self._exec(
            "SELECT * FROM memories WHERE user_id=? AND status!='deleted' ORDER BY last_seen_at DESC",
            (user_id,),
        ).fetchall()
        results = []
        for row in rows:
            d = self._row_to_dict(row)
            if self._is_expired(d, now):
                continue
            results.append(d)
            if len(results) >= max_items:
                break
        return results

    def query_semantic(
        self, user_id: str, query: str, *,
        top_k: Optional[int] = None, min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if not query.strip():
            return []
        emb = self._ensure_embedder()
        if emb is None:
            return []
        top_k = top_k if top_k is not None else RAG_TOP_K
        if top_k <= 0:
            return []
        min_score = min_score if min_score is not None else RAG_MIN_SCORE
        if self._embed_lock:
            with self._embed_lock:
                hits = emb.query(query_text=query, user_id=user_id, top_k=max(1, top_k * 2))
        else:
            hits = emb.query(query_text=query, user_id=user_id, top_k=max(1, top_k * 2))

        now = time.time()
        results: List[Dict[str, Any]] = []
        if RAG_DEBUG:
            print(f"[RAG] query='{query}' raw_scores={[(h.score, h.metadata.get('key','')) for h in hits[:10]]}")
        if not hits:
            return results
        # Batch the SQLite fetch into a single IN-list query so we don't pay
        # one round trip per hit (audit LAT-5). Order is preserved by the
        # ``hits`` loop below using a memory_id -> row dict.
        hit_ids = [h.memory_id for h in hits]
        placeholders = ",".join("?" * len(hit_ids))
        try:
            rows = self._exec(
                f"SELECT * FROM memories WHERE user_id=? AND status='confirmed' AND memory_id IN ({placeholders})",
                (user_id, *hit_ids),
            ).fetchall()
        except Exception:
            rows = []
        rows_by_id = {row["memory_id"]: row for row in rows}
        for hit in hits:
            row = rows_by_id.get(hit.memory_id)
            if not row:
                continue
            d = self._row_to_dict(row)
            if self._is_expired(d, now):
                continue
            if d.get("meta", {}).get("status") in {"provisional", "deleted"}:
                continue
            boosted = hit.score
            if RAG_RECENCY_WEIGHT > 0 and RAG_RECENCY_DAYS > 0:
                last_seen = float(d.get("last_seen_at", 0.0))
                age_days = max(0.0, (now - last_seen) / 86400.0)
                recency = max(0.0, 1.0 - (age_days / float(RAG_RECENCY_DAYS)))
                boosted = hit.score + (RAG_RECENCY_WEIGHT * recency)
            if boosted < min_score:
                continue
            d["rag_score"] = hit.score
            d["rag_score_boosted"] = boosted
            results.append(d)
            if len(results) >= top_k:
                break
        return results

    def list_provisional(self, user_id: str, max_items: int) -> List[Dict[str, Any]]:
        now = time.time()
        rows = self._exec(
            "SELECT * FROM memories WHERE user_id=? AND status='provisional' ORDER BY last_seen_at DESC",
            (user_id,),
        ).fetchall()
        results = []
        for row in rows:
            d = self._row_to_dict(row)
            if self._is_expired(d, now):
                continue
            results.append(d)
            if len(results) >= max_items:
                break
        return results

    def list_today(self, user_id: str, max_items: int) -> List[Dict[str, Any]]:
        now = time.time()
        today = datetime.now().date()
        rows = self._exec(
            "SELECT * FROM memories WHERE user_id=? AND status='confirmed' AND mtype NOT IN ('episodic_summary','action_log') ORDER BY created_at",
            (user_id,),
        ).fetchall()
        results = []
        for row in rows:
            d = self._row_to_dict(row)
            if self._is_expired(d, now):
                continue
            created = float(d.get("created_at", 0.0) or 0.0)
            if created <= 0:
                continue
            if datetime.fromtimestamp(created).date() != today:
                continue
            results.append(d)
            if len(results) >= max_items:
                break
        return results

    def list_today_provisional(self, user_id: str, max_items: int) -> List[Dict[str, Any]]:
        now = time.time()
        today = datetime.now().date()
        rows = self._exec(
            "SELECT * FROM memories WHERE user_id=? AND status='provisional' ORDER BY created_at",
            (user_id,),
        ).fetchall()
        results = []
        for row in rows:
            d = self._row_to_dict(row)
            if self._is_expired(d, now):
                continue
            created = float(d.get("created_at", 0.0) or 0.0)
            if created <= 0:
                continue
            if datetime.fromtimestamp(created).date() != today:
                continue
            results.append(d)
            if len(results) >= max_items:
                break
        return results

    def list_daily_summaries(self, user_id: str, *, day: str) -> List[Dict[str, Any]]:
        key = f"daily_{day}"
        rows = self._exec(
            "SELECT * FROM memories WHERE user_id=? AND mtype='episodic_summary' AND key=? ORDER BY created_at",
            (user_id, key),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def list_daily_summaries_all(self, *, day: str) -> Dict[str, List[Dict[str, Any]]]:
        key = f"daily_{day}"
        rows = self._exec(
            "SELECT * FROM memories WHERE mtype='episodic_summary' AND key=? ORDER BY created_at",
            (key,),
        ).fetchall()
        results: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            d = self._row_to_dict(row)
            uid = d.get("user_id", "")
            results.setdefault(uid, []).append(d)
        return results

    # ------------------------------------------------------------------
    # Fuzzy search / delete
    # ------------------------------------------------------------------

    def find_matches(
        self, user_id: str, query: str, *,
        mtype_hint: Optional[str] = None, max_results: int = 5,
        include_deleted: bool = False,
    ) -> List[Tuple[float, str, str, Dict[str, Any]]]:
        sql = "SELECT * FROM memories WHERE user_id=?"
        params: list = [user_id]
        if not include_deleted:
            sql += " AND status!='deleted'"
        if mtype_hint:
            sql += " AND mtype=?"
            params.append(mtype_hint.strip().lower())
        rows = self._exec(sql, tuple(params)).fetchall()
        now = time.time()
        query_lower = (query or "").strip().lower()
        query_words = set(re.findall(r'\w+', query_lower))
        if not query_words:
            return []
        results: List[Tuple[float, str, str, Dict[str, Any]]] = []
        for row in rows:
            d = self._row_to_dict(row)
            if self._is_expired(d, now):
                continue
            mtype = d.get("mtype", "")
            key = d.get("key", "")
            score = self._fuzzy_score(query_lower, query_words, mtype, key, d)
            if score > 0.0:
                results.append((score, mtype, key, d))
        results.sort(key=lambda x: x[0], reverse=True)
        return results[:max_results]

    @staticmethod
    def _fuzzy_score(query_lower: str, query_words: set, mtype: str, key: str, obj: Dict[str, Any]) -> float:
        value = str(obj.get("value", "")).lower()
        evidence = str(obj.get("evidence", "")).lower()
        key_lower = key.lower()
        key_norm = re.sub(r"[_\-]+", " ", key_lower)
        searchable = f"{mtype} {key_lower} {key_norm} {value} {evidence}"
        searchable_words = set(re.findall(r'\w+', searchable))
        score = 0.0
        if query_lower in value:
            score += 0.5
        if query_lower in key_lower or query_lower in key_norm:
            score += 0.3
        if query_words and searchable_words:
            overlap = len(query_words & searchable_words)
            union = len(query_words | searchable_words)
            score += (overlap / union if union else 0.0) * 0.3
        partial = 0
        for qw in query_words:
            if len(qw) >= 3:
                for sw in searchable_words:
                    if qw in sw or sw in qw:
                        partial += 1
                        break
        if partial > 0:
            score += min(partial * 0.05, 0.15)
        return min(score, 1.0)

    def fuzzy_delete(
        self, user_id: str, query: str, *,
        mtype_hint: Optional[str] = None, min_score: float = 0.3,
        reason: str = "fuzzy_user_request",
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        matches = self.find_matches(user_id, query, mtype_hint=mtype_hint, max_results=1)
        if not matches:
            return (False, None)
        score, mtype, key, item = matches[0]
        if score < min_score:
            return (False, None)
        success = self.mark_deleted(user_id, mtype, key, reason=reason)
        if success:
            return (True, {"mtype": mtype, "key": key, "value": item.get("value", ""), "score": score})
        return (False, None)

    # ------------------------------------------------------------------
    # Context rendering
    # ------------------------------------------------------------------

    def render_context_block(
        self, user_id: str, max_items: int, *,
        semantic_items: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        # When RAG is on, trust the semantic ranker. Mixing in
        # ``query_recent`` (ordered by ``last_seen_at DESC``) caused
        # unrelated-but-recent facts like ``dog_name`` to be pinned in
        # the prompt for hours after a single mention, leading to spam
        # like Rin volunteering "Ellie still likes pretzels" mid-sushi
        # conversation. Set RIN_RAG_RECENT_FALLBACK=1 to restore the
        # legacy merge behavior.
        use_recent = (not RAG_ENABLED) or RAG_RECENT_FALLBACK or semantic_items is None
        if use_recent:
            recent = self.query_recent(user_id, max_items=max_items * 3)
            items = list(semantic_items or []) + recent
        else:
            items = list(semantic_items or [])
        if not items:
            return ""
        confirmed: List[Dict[str, Any]] = []
        seen: set = set()
        for it in items:
            meta = it.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status in {"provisional", "deleted"}:
                continue
            mid = str(it.get("memory_id") or self._memory_id(user_id, it.get("mtype", ""), it.get("key", "")))
            if mid in seen:
                continue
            seen.add(mid)
            confirmed.append(it)
        confirmed = confirmed[:max_items]
        if not confirmed:
            return ""
        lines = [
            "BACKGROUND FACTS (reference only if directly relevant to the current turn; "
            "do not proactively bring these up):",
        ]
        for it in confirmed:
            lines.append(
                f"- [{it.get('mtype','note')}] {it.get('key','')}: {it.get('value','')} (conf={float(it.get('confidence',0.0)):.2f})"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Vacuum / maintenance
    # ------------------------------------------------------------------

    def vacuum_user(self, user_id: str, *, keep_deleted: bool = False, keep_provisional: bool = True) -> int:
        conditions = ["user_id=?"]
        params: list = [user_id]
        if not keep_deleted:
            conditions.append("status!='deleted'")
        if not keep_provisional:
            conditions.append("status!='provisional'")
        where = " AND ".join(conditions)
        with self._lock:
            now = time.time()
            rows_before = self._conn.execute("SELECT COUNT(*) FROM memories WHERE user_id=?", (user_id,)).fetchone()[0]
            rows = self._conn.execute(f"SELECT * FROM memories WHERE {where}", tuple(params)).fetchall()
            keep_ids = []
            for row in rows:
                d = self._row_to_dict(row)
                if self._is_expired(d, now):
                    continue
                keep_ids.append(d["memory_id"])
            # Always reapply the SELECT's WHERE clause to the DELETE — see audit
            # BUG-7. The previous else-branch fallback ran an unfiltered DELETE
            # for the entire user, wiping (e.g.) soft-deleted rows even when
            # ``keep_deleted=True`` excluded them from vacuuming.
            if keep_ids:
                self._conn.execute(
                    f"DELETE FROM memories WHERE {where} AND memory_id NOT IN ({','.join('?' * len(keep_ids))})",
                    (*params, *keep_ids),
                )
            else:
                self._conn.execute(f"DELETE FROM memories WHERE {where}", tuple(params))
            self._conn.commit()

        # If vacuum actually deleted anything, rebuild the RAG index so
        # embeddings don't point at rows that no longer exist.
        if rows_before != len(keep_ids):
            try:
                self.rebuild_rag_index(user_id)
            except Exception as e:
                print(f"[RAG] rebuild after vacuum failed user={user_id}: {e}")
        return len(keep_ids)

    def vacuum_all(self, *, keep_deleted: bool = False, keep_provisional: bool = True) -> int:
        rows = self._exec("SELECT DISTINCT user_id FROM memories").fetchall()
        total = 0
        for row in rows:
            total += self.vacuum_user(row["user_id"], keep_deleted=keep_deleted, keep_provisional=keep_provisional)
        return total

    # ------------------------------------------------------------------
    # RAG index
    # ------------------------------------------------------------------

    def get_rag_index_state(self, user_id: str) -> Dict[str, Any]:
        emb = self._ensure_embedder()
        if emb is None:
            return {"summary": "RAG embedder is not available."}
        rows = self._exec("SELECT status, COUNT(*) as cnt FROM memories WHERE user_id=? GROUP BY status", (user_id,)).fetchall()
        total = sum(r["cnt"] for r in rows)
        status_counts = {r["status"]: r["cnt"] for r in rows}
        confirmed = status_counts.get("confirmed", 0)
        provisional = status_counts.get("provisional", 0)
        deleted = status_counts.get("deleted", 0)
        indexed = emb.count(user_id=user_id)
        summary = f"Memories: {total} total, {confirmed} confirmed, {provisional} provisional, {deleted} deleted, {indexed} indexed."
        return {"summary": summary, "detail": summary}

    def rebuild_rag_index(self, user_id: str) -> Tuple[bool, int]:
        emb = self._ensure_embedder()
        if emb is None:
            return (False, 0)
        try:
            if self._embed_lock:
                with self._embed_lock:
                    emb.delete_by_user(user_id=user_id)
            else:
                emb.delete_by_user(user_id=user_id)
        except Exception as e:
            # Continue anyway: upserts overwrite matching ids, but rows
            # deleted from SQLite may linger in the vector index, so
            # surface the failure instead of hiding it.
            print(f"[RAG] rebuild: failed to clear index for {user_id}: {e}")
        rows = self._exec(
            "SELECT * FROM memories WHERE user_id=? AND status='confirmed'",
            (user_id,),
        ).fetchall()

        # Batched encode + upsert (audit LAT-9). Previously this loop did
        # ``embed_texts([text])`` per row, paying full sentence-transformers
        # tokenizer overhead N times. Batches of 64 are a good middle
        # ground for CPU/GPU memory and latency.
        BATCH_SIZE = 64
        ids_buf: List[str] = []
        texts_buf: List[str] = []
        metas_buf: List[Dict[str, Any]] = []
        count = 0

        def _flush() -> int:
            nonlocal ids_buf, texts_buf, metas_buf
            if not ids_buf:
                return 0
            n = len(ids_buf)
            if self._embed_lock:
                with self._embed_lock:
                    emb.upsert_many(memory_ids=ids_buf, texts=texts_buf, metadatas=metas_buf)
            else:
                emb.upsert_many(memory_ids=ids_buf, texts=texts_buf, metadatas=metas_buf)
            ids_buf = []
            texts_buf = []
            metas_buf = []
            return n

        for row in rows:
            d = self._row_to_dict(row)
            mtype = d.get("mtype", "")
            key = d.get("key", "")
            mid = d.get("memory_id") or self._memory_id(user_id, mtype, key)
            text = build_embedding_text(d)
            if not text:
                continue
            ids_buf.append(mid)
            texts_buf.append(text)
            metas_buf.append({"user_id": user_id, "mtype": mtype, "key": key})
            if len(ids_buf) >= BATCH_SIZE:
                count += _flush()
        count += _flush()
        return (True, count)

    # ------------------------------------------------------------------
    # Compatibility / migration helpers
    # ------------------------------------------------------------------

    # NOTE: ``load_index`` (no-op for SQLite) was removed — see audit §4.
    # ``repair_legacy_filenames`` / ``repair_legacy_filenames_debug``
    # (which always returned 0 / empty) were also removed; their Discord
    # admin commands and CLI call sites are gone.

    def merge_user_files(self, from_user_id: str, to_user_id: str, *, keep_source: bool = True) -> bool:
        """Merge memories from one user to another.

        After the SQL merge the RAG index is rebuilt for the target user so
        that semantic search over `to_user_id` sees the newly migrated rows.
        The source user's RAG index is left alone when `keep_source` is
        true, and cleared + rebuilt empty otherwise.
        """
        if from_user_id == to_user_id:
            return True
        with self._lock:
            rows = self._conn.execute("SELECT * FROM memories WHERE user_id=?", (from_user_id,)).fetchall()
            for row in rows:
                d = self._row_to_dict(row)
                d["user_id"] = to_user_id
                new_mid = self._memory_id(to_user_id, d["mtype"], d["key"])
                try:
                    self._conn.execute(
                        """INSERT OR REPLACE INTO memories
                           (memory_id,user_id,mtype,key,value,confidence,evidence,created_at,last_seen_at,ttl_days,source,status,meta_json)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (new_mid, to_user_id, d["mtype"], d["key"], d["value"],
                         d["confidence"], d.get("evidence", ""), d["created_at"],
                         d["last_seen_at"], d["ttl_days"], d.get("source", ""),
                         d.get("meta", {}).get("status", "confirmed"),
                         json.dumps(d.get("meta", {}), ensure_ascii=False)),
                    )
                except Exception:
                    continue
            if not keep_source:
                self._conn.execute("DELETE FROM memories WHERE user_id=?", (from_user_id,))
            self._conn.commit()

        try:
            self.rebuild_rag_index(to_user_id)
            if not keep_source:
                self.rebuild_rag_index(from_user_id)
        except Exception as e:
            print(f"[RAG] rebuild after merge failed from={from_user_id} to={to_user_id}: {e}")
        return True

    # ------------------------------------------------------------------
    # JSONL migration
    # ------------------------------------------------------------------

    @classmethod
    def migrate_from_jsonl(cls, jsonl_dir: str, db_path: str) -> "MemoryStoreSQLite":
        """Import all JSONL files into a new SQLite database."""
        store = cls(db_path)
        root = Path(jsonl_dir)
        if not root.exists():
            return store
        for p in root.glob("*.jsonl"):
            if not p.is_file():
                continue
            with p.open("r", encoding="utf-8") as f:
                seen: Dict[Tuple[str, str], Dict[str, Any]] = {}
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    mtype = str(obj.get("mtype", "")).strip().lower()
                    key = normalize_key(str(obj.get("key", "")))
                    if not mtype or not key:
                        continue
                    seen[(mtype, key)] = obj
                for (mtype, key), obj in seen.items():
                    user_id = str(obj.get("user_id", p.stem))
                    memory_id = str(obj.get("memory_id") or cls._memory_id(user_id, mtype, key))
                    meta = obj.get("meta") or {}
                    status = meta.get("status", "confirmed") if isinstance(meta, dict) else "confirmed"
                    meta_json = json.dumps(meta, ensure_ascii=False) if isinstance(meta, dict) else "{}"
                    try:
                        store._conn.execute(
                            """INSERT OR REPLACE INTO memories
                               (memory_id,user_id,mtype,key,value,confidence,evidence,
                                created_at,last_seen_at,ttl_days,source,status,meta_json)
                               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (memory_id, user_id, mtype, key,
                             str(obj.get("value", "")),
                             float(obj.get("confidence", 0.5)),
                             str(obj.get("evidence", "")),
                             float(obj.get("created_at", time.time())),
                             float(obj.get("last_seen_at", time.time())),
                             int(obj.get("ttl_days", 365)),
                             str(obj.get("source", "")),
                             status, meta_json),
                        )
                    except Exception:
                        continue
        store._conn.commit()
        print(f"[MEMORY] migrated JSONL from {jsonl_dir} to SQLite at {db_path}")
        return store
