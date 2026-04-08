from __future__ import annotations
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import hashlib

from .schemas import MemoryItem
from .utils import normalize_key, normalize_value, clamp, fuzzy_value_match
from config import (
    RAG_ENABLED,
    RAG_CHROMA_DIR,
    RAG_EMBED_MODEL,
    RAG_DEBUG,
    RAG_MIN_SCORE,
    RAG_RECENCY_DAYS,
    RAG_RECENCY_WEIGHT,
    RAG_TOP_K,
    RAG_ASYNC_UPSERT,
    SESSION_SUMMARY_MAX_CHARS,
    IDENTITY_MAP_PATH,
)
from .embeddings import MemoryEmbedder, build_embedding_text

import threading
from concurrent.futures import ThreadPoolExecutor

class MemoryStore:
    """
    Tier B store:
    - JSONL per user
    - in-memory index of latest values for (mtype,key)
    """

    def __init__(self, root_dir: str) -> None:
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index: Dict[str, Dict[Tuple[str, str], Dict[str, Any]]] = {}
        self._lock = threading.RLock()
        try:
            self._repair_legacy_filenames()
        except Exception:
            pass
        try:
            self._auto_merge_discord_aliases(IDENTITY_MAP_PATH)
        except Exception:
            pass
        self._embedder: Optional[MemoryEmbedder] = None
        self._embed_executor: Optional[ThreadPoolExecutor] = None
        self._embed_lock: Optional[threading.Lock] = None
        if RAG_ENABLED:
            try:
                self._embedder = MemoryEmbedder(
                    model_name=RAG_EMBED_MODEL,
                    chroma_dir=RAG_CHROMA_DIR,
                )
                self._embed_lock = threading.Lock()
                if RAG_ASYNC_UPSERT:
                    self._embed_executor = ThreadPoolExecutor(max_workers=1)
            except Exception:
                self._embedder = None
                self._embed_executor = None
                self._embed_lock = None
    

    def _path(self, user_id: str) -> Path:
        discord_path = self._discord_path_from_user_id(user_id)
        if discord_path is not None:
            return discord_path
        safe = self._normalize_user_id_for_path(user_id)
        # Windows-safe filenames (avoid colon/ADS and invalid chars)
        safe = re.sub(r"[<>:\"/\\\\|?*\\x00-\\x1F]", "_", safe)
        safe = safe.strip(" .") or "default"
        return self.root / f"{safe}.jsonl"

    def _discord_path_from_user_id(self, user_id: str) -> Optional[Path]:
        safe = (user_id or "").strip()
        if not safe:
            return None
        safe = safe.replace("\ufeff", "").replace("\x00", "")
        digits = re.findall(r"\d{12,20}", safe)
        if digits:
            return self.root / f"discord_{digits[0]}.jsonl"
        letters_only = re.sub(r"[^a-z]", "", safe.lower())
        if "discord" in letters_only:
            digits = "".join(re.findall(r"\d", safe))
            if len(digits) >= 12:
                return self.root / f"discord_{digits}.jsonl"
        return None

    def _normalize_user_id_for_path(self, user_id: str) -> str:
        safe = (user_id or "default").strip() or "default"
        safe = safe.replace("\ufeff", "").replace("\x00", "")
        long_digits = re.findall(r"\d{12,20}", safe)
        if long_digits:
            return f"discord:{long_digits[0]}"
        lower = safe.lower()
        letters_only = re.sub(r"[^a-z]", "", lower)
        if "discord" in letters_only:
            digits = "".join(re.findall(r"\d", safe))
            if digits:
                safe = f"discord:{digits}"
        return safe

    def _next_backup_path(self, p: Path) -> Path:
        base = p.with_suffix(p.suffix + ".bak")
        if not base.exists():
            return base
        for i in range(2, 100):
            cand = p.with_suffix(p.suffix + f".bak{i}")
            if not cand.exists():
                return cand
        return base

    def _auto_merge_discord_aliases(self, identity_map_path: str) -> None:
        if not identity_map_path:
            return
        path = Path(identity_map_path)
        if not path.exists():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        aliases = data.get("aliases", {})
        if not isinstance(aliases, dict):
            return
        for alias, canonical in aliases.items():
            alias = str(alias).strip()
            canonical = str(canonical).strip()
            if not alias.startswith("discord:"):
                continue
            if not canonical or canonical == alias:
                continue
            src = self._path(alias)
            if not src.exists():
                continue
            self.merge_user_files(alias, canonical, keep_source=True)

    def _repair_legacy_filenames(self, *, debug: bool = False) -> tuple[int, int, int, list[dict]]:
        moved_files = 0
        skipped = 0
        errors = 0
        details: list[dict] = []
        for p in self.root.glob("*.jsonl"):
            if not p.is_file():
                continue
            line_groups: Dict[Path, List[str]] = {}
            parse_errors = 0
            try:
                with p.open("r", encoding="utf-8") as f:
                    for raw in f:
                        line = raw.strip()
                        if not line:
                            continue
                        line = line.lstrip("\ufeff").replace("\x00", "").strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except Exception:
                            parse_errors += 1
                            continue
                        user_id = str(obj.get("user_id", "") or "").strip()
                        if not user_id:
                            parse_errors += 1
                            continue
                        expected = self._path(user_id)
                        line_groups.setdefault(expected, []).append(line + "\n")
            except Exception:
                errors += 1
                if debug:
                    details.append({"file": p.name, "action": "error", "reason": "read_failed"})
                continue
            if not line_groups:
                errors += 1
                if debug:
                    details.append({"file": p.name, "action": "error", "reason": "parse_failed"})
                continue

            targets = list(line_groups.keys())
            needs_repair = parse_errors > 0 or len(targets) > 1 or (len(targets) == 1 and targets[0].name.lower() != p.name.lower())
            if not needs_repair:
                skipped += 1
                if debug:
                    only = targets[0]
                    details.append({
                        "file": p.name,
                        "action": "skip",
                        "reason": "already_correct",
                        "expected": only.name,
                    })
                continue

            try:
                temp_for_self: Optional[Path] = None
                p_lower = p.resolve().as_posix().lower()
                for target, lines in line_groups.items():
                    target_lower = target.resolve().as_posix().lower()
                    if target_lower == p_lower:
                        temp_for_self = p.with_suffix(p.suffix + ".repair.tmp")
                        with temp_for_self.open("w", encoding="utf-8") as dst:
                            for line in lines:
                                dst.write(line)
                    else:
                        with target.open("a", encoding="utf-8") as dst:
                            for line in lines:
                                dst.write(line)

                backup = self._next_backup_path(p)
                p.replace(backup)
                if temp_for_self and temp_for_self.exists():
                    temp_for_self.replace(p)
                moved_files += 1
                if debug:
                    details.append({
                        "file": p.name,
                        "action": "split" if len(targets) > 1 else "renamed",
                        "expected": ", ".join(sorted(t.name for t in targets)),
                        "reason": "parsed_with_errors" if parse_errors > 0 else "parsed_lines",
                    })
            except Exception:
                errors += 1
                if debug:
                    details.append({"file": p.name, "action": "error", "reason": "repair_failed"})
                continue
        return moved_files, skipped, errors, details

    def repair_legacy_filenames(self) -> int:
        moved, _, _, _ = self._repair_legacy_filenames()
        return moved

    def repair_legacy_filenames_debug(self) -> tuple[int, int, int, list[dict]]:
        return self._repair_legacy_filenames(debug=True)

    def split_mixed_file(self, filename: str) -> dict:
        name = (filename or "").strip()
        if not name:
            return {"ok": False, "reason": "missing_filename"}
        if not name.lower().endswith(".jsonl"):
            name += ".jsonl"
        p = self.root / name
        if not p.exists():
            return {"ok": False, "reason": "file_not_found"}

        line_groups: Dict[Path, List[str]] = {}
        parse_errors = 0
        try:
            with p.open("r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    line = line.lstrip("\ufeff").replace("\x00", "").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        parse_errors += 1
                        continue
                    user_id = str(obj.get("user_id", "") or "").strip()
                    if not user_id:
                        parse_errors += 1
                        continue
                    expected = self._path(user_id)
                    line_groups.setdefault(expected, []).append(line + "\n")
        except Exception:
            return {"ok": False, "reason": "read_failed"}

        if not line_groups:
            return {"ok": False, "reason": "parse_failed"}

        try:
            temp_for_self: Optional[Path] = None
            p_lower = p.resolve().as_posix().lower()
            for target, lines in line_groups.items():
                target_lower = target.resolve().as_posix().lower()
                if target_lower == p_lower:
                    temp_for_self = p.with_suffix(p.suffix + ".repair.tmp")
                    with temp_for_self.open("w", encoding="utf-8") as dst:
                        for line in lines:
                            dst.write(line)
                else:
                    with target.open("a", encoding="utf-8") as dst:
                        for line in lines:
                            dst.write(line)

            backup = self._next_backup_path(p)
            p.replace(backup)
            if temp_for_self and temp_for_self.exists():
                temp_for_self.replace(p)
        except Exception:
            return {"ok": False, "reason": "repair_failed"}

        return {
            "ok": True,
            "targets": [t.name for t in line_groups.keys()],
            "parse_errors": parse_errors,
            "backup": backup.name,
        }

    def inspect_file_user_ids(self, filename: str) -> dict:
        name = (filename or "").strip()
        if not name:
            return {"ok": False, "reason": "missing_filename"}
        if not name.lower().endswith(".jsonl"):
            name += ".jsonl"
        p = self.root / name
        if not p.exists():
            return {"ok": False, "reason": "file_not_found"}
        ids: Dict[str, int] = {}
        try:
            with p.open("r", encoding="utf-8") as f:
                for raw in f:
                    line = raw.strip()
                    if not line:
                        continue
                    line = line.lstrip("\ufeff").replace("\x00", "").strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    user_id = str(obj.get("user_id", "") or "").strip()
                    if not user_id:
                        continue
                    ids[user_id] = ids.get(user_id, 0) + 1
        except Exception:
            return {"ok": False, "reason": "read_failed"}
        items = []
        for uid, count in ids.items():
            normalized = self._normalize_user_id_for_path(uid)
            expected = self._path(uid).name
            items.append({
                "user_id": uid,
                "normalized": normalized,
                "count": count,
                "expected": expected,
            })
        return {"ok": True, "items": items}

    def cleanup_legacy_files(self, *, archive_dir: str = "_archive") -> dict:
        archive = self.root / archive_dir
        archive.mkdir(parents=True, exist_ok=True)
        moved: list[str] = []
        skipped: list[str] = []

        for p in self.root.glob("*.jsonl*"):
            if not p.is_file():
                continue
            name = p.name
            lower = name.lower()
            if re.search(r"\.bak\d*$", lower) or ".repair.tmp" in lower:
                target = archive / name
            elif re.match(r"^discord_+\.jsonl$", lower):
                # Legacy underscore file, archive it
                target = archive / name
            else:
                skipped.append(name)
                continue

            try:
                if target.exists():
                    target = archive / f"{name}.dup"
                p.replace(target)
                moved.append(name)
            except Exception:
                skipped.append(name)

        return {"moved": moved, "skipped": skipped, "archive": archive.as_posix()}
    def merge_user_files(self, from_user_id: str, to_user_id: str, *, keep_source: bool = True) -> bool:
        if not from_user_id or not to_user_id:
            return False
        src = self._path(from_user_id)
        dst = self._path(to_user_id)
        if not src.exists():
            return False
        if src.resolve().as_posix().lower() == dst.resolve().as_posix().lower():
            return False
        try:
            with src.open("r", encoding="utf-8") as fsrc, dst.open("a", encoding="utf-8") as fdst:
                for raw in fsrc:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        fdst.write(raw)
                        continue
                    obj["user_id"] = to_user_id
                    mtype = str(obj.get("mtype", "")).strip().lower()
                    key = str(obj.get("key", "")).strip()
                    if mtype and key:
                        obj["memory_id"] = self._memory_id(to_user_id, mtype, key)
                    fdst.write(json.dumps(obj, ensure_ascii=False) + "\n")
        except Exception:
            return False
        if keep_source:
            try:
                backup = self._next_backup_path(src)
                src.replace(backup)
            except Exception:
                pass
        else:
            try:
                src.unlink()
            except Exception:
                pass
        return True

    def _memory_id(self, user_id: str, mtype: str, key: str) -> str:
        raw = f"{user_id}|{mtype}|{normalize_key(key)}".encode("utf-8", errors="ignore")
        return "mem_" + hashlib.sha1(raw).hexdigest()[:16]
    
    def _is_expired(self, obj: Dict[str, Any], now: float) -> bool:
        ttl_days = int(obj.get("ttl_days", 0) or 0)
        if ttl_days <= 0:
            return False
        last_seen = float(obj.get("last_seen_at", obj.get("created_at", 0.0)) or 0.0)
        return (now - last_seen) > (ttl_days * 86400.0)

    def load_index(self, user_id: str) -> None:
        p = self._path(user_id)
        idx: Dict[Tuple[str, str], Dict[str, Any]] = {}
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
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
                    if not obj.get("memory_id"):
                        obj["memory_id"] = self._memory_id(user_id, mtype, key)
                    idx[(mtype, key)] = obj
        with self._lock:
            self._index[user_id] = idx

    def list_daily_summaries(self, user_id: str, *, day: str) -> List[Dict[str, Any]]:
        """
        Return all episodic_summary entries for a given day (in file order).
        """
        p = self._path(user_id)
        if not p.exists():
            return []
        items: List[Dict[str, Any]] = []
        key = f"daily_{day}"
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if str(obj.get("mtype", "")).strip().lower() != "episodic_summary":
                    continue
                if str(obj.get("key", "")).strip() != key:
                    continue
                items.append(obj)
        return items

    def list_daily_summaries_all(self, *, day: str) -> Dict[str, List[Dict[str, Any]]]:
        results: Dict[str, List[Dict[str, Any]]] = {}
        for p in self.root.glob("*.jsonl"):
            if not p.is_file():
                continue
            user_id = p.stem
            try:
                items = self.list_daily_summaries(user_id, day=day)
            except Exception:
                items = []
            if items:
                results[user_id] = items
        return results

    def peek(self, user_id: str, mtype: str, key: str) -> Dict[str, Any] | None:
        k = normalize_key(key)
        mt = (mtype or "").strip().lower()

        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            return self._index[user_id].get((mt, k))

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
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            for (omtype, _), obj in self._index[user_id].items():
                if omtype != mt:
                    continue
                existing_val = normalize_value(str(obj.get("value", "")))
                if not existing_val:
                    continue
                if existing_val == v_norm:
                    return True
                if existing_val in v_norm or v_norm in existing_val:
                    return True
                if fuzzy_value_match(existing_val, v_norm):
                    return True
        return False

    def has_same_value_any_type(
        self,
        user_id: str,
        value: str,
        *,
        types: Optional[List[str]] = None,
        exclude_mtype: Optional[str] = None,
    ) -> bool:
        v_norm = normalize_value(value)
        if not v_norm:
            return False
        types_set = {t.strip().lower() for t in (types or []) if t}
        exclude = (exclude_mtype or "").strip().lower()
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            for (omtype, _), obj in self._index[user_id].items():
                if exclude and omtype == exclude:
                    continue
                if types_set and omtype not in types_set:
                    continue
                existing_val = normalize_value(str(obj.get("value", "")))
                if not existing_val:
                    continue
                if existing_val == v_norm:
                    return True
                if existing_val in v_norm or v_norm in existing_val:
                    return True
                if fuzzy_value_match(existing_val, v_norm):
                    return True
        return False

    def upsert(self, item: MemoryItem) -> None:
        with self._lock:
            user_id = item.user_id
            if user_id not in self._index:
                self.load_index(user_id)
            key = normalize_key(item.key)
            mtype = (item.mtype or "").strip().lower()
            item.confidence = clamp(item.confidence, 0.0, 1.0)
            memory_id = self._memory_id(user_id, mtype, key)
            existing = self._index[user_id].get((mtype, key))
            now = time.time()
            if existing:
                old_val = str(existing.get("value", ""))
                old_conf = float(existing.get("confidence", 0.0))
                if mtype == "episodic_summary":
                    new_val = item.value
                else:
                    new_val = item.value[:200]
                new_conf = item.confidence
                # Update in-memory last_seen always (used for recency ordering)
                existing["last_seen_at"] = now
                # Decide if anything material changed
                material_change = False
                if old_val != new_val:
                    material_change = True
                if new_conf > old_conf:
                    material_change = True
                # (optional) treat these as material only if you want:
                # ttl/source/meta/evidence changes
                if int(existing.get("ttl_days", 0) or 0) != int(item.ttl_days):
                    material_change = True
                if str(existing.get("source", "")) != str(item.source):
                    material_change = True
                if existing.get("meta") != item.meta:
                    material_change = True
                if not material_change:
                    # IMPORTANT: do not append another JSONL line.
                    # This prevents duplicates/bloat across runs.
                    return
                # Apply updates
                existing.update(
                    {
                        "value": new_val,
                        "confidence": new_conf,
                        "evidence": item.evidence[:500],
                        "ttl_days": int(item.ttl_days),
                        "source": item.source,
                        "meta": item.meta,
                        "memory_id": existing.get("memory_id") or memory_id,
                    }
                )
                obj = existing
            else:
                new_val = item.value if mtype == "episodic_summary" else item.value[:200]
                obj = {
                    "id": item.id,
                    "user_id": item.user_id,
                    "mtype": mtype,
                    "key": key,
                    "value": new_val,
                    "confidence": item.confidence,
                    "evidence": item.evidence[:500],
                    "created_at": item.created_at,
                    "last_seen_at": item.last_seen_at,
                    "ttl_days": int(item.ttl_days),
                    "source": item.source,
                    "meta": item.meta,
                    "memory_id": memory_id,
                }
                self._index[user_id][(mtype, key)] = obj
            # append-only JSONL (only when material change or new)
            p = self._path(user_id)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        if self._embedder:
            meta = obj.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status == "provisional":
                return
            text = build_embedding_text(obj)
            def task():
                try:
                    if self._embed_lock:
                        with self._embed_lock:
                            self._embedder.upsert(
                                memory_id=obj.get("memory_id") or memory_id,
                                text=text,
                                metadata={"user_id": user_id, "mtype": mtype, "key": key},
                            )
                    else:
                        self._embedder.upsert(
                            memory_id=obj.get("memory_id") or memory_id,
                            text=text,
                            metadata={"user_id": user_id, "mtype": mtype, "key": key},
                        )
                except Exception:
                    pass
            if self._embed_executor:
                self._embed_executor.submit(task)
            else:
                task()
    
    def mark_deleted(self, user_id: str, mtype: str, key: str, *, reason: str = "user_request") -> bool:
        """
        Soft-delete a memory by marking its meta.status='deleted' and appending a JSONL line.
        Returns True if something was deleted, False if nothing matched.
        """
        mt = (mtype or "").strip().lower()
        k = normalize_key(key)
        if not mt or not k:
            return False

        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)

            existing = self._index[user_id].get((mt, k))
            if not existing:
                return False

            meta = existing.get("meta") or {}
            if not isinstance(meta, dict):
                meta = {}

            # already deleted
            if meta.get("status") == "deleted":
                return True

            now = time.time()
            meta2 = dict(meta)
            meta2.update({"status": "deleted", "delete_reason": reason, "deleted_at": now})

            existing.update(
                {
                    "last_seen_at": now,
                    "meta": meta2,
                    "source": "user",
                    "evidence": f"Deleted by user request ({reason})",
                    # keep value as-is for audit; render_context_block will skip it.
                }
            )

            # append tombstone record
            p = self._path(user_id)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(existing, ensure_ascii=False) + "\n")
        if self._embedder:
            mid = existing.get("memory_id") or self._memory_id(user_id, mt, k)
            def task():
                try:
                    if self._embed_lock:
                        with self._embed_lock:
                            self._embedder.delete(memory_id=mid)
                    else:
                        self._embedder.delete(memory_id=mid)
                except Exception:
                    pass
            if self._embed_executor:
                self._embed_executor.submit(task)
            else:
                task()
        return True

    # =========================================================================
    # Fuzzy search for natural language memory deletion
    # =========================================================================
    
    def _is_deleted(self, obj: Dict[str, Any]) -> bool:
        """Check if a memory item is soft-deleted."""
        meta = obj.get("meta") or {}
        if isinstance(meta, dict):
            return meta.get("status") == "deleted"
        return False

    def find_matches(
        self,
        user_id: str,
        query: str,
        *,
        mtype_hint: str | None = None,
        max_results: int = 5,
        include_deleted: bool = False,
    ) -> List[Tuple[float, str, str, Dict[str, Any]]]:
        """
        Fuzzy search over memory items.
        
        Args:
            user_id: User to search
            query: Natural language query (e.g., "hamburgers", "call me", "my name")
            mtype_hint: Optional type filter ("preference", "profile", etc.)
            max_results: Maximum matches to return
            include_deleted: Whether to include soft-deleted items
            
        Returns:
            List of (score, mtype, key, item_dict) tuples, sorted by score descending.
            Score is 0.0-1.0 where 1.0 is exact match.
        """
        import re
        
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            items = list(self._index[user_id].items())
        
        now = time.time()
        query_lower = (query or "").strip().lower()
        query_words = set(re.findall(r'\w+', query_lower))
        
        if not query_words:
            return []
        
        results: List[Tuple[float, str, str, Dict[str, Any]]] = []
        
        for (mtype, key), obj in items:
            # Skip expired
            if self._is_expired(obj, now):
                continue
            
            # Skip deleted unless requested
            if not include_deleted and self._is_deleted(obj):
                continue
            
            # Type filter
            if mtype_hint and mtype != mtype_hint.strip().lower():
                continue
            
            # Score calculation
            score = self._fuzzy_score(query_lower, query_words, mtype, key, obj)
            
            if score > 0.0:
                results.append((score, mtype, key, obj))
        
        # Sort by score descending
        results.sort(key=lambda x: x[0], reverse=True)
        return results[:max_results]
    
    def _fuzzy_score(
        self,
        query_lower: str,
        query_words: set,
        mtype: str,
        key: str,
        obj: Dict[str, Any],
    ) -> float:
        """
        Calculate fuzzy match score between query and memory item.
        Returns 0.0-1.0 where higher is better match.
        """
        import re
        
        value = str(obj.get("value", "")).lower()
        evidence = str(obj.get("evidence", "")).lower()
        key_lower = key.lower()
        key_norm = re.sub(r"[_\-]+", " ", key_lower)
        
        # Combine searchable text (include normalized key for better word overlap)
        searchable = f"{mtype} {key_lower} {key_norm} {value} {evidence}"
        searchable_words = set(re.findall(r'\w+', searchable))
        
        score = 0.0
        
        # Exact substring match in value (highest weight)
        if query_lower in value:
            score += 0.5
        
        # Exact substring match in key
        if query_lower in key_lower or query_lower in key_norm:
            score += 0.3
        
        # Word overlap (Jaccard-like)
        if query_words and searchable_words:
            overlap = len(query_words & searchable_words)
            union = len(query_words | searchable_words)
            word_score = overlap / union if union > 0 else 0.0
            score += word_score * 0.3
        
        # Partial word matching (for typos, stems)
        partial_matches = 0
        for qw in query_words:
            if len(qw) >= 3:
                for sw in searchable_words:
                    if qw in sw or sw in qw:
                        partial_matches += 1
                        break  # Only count once per query word
        if partial_matches > 0:
            score += min(partial_matches * 0.05, 0.15)
        
        # Cap at 1.0
        return min(score, 1.0)
    
    def fuzzy_delete(
        self,
        user_id: str,
        query: str,
        *,
        mtype_hint: str | None = None,
        min_score: float = 0.3,
        reason: str = "fuzzy_user_request",
    ) -> Tuple[bool, Dict[str, Any] | None]:
        """
        Find the best matching memory and delete it.
        
        Args:
            user_id: User ID
            query: Natural language description of what to delete
            mtype_hint: Optional type filter
            min_score: Minimum match score required (0.0-1.0)
            reason: Deletion reason for audit
            
        Returns:
            (success: bool, deleted_item: Optional[dict])
            - (True, item) if something was deleted
            - (False, None) if no match found above threshold
        """
        matches = self.find_matches(
            user_id,
            query,
            mtype_hint=mtype_hint,
            max_results=1,
            include_deleted=False,
        )
        
        if not matches:
            return (False, None)
        
        score, mtype, key, item = matches[0]
        
        if score < min_score:
            return (False, None)
        
        success = self.mark_deleted(user_id, mtype, key, reason=reason)
        
        if success:
            return (True, {"mtype": mtype, "key": key, "value": item.get("value", ""), "score": score})
        
        return (False, None)
    
    def query_recent(self, user_id: str, max_items: int) -> List[Dict[str, Any]]:
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            items = list(self._index[user_id].values())

        now = time.time()
        items = [x for x in items if not self._is_expired(x, now)]
        items.sort(key=lambda x: float(x.get("last_seen_at", 0.0)), reverse=True)
        return items[:max_items]

    def query_semantic(
        self,
        user_id: str,
        query: str,
        *,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if not self._embedder or not query.strip():
            return []
        top_k = top_k if top_k is not None else RAG_TOP_K
        min_score = min_score if min_score is not None else RAG_MIN_SCORE
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            items = self._index[user_id]
        if self._embed_lock:
            with self._embed_lock:
                hits = self._embedder.query(
                    query_text=query,
                    user_id=user_id,
                    top_k=max(1, top_k * 2),
                )
        else:
            hits = self._embedder.query(
                query_text=query,
                user_id=user_id,
                top_k=max(1, top_k * 2),
            )
        now = time.time()
        results: List[Dict[str, Any]] = []
        id_map: Dict[str, Dict[str, Any]] = {}
        for (mtype, key), obj in items.items():
            mid = str(obj.get("memory_id") or self._memory_id(user_id, mtype, key))
            id_map[mid] = obj
        if RAG_DEBUG:
            dbg_scores: List[Tuple[float, str]] = []
            for h in hits:
                dbg_scores.append((h.score, str(h.metadata.get("key", ""))))
            print(f"[RAG] query='{query}' raw_scores={dbg_scores[:10]}")
        for hit in hits:
            obj = id_map.get(str(hit.memory_id))
            if not obj:
                continue
            if self._is_expired(obj, now):
                continue
            meta = obj.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status in {"provisional", "deleted"}:
                continue
            boosted_score = hit.score
            if RAG_RECENCY_WEIGHT > 0 and RAG_RECENCY_DAYS > 0:
                last_seen = float(obj.get("last_seen_at", 0.0))
                age_days = max(0.0, (now - last_seen) / 86400.0)
                recency_score = max(0.0, 1.0 - (age_days / float(RAG_RECENCY_DAYS)))
                boosted_score = hit.score + (RAG_RECENCY_WEIGHT * recency_score)
            if boosted_score < min_score:
                continue
            obj2 = dict(obj)
            obj2["rag_score"] = hit.score
            obj2["rag_score_boosted"] = boosted_score
            results.append(obj2)
            if len(results) >= top_k:
                break
        return results

    def list_provisional(self, user_id: str, max_items: int) -> List[Dict[str, Any]]:
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            items = list(self._index[user_id].values())
        now = time.time()
        provisional: List[Dict[str, Any]] = []
        for it in items:
            if self._is_expired(it, now):
                continue
            meta = it.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status == "provisional":
                provisional.append(it)
        provisional.sort(key=lambda x: float(x.get("last_seen_at", 0.0)), reverse=True)
        return provisional[:max_items]

    def list_today(self, user_id: str, max_items: int) -> List[Dict[str, Any]]:
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            items = list(self._index[user_id].values())
        now = time.time()
        today = datetime.now().date()
        results: List[Dict[str, Any]] = []
        for it in items:
            if self._is_expired(it, now):
                continue
            meta = it.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status in {"provisional", "deleted"}:
                continue
            mtype = str(it.get("mtype", "")).strip().lower()
            if mtype in {"episodic_summary", "action_log"}:
                continue
            created_at = float(it.get("created_at", 0.0) or 0.0)
            if created_at <= 0:
                continue
            if datetime.fromtimestamp(created_at).date() != today:
                continue
            results.append(it)
        results.sort(key=lambda x: float(x.get("created_at", 0.0)))
        return results[:max_items]

    def list_today_provisional(self, user_id: str, max_items: int) -> List[Dict[str, Any]]:
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            items = list(self._index[user_id].values())
        now = time.time()
        today = datetime.now().date()
        results: List[Dict[str, Any]] = []
        for it in items:
            if self._is_expired(it, now):
                continue
            meta = it.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status != "provisional":
                continue
            created_at = float(it.get("created_at", 0.0) or 0.0)
            if created_at <= 0:
                continue
            if datetime.fromtimestamp(created_at).date() != today:
                continue
            results.append(it)
        results.sort(key=lambda x: float(x.get("created_at", 0.0)))
        return results[:max_items]

    def set_status(
        self,
        user_id: str,
        mtype: str,
        key: str,
        *,
        status: str,
        reason: str = "manual",
    ) -> bool:
        mt = (mtype or "").strip().lower()
        k = normalize_key(key)
        if not mt or not k:
            return False
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            existing = self._index[user_id].get((mt, k))
            if not existing:
                return False
            meta = existing.get("meta") or {}
            if not isinstance(meta, dict):
                meta = {}
            now = time.time()
            meta2 = dict(meta)
            meta2.update({"status": status, "status_reason": reason, "status_at": now})
            existing.update(
                {
                    "last_seen_at": now,
                    "meta": meta2,
                }
            )
            p = self._path(user_id)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(existing, ensure_ascii=False) + "\n")
        if self._embedder:
            mid = existing.get("memory_id") or self._memory_id(user_id, mt, k)
            def task():
                try:
                    if status == "confirmed":
                        text = build_embedding_text(existing)
                        if self._embed_lock:
                            with self._embed_lock:
                                self._embedder.upsert(
                                    memory_id=mid,
                                    text=text,
                                    metadata={"user_id": user_id, "mtype": mt, "key": k},
                                )
                        else:
                            self._embedder.upsert(
                                memory_id=mid,
                                text=text,
                                metadata={"user_id": user_id, "mtype": mt, "key": k},
                            )
                    elif status in {"deleted", "provisional"}:
                        if self._embed_lock:
                            with self._embed_lock:
                                self._embedder.delete(memory_id=mid)
                        else:
                            self._embedder.delete(memory_id=mid)
                except Exception:
                    pass
            if self._embed_executor:
                self._embed_executor.submit(task)
            else:
                task()
        return True

    def vacuum_user(self, user_id: str, *, keep_deleted: bool = False, keep_provisional: bool = True) -> int:
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            items = list(self._index[user_id].values())
        now = time.time()
        kept: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for obj in items:
            if self._is_expired(obj, now):
                continue
            meta = obj.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status == "deleted" and not keep_deleted:
                continue
            if status == "provisional" and not keep_provisional:
                continue
            mtype = str(obj.get("mtype", "")).strip().lower()
            key = normalize_key(str(obj.get("key", "")))
            if not mtype or not key:
                continue
            kept[(mtype, key)] = obj
        # rewrite file
        p = self._path(user_id)
        with p.open("w", encoding="utf-8") as f:
            for obj in kept.values():
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        with self._lock:
            self._index[user_id] = kept
        return len(kept)

    def vacuum_all(self, *, keep_deleted: bool = False, keep_provisional: bool = True) -> int:
        """
        Vacuum all user JSONL files under the memory root directory.
        Returns the total number of items kept across all users.
        """
        total = 0
        for p in self.root.glob("*.jsonl"):
            user_id = p.stem
            total += self.vacuum_user(
                user_id,
                keep_deleted=keep_deleted,
                keep_provisional=keep_provisional,
            )
        return total

    def render_context_block(
        self,
        user_id: str,
        max_items: int,
        *,
        semantic_items: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        recent = self.query_recent(user_id, max_items=max_items * 3)
        items = list(semantic_items or []) + recent
        if not items:
            return ""
        
        confirmed: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for it in items:
            meta = it.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status in {"provisional", "deleted"}:
                continue
            mid = str(it.get("memory_id") or self._memory_id(user_id, it.get("mtype",""), it.get("key","")))
            if mid in seen:
                continue
            seen.add(mid)
            confirmed.append(it)
        
        confirmed = confirmed[:max_items]
        if not confirmed:
            return ""
        
        lines = ["MEMORY (trusted user facts/preferences):"]
        for it in confirmed:
            lines.append(
                f"- [{it.get('mtype','note')}] {it.get('key','')}: {it.get('value','')} (conf={float(it.get('confidence',0.0)):.2f})"
            )
        return "\n".join(lines)

    def get_rag_index_state(self, user_id: str) -> Dict[str, Any]:
        if not self._embedder:
            return {"summary": "RAG embedder is not available."}
        if self._embed_lock:
            with self._embed_lock:
                state = self._embedder.read_index_state()
        else:
            state = self._embedder.read_index_state()
        users = state.get("users") if isinstance(state, dict) else {}
        user_state = users.get(user_id) if isinstance(users, dict) else {}
        with self._lock:
            if user_id not in self._index:
                self.load_index(user_id)
            items = list(self._index[user_id].values())
        total = len(items)
        provisional = 0
        deleted = 0
        for it in items:
            meta = it.get("meta") or {}
            status = meta.get("status") if isinstance(meta, dict) else None
            if status == "provisional":
                provisional += 1
            elif status == "deleted":
                deleted += 1
        confirmed = max(0, total - provisional - deleted)
        if self._embed_lock:
            with self._embed_lock:
                indexed_count = self._embedder.count(user_id=user_id)
        else:
            indexed_count = self._embedder.count(user_id=user_id)
        fp_summary = ""
        if isinstance(user_state, dict) and user_state:
            fp_summary = (
                f"offset={user_state.get('offset_bytes', 0)} "
                f"size={user_state.get('file_size_bytes', 0)} "
                f"mtime_ns={user_state.get('mtime_ns', 0)} "
                f"last_item_id={user_state.get('last_item_id', '')}"
            )
        dirty = False
        try:
            p = self._path(user_id)
            if p.exists() and isinstance(user_state, dict) and user_state:
                stat = p.stat()
                last_offset = int(user_state.get("offset_bytes", 0) or 0)
                if stat.st_size < last_offset:
                    dirty = True
                elif int(user_state.get("mtime_ns", 0) or 0) != getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)):
                    # semantic dirty: only if confirmed items exist after offset
                    with p.open("r", encoding="utf-8") as f:
                        try:
                            f.seek(last_offset)
                        except Exception:
                            f.seek(0)
                        while True:
                            line = f.readline()
                            if not line:
                                break
                            try:
                                obj = json.loads(line)
                            except Exception:
                                continue
                            meta = obj.get("meta") or {}
                            status = meta.get("status") if isinstance(meta, dict) else None
                            if status in {"provisional", "deleted"}:
                                continue
                            dirty = True
                            break
        except Exception:
            pass
        summary = (
            f"Index {'is' if not dirty else 'may be'} in sync. "
            f"Memories: {total} total, {confirmed} confirmed, {provisional} provisional, {deleted} deleted."
        )
        detail = (
            f"user={user_id} total={total} confirmed={confirmed} provisional={provisional} "
            f"deleted={deleted} indexed={indexed_count} dirty={dirty} model={RAG_EMBED_MODEL} "
            f"state={fp_summary}".strip()
        )
        return {"summary": summary, "detail": detail}

    def rebuild_rag_index(self, user_id: str) -> Tuple[bool, int]:
        if not self._embedder:
            return (False, 0)
        p = self._path(user_id)
        if not p.exists():
            return (False, 0)
        try:
            if self._embed_lock:
                with self._embed_lock:
                    self._embedder.delete_by_user(user_id=user_id)
            else:
                self._embedder.delete_by_user(user_id=user_id)
        except Exception:
            pass
        count = 0
        last_hash = ""
        last_item_id = ""
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                meta = obj.get("meta") or {}
                status = meta.get("status") if isinstance(meta, dict) else None
                if status in {"provisional", "deleted"}:
                    continue
                mtype = str(obj.get("mtype", "")).strip().lower()
                key = normalize_key(str(obj.get("key", "")))
                if not mtype or not key:
                    continue
                mid = str(obj.get("memory_id") or obj.get("id") or self._memory_id(user_id, mtype, key))
                text = build_embedding_text(obj)
                if not text:
                    continue
                if self._embed_lock:
                    with self._embed_lock:
                        self._embedder.upsert(
                            memory_id=mid,
                            text=text,
                            metadata={"user_id": user_id, "mtype": mtype, "key": key},
                        )
                else:
                    self._embedder.upsert(
                        memory_id=mid,
                        text=text,
                        metadata={"user_id": user_id, "mtype": mtype, "key": key},
                    )
                last_hash = hashlib.sha1(line.encode("utf-8", errors="ignore")).hexdigest()
                last_item_id = mid
                count += 1
            state = self._embedder.read_index_state()
            users = state.get("users") if isinstance(state, dict) else {}
            if isinstance(users, dict):
                stat = p.stat()
                users[user_id] = {
                    "offset_bytes": f.tell(),
                    "file_size_bytes": stat.st_size,
                    "mtime_ns": getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)),
                    "last_line_hash": last_hash,
                    "last_item_id": last_item_id,
                    "last_indexed_at": int(time.time()),
                }
                state["users"] = users
                self._embedder.write_index_state(state)
        return (True, count)
