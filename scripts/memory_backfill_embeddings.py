from __future__ import annotations

import argparse
import hashlib
import time
import json
from pathlib import Path
from typing import Dict, Any

from config import RAG_CHROMA_DIR, RAG_EMBED_MODEL, RAG_ENABLED, MEMORY_DB_DIR
from memory.embeddings import MemoryEmbedder, build_embedding_text


def memory_id(user_id: str, mtype: str, key: str) -> str:
    raw = f"{user_id}|{mtype}|{key}".encode("utf-8", errors="ignore")
    return "mem_" + hashlib.sha1(raw).hexdigest()[:16]

def line_hash(line: str) -> str:
    return hashlib.sha1(line.encode("utf-8", errors="ignore")).hexdigest()

def file_fingerprint(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    return {
        "file_size_bytes": stat.st_size,
        "mtime_ns": getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)),
    }

def rescan_to_hash(file_path: Path, target_hash: str) -> int:
    if not target_hash:
        return 0
    with file_path.open("r", encoding="utf-8") as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line_hash(line.strip()) == target_hash:
                return f.tell()
    return 0

def rescan_to_id(file_path: Path, target_id: str, target_hash: str) -> int:
    if not target_id:
        return 0
    with file_path.open("r", encoding="utf-8") as f:
        while True:
            line = f.readline()
            if not line:
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            oid = str(obj.get("memory_id") or obj.get("id") or "")
            if oid == target_id:
                if target_hash and line_hash(line.strip()) != target_hash:
                    # hash mismatch, keep searching
                    continue
                return f.tell()
    return 0

def should_index(obj: Dict[str, Any]) -> bool:
    meta = obj.get("meta") or {}
    status = meta.get("status") if isinstance(meta, dict) else None
    return status not in {"provisional", "deleted"}


def index_user(file_path: Path, user_id: str, embedder: MemoryEmbedder) -> int:
    count = 0
    state = embedder.read_index_state()
    users = state.get("users") if isinstance(state, dict) else {}
    last_offset = 0
    last_hash = ""
    last_size = 0
    last_mtime = 0
    last_item_id = ""
    if isinstance(users, dict):
        user_state = users.get(user_id) or {}
        last_offset = int(user_state.get("offset_bytes", 0) or 0)
        last_hash = str(user_state.get("last_line_hash", "") or "")
        last_size = int(user_state.get("file_size_bytes", 0) or 0)
        last_mtime = int(user_state.get("mtime_ns", 0) or 0)
        last_item_id = str(user_state.get("last_item_id", "") or "")
    current_fp = file_fingerprint(file_path)
    if last_offset > 0:
        if current_fp["file_size_bytes"] < last_offset:
            last_offset = 0
        elif last_size != current_fp["file_size_bytes"] or last_mtime != current_fp["mtime_ns"]:
            # Try rescan by hash to find a safe offset
            last_offset = rescan_to_id(file_path, last_item_id, last_hash)
            if last_offset == 0:
                last_offset = rescan_to_hash(file_path, last_hash)
    with file_path.open("r", encoding="utf-8") as f:
        if last_offset > 0:
            try:
                f.seek(last_offset)
            except Exception:
                pass
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            if not should_index(obj):
                continue
            mtype = str(obj.get("mtype", "")).strip().lower()
            key = str(obj.get("key", "")).strip()
            if not mtype or not key:
                continue
            mid = obj.get("memory_id") or memory_id(user_id, mtype, key)
            text = build_embedding_text(obj)
            if not text:
                continue
            embedder.upsert(
                memory_id=mid,
                text=text,
                metadata={"user_id": user_id, "mtype": mtype, "key": key},
            )
            last_hash = line_hash(line)
            last_item_id = str(mid)
            count += 1
        try:
            if isinstance(users, dict):
                pos = f.tell()
                fp = file_fingerprint(file_path)
                users[user_id] = {
                    "offset_bytes": pos,
                    "file_size_bytes": fp["file_size_bytes"],
                    "mtime_ns": fp["mtime_ns"],
                    "last_line_hash": last_hash or "",
                    "last_item_id": last_item_id or "",
                    "last_indexed_at": int(time.time()),
                }
                state["users"] = users
            embedder.write_index_state(state)
        except Exception:
            pass
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill memory embeddings into Chroma.")
    ap.add_argument("--user", default="", help="User id to backfill (default: all users)")
    args = ap.parse_args()

    if not RAG_ENABLED:
        print("RAG is disabled. Set RIN_RAG_ENABLED=1 to enable.")
        return

    embedder = MemoryEmbedder(model_name=RAG_EMBED_MODEL, chroma_dir=RAG_CHROMA_DIR)
    root = Path(MEMORY_DB_DIR)
    if args.user:
        path = root / f"{args.user}.jsonl"
        if not path.exists():
            print(f"User file not found: {path}")
            return
        count = index_user(path, args.user, embedder)
        print(f"Indexed {count} memories for user {args.user}.")
        return

    total = 0
    for p in root.glob("*.jsonl"):
        user_id = p.stem
        total += index_user(p, user_id, embedder)
    print(f"Indexed {total} memories across all users.")


if __name__ == "__main__":
    main()
