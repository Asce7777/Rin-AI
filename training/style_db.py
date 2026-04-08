# training/style_db.py
"""
Style examples database for Rin's training pipeline.

Uses ChromaDB to store and retrieve curated "gold standard" responses
indexed by situation type and semantic similarity. Sources include:
  - Neuro-sama transcripts (imported via transcript_importer)
  - User-rated "good" responses from feedback
  - Manually curated examples

Used for:
  - Fine-tuning data augmentation
  - Runtime few-shot injection (Phase 4A)

Usage:
    db = StyleDB()
    db.add_example("greeting", "hey what's up", "Not much! Just vibing. What's going on with you?")
    examples = db.search("someone said hello", n=3)
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from training.data_collector import TRAINING_DATA_DIR


_COLLECTION_NAME = "rin_style_examples"
_lock = threading.RLock()


def _style_db_dir() -> str:
    return os.path.join(TRAINING_DATA_DIR, "style_chroma")


class StyleDB:
    """
    ChromaDB-backed database of curated style examples.

    Each example has:
      - situation_type: categorical tag (greeting, banter, emotional, gaming, etc.)
      - user_text: the user message / prompt
      - assistant_text: the ideal response
      - source: where it came from (neuro_transcript, rated_good, manual, etc.)
      - metadata: arbitrary extra fields
    """

    def __init__(self, persist_dir: Optional[str] = None):
        self._persist_dir = persist_dir or _style_db_dir()
        self._collection = None
        self._client = None

    def _ensure_collection(self):
        if self._collection is not None:
            return
        try:
            import chromadb
            self._client = chromadb.PersistentClient(path=self._persist_dir)
            self._collection = self._client.get_or_create_collection(
                name=_COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as e:
            print(f"[STYLE_DB] ChromaDB init error: {e}")
            raise

    def add_example(
        self,
        situation_type: str,
        user_text: str,
        assistant_text: str,
        *,
        source: str = "manual",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Add a style example. Returns the document ID."""
        import uuid
        with _lock:
            self._ensure_collection()
            doc_id = uuid.uuid4().hex
            doc_text = f"[{situation_type}] User: {user_text} | Assistant: {assistant_text}"
            meta = {
                "situation_type": situation_type,
                "user_text": user_text,
                "assistant_text": assistant_text,
                "source": source,
            }
            if metadata:
                meta.update({k: str(v) for k, v in metadata.items()})
            self._collection.add(
                ids=[doc_id],
                documents=[doc_text],
                metadatas=[meta],
            )
            return doc_id

    def add_examples_batch(
        self,
        examples: List[Dict[str, Any]],
    ) -> int:
        """Batch add examples. Each dict needs: situation_type, user_text, assistant_text."""
        import uuid
        with _lock:
            self._ensure_collection()
            ids = []
            docs = []
            metas = []
            for ex in examples:
                doc_id = uuid.uuid4().hex
                sit = ex.get("situation_type", "general")
                user = ex.get("user_text", "")
                asst = ex.get("assistant_text", "")
                source = ex.get("source", ex.get("source_type", "imported"))
                doc = f"[{sit}] User: {user} | Assistant: {asst}"
                meta = {
                    "situation_type": sit,
                    "user_text": user,
                    "assistant_text": asst,
                    "source": source,
                }
                ids.append(doc_id)
                docs.append(doc)
                metas.append(meta)

            if ids:
                # ChromaDB batch add in chunks of 500
                for i in range(0, len(ids), 500):
                    self._collection.add(
                        ids=ids[i:i+500],
                        documents=docs[i:i+500],
                        metadatas=metas[i:i+500],
                    )
            return len(ids)

    def search(
        self,
        query: str,
        n: int = 5,
        situation_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search for similar style examples.

        Returns list of dicts with: user_text, assistant_text, situation_type,
        source, score.
        """
        with _lock:
            self._ensure_collection()
            where_filter = None
            if situation_type:
                where_filter = {"situation_type": situation_type}

            try:
                results = self._collection.query(
                    query_texts=[query],
                    n_results=n,
                    where=where_filter,
                )
            except Exception:
                results = self._collection.query(
                    query_texts=[query],
                    n_results=n,
                )

            examples: List[Dict[str, Any]] = []
            if not results or not results.get("metadatas"):
                return examples

            metadatas = results["metadatas"][0]
            distances = results.get("distances", [[]])[0]

            for i, meta in enumerate(metadatas):
                dist = distances[i] if i < len(distances) else 1.0
                score = max(0.0, 1.0 - dist)
                examples.append({
                    "user_text": meta.get("user_text", ""),
                    "assistant_text": meta.get("assistant_text", ""),
                    "situation_type": meta.get("situation_type", ""),
                    "source": meta.get("source", ""),
                    "score": round(score, 3),
                })
            return examples

    def count(self) -> int:
        """Get total number of style examples."""
        with _lock:
            self._ensure_collection()
            return self._collection.count()

    def import_from_style_refs(self, data_dir: Optional[str] = None) -> int:
        """Import all style references from training_data/style_references/ into ChromaDB."""
        from training.exporter import load_style_references
        refs = load_style_references(data_dir)
        if not refs:
            print("[STYLE_DB] No style references found to import.")
            return 0
        count = self.add_examples_batch(refs)
        print(f"[STYLE_DB] Imported {count} style references into ChromaDB.")
        return count

    def import_from_feedback(
        self,
        data_dir: Optional[str] = None,
        min_rating: int = 1,
    ) -> int:
        """Import positively-rated responses from feedback as style examples."""
        from training.exporter import load_feedback
        feedback = load_feedback(data_dir)
        examples = []
        for fb in feedback:
            if fb.get("rating", 0) >= min_rating:
                user = fb.get("user_text", "")
                asst = fb.get("assistant_text", "")
                if user and asst:
                    examples.append({
                        "situation_type": "rated_good",
                        "user_text": user,
                        "assistant_text": asst,
                        "source": "rated_feedback",
                    })
        if not examples:
            print("[STYLE_DB] No positively-rated feedback to import.")
            return 0
        count = self.add_examples_batch(examples)
        print(f"[STYLE_DB] Imported {count} rated examples into ChromaDB.")
        return count

    def get_few_shot_examples(
        self,
        user_text: str,
        n: int = 3,
        min_score: float = 0.3,
    ) -> str:
        """
        Get formatted few-shot examples for injection into the system prompt.

        Returns a formatted string block ready for prompt insertion.
        """
        results = self.search(user_text, n=n)
        if not results:
            return ""
        good_results = [r for r in results if r["score"] >= min_score]
        if not good_results:
            return ""

        lines = ["STYLE EXAMPLES (respond in a similar tone and style):"]
        for i, r in enumerate(good_results, 1):
            lines.append(f"  Example {i}:")
            lines.append(f"    User: {r['user_text']}")
            lines.append(f"    Rin: {r['assistant_text']}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_db: Optional[StyleDB] = None


def get_style_db() -> StyleDB:
    global _db
    if _db is None:
        _db = StyleDB()
    return _db


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Manage Rin's style examples database")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("import-refs", help="Import style references into ChromaDB")
    sub.add_parser("import-feedback", help="Import rated feedback into ChromaDB")
    sub.add_parser("count", help="Show number of style examples")

    search_p = sub.add_parser("search", help="Search for similar examples")
    search_p.add_argument("query", help="Search query")
    search_p.add_argument("-n", type=int, default=5)

    add_p = sub.add_parser("add", help="Manually add a style example")
    add_p.add_argument("--type", default="general", help="Situation type")
    add_p.add_argument("--user", required=True, help="User text")
    add_p.add_argument("--assistant", required=True, help="Assistant response")

    args = parser.parse_args()
    db = StyleDB()

    if args.command == "import-refs":
        db.import_from_style_refs()
    elif args.command == "import-feedback":
        db.import_from_feedback()
    elif args.command == "count":
        print(f"Style examples: {db.count()}")
    elif args.command == "search":
        results = db.search(args.query, n=args.n)
        for r in results:
            print(f"  [{r['situation_type']}] score={r['score']} source={r['source']}")
            print(f"    User: {r['user_text']}")
            print(f"    Rin:  {r['assistant_text']}")
            print()
    elif args.command == "add":
        doc_id = db.add_example(args.type, args.user, args.assistant, source="manual")
        print(f"Added: {doc_id}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
