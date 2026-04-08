from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None  # type: ignore

try:
    import chromadb
except Exception:
    chromadb = None  # type: ignore


@dataclass
class MemoryEmbeddingResult:
    memory_id: str
    score: float
    metadata: Dict[str, Any]


class MemoryEmbedder:
    def __init__(self, *, model_name: str, chroma_dir: str) -> None:
        if SentenceTransformer is None:
            raise RuntimeError("sentence-transformers not installed")
        if chromadb is None:
            raise RuntimeError("chromadb not installed")
        self._model = SentenceTransformer(model_name)
        self._client = chromadb.PersistentClient(path=str(Path(chroma_dir)))
        self._collection = self._client.get_or_create_collection(
            name="memory",
            metadata={"hnsw:space": "cosine"},
        )
        self._state_path = Path(chroma_dir) / "index_state.json"

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, normalize_embeddings=True)
        if isinstance(vectors, np.ndarray):
            vectors = vectors.tolist()
        return vectors  # type: ignore[return-value]

    def upsert(
        self,
        *,
        memory_id: str,
        text: str,
        metadata: Dict[str, Any],
    ) -> None:
        emb = self.embed_texts([text])[0]
        self._collection.upsert(
            ids=[memory_id],
            embeddings=[emb],
            metadatas=[metadata],
            documents=[text],
        )

    def delete(self, *, memory_id: str) -> None:
        self._collection.delete(ids=[memory_id])

    def query(
        self,
        *,
        query_text: str,
        user_id: str,
        top_k: int,
    ) -> List[MemoryEmbeddingResult]:
        if not query_text:
            return []
        emb = self.embed_texts([query_text])[0]
        res = self._collection.query(
            query_embeddings=[emb],
            n_results=max(1, top_k),
            where={"user_id": user_id},
        )
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        metadatas = (res.get("metadatas") or [[]])[0]
        results: List[MemoryEmbeddingResult] = []
        for mid, dist, meta in zip(ids, distances, metadatas):
            if mid is None or dist is None:
                continue
            score = 1.0 - float(dist)
            results.append(
                MemoryEmbeddingResult(
                    memory_id=str(mid),
                    score=score,
                    metadata=meta or {},
                )
            )
        return results

    def delete_by_user(self, *, user_id: str) -> None:
        if not user_id:
            return
        self._collection.delete(where={"user_id": user_id})

    def read_index_state(self) -> Dict[str, Any]:
        if not self._state_path.exists():
            return {"version": 2, "users": {}}
        try:
            return json.loads(self._state_path.read_text(encoding="utf-8"))
        except Exception:
            return {"version": 2, "users": {}}

    def write_index_state(self, state: Dict[str, Any]) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._state_path)

    def count(self, *, user_id: Optional[str] = None) -> Optional[int]:
        try:
            if user_id:
                return int(self._collection.count(where={"user_id": user_id}))
            return int(self._collection.count())
        except Exception:
            return None


def build_embedding_text(obj: Dict[str, Any]) -> str:
    mtype = str(obj.get("mtype", "")).strip()
    key = str(obj.get("key", "")).strip()
    value = str(obj.get("value", "")).strip()
    evidence = str(obj.get("evidence", "")).strip()
    parts = [p for p in [mtype, key, value, evidence] if p]
    return " | ".join(parts)
