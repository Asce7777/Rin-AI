"""Shared voice-embedding ops used by both entry points."""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def normalize_embedding(embedding: object) -> Optional[np.ndarray]:
    """Return a finite unit vector, or None for an unusable voiceprint."""
    if not isinstance(embedding, np.ndarray) or embedding.ndim != 1 or embedding.size < 2:
        return None
    if not np.issubdtype(embedding.dtype, np.number) or np.iscomplexobj(embedding):
        return None
    vector = embedding.astype(np.float64)
    if not np.all(np.isfinite(vector)):
        return None
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return (vector / norm).astype(np.float32)


def average_embeddings(embs: Iterable["np.ndarray"]) -> Optional["np.ndarray"]:
    """Average directions equally; never mix incompatible embedding spaces."""
    items = [normalized for e in embs if (normalized := normalize_embedding(e)) is not None]
    if not items:
        return None
    if any(e.shape != items[0].shape for e in items):
        return None
    return normalize_embedding(np.mean(np.stack(items), axis=0))
