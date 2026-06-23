"""Shared voice-embedding ops used by both entry points."""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def average_embeddings(embs: Iterable["np.ndarray"]) -> Optional["np.ndarray"]:
    """Return the mean of a list of 1-D embedding vectors, or None if empty.

    Non-ndarray or empty entries are skipped. Falls back to the first item
    if np.stack fails (e.g. shape mismatch).
    """
    items = [e for e in embs if isinstance(e, np.ndarray) and e.size > 0]
    if not items:
        return None
    try:
        return np.mean(np.stack(items), axis=0)
    except Exception:
        return items[0]
