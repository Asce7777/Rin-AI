from __future__ import annotations
import json
from typing import Any, Dict, Optional

def safe_json_loads(s: str) -> Optional[Dict[str, Any]]:
    if not s:
        return None
    s = s.strip()

    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Try to extract first {...}
    a = s.find("{")
    b = s.rfind("}")
    if a >= 0 and b > a:
        chunk = s[a:b+1]
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return None
    return None

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))

def normalize_key(k: str) -> str:
    return " ".join((k or "").strip().lower().split())


def normalize_value(v: str) -> str:
    return " ".join((v or "").strip().lower().split())


def _tokenize(s: str) -> set:
    """Split a normalized string into word-level tokens, stripping underscores."""
    return {t for t in s.replace("_", " ").split() if t}


def fuzzy_value_match(a: str, b: str, *, threshold: float = 0.75) -> bool:
    """Return True if two values are near-duplicates using Jaccard token overlap.

    Catches morphological variants like 'dislike_emojis' vs 'dislikes_emojis'.
    """
    na = normalize_value(a)
    nb = normalize_value(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    ta = _tokenize(na)
    tb = _tokenize(nb)
    if not ta or not tb:
        return False
    intersection = ta & tb
    union = ta | tb
    jaccard = len(intersection) / len(union)
    if jaccard >= threshold:
        return True
    # Also check prefix-based similarity: 'dislike' vs 'dislikes'
    for wa in ta:
        for wb in tb:
            if wa != wb and (wa.startswith(wb) or wb.startswith(wa)):
                if abs(len(wa) - len(wb)) <= 2:
                    intersection.add(wa)
    if not union:
        return False
    return len(intersection) / len(union) >= threshold