# runtime/moments.py
"""Memorable-moment capture and recall ("inside jokes").

When a turn lands with high emotional energy (excited/playful tone, or the
user is audibly laughing), there's a chance the exchange gets stored as a
``moment`` memory. The spontaneous-interjection loop can later resurface a
random moment as a callback ("hey, remember when..."), which is one of the
strongest "she actually remembers hanging out with me" signals.
"""
from __future__ import annotations

import random
import re
import time
from typing import Optional

from memory.schemas import MemoryItem

_LAUGH_RE = re.compile(r"\b(lo+l|lmao+|rofl|ha(ha)+|he(he)+)\b", re.IGNORECASE)
_FUN_TONES = {"EXCITED", "PLAYFUL"}
# Capture probability when a turn qualifies — moments should feel rare
# enough to be special, not a log of every joke.
_CAPTURE_PROB = 0.35
_TTL_DAYS = 120


def maybe_capture_moment(
    mem_store,
    *,
    user_id: str,
    user_text: str,
    reply_text: str,
    tone_name: Optional[str],
    allow_persistence: bool = True,
) -> bool:
    """Store this exchange as a ``moment`` memory if it qualifies. Best-effort."""
    if not allow_persistence:
        return False
    user_text = (user_text or "").strip()
    reply_text = (reply_text or "").strip()
    if not user_id or len(user_text) < 8 or not reply_text:
        return False
    # Dark humor can coexist with sadness or frustration. A tone keyword
    # alone must not veto a shared joke; keep the original tone as context.
    funny = bool(_LAUGH_RE.search(user_text))
    if (tone_name or "").upper() not in _FUN_TONES and not funny:
        return False
    if random.random() > _CAPTURE_PROB:
        return False
    try:
        value = f'they said "{user_text[:100]}" and you replied "{reply_text[:80]}"'
        mem_store.upsert(MemoryItem.new(
            user_id=user_id,
            mtype="moment",
            key=f"moment_{int(time.time())}",
            value=value,
            confidence=0.8,
            evidence="auto-captured high-energy exchange",
            ttl_days=_TTL_DAYS,
            source="system",
            meta={"tone": (tone_name or "").upper() or "UNKNOWN"},
        ))
        print(f"[MOMENTS] captured: {value[:80]}")
        return True
    except Exception as e:
        print(f"[MOMENTS] capture failed: {e}")
        return False


def get_random_moment(mem_store, user_id: str) -> Optional[str]:
    """Return the value of a random stored moment for *user_id*, if any."""
    if not user_id:
        return None
    try:
        rows = mem_store.query_recent(user_id, 100)
        moments = [r for r in rows if r.get("mtype") == "moment" and r.get("value")]
        if not moments:
            return None
        return str(random.choice(moments)["value"])
    except Exception:
        return None
