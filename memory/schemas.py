from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Dict, Any, Optional
import time
import uuid

MemoryType = Literal["profile", "preference", "fact", "commitment", "action_log", "note", "episodic_summary", "moment"]

@dataclass
class MemoryItem:
    id: str
    user_id: str
    mtype: MemoryType
    key: str
    value: str
    confidence: float
    evidence: str
    created_at: float
    last_seen_at: float
    ttl_days: int
    source: str
    meta: Dict[str, Any]

    @staticmethod
    def new(
        *,
        user_id: str,
        mtype: MemoryType,
        key: str,
        value: str,
        confidence: float,
        evidence: str,
        ttl_days: int,
        source: str,
        meta: Optional[Dict[str, Any]] = None,
    ) -> "MemoryItem":
        now = time.time()
        return MemoryItem(
            id=f"mem_{uuid.uuid4().hex[:10]}",
            user_id=user_id,
            mtype=mtype,
            key=key,
            value=value,
            confidence=float(confidence),
            evidence=evidence,
            created_at=now,
            last_seen_at=now,
            ttl_days=int(ttl_days),
            source=source,
            meta=meta or {},
        )
