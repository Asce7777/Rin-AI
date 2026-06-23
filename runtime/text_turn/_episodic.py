"""Episodic (daily / weekly) summary persistence.

Extracted from the tail of `process_text_turn`, where the background
session-summary thread was responsible for (a) computing the updated session
summary and (b) writing the cleaned bullet list into `episodic_summary`
memory keyed by day and ISO week. The storage half lives here now so
`_core.py` doesn't have to carry `MemoryItem` construction for two different
cadences inline.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict

from memory import MemoryStore
from memory.schemas import MemoryItem


def _store_period(
    mem_store: MemoryStore,
    *,
    user_id: str,
    period: str,
    key: str,
    value: str,
    ttl_days: int,
    evidence: str = "Session summary",
    extra_meta: Dict[str, Any] | None = None,
) -> None:
    """Upsert a single episodic summary, skipping if the value is unchanged."""
    existing = mem_store.peek(user_id, "episodic_summary", key)
    if existing and str(existing.get("value", "")) == value:
        return
    meta: Dict[str, Any] = {"period": period}
    if extra_meta:
        meta.update(extra_meta)
    item = MemoryItem.new(
        user_id=user_id,
        mtype="episodic_summary",
        key=key,
        value=value,
        confidence=1.0,
        evidence=evidence,
        ttl_days=ttl_days,
        source="system",
        meta=meta,
    )
    mem_store.upsert(item)


def write_daily_and_weekly_episodic(
    mem_store: MemoryStore,
    *,
    user_id: str,
    cleaned_summary: str,
    now_dt: datetime,
    ttl_days: int,
    daily_enabled: bool,
    weekly_enabled: bool,
) -> None:
    """Write today's daily summary and, if due, the weekly rollup.

    Safe to call repeatedly per turn: `_store_period` no-ops when the value
    for a given (mtype, key) hasn't changed, and the weekly rollup is
    skipped for the rest of the day after the first successful rollup.
    """
    if not cleaned_summary:
        return

    if daily_enabled:
        daily_key = f"daily_{now_dt.strftime('%Y-%m-%d')}"
        _store_period(
            mem_store,
            user_id=user_id,
            period="daily",
            key=daily_key,
            value=cleaned_summary,
            ttl_days=ttl_days,
        )

    if not weekly_enabled:
        return

    iso_year, iso_week, _ = now_dt.isocalendar()
    weekly_key = f"weekly_{iso_year}-W{iso_week:02d}"
    existing_weekly = mem_store.peek(user_id, "episodic_summary", weekly_key)
    today_str = now_dt.strftime("%Y-%m-%d")
    if (
        existing_weekly
        and (existing_weekly.get("meta") or {}).get("last_rollup_date") == today_str
    ):
        return

    daily_summaries: list[str] = []
    for i in range(7):
        day = (now_dt - timedelta(days=i)).strftime("%Y-%m-%d")
        dkey = f"daily_{day}"
        dobj = mem_store.peek(user_id, "episodic_summary", dkey)
        if dobj and dobj.get("value"):
            daily_summaries.append(f"{day}: {dobj.get('value')}")
    if not daily_summaries:
        return

    weekly_value = "Weekly rollup:\n- " + "\n- ".join(reversed(daily_summaries))
    item = MemoryItem.new(
        user_id=user_id,
        mtype="episodic_summary",
        key=weekly_key,
        value=weekly_value,
        confidence=1.0,
        evidence="Weekly rollup from daily summaries",
        ttl_days=ttl_days,
        source="system",
        meta={
            "period": "weekly",
            "rollup_from": "daily",
            "last_rollup_date": today_str,
        },
    )
    mem_store.upsert(item)
