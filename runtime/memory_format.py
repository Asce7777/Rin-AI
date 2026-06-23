# runtime/memory_format.py
"""Memory display, filtering, and formatting helpers.

Provides functions for rendering memory lists, session highlights,
system status, and detecting memory-related meta requests.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from config import RAG_ENABLED

from runtime.text_utils import (
    normalize_text,
    normalize_summary_sentence,
    dedupe_key,
)


# Audit REF-4: ``memory_trigger_should_run`` previously had two
# implementations. The canonical one lives in ``nlu.parser``; we re-export
# it here to keep the public API of this module stable.
from nlu.parser import memory_trigger_should_run  # noqa: F401


def filter_visible_memories(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    visible: List[Dict[str, Any]] = []
    for it in items:
        meta = it.get("meta") or {}
        status = meta.get("status") if isinstance(meta, dict) else None
        if status == "deleted":
            continue
        if status == "provisional":
            continue
        visible.append(it)
    return visible


def format_memory_items(items: List[Dict[str, Any]], max_items: int) -> str:
    visible = filter_visible_memories(items)
    visible = [it for it in visible if str(it.get("mtype", "")).strip().lower() != "episodic_summary"]
    if not visible:
        return "I don't have any memories yet."
    visible = visible[:max_items]
    lines = ["Here are the most recent memories:"]
    for it in visible:
        lines.append(f"- [{it.get('mtype','note')}] {it.get('key','')}: {it.get('value','')}")
    return "\n".join(lines)


def format_today_items(items: List[Dict[str, Any]], max_items: int) -> str:
    if not items:
        return "I don't have any memories from today yet."
    items = items[:max_items]
    lines = ["Here is what I remember about today:"]
    for it in items:
        mtype = str(it.get("mtype", "note") or "note").strip().lower()
        key = str(it.get("key", "") or "").strip()
        value = str(it.get("value", "") or "").strip()
        if mtype == "preference":
            lines.append(f"- You prefer {value}.")
        elif mtype == "profile":
            if key:
                pretty_key = key.replace("_", " ")
                lines.append(f"- Your {pretty_key} is {value}.")
            else:
                lines.append(f"- {value}.")
        elif mtype == "fact":
            lines.append(f"- {value}.")
        elif mtype == "commitment":
            lines.append(f"- You committed to {value}.")
        else:
            if key and value:
                lines.append(f"- {key}: {value}.")
            elif value:
                lines.append(f"- {value}.")
            else:
                lines.append(f"- {mtype}.")
    return "\n".join(lines)


def is_summary_noise(sentence: str) -> bool:
    s = (sentence or "").strip().lower()
    if not s:
        return True
    if re.search(r"^(summary|session) complete\b", s):
        return True
    if re.search(r"^end of (summary|session summary)\b", s):
        return True
    if re.search(r"^(todo|ongoing|next actions)\b", s):
        return True
    if re.search(r"^session is active\b", s):
        return True
    return False


def clean_session_highlights_text(
    *,
    text: str,
    user_label: str,
    assistant_label: str,
) -> List[str]:
    from runtime.session import _strip_role_artifacts
    cleaned = _strip_role_artifacts(
        text or "",
        user_label=user_label,
        assistant_label=assistant_label,
    ).strip()
    if not cleaned:
        return []
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return []
    if all(ln.startswith("- ") for ln in lines):
        if len(lines) == 1 and " - " in lines[0]:
            single = lines[0][2:].strip()
            candidates = [p.strip() for p in single.split(" - ") if p.strip()]
        else:
            candidates = [ln[2:].strip() for ln in lines]
    elif " - " in cleaned:
        candidates = [p.strip() for p in cleaned.split(" - ") if p.strip()]
    else:
        candidates = re.split(r"(?<=[.!?])\s+", " ".join(lines))
    bullets: List[str] = []
    seen: set[str] = set()
    for c in candidates:
        c = normalize_summary_sentence(c)
        if not c or is_summary_noise(c):
            continue
        if c[-1] not in ".!?":
            c += "."
        key = dedupe_key(c)
        if not key or key in seen:
            continue
        seen.add(key)
        bullets.append(c)
    return bullets


def ensure_bullets(text: str, *, user_label: str, assistant_label: str) -> List[str]:
    bullets = clean_session_highlights_text(
        text=text or "",
        user_label=user_label,
        assistant_label=assistant_label,
    )
    if bullets:
        return [f"- {b}" for b in bullets]
    s = (text or "").strip()
    if not s:
        return []
    if "\n" in s:
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        if all(ln.startswith("- ") for ln in lines):
            return lines
    if " - " in s:
        parts = [p.strip() for p in s.split(" - ") if p.strip()]
        return [f"- {p}" for p in parts]
    return [f"- {s}"]


def format_today_detailed(
    *,
    confirmed: List[Dict[str, Any]],
    provisional: List[Dict[str, Any]],
    session_summary: Optional[str],
    max_items: int,
    user_label: str,
    assistant_label: str,
) -> str:
    lines: List[str] = ["Here is your detailed memory summary for today:"]
    if confirmed:
        lines.append("Confirmed:")
        lines.append(format_today_items(confirmed, max_items=max_items).replace("Here is what I remember about today:\n", ""))
    else:
        lines.append("Confirmed: none yet.")
    if provisional:
        lines.append("Provisional (unconfirmed):")
        for it in provisional[:max_items]:
            mtype = str(it.get("mtype", "note") or "note").strip().lower()
            key = str(it.get("key", "") or "").strip()
            value = str(it.get("value", "") or "").strip()
            if key and value:
                lines.append(f"- [{mtype}] {key}: {value}")
            elif value:
                lines.append(f"- [{mtype}] {value}")
    else:
        lines.append("Provisional (unconfirmed): none.")
    if session_summary:
        from runtime.session import _strip_role_artifacts
        cleaned = _strip_role_artifacts(
            session_summary,
            user_label=user_label,
            assistant_label=assistant_label,
        ).strip()
        if cleaned:
            lines.append("Session highlights:")
            lines.extend(ensure_bullets(cleaned, user_label=user_label, assistant_label=assistant_label))
    return "\n".join(lines)


def build_session_highlights_from_daily(
    *,
    summaries: List[str],
    user_label: str,
    assistant_label: str,
    max_bullets: int = 6,
) -> str:
    bullets: List[str] = []
    seen: set[str] = set()
    for raw in summaries:
        candidates = clean_session_highlights_text(
            text=raw,
            user_label=user_label,
            assistant_label=assistant_label,
        )
        for c in candidates:
            key = dedupe_key(c)
            if key in seen:
                continue
            seen.add(key)
            bullets.append(f"- {c}")
            if len(bullets) >= max_bullets:
                break
        if len(bullets) >= max_bullets:
            break
    return "\n".join(bullets).strip()


def is_memory_meta_request(text: str) -> bool:
    s = normalize_text(text or "")
    if re.search(r"\b(list|show)\s+(my|your)\s+memories\b", s):
        return True
    if re.search(r"\bwhat\s+do\s+you\s+remember\b", s):
        return True
    if re.search(r"\b(what do you remember about|do you remember(?: anything)? about|remember anything about|search memories for|find memories about|memory search|what do you remember from|do you remember from)\b", s):
        return True
    if re.search(r"\b(list|show|review)\s+(my\s+)?provisional\s+memories\b", s):
        return True
    if re.search(r"\bapprove\s+memory\b|\breject\s+memory\b", s):
        return True
    if re.search(r"\b(memory\s+index\s+state|rag\s+hits|rag\s+matches)\b", s):
        return True
    return False


def format_system_status(
    *,
    state,
    stt=None,
    tts=None,
    tool_executor=None,
    mem_store,
    voice_store=None,
) -> str:
    rag_info = mem_store.get_rag_index_state(state.user_id) if RAG_ENABLED else {}
    rag_dirty = "unknown"
    detail = rag_info.get("detail", "")
    if "dirty=True" in detail:
        rag_dirty = "yes"
    elif "dirty=False" in detail:
        rag_dirty = "no"
    # Memory count: SQLite store exposes query_recent; fall back to legacy _index attr.
    try:
        mem_count = len(mem_store.query_recent(state.user_id, max_items=1_000_000))
    except Exception:
        try:
            mem_count = len(getattr(mem_store, "_index", {}).get(state.user_id, {}))
        except Exception:
            mem_count = 0
    voice_count = voice_store.count() if voice_store else 0
    lines = [
        f"STT: {state.stt_mode}",
        f"Brain: {state.chat_mode}",
        f"Tools: {'enabled' if tool_executor else 'disabled'}",
        f"Memory: {mem_count} items (rag_dirty={rag_dirty})",
        f"Voice ID: {'enabled' if voice_store else 'disabled'} ({voice_count} profiles)",
    ]
    return "System status: " + "; ".join(lines)
