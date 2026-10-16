from __future__ import annotations
from typing import Dict, Any, List, Sequence, Tuple
import re

from .db import MemoryStoreSQLite as MemoryStore
from .schemas import MemoryItem
from .utils import safe_json_loads, clamp, normalize_key, normalize_value
from .utils import default_ttl as _default_ttl

# ---- Memory post-filter (prevents identity spam + repeats) ----

BLOCKED_KEYS = {
    "assistant_name",
    "assistant_model",
    "assistant_identity",
    "assistant_system",
    "assistant_persona",
}

ALLOWED_ASSISTANT_KEYS = {
    "assistant_rule",
    "assistant_preference",
    "assistant_commitment",
    "assistant_behavior",
}

BLOCKED_KEY_PREFIXES = ("model_", "system_")

# Some keys tend to be redundant; prefer a canonical one
PREFER_CANONICAL_KEYS = {
    # if we already store "name", don't also store "user_name"
    ("profile", "user_name"): ("profile", "name"),
}

def _is_blocked_key(key: str) -> bool:
    k = (key or "").strip().lower()
    if k in BLOCKED_KEYS:
        return True
    return any(k.startswith(p) for p in BLOCKED_KEY_PREFIXES)

def _fingerprint(mtype: str, key: str, value: str) -> tuple[str, str, str]:
    return (
        (mtype or "").strip().lower(),
        (key or "").strip().lower(),
        (value or "").strip(),
    )

def _canon_action(a: Dict[str, Any]) -> str:
    """
    Canonical string signature for an executed action.
    Example output:
      "SET_TIMER:seconds=300"
      "SET_STT:mode=local"
      "SLEEP"
      "EXIT"
    """
    atype = str(a.get("type", "")).strip().upper()
    payload = a.get("payload", {}) or {}
    if not isinstance(payload, dict):
        payload = {}
    kv = ",".join(f"{k}={payload[k]}" for k in sorted(payload.keys()))
    return f"{atype}:{kv}" if kv else atype

MEMORY_DECIDER_PROMPT = """You are a memory extraction module for a voice assistant.
Decide whether to store LONG-TERM, user-relevant memory.

Store ONLY:
- stable profile facts (name, timezone, etc.)
- preferences
- persistent projects/goals
- important constraints
- negative facts that matter long-term (e.g., "I don't have a cat")
- action_log ONLY for actions that actually occurred
- assistant behavior/rules/preferences/commitments ONLY using keys: assistant_rule, assistant_preference, assistant_commitment, assistant_behavior
- When the user CORRECTS existing information (e.g., "my favorite game is NOT X, it's Y"), always store the correction with high confidence.

DO NOT store:
- transient chit-chat
- assistant identity or system facts
- actions that did NOT execute
- session-control actions (sleep, exit)
- sensitive personal data (medical, financial, passwords, exact address)
- what the assistant guessed or hallucinated — only store what the USER explicitly stated

KEY NAMING RULES:
- Use short, generic keys like "favorite_game", "favorite_color", "timezone"
- NEVER include the user's name in the key (e.g., use "favorite_game" NOT "nathan_favorite_game")
- Use snake_case with no prefixes

Return JSON ONLY:
{
  "should_write": true|false,
  "items": [
    {"type":"profile|preference|fact|commitment|action_log|note","key":"...","value":"...","confidence":0-1,"ttl_days":30-3650,"evidence":"..."}
  ]
}
If nothing to store: {"should_write": false, "items": []}
If should_write is true, items MUST be a non-empty array.
"""

MEMORY_DECIDER_REPAIR_PROMPT = """You are a memory extraction module.
Your output MUST be valid JSON and MUST follow this schema:
{
  "should_write": true|false,
  "items": [
    {"type":"profile|preference|fact|commitment|action_log|note","key":"...","value":"...","confidence":0-1,"ttl_days":30-3650,"evidence":"..."}
  ]
}
Rules:
- If nothing to store, set should_write to false and items to [].
- If should_write is true, items MUST be a non-empty array.
- Return JSON only. No extra text.
"""

def _extract_negative_facts(user_text: str) -> List[Dict[str, Any]]:
    s = (user_text or "").strip()
    if not s:
        return []
    patterns = [
        r"\bi\s+(?:do\s+not|don't)\s+have\s+(?:a|an|any)?\s*([^\.\?!,;]+)",
        r"\bi\s+have\s+no\s+([^\.\?!,;]+)",
        r"\bi\s+(?:do\s+not|don't)\s+own\s+(?:a|an|any)?\s*([^\.\?!,;]+)",
    ]
    items: List[Dict[str, Any]] = []
    for pat in patterns:
        m = re.search(pat, s, re.IGNORECASE)
        if not m:
            continue
        noun = m.group(1).strip()
        noun = re.sub(r"\b(though|actually|right\s+now|anymore)\b.*$", "", noun, flags=re.IGNORECASE).strip()
        noun = re.sub(r"^[\"'`]+|[\"'`]+$", "", noun).strip()
        if not noun or len(noun) > 64:
            continue
        key = f"not_have_{normalize_key(noun)}"
        val = f"User does not have {noun}."
        items.append(
            {
                "type": "fact",
                "key": key,
                "value": val,
                "confidence": 0.55,
                "ttl_days": _default_ttl("fact"),
                "evidence": user_text,
            }
        )
    return items

def _should_be_provisional(*, user_text: str, actions_executed: List[Dict[str, Any]] | None) -> bool:
    s = (user_text or "").lower()

    # If something executed, it's inherently grounded (confirmed-worthy)
    if actions_executed:
        return False

    # Explicit memory / preference / identity signals => confirmed-worthy
    explicit_substrings = [
        "remember", "from now on", "call me", "my name is",
        "i prefer", "i like", "i don't like", "i love", "i enjoy",
        "i hate", "i dislike", "always", "never", "timezone",
        "my favorite", "my favourite", "don't forget", "do not forget",
    ]
    if any(t in s for t in explicit_substrings):
        return False

    # Pattern-based: "my X is Y" (e.g., "my favorite game is Elden Ring")
    if re.search(r"\bmy\s+\w+(?:\s+\w+)?\s+is\b", s):
        return False

    # First-person statements ("I work nights", "I just adopted a cat") are the
    # user telling Rin directly, not something she inferred.
    if re.search(
        r"\bi(?:'m|\s+am|\s+(?:just\s+|recently\s+|finally\s+)?(?:have|own|work|live|study|play|"
        r"adopted|got|bought|moved|started|finished|joined|switched|graduated|married))\b",
        s,
    ):
        return False

    # Otherwise treat as unprompted learning => provisional
    return True

def decide_and_write_memory(
    *,
    store: MemoryStore,
    user_id: str,
    user_text: str,
    assistant_text: str,
    decider_call,  # fn(convo_text, sys_prompt)->str
    decider_source: str,
    allow_store_assistant_commitments: bool,
    actions_executed: List[Dict[str, Any]] | None = None,
    user_display_name: str = "",
) -> Dict[str, Any]:
    return decide_and_write_memory_turns(
        store=store,
        user_id=user_id,
        turns=[(user_text, assistant_text)],
        decider_call=decider_call,
        decider_source=decider_source,
        allow_store_assistant_commitments=allow_store_assistant_commitments,
        actions_executed=actions_executed,
        user_display_name=user_display_name,
    )


def decide_and_write_memory_turns(
    *,
    store: MemoryStore,
    user_id: str,
    turns: Sequence[Tuple[str, str]],
    decider_call,  # fn(convo_text, sys_prompt)->str
    decider_source: str,
    allow_store_assistant_commitments: bool,
    actions_executed: List[Dict[str, Any]] | None = None,
    user_display_name: str = "",
) -> Dict[str, Any]:
    """One decider pass over several ``(user_text, assistant_text)`` turns."""
    # Use the user's actual name in the conversation template so the LLM
    # references them by name (not the generic "USER") in evidence fields.
    raw_name = user_display_name.strip() if user_display_name else user_id
    name_label = raw_name.title() if raw_name else "User"
    convo = "CONVERSATION:\n" + "".join(f"{name_label}: {u}\nASSISTANT: {a}\n" for u, a in turns)
    user_text = "\n".join(u for u, _ in turns if u)
    raw = ""
    errors: Dict[str, str] = {}
    written: List[Dict[str, Any]] = []

    executed_set = set()
    if actions_executed:
        for a in actions_executed:
            if isinstance(a, dict):
                executed_set.add(_canon_action(a))
                
    seen: set[tuple[str, str, str]] = set()

    try:
        raw = decider_call(convo, MEMORY_DECIDER_PROMPT)
    except Exception as e:
        return {"wrote": 0, "written": [], "errors": {"decider_call": str(e)}, "raw": ""}

    obj = safe_json_loads(raw)
    if not obj:
        try:
            raw = decider_call(convo, MEMORY_DECIDER_REPAIR_PROMPT)
        except Exception as e:
            return {"wrote": 0, "written": [], "errors": {"decider_call": str(e)}, "raw": ""}
        obj = safe_json_loads(raw)
        if not obj:
            return {"wrote": 0, "written": [], "errors": {"parse": "invalid_json"}, "raw": raw[:400]}

    items_raw = obj.get("items", [])
    should_write = bool(obj.get("should_write", False))
    if should_write and isinstance(items_raw, list) and len(items_raw) == 0:
        try:
            raw_retry = decider_call(convo, MEMORY_DECIDER_REPAIR_PROMPT)
        except Exception as e:
            return {"wrote": 0, "written": [], "errors": {"decider_call": str(e)}, "raw": ""}
        obj_retry = safe_json_loads(raw_retry)
        if obj_retry:
            raw = raw_retry
            obj = obj_retry
            items_raw = obj.get("items", [])
            should_write = bool(obj.get("should_write", False))
        else:
            errors["schema"] = "empty_items_with_should_write"

    if not should_write:
        neg_items = [item for u, _ in turns for item in _extract_negative_facts(u)]
        if not neg_items:
            return {"wrote": 0, "written": [], "errors": {}, "raw": raw[:400]}
        items = neg_items
    else:
        items = items_raw or []

    if not isinstance(items, list):
        return {"wrote": 0, "written": [], "errors": {"schema": "items_not_list"}, "raw": raw[:400]}

    if not items:
        neg_items = [item for u, _ in turns for item in _extract_negative_facts(u)]
        if not neg_items:
            return {"wrote": 0, "written": [], "errors": {}, "raw": raw[:400]}
        items = neg_items

    for it in items:
        if not isinstance(it, dict):
            continue
        mtype = str(it.get("type", "note")).strip().lower()
        if mtype not in {"profile", "preference", "fact", "commitment", "action_log", "note"}:
            mtype = "note"

        key = normalize_key(str(it.get("key", "")))
        val = str(it.get("value", "")).strip()
        if not key or not val:
            continue

        # Strip username prefix from key if the LLM included it
        # e.g. "nathan_favorite_game" → "favorite_game"
        uid_lower = (user_id or "").strip().lower()
        if uid_lower and key.startswith(uid_lower + "_"):
            key = key[len(uid_lower) + 1:]
        elif uid_lower and key.startswith(uid_lower + " "):
            key = key[len(uid_lower) + 1:]
        # Also strip trailing "_preference" redundancy for preference types
        # e.g. "favorite_game_preference" → "favorite_game" when mtype is already "preference"
        if mtype == "preference" and key.endswith("_preference"):
            stripped = key[: -len("_preference")]
            if stripped:
                key = stripped

        if not key:
            continue

        # --- Assistant self-memory allowlist ---
        if key.startswith("assistant_"):
            # Block all assistant_* unless explicitly allowlisted
            if key not in ALLOWED_ASSISTANT_KEYS:
                continue

            # Optional: gate assistant commitments with the knob
            if key == "assistant_commitment" and not allow_store_assistant_commitments:
                continue

        if mtype == "action_log":
            val_sig = (val or "").strip()
            if val_sig in {"SLEEP", "EXIT"}:
                continue
            if val_sig not in executed_set:
                continue

        # Cross-run dedupe: skip if same value already stored (same key or any key)
        if store.has_same_value(user_id, mtype, key, val[:200]):
            continue
        if store.has_same_value_any_key(user_id, mtype, val[:200]):
            continue
        # Stricter dedupe: avoid duplicates across related memory types
        if mtype in {"profile", "preference", "fact", "note"}:
            if store.has_same_value_any_type(
                user_id,
                val[:200],
                types=["profile", "preference", "fact", "note"],
                exclude_mtype=mtype,
            ):
                continue

        # Block assistant identity / constant system trivia
        if _is_blocked_key(key):
            continue

        # Collapse redundant keys
        canon = PREFER_CANONICAL_KEYS.get((mtype, key))
        if canon:
            # only skip if the canonical already exists in the same decision
            canon_type, canon_key = canon
            canon_key = normalize_key(canon_key)
            if any(w.get("type") == canon_type and w.get("key", "") == canon_key for w in written):
                continue
            if store.peek(user_id, canon_type, canon_key) is not None:
                continue
        
        # Dedupe identical memories
        fp = _fingerprint(mtype, key, val[:200])
        if fp in seen:
            continue
        seen.add(fp)

        conf = clamp(float(it.get("confidence", 0.5)), 0.0, 1.0)
        ttl = int(it.get("ttl_days") or _default_ttl(mtype))
        ttl = max(30, min(3650, ttl))
        evidence = str(it.get("evidence", "")).strip() or user_text

        # Provisional/promotion logic
        provisional = _should_be_provisional(
            user_text=user_text,
            actions_executed=actions_executed,
        )

        existing = store.peek(user_id, mtype, key)
        if existing and normalize_value(str(existing.get("value", ""))) == normalize_value(val[:200]):
            old_meta = existing.get("meta") or {}
            if isinstance(old_meta, dict) and old_meta.get("status") == "provisional":
                provisional = False
                conf = max(conf, 0.80)
                ttl = max(ttl, _default_ttl(mtype))
        
        if provisional:
            conf = min(conf, 0.55)
            meta2 = {"decider": decider_source, "status": "provisional"}
        else: 
            meta2 = {"decider": decider_source, "status": "confirmed"}

        item = MemoryItem.new(
            user_id=user_id,
            mtype=mtype,  # type: ignore
            key=key,
            value=val[:200],
            confidence=conf,
            evidence=evidence[:500],
            ttl_days=ttl,
            source=decider_source,
            meta=meta2,
        )

        try:
            store.upsert(item)
            written.append({"type": mtype, "key": key, "value": val[:200], "confidence": conf, "ttl_days": ttl})
        except Exception as e:
            errors[f"write_{key}"] = str(e)

    return {"wrote": len(written), "written": written, "errors": errors, "raw": raw[:400]}