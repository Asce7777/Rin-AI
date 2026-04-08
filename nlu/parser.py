# nlu/parser.py
"""
Natural Language Understanding for Rin.

Combines:
  1. Regex-based intent matching (fast, for well-known commands)
  2. LLM-based intent classification fallback (handles paraphrasing, STT errors)

The regex layer catches clear commands ("switch to cloud STT", "memory off").
The LLM fallback catches natural phrasing that regex misses ("could you use
the online speech thing instead?").
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from contracts import ActionRequest, NLUResult


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

def normalize_text(t: str) -> str:
    """Collapse whitespace, strip."""
    t = (t or "").strip()
    t = re.sub(r"\s+", " ", t)
    return t


def canon(t: str) -> str:
    """Lowercase, remove punctuation except apostrophes."""
    s = normalize_text(t).lower()
    s = re.sub(r"[^\w\s']", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_delete_query(query: str) -> str:
    s = normalize_text(query or "")
    s = re.sub(r"^(i\s+)?(like|love|prefer)\s+", "", s)
    s = re.sub(r"\b(memory|memories)\b", "", s)
    s = re.sub(r"\b(of|about|that|the|my)\b", "", s)
    s = re.sub(r"\b(me\s+(saying|telling|mentioning|seeing))\b", "", s)
    s = re.sub(r"\b(alright|yeah|please|ok|okay)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _parse_indices(text: str) -> List[int]:
    if not text:
        return []
    word_map = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
        "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
        "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
        "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
        "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
    }
    pattern = r"\b(\d+|" + "|".join(sorted(word_map.keys(), key=len, reverse=True)) + r")\b"
    seen: List[int] = []
    for m in re.finditer(pattern, text.lower()):
        tok = m.group(1)
        if tok.isdigit():
            v = int(tok)
        else:
            v = word_map.get(tok)
        if not v:
            continue
        if v not in seen:
            seen.append(v)
    return seen


# ---------------------------------------------------------------------------
# Memory turn prefix patterns
# ---------------------------------------------------------------------------

MEMORY_TURN_PREFIX_PATTERNS = [
    r"^(don'?t|do\s*not|never)\s+(remember|save)\s+(this|that)[\s,.\-:]*",
    r"^(don'?t|do\s*not|never)\s+(remember|save)[\s,.\-:]*",
    r"^(forget|skip)\s+(this|that)[\s,.\-:]*",
    r"^(forget|skip)[\s,.\-:]*",
    r"^(private)[\s,.\-:]*",
    r"^(off\s+the\s+record)[\s,.\-:]*",
]


def strip_memory_turn_prefix(text: str) -> str:
    """Strip privacy-latch prefix from text so the rest can be processed."""
    for pattern in MEMORY_TURN_PREFIX_PATTERNS:
        new_text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
        if new_text != text:
            return new_text if new_text else text
    return text


def memory_trigger_should_run(user_text: str) -> bool:
    """Quick heuristic: does this text likely contain memory-worthy content?"""
    s = (user_text or "").lower()
    triggers = [
        "remember", "my name is", "call me", "i prefer", "i like", "i don't like",
        "from now on", "always", "never", "timezone", "my birthday",
    ]
    return any(t in s for t in triggers)


# ---------------------------------------------------------------------------
# Regex-based NLU (fast path)
# ---------------------------------------------------------------------------

def nlu_parse(text: str, *, trace_id: str) -> NLUResult:
    """
    Parse user text for known intents/actions using regex patterns.
    Returns NLUResult with matched actions and residual text for the LLM.
    """
    raw = normalize_text(text)
    s = canon(raw)

    actions: List[ActionRequest] = []
    residual = raw

    def strip(pattern: str) -> None:
        nonlocal residual
        residual = re.sub(pattern, " ", residual, flags=re.IGNORECASE)
        residual = re.sub(r"\s+", " ", residual).strip()

    # ---- EXIT
    if re.search(r"\b(quit|exit)\b", s) or re.search(r"\b(stop)\b.*\b(rin|listening)\b", s):
        actions.append(ActionRequest(type="EXIT", payload={}, confidence=0.95, source="nlu"))
        strip(r"\b(quit|exit)\b|\bstop\b.*\b(rin|listening)\b")

    # ---- SLEEP
    if re.search(r"\b(go\s+idle|sleep)\b", s) or re.search(r"\bthanks?\s+rin\b", s):
        actions.append(ActionRequest(type="SLEEP", payload={}, confidence=0.95, source="nlu"))
        strip(r"\b(go\s+idle|sleep)\b|\bthanks?\s+rin\b")

    # ---- VOICE enrollment
    if any(re.search(p, s) for p in [
        r"\b(enroll|register|set\s*up|setup|train)\s+(my\s+)?voice\b",
        r"\b(voice\s+enrollment|voice\s+id\s+enroll|enroll\s+voice)\b",
    ]):
        actions.append(ActionRequest(type="VOICE_ENROLL", payload={}, confidence=0.95, source="nlu"))
        strip(r"\b(enroll|register|set\s*up|setup|train)\s+(my\s+)?voice\b|\b(voice\s+enrollment|voice\s+id\s+enroll|enroll\s+voice)\b")

    # ---- STT mode (mutual exclusion)
    stt_matched = False
    if any(re.search(p, s) for p in [
        r"\b(switch|change|go)\s*(back)?\s*(to)?\s*local\s*(stt|speech|whisper)?\b",
        r"\buse\s+(local|whisper)\s*(stt|speech)?\b",
        r"\blocal\s+stt\b",
    ]):
        actions.append(ActionRequest(type="SET_STT", payload={"mode": "local"}, confidence=0.95, source="nlu"))
        strip(r"\b(switch|change|go)\s*(back)?\s*(to)?\s*local\s*(stt|speech|whisper)?\b|\buse\s+(local|whisper)\s*(stt|speech)?\b|\blocal\s+stt\b")
        stt_matched = True

    if not stt_matched and any(re.search(p, s) for p in [
        r"\b(switch|change|go)\s*(back)?\s*(to)?\s*(cloud|realtime|openai)\s*(stt|speech)?\b",
        r"\buse\s+(cloud|realtime|openai)\s*(stt|speech)?\b",
        r"\bcloud\s+stt\b",
    ]):
        actions.append(ActionRequest(type="SET_STT", payload={"mode": "cloud"}, confidence=0.95, source="nlu"))
        strip(r"\b(switch|change|go)\s*(back)?\s*(to)?\s*(cloud|realtime|openai)\s*(stt|speech)?\b|\buse\s+(cloud|realtime|openai)\s*(stt|speech)?\b|\bcloud\s+stt\b")

    # ---- CHAT mode
    if re.search(r"\b(set|use|switch to|change to)\s+(cloud|openai)\s+(chat|brain|mode)\b", s) or s in {"use cloud brain", "cloud chat"}:
        actions.append(ActionRequest(type="SET_CHAT", payload={"mode": "cloud"}, confidence=0.95, source="nlu"))
        strip(r"\b(set|use|switch to|change to)\s+(cloud|openai)\s+(chat|brain|mode)\b|\b(use cloud brain|cloud chat)\b")

    if re.search(r"\b(set|use|switch to|change to)\s+(local)\s+(chat|brain|mode)\b", s) or s in {"use local brain", "local chat"}:
        actions.append(ActionRequest(type="SET_CHAT", payload={"mode": "local"}, confidence=0.95, source="nlu"))
        strip(r"\b(set|use|switch to|change to)\s+local\s+(chat|brain|mode)\b|\b(use local brain|local chat)\b")

    if re.search(r"\b(set|use|switch to|change to|go back to|return to)\s+(auto|default)\s+(chat|brain|mode)\b", s) \
       or re.search(r"\b(auto|default)\s+(chat|brain|mode)\b", s) \
       or s in {"auto mode", "default mode", "go back to auto", "go back to default"}:
        actions.append(ActionRequest(type="SET_CHAT", payload={"mode": "auto"}, confidence=0.95, source="nlu"))
        strip(r"\b(set|use|switch to|change to|go back to|return to)\s+(auto|default)\s+(chat|brain|mode)\b|\b(auto|default)\s+(chat|brain|mode)\b|\b(auto mode|default mode|go back to auto|go back to default)\b")

    # ---- MEMORY toggle
    if re.search(r"\b(turn|set)\s+memory\s+(on|enable)\b", s) or s in {"memory on", "enable memory"}:
        actions.append(ActionRequest(type="MEMORY_TOGGLE", payload={"enabled": True}, confidence=0.95, source="nlu"))
        strip(r"\b(turn|set)\s+memory\s+(on|enable)\b|\b(memory on|enable memory)\b")

    if re.search(r"\b(turn|set)\s+memory\s+(off|disable)\b", s) or s in {"memory off", "disable memory"}:
        actions.append(ActionRequest(type="MEMORY_TOGGLE", payload={"enabled": False}, confidence=0.95, source="nlu"))
        strip(r"\b(turn|set)\s+memory\s+(off|disable)\b|\b(memory off|disable memory)\b")

    # ---- MEMORY turn privacy latch
    if re.search(r"\b(don'?t|do\s*not|never)\s+(remember|save)\b", s) \
       or re.search(r"\bforget\s+(this|that)\b(?:\s+please)?\s*(?:$|[.!?])", s) \
       or re.search(r"\bprivate\b", s) \
       or re.search(r"\boff\s+the\s+record\b", s):
        actions.append(ActionRequest(type="MEMORY_TURN", payload={"allow": False}, confidence=0.95, source="nlu"))
        strip(r"\b(don'?t|do\s*not|never)\s+(remember|save)\b|\bforget\s+(this|that)\b|\bprivate\b|\boff\s+the\s+record\b")

    if re.search(r"\bremember\s+this\b", s) and not re.search(r"\b(don'?t|do\s*not|never)\b", s):
        actions.append(ActionRequest(type="MEMORY_TURN", payload={"allow": True}, confidence=0.95, source="nlu"))
        strip(r"\bremember\s+this\b")

    # ---- MEMORY delete (exact + fuzzy)
    m = re.search(r"\b(forget|delete|remove)\s+memory\s+(profile|preference|fact|commitment|note)\s+(.+)\b", s)
    if m:
        mtype = m.group(2).lower().strip()
        key = m.group(3).strip()
        if key:
            actions.append(ActionRequest(type="MEMORY_DELETE", payload={"mtype": mtype, "key": key}, confidence=0.95, source="nlu"))
            strip(r"\b(forget|delete|remove)\s+memory\s+(profile|preference|fact|commitment|note)\s+(.+)\b")

    fuzzy_delete_patterns = [
        (r"\bforget\s+that\s+(.+)", 1),
        (r"\b(forget|delete|remove)\s+((my|your|the)\s+)?memory\s+of\s+(.+)", 4),
        (r"\b(forget|delete|remove)\s+(the\s+)?memory\s+(about\s+|that\s+)?(.+)", 4),
        (r"\bstop\s+remembering\s+(that\s+)?(.+)", 2),
        (r"\bforget\s+what\s+you\s+(know|remember)\s+about\s+(.+)", 2),
        (r"\bdelete\s+what\s+you\s+(know|remember)\s+about\s+(.+)", 2),
    ]
    for pattern, group_idx in fuzzy_delete_patterns:
        mm = re.search(pattern, s)
        if mm:
            query = (mm.group(group_idx) or "").strip()
            query = re.sub(r"^(that|the|my|i)\s+", "", query).strip()
            query = _normalize_delete_query(query)
            if len(query) >= 3:
                actions.append(ActionRequest(type="MEMORY_DELETE_FUZZY", payload={"query": query}, confidence=0.85, source="nlu"))
                strip(pattern)
            break

    # ---- MEMORY list/search
    if ("today" in s) and re.search(r"\b(remember|memories|memory)\b", s):
        actions.append(ActionRequest(type="MEMORY_SEARCH", payload={"query": "today"}, confidence=0.9, source="nlu"))
        strip(r"\b(remember|memories|memory)\b.*\btoday\b|\btoday\b.*\b(remember|memories|memory)\b")

    if re.search(r"\b(today\s+summary|today\s+digest|today\s+report)\b", s):
        actions.append(ActionRequest(type="MEMORY_SEARCH", payload={"query": "today summary"}, confidence=0.9, source="nlu"))
        strip(r"\b(today\s+summary|today\s+digest|today\s+report)\b")

    m = re.search(r"\b(what do you remember about|do you remember(?: anything)? about|remember anything about|search memories for|find memories about|memory search|what do you remember from|do you remember from)\s+(.+)\b", s)
    if m and not any(a.type == "MEMORY_SEARCH" for a in actions):
        query = m.group(2).strip()
        if query:
            actions.append(ActionRequest(type="MEMORY_SEARCH", payload={"query": query}, confidence=0.9, source="nlu"))
            strip(r"\b(what do you remember about|do you remember(?: anything)? about|remember anything about|search memories for|find memories about|memory search|what do you remember from|do you remember from)\s+(.+)\b")

    if not any(a.type == "MEMORY_SEARCH" for a in actions):
        if re.search(r"\b(list|show)\s+(my|your)\s+memories\b", s) or re.search(r"\bwhat do you remember\b", s):
            actions.append(ActionRequest(type="MEMORY_LIST", payload={}, confidence=0.9, source="nlu"))
            strip(r"\b(list|show)\s+(my|your)\s+memories\b|\bwhat do you remember\b")

    m = re.search(r"\b(show|list|debug)\s+rag\s+(hits|results|matches)\s+(for|about)\s+(.+)\b", s)
    if m:
        query = m.group(4).strip()
        if query:
            actions.append(ActionRequest(type="MEMORY_RAG_DEBUG", payload={"query": query}, confidence=0.9, source="nlu"))
            strip(r"\b(show|list|debug)\s+rag\s+(hits|results|matches)\s+(for|about)\s+(.+)\b")

    if re.search(r"\b(show|list)\s+(my\s+)?rag\s+index\s+state\b", s) or re.search(r"\b(show|list)\s+index\s+state\b", s):
        actions.append(ActionRequest(type="MEMORY_INDEX_STATE", payload={}, confidence=0.9, source="nlu"))
        strip(r"\b(show|list)\s+(my\s+)?rag\s+index\s+state\b|\b(show|list)\s+index\s+state\b")

    m = re.search(r"\b(show|list)\s+index\s+state\s+for\s+user\s+([a-z0-9_\-]+)\b", s, re.IGNORECASE)
    if m:
        actions.append(ActionRequest(type="MEMORY_INDEX_STATE_USER", payload={"user_id": m.group(2)}, confidence=0.9, source="nlu"))
        strip(r"\b(show|list)\s+index\s+state\s+for\s+user\s+[a-z0-9_\-]+\b")

    m = re.search(r"\brebuild\s+rag\s+index(?:\s+for\s+user\s+([a-z0-9_\-]+))?\b", s, re.IGNORECASE)
    if m:
        payload: Dict[str, Any] = {}
        if m.group(1):
            payload["user_id"] = m.group(1)
        actions.append(ActionRequest(type="MEMORY_RAG_REBUILD", payload=payload, confidence=0.9, source="nlu"))
        strip(r"\brebuild\s+rag\s+index(?:\s+for\s+user\s+[a-z0-9_\-]+)?\b")

    if re.search(r"\b(system\s+status|status\s+check|system\s+health|show\s+status|check\s+status|health\s+check)\b", s):
        actions.append(ActionRequest(type="SYSTEM_STATUS", payload={}, confidence=0.9, source="nlu"))
        strip(r"\b(system\s+status|status\s+check|system\s+health|show\s+status|check\s+status|health\s+check)\b")

    # ---- MEMORY provisional review
    if re.search(r"\b(list|show|review)\s+(my\s+|your\s+)?provisional\s+memories\b", s):
        actions.append(ActionRequest(type="MEMORY_LIST_PROVISIONAL", payload={}, confidence=0.9, source="nlu"))
        strip(r"\b(list|show|review)\s+(my\s+|your\s+)?provisional\s+memories\b")

    m = re.search(r"\b(approve|confirm|keep)\s+(provisional\s+)?memory\s+#?\s*(\d+)\b", s)
    if m:
        actions.append(ActionRequest(type="MEMORY_APPROVE", payload={"index": int(m.group(3))}, confidence=0.9, source="nlu"))
        strip(r"\b(approve|confirm|keep)\s+(provisional\s+)?memory\s+#?\s*(\d+)\b")

    m = re.search(r"\b(approve|confirm|keep)\s+number\s+([0-9a-z]+)\b", s)
    if m:
        idxs = _parse_indices(m.group(2))
        if idxs:
            actions.append(ActionRequest(type="MEMORY_APPROVE", payload={"index": idxs[0]}, confidence=0.9, source="nlu"))
            strip(r"\b(approve|confirm|keep)\s+number\s+([0-9a-z]+)\b")

    m = re.search(r"\b(reject|discard|remove)\s+(provisional\s+)?memory\s+#?\s*(\d+)\b", s)
    if m:
        actions.append(ActionRequest(type="MEMORY_REJECT", payload={"index": int(m.group(3))}, confidence=0.9, source="nlu"))
        strip(r"\b(reject|discard|remove)\s+(provisional\s+)?memory\s+#?\s*(\d+)\b")

    m = re.search(r"\b(reject|discard|remove)\s+number\s+([0-9a-z]+)\b", s)
    if m:
        idxs = _parse_indices(m.group(2))
        if idxs:
            actions.append(ActionRequest(type="MEMORY_REJECT", payload={"index": idxs[0]}, confidence=0.9, source="nlu"))
            strip(r"\b(reject|discard|remove)\s+number\s+([0-9a-z]+)\b")

    if re.search(r"\b(approve|confirm|keep)\s+all\s+(provisional\s+)?memories\b", s):
        actions.append(ActionRequest(type="MEMORY_APPROVE_ALL", payload={}, confidence=0.9, source="nlu"))
        strip(r"\b(approve|confirm|keep)\s+all\s+(provisional\s+)?memories\b")

    if re.search(r"\b(reject|discard|remove)\s+all\s+(provisional\s+)?memories\b", s):
        actions.append(ActionRequest(type="MEMORY_REJECT_ALL", payload={}, confidence=0.9, source="nlu"))
        strip(r"\b(reject|discard|remove)\s+all\s+(provisional\s+)?memories\b")

    m = re.search(r"\b(approve|confirm|keep)\s+memories?\s+([0-9,\sand]+)\b", s)
    if m:
        indices = _parse_indices(m.group(2))
        if indices:
            actions.append(ActionRequest(type="MEMORY_APPROVE_LIST", payload={"indices": indices}, confidence=0.9, source="nlu"))
            strip(r"\b(approve|confirm|keep)\s+memories?\s+[0-9,\sand]+\b")

    m = re.search(r"\b(reject|discard|remove)\s+memories?\s+([0-9,\sand]+)\b", s)
    if m:
        indices = _parse_indices(m.group(2))
        if indices:
            actions.append(ActionRequest(type="MEMORY_REJECT_LIST", payload={"indices": indices}, confidence=0.9, source="nlu"))
            strip(r"\b(reject|discard|remove)\s+memories?\s+[0-9,\sand]+\b")

    m = re.search(
        r"\b(accept|approve|keep)\s+(memories\s+)?([0-9,\sand]+)\s+but\s+(reject|discard|remove)\s+(memories\s+)?([0-9,\sand]+)\b",
        s,
    )
    if m:
        approve_idx = _parse_indices(m.group(3))
        reject_idx = _parse_indices(m.group(6))
        if approve_idx or reject_idx:
            actions.append(ActionRequest(
                type="MEMORY_APPROVE_REJECT_LIST",
                payload={"approve": approve_idx, "reject": reject_idx},
                confidence=0.9,
                source="nlu",
            ))
            strip(r"\b(accept|approve|keep)\s+(memories\s+)?[0-9,\sand]+\s+but\s+(reject|discard|remove)\s+(memories\s+)?[0-9,\sand]+\b")

    # ---- MEMORY vacuum
    if re.search(r"\b(vacuum|compact|cleanup|clean\s+up)\s+memory\b", s) or re.search(r"\bmemory\s+(vacuum|cleanup|clean\s+up)\b", s):
        actions.append(ActionRequest(type="MEMORY_VACUUM", payload={}, confidence=0.9, source="nlu"))
        strip(r"\b(vacuum|compact|cleanup|clean\s+up)\s+memory\b|\bmemory\s+(vacuum|cleanup|clean\s+up)\b")

    # Question heuristic
    is_question = ("?" in raw) or any(w in s for w in ["what", "which", "how", "why", "when"])

    return NLUResult(
        trace_id=trace_id,
        actions=actions,
        residual_text=residual.strip(),
        is_question=is_question,
        confidence=0.95 if actions else 0.60,
    )


# ---------------------------------------------------------------------------
# LLM-based intent classification (fallback for natural phrasing)
# ---------------------------------------------------------------------------

_INTENT_CLASSIFICATION_PROMPT = """\
You classify user voice commands for a voice assistant named Rin.
Given the user's text, determine if they want to perform a system action.

Respond with ONLY valid JSON. No other text.

Possible intents:
- {"intent": "set_stt", "mode": "local|cloud"} — switch speech-to-text engine
- {"intent": "set_chat", "mode": "local|cloud|auto"} — switch chat brain
- {"intent": "sleep"} — go to sleep/idle
- {"intent": "exit"} — quit/leave
- {"intent": "memory_on"} — enable memory
- {"intent": "memory_off"} — disable memory
- {"intent": "voice_enroll"} — enroll voice
- {"intent": "none"} — not a system command, just conversation

Examples:
"could you use the online speech recognition?" → {"intent": "set_stt", "mode": "cloud"}
"go back to the local one for listening" → {"intent": "set_stt", "mode": "local"}
"use the smarter brain for answers" → {"intent": "set_chat", "mode": "cloud"}
"stop saving what I say" → {"intent": "memory_off"}
"that's all for now, goodnight" → {"intent": "sleep"}
"what's the weather like?" → {"intent": "none"}
"""


def nlu_parse_with_llm_fallback(
    text: str,
    *,
    trace_id: str,
    call_local: Optional[Callable] = None,
) -> NLUResult:
    """
    Parse with regex first; if no actions found and text looks like it might
    be a command, try LLM classification as fallback.
    """
    result = nlu_parse(text, trace_id=trace_id)

    # If regex found actions, trust it
    if result.actions:
        return result

    # Only try LLM fallback if text looks like it could be a command
    if not _might_be_command(text):
        return result

    if call_local is None:
        return result

    # Try LLM classification
    try:
        meta: Dict[str, Any] = {}
        raw_response = call_local(text, _INTENT_CLASSIFICATION_PROMPT, meta)
        action = _parse_llm_intent(raw_response, trace_id=trace_id)
        if action is not None:
            result.actions.append(action)
            result.confidence = 0.80  # Lower confidence for LLM-classified
            print(f"[NLU_LLM] classified: {action.type} from '{text}'")
    except Exception as e:
        print(f"[NLU_LLM] fallback failed: {e}")

    return result


def _might_be_command(text: str) -> bool:
    """Quick check: does this text look like it might be a system command?"""
    s = (text or "").lower()
    command_indicators = [
        "switch", "change", "use", "turn", "enable", "disable",
        "go to", "set", "stop", "quit", "exit", "leave",
        "sleep", "idle", "wake", "enroll", "remember", "forget",
        "memory", "voice", "brain", "speech", "stt", "local", "cloud",
        "online", "offline", "smarter", "faster",
    ]
    return any(word in s for word in command_indicators)


def _parse_llm_intent(raw: str, *, trace_id: str) -> Optional[ActionRequest]:
    """Parse LLM JSON response into an ActionRequest."""
    if not raw:
        return None
    raw = raw.strip()
    # Extract JSON from response
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        obj = json.loads(raw[start:end + 1])
    except Exception:
        return None

    intent = str(obj.get("intent", "")).strip().lower()
    if intent == "none" or not intent:
        return None

    if intent == "set_stt":
        mode = str(obj.get("mode", "")).strip().lower()
        if mode in ("local", "cloud"):
            return ActionRequest(type="SET_STT", payload={"mode": mode}, confidence=0.80, source="model")
    elif intent == "set_chat":
        mode = str(obj.get("mode", "")).strip().lower()
        if mode in ("local", "cloud", "auto"):
            return ActionRequest(type="SET_CHAT", payload={"mode": mode}, confidence=0.80, source="model")
    elif intent == "sleep":
        return ActionRequest(type="SLEEP", payload={}, confidence=0.80, source="model")
    elif intent == "exit":
        return ActionRequest(type="EXIT", payload={}, confidence=0.80, source="model")
    elif intent == "memory_on":
        return ActionRequest(type="MEMORY_TOGGLE", payload={"enabled": True}, confidence=0.80, source="model")
    elif intent == "memory_off":
        return ActionRequest(type="MEMORY_TOGGLE", payload={"enabled": False}, confidence=0.80, source="model")
    elif intent == "voice_enroll":
        return ActionRequest(type="VOICE_ENROLL", payload={}, confidence=0.80, source="model")

    return None
