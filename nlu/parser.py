# nlu/parser.py
"""
Natural Language Understanding for Rin.

Regex-based intent matching for well-known commands ("switch to cloud STT",
"memory off"). Low-confidence turns fall through to the backchannel /
normal-chat paths in the callers.

NOTE: Every regex used in the per-turn fast path is precompiled at module
load — see audit LAT-6. ``nlu_parse`` runs on every user turn (sometimes
tens of patterns), and the previous implementation passed raw string
patterns to ``re.search`` / ``re.sub`` on every call. Python's internal
re-cache mostly absorbs this but is bounded and not free. Precompiling
moves that cost to startup.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from contracts import ActionRequest, NLUResult
from nlu.timers import parse_timer_seconds


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
_NON_WORD_RE = re.compile(r"[^\w\s']")


# Audit REF-4: normalize_text is the canonical implementation in
# runtime.text_utils (also precompiled). Alias here so callers can keep
# using ``nlu.parser.normalize_text`` without duplicating the logic.
from runtime.text_utils import normalize_text  # noqa: E402,F401


def canon(t: str) -> str:
    """Lowercase, remove punctuation except apostrophes."""
    s = normalize_text(t).lower()
    s = _NON_WORD_RE.sub("", s)
    return _WS_RE.sub(" ", s).strip()


# Audit REF-4: delegate to the canonical implementation in
# ``runtime.text_utils`` so we don't maintain two copies of the same
# delete-query scrubber. (The module-level _DELETE_NORM_PATTERNS list was
# removed; runtime.text_utils does the same regex sequence.)
from runtime.text_utils import normalize_delete_query as _normalize_delete_query  # noqa: F401


_INDEX_WORD_MAP = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5,
    "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
}
_INDEX_RE = re.compile(
    r"\b(\d+|" + "|".join(sorted(_INDEX_WORD_MAP.keys(), key=len, reverse=True)) + r")\b"
)


def _parse_indices(text: str) -> List[int]:
    if not text:
        return []
    seen: List[int] = []
    for m in _INDEX_RE.finditer(text.lower()):
        tok = m.group(1)
        v = int(tok) if tok.isdigit() else _INDEX_WORD_MAP.get(tok)
        if not v:
            continue
        if v not in seen:
            seen.append(v)
    return seen


# ---------------------------------------------------------------------------
# Memory turn prefix patterns
# ---------------------------------------------------------------------------

_MEM_PREFIX_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in (
        r"^(don'?t|do\s*not|never)\s+(remember|save)\s+(this|that)[\s,.\-:]*",
        r"^(don'?t|do\s*not|never)\s+(remember|save)[\s,.\-:]*",
        r"^(forget|skip)\s+(this|that)[\s,.\-:]*",
        r"^(forget|skip)[\s,.\-:]*",
        r"^(private)[\s,.\-:]*",
        r"^(off\s+the\s+record)[\s,.\-:]*",
    )
]

# Public alias kept for backward compatibility (some external callers
# imported this list to introspect the prefix set).
MEMORY_TURN_PREFIX_PATTERNS = [p.pattern for p in _MEM_PREFIX_PATTERNS]


def strip_memory_turn_prefix(text: str) -> str:
    """Strip privacy-latch prefix from text so the rest can be processed."""
    for pattern in _MEM_PREFIX_PATTERNS:
        new_text = pattern.sub("", text).strip()
        if new_text != text:
            return new_text if new_text else text
    return text


_MEMORY_TRIGGER_TOKENS = (
    "remember", "my name is", "call me", "i prefer", "i like", "i don't like",
    "from now on", "always", "never", "timezone", "my birthday",
)


def memory_trigger_should_run(user_text: str) -> bool:
    """Quick heuristic: does this text likely contain memory-worthy content?"""
    s = (user_text or "").lower()
    return any(t in s for t in _MEMORY_TRIGGER_TOKENS)


# ---------------------------------------------------------------------------
# Compiled per-branch patterns for the fast NLU path
# ---------------------------------------------------------------------------

# Each entry pairs a *match* pattern with the *strip* pattern that should
# scrub the matched fragment from the residual brain prompt. They are kept
# as a pair so we can compile once and reference both compiled forms in
# ``nlu_parse`` below.

# EXIT / SLEEP only fire when a whole sentence is the command ("Okay, please
# quit.", "That's enough. Go to sleep.") and nothing but a sign-off follows.
# Matching the words anywhere shut Rin down on "I'm gonna rage quit this game",
# "where's the exit?", "I didn't sleep well" and "thanks Rin, what time is it?".
_CLAUSE_SPLIT_RE = re.compile(r"[.!?;\n]+")
_COMMAND_QUOTE_RE = re.compile(r'"[^"\n]*"|“[^”\n]*”|`[^`\n]*`|(?<!\w)\x27[^\x27\n]*\x27(?!\w)')
_CLAUSE_LEAD_RE = re.compile(r"^(?:(?:hey|hi|yo|ok|okay|alright|so|and|now|well|um+|uh+|rin)\s+)+")
_CONTROL_PREFIX = (
    r"(?:i\s+think\s+)?(?:(?:just\s+)?right\s+now\s+)?"
    r"(?:please\s+)?(?:(?:can|could|would)\s+you\s+(?:please\s+)?|you\s+can\s+|"
    r"i\s+(?:need|want)\s+you\s+to\s+(?:please\s+)?|"
    r"i(?:'d|\s+would)\s+like\s+(?:for\s+)?you\s+to\s+(?:please\s+)?)?"
)

_RE_EXIT_CLAUSE = re.compile(
    r"^" + _CONTROL_PREFIX +
    r"(?:do\s+(?:the\s+)?)?"
    r"(?:quit|exit|shut\s*down|power\s+off|stop\s+listening|stop\s+rin)"
    r"(?:\s+(?:now|please|rin|(?:the\s+)?command|the\s+program|the\s+app|for\s+(?:now|today|the\s+day)))*$"
)
_RE_FAREWELL_EXIT = re.compile(r"^(?:good\s*bye|bye)(?:\s+rin)?$")
_RE_EXIT_STRIP = re.compile(r"\b(quit|exit)\b|\bstop\b.*\b(rin|listening)\b", re.IGNORECASE)

_RE_SLEEP_CLAUSE = re.compile(
    r"^" + _CONTROL_PREFIX + r"(?:time\s+to\s+)?"
    r"(?:go\s+(?:to\s+)?sleep|go\s+idle|sleep(?:\s+mode)?)"
    r"(?:\s+(?:now|then|please|rin|for\s+(?:now|a\s+bit|a\s+while)))*$"
    r"|^(?:thanks?|thank\s+you)\s+rin(?:\s+that'?s\s+(?:all|it))?$"
)
_RE_SLEEP_STRIP = re.compile(r"\b(go\s+idle|sleep)\b|\bthanks?\s+rin\b", re.IGNORECASE)

_RE_SIGN_OFF = re.compile(
    r"^(?:good\s*night|night|bye|bye\s+bye|goodbye|see\s+(?:you|ya)(?:\s+later)?|later|"
    r"thanks?|thank\s+you|love\s+you|sweet\s+dreams)(?:\s+rin)?$"
)

_RE_VOICE_ENROLL_MATCH = (
    re.compile(r"\b(enroll|register|set\s*up|setup|train)\s+(my\s+)?voice\b"),
    re.compile(r"\b(voice\s+enrollment|voice\s+id\s+enroll|enroll\s+voice)\b"),
)
_RE_VOICE_ENROLL_STRIP = re.compile(
    r"\b(enroll|register|set\s*up|setup|train)\s+(my\s+)?voice\b|\b(voice\s+enrollment|voice\s+id\s+enroll|enroll\s+voice)\b",
    re.IGNORECASE,
)

_RE_STT_LOCAL_MATCH = (
    re.compile(r"\b(switch|change|go)\s*(back)?\s*(to)?\s*local\s*(stt|speech|whisper)?\b"),
    re.compile(r"\buse\s+(local|whisper)\s*(stt|speech)?\b"),
    re.compile(r"\blocal\s+stt\b"),
)
_RE_STT_LOCAL_STRIP = re.compile(
    r"\b(switch|change|go)\s*(back)?\s*(to)?\s*local\s*(stt|speech|whisper)?\b|\buse\s+(local|whisper)\s*(stt|speech)?\b|\blocal\s+stt\b",
    re.IGNORECASE,
)

_RE_STT_CLOUD_MATCH = (
    re.compile(r"\b(switch|change|go)\s*(back)?\s*(to)?\s*(cloud|realtime|openai)\s*(stt|speech)?\b"),
    re.compile(r"\buse\s+(cloud|realtime|openai)\s*(stt|speech)?\b"),
    re.compile(r"\bcloud\s+stt\b"),
)
_RE_STT_CLOUD_STRIP = re.compile(
    r"\b(switch|change|go)\s*(back)?\s*(to)?\s*(cloud|realtime|openai)\s*(stt|speech)?\b|\buse\s+(cloud|realtime|openai)\s*(stt|speech)?\b|\bcloud\s+stt\b",
    re.IGNORECASE,
)

_RE_CHAT_CLOUD_MATCH = re.compile(r"\b(set|use|switch to|change to)\s+(cloud|openai)\s+(chat|brain|mode)\b")
_RE_CHAT_CLOUD_STRIP = re.compile(
    r"\b(set|use|switch to|change to)\s+(cloud|openai)\s+(chat|brain|mode)\b|\b(use cloud brain|cloud chat)\b",
    re.IGNORECASE,
)
_RE_CHAT_LOCAL_MATCH = re.compile(r"\b(set|use|switch to|change to)\s+(local)\s+(chat|brain|mode)\b")
_RE_CHAT_LOCAL_STRIP = re.compile(
    r"\b(set|use|switch to|change to)\s+local\s+(chat|brain|mode)\b|\b(use local brain|local chat)\b",
    re.IGNORECASE,
)
_RE_CHAT_AUTO_MATCH = (
    re.compile(r"\b(set|use|switch to|change to|go back to|return to)\s+(auto|default)\s+(chat|brain|mode)\b"),
    re.compile(r"\b(auto|default)\s+(chat|brain|mode)\b"),
)
_RE_CHAT_AUTO_STRIP = re.compile(
    r"\b(set|use|switch to|change to|go back to|return to)\s+(auto|default)\s+(chat|brain|mode)\b|\b(auto|default)\s+(chat|brain|mode)\b|\b(auto mode|default mode|go back to auto|go back to default)\b",
    re.IGNORECASE,
)

_RE_MEM_TOGGLE_ON_MATCH = re.compile(r"\b(turn|set)\s+memory\s+(on|enable)\b")
_RE_MEM_TOGGLE_ON_STRIP = re.compile(r"\b(turn|set)\s+memory\s+(on|enable)\b|\b(memory on|enable memory)\b", re.IGNORECASE)
_RE_MEM_TOGGLE_OFF_MATCH = re.compile(r"\b(turn|set)\s+memory\s+(off|disable)\b")
_RE_MEM_TOGGLE_OFF_STRIP = re.compile(r"\b(turn|set)\s+memory\s+(off|disable)\b|\b(memory off|disable memory)\b", re.IGNORECASE)

# Privacy latch phrases. A bare "private" ("private match") or "I don't
# remember that" (the user forgetting) must not mark the turn off-record.
_RE_PRIVACY_PHRASES = (
    re.compile(
        r"\b(?:keep\s+(?:this|that|it)\s+(?:private|between\s+us)|(?:this|that)\s+is\s+private"
        r"|that'?s\s+private|between\s+you\s+and\s+me|just\s+between\s+us)\b"
    ),
    re.compile(r"\boff\s+the\s+record\b"),
)
_RE_PRIVACY_DONT_SAVE = re.compile(
    r"\b(?:don'?t|do\s+not|never)\s+(?:remember|save|store)\s+(?:this|that|it|any\s+of\s+(?:this|that))\b"
)
_RE_PRIVACY_FIRST_PERSON = re.compile(
    r"\b(?:i|we|you|they|he|she)\s+(?:really\s+|just\s+|still\s+)?(?:don'?t|do\s+not|never)\s+(?:remember|save)\b"
)
_RE_PRIVACY_FORGET_THIS = re.compile(r"\bforget\s+(this|that)\b(?:\s+please)?\s*(?:$|[.!?])")
# "Don't forget (that) X" asks Rin to remember X — never a delete or a privacy latch.
_RE_DONT_FORGET = re.compile(r"\b(?:don'?t|do\s+not|never|won'?t)\s+forget\b")
_RE_PRIVACY_LATCH_STRIP = re.compile(
    r"\b(don'?t|do\s*not|never)\s+(remember|save|store)\b|\bforget\s+(this|that)\b"
    r"|\bkeep\s+(?:this|that|it)\s+private\b|\boff\s+the\s+record\b",
    re.IGNORECASE,
)

_RE_REMEMBER_THIS = re.compile(r"\bremember\s+this\b")
_RE_REMEMBER_THIS_NEG = re.compile(r"\b(don'?t|do\s*not|never)\b")

_RE_MEM_DELETE_EXACT = re.compile(r"\b(forget|delete|remove)\s+memory\s+(profile|preference|fact|commitment|note)\s+(.+)\b")
_RE_MEM_DELETE_EXACT_STRIP = re.compile(r"\b(forget|delete|remove)\s+memory\s+(profile|preference|fact|commitment|note)\s+(.+)\b", re.IGNORECASE)

# (compiled_pattern, group_index, compiled_strip)
_FUZZY_DELETE_PATTERNS = [
    (re.compile(r"\bforget\s+that\s+(.+)"), 1),
    (re.compile(r"\b(forget|delete|remove)\s+((my|your|the)\s+)?memory\s+of\s+(.+)"), 4),
    (re.compile(r"\b(forget|delete|remove)\s+(the\s+)?memory\s+(about\s+|that\s+)?(.+)"), 4),
    (re.compile(r"\bstop\s+remembering\s+(that\s+)?(.+)"), 2),
    (re.compile(r"\bforget\s+what\s+you\s+(know|remember)\s+about\s+(.+)"), 2),
    (re.compile(r"\bdelete\s+what\s+you\s+(know|remember)\s+about\s+(.+)"), 2),
]
_RE_FUZZY_QUERY_PREFIX = re.compile(r"^(that|the|my|i)\s+")

_RE_TODAY_MEM = re.compile(r"\b(?:what\s+(?:do|did)\s+you\s+remember|do\s+you\s+remember|memor(?:y|ies))\b")
_RE_TODAY_MEM_STRIP = re.compile(
    r"\b(remember|memories|memory)\b.*\btoday\b|\btoday\b.*\b(remember|memories|memory)\b",
    re.IGNORECASE,
)
_RE_TODAY_DIGEST_MATCH = re.compile(r"\b(today\s+summary|today\s+digest|today\s+report)\b")
_RE_TODAY_DIGEST_STRIP = re.compile(r"\b(today\s+summary|today\s+digest|today\s+report)\b", re.IGNORECASE)

_RE_MEM_SEARCH_MATCH = re.compile(
    r"\b(what do you remember about|do you remember(?: anything)? about|remember anything about|search memories for|find memories about|memory search|what do you remember from|do you remember from)\s+(.+)\b"
)
_RE_MEM_SEARCH_STRIP = re.compile(
    r"\b(what do you remember about|do you remember(?: anything)? about|remember anything about|search memories for|find memories about|memory search|what do you remember from|do you remember from)\s+(.+)\b",
    re.IGNORECASE,
)

_RE_MEM_LIST = (
    re.compile(r"\b(list|show)\s+(my|your)\s+memories\b"),
    re.compile(r"\bwhat do you remember\b"),
)
_RE_MEM_LIST_STRIP = re.compile(r"\b(list|show)\s+(my|your)\s+memories\b|\bwhat do you remember\b", re.IGNORECASE)

_RE_RAG_DEBUG_MATCH = re.compile(r"\b(show|list|debug)\s+rag\s+(hits|results|matches)\s+(for|about)\s+(.+)\b")
_RE_RAG_DEBUG_STRIP = re.compile(r"\b(show|list|debug)\s+rag\s+(hits|results|matches)\s+(for|about)\s+(.+)\b", re.IGNORECASE)

_RE_INDEX_STATE = (
    re.compile(r"\b(show|list)\s+(my\s+)?rag\s+index\s+state\b"),
    re.compile(r"\b(show|list)\s+index\s+state\b"),
)
_RE_INDEX_STATE_STRIP = re.compile(r"\b(show|list)\s+(my\s+)?rag\s+index\s+state\b|\b(show|list)\s+index\s+state\b", re.IGNORECASE)
_RE_INDEX_STATE_USER_MATCH = re.compile(r"\b(show|list)\s+index\s+state\s+for\s+user\s+([a-z0-9_\-]+)\b", re.IGNORECASE)
_RE_INDEX_STATE_USER_STRIP = re.compile(r"\b(show|list)\s+index\s+state\s+for\s+user\s+[a-z0-9_\-]+\b", re.IGNORECASE)
_RE_RAG_REBUILD_MATCH = re.compile(r"\brebuild\s+rag\s+index(?:\s+for\s+user\s+([a-z0-9_\-]+))?\b", re.IGNORECASE)
_RE_RAG_REBUILD_STRIP = re.compile(r"\brebuild\s+rag\s+index(?:\s+for\s+user\s+[a-z0-9_\-]+)?\b", re.IGNORECASE)

_RE_SYSTEM_STATUS_MATCH = re.compile(r"\b(system\s+status|status\s+check|system\s+health|show\s+status|check\s+status|health\s+check)\b")
_RE_SYSTEM_STATUS_STRIP = re.compile(r"\b(system\s+status|status\s+check|system\s+health|show\s+status|check\s+status|health\s+check)\b", re.IGNORECASE)

_RE_PROV_LIST_MATCH = re.compile(r"\b(list|show|review)\s+(my\s+|your\s+)?provisional\s+memories\b")
_RE_PROV_LIST_STRIP = re.compile(r"\b(list|show|review)\s+(my\s+|your\s+)?provisional\s+memories\b", re.IGNORECASE)

_RE_APPROVE_NUM_MATCH = re.compile(r"\b(approve|confirm|keep)\s+(provisional\s+)?memory\s+#?\s*(\d+)\b")
_RE_APPROVE_NUM_STRIP = re.compile(r"\b(approve|confirm|keep)\s+(provisional\s+)?memory\s+#?\s*(\d+)\b", re.IGNORECASE)
_RE_APPROVE_NUMBER_WORD_MATCH = re.compile(r"\b(approve|confirm|keep)\s+number\s+([0-9a-z]+)\b")
_RE_APPROVE_NUMBER_WORD_STRIP = re.compile(r"\b(approve|confirm|keep)\s+number\s+([0-9a-z]+)\b", re.IGNORECASE)

_RE_REJECT_NUM_MATCH = re.compile(r"\b(reject|discard|remove)\s+(provisional\s+)?memory\s+#?\s*(\d+)\b")
_RE_REJECT_NUM_STRIP = re.compile(r"\b(reject|discard|remove)\s+(provisional\s+)?memory\s+#?\s*(\d+)\b", re.IGNORECASE)
_RE_REJECT_NUMBER_WORD_MATCH = re.compile(r"\b(reject|discard|remove)\s+number\s+([0-9a-z]+)\b")
_RE_REJECT_NUMBER_WORD_STRIP = re.compile(r"\b(reject|discard|remove)\s+number\s+([0-9a-z]+)\b", re.IGNORECASE)

_RE_APPROVE_ALL_MATCH = re.compile(r"\b(approve|confirm|keep)\s+all\s+(provisional\s+)?memories\b")
_RE_APPROVE_ALL_STRIP = re.compile(r"\b(approve|confirm|keep)\s+all\s+(provisional\s+)?memories\b", re.IGNORECASE)
_RE_REJECT_ALL_MATCH = re.compile(r"\b(reject|discard|remove)\s+all\s+(provisional\s+)?memories\b")
_RE_REJECT_ALL_STRIP = re.compile(r"\b(reject|discard|remove)\s+all\s+(provisional\s+)?memories\b", re.IGNORECASE)

_RE_APPROVE_LIST_MATCH = re.compile(r"\b(approve|confirm|keep)\s+memories?\s+([0-9,\sand]+)\b")
_RE_APPROVE_LIST_STRIP = re.compile(r"\b(approve|confirm|keep)\s+memories?\s+[0-9,\sand]+\b", re.IGNORECASE)
_RE_REJECT_LIST_MATCH = re.compile(r"\b(reject|discard|remove)\s+memories?\s+([0-9,\sand]+)\b")
_RE_REJECT_LIST_STRIP = re.compile(r"\b(reject|discard|remove)\s+memories?\s+[0-9,\sand]+\b", re.IGNORECASE)

_RE_APPROVE_REJECT_MATCH = re.compile(
    r"\b(accept|approve|keep)\s+(memories\s+)?([0-9,\sand]+)\s+but\s+(reject|discard|remove)\s+(memories\s+)?([0-9,\sand]+)\b"
)
_RE_APPROVE_REJECT_STRIP = re.compile(
    r"\b(accept|approve|keep)\s+(memories\s+)?[0-9,\sand]+\s+but\s+(reject|discard|remove)\s+(memories\s+)?[0-9,\sand]+\b",
    re.IGNORECASE,
)

_RE_VACUUM_MATCH = (
    re.compile(r"\b(vacuum|compact|cleanup|clean\s+up)\s+memory\b"),
    re.compile(r"\bmemory\s+(vacuum|cleanup|clean\s+up)\b"),
)
_RE_VACUUM_STRIP = re.compile(
    r"\b(vacuum|compact|cleanup|clean\s+up)\s+memory\b|\bmemory\s+(vacuum|cleanup|clean\s+up)\b",
    re.IGNORECASE,
)

_QUESTION_WORDS = ("what", "which", "how", "why", "when")


# ---------------------------------------------------------------------------
# Regex-based NLU (fast path)
# ---------------------------------------------------------------------------

def _command_clauses(raw: str) -> List[str]:
    """Split an utterance into canonical sentences with leading fillers removed."""
    clauses: List[str] = []
    # Quoted command examples are conversation, including punctuation inside
    # the quote that would otherwise create a standalone command sentence.
    unquoted = _COMMAND_QUOTE_RE.sub(" quoted text ", raw or "")
    for part in _CLAUSE_SPLIT_RE.split(unquoted):
        clause = _CLAUSE_LEAD_RE.sub("", canon(part)).strip()
        if clause:
            clauses.append(clause)
    return clauses


def _lifecycle_command(clauses: List[str]) -> str | None:
    """Match complete commands, including explicit quit-or-sleep alternatives."""
    for i in range(len(clauses) - 1, -1, -1):
        if not all(_RE_SIGN_OFF.fullmatch(c) for c in clauses[i + 1:]):
            continue
        # A final explicit request can follow a conversational preamble.
        # Require the polite command prefix; never match a bare keyword in
        # a question such as "why did you quit?".
        clause = re.sub(r"^.*\bbut\s+(?=(?:can|could|would)\s+you\s+)", "", clauses[i])
        choices = re.split(r"\s+or\s+(?:(?:actually|just)\s+)*", clause)
        commands = [
            "EXIT" if _RE_EXIT_CLAUSE.fullmatch(choice) else
            "SLEEP" if _RE_SLEEP_CLAUSE.fullmatch(choice) else None
            for choice in choices
        ]
        if commands and all(commands):
            # Either was requested; sleep is the reversible option.
            return "SLEEP" if "SLEEP" in commands else "EXIT"
    # An explicit sleep/exit above wins over a following polite farewell.
    if clauses and _RE_FAREWELL_EXIT.fullmatch(clauses[-1]):
        return "EXIT"
    return None


def nlu_parse(text: str, *, trace_id: str) -> NLUResult:
    """Parse user text for known intents/actions using precompiled regex patterns."""
    raw = normalize_text(text)
    s = canon(raw)
    clauses = _command_clauses(raw)
    lifecycle = _lifecycle_command(clauses)
    dont_forget = bool(_RE_DONT_FORGET.search(s))

    actions: List[ActionRequest] = []
    residual = raw

    timer_seconds = parse_timer_seconds(raw)
    if timer_seconds is not None:
        actions.append(ActionRequest(type="SET_TIMER", payload={"seconds": timer_seconds}))
        residual = ""

    def strip(pattern: re.Pattern) -> None:
        nonlocal residual
        residual = pattern.sub(" ", residual)
        residual = _WS_RE.sub(" ", residual).strip()

    # ---- EXIT
    if lifecycle == "EXIT":
        actions.append(ActionRequest(type="EXIT", payload={}, confidence=0.95, source="nlu"))
        strip(_RE_EXIT_STRIP)

    # ---- SLEEP
    if lifecycle == "SLEEP":
        actions.append(ActionRequest(type="SLEEP", payload={}, confidence=0.95, source="nlu"))
        strip(_RE_SLEEP_STRIP)

    # ---- VOICE enrollment
    if any(p.search(s) for p in _RE_VOICE_ENROLL_MATCH):
        actions.append(ActionRequest(type="VOICE_ENROLL", payload={}, confidence=0.95, source="nlu"))
        strip(_RE_VOICE_ENROLL_STRIP)

    # ---- STT mode (mutual exclusion)
    stt_matched = False
    if any(p.search(s) for p in _RE_STT_LOCAL_MATCH):
        actions.append(ActionRequest(type="SET_STT", payload={"mode": "local"}, confidence=0.95, source="nlu"))
        strip(_RE_STT_LOCAL_STRIP)
        stt_matched = True

    if not stt_matched and any(p.search(s) for p in _RE_STT_CLOUD_MATCH):
        actions.append(ActionRequest(type="SET_STT", payload={"mode": "cloud"}, confidence=0.95, source="nlu"))
        strip(_RE_STT_CLOUD_STRIP)

    # ---- CHAT mode
    if _RE_CHAT_CLOUD_MATCH.search(s) or s in {"use cloud brain", "cloud chat"}:
        actions.append(ActionRequest(type="SET_CHAT", payload={"mode": "cloud"}, confidence=0.95, source="nlu"))
        strip(_RE_CHAT_CLOUD_STRIP)

    if _RE_CHAT_LOCAL_MATCH.search(s) or s in {"use local brain", "local chat"}:
        actions.append(ActionRequest(type="SET_CHAT", payload={"mode": "local"}, confidence=0.95, source="nlu"))
        strip(_RE_CHAT_LOCAL_STRIP)

    if any(p.search(s) for p in _RE_CHAT_AUTO_MATCH) \
       or s in {"auto mode", "default mode", "go back to auto", "go back to default"}:
        actions.append(ActionRequest(type="SET_CHAT", payload={"mode": "auto"}, confidence=0.95, source="nlu"))
        strip(_RE_CHAT_AUTO_STRIP)

    # ---- MEMORY toggle
    if _RE_MEM_TOGGLE_ON_MATCH.search(s) or s in {"memory on", "enable memory"}:
        actions.append(ActionRequest(type="MEMORY_TOGGLE", payload={"enabled": True}, confidence=0.95, source="nlu"))
        strip(_RE_MEM_TOGGLE_ON_STRIP)

    if _RE_MEM_TOGGLE_OFF_MATCH.search(s) or s in {"memory off", "disable memory"}:
        actions.append(ActionRequest(type="MEMORY_TOGGLE", payload={"enabled": False}, confidence=0.95, source="nlu"))
        strip(_RE_MEM_TOGGLE_OFF_STRIP)

    # ---- MEMORY turn privacy latch
    privacy_patterns = list(_RE_PRIVACY_PHRASES)
    if not _RE_PRIVACY_FIRST_PERSON.search(s):
        privacy_patterns.append(_RE_PRIVACY_DONT_SAVE)
    if not dont_forget:
        privacy_patterns.append(_RE_PRIVACY_FORGET_THIS)
    if any(p.search(s) for p in privacy_patterns):
        actions.append(ActionRequest(type="MEMORY_TURN", payload={"allow": False}, confidence=0.95, source="nlu"))
        strip(_RE_PRIVACY_LATCH_STRIP)

    if _RE_REMEMBER_THIS.search(s) and not _RE_REMEMBER_THIS_NEG.search(s):
        actions.append(ActionRequest(type="MEMORY_TURN", payload={"allow": True}, confidence=0.95, source="nlu"))
        strip(_RE_REMEMBER_THIS)

    if dont_forget and not any(a.type == "MEMORY_TURN" for a in actions):
        actions.append(ActionRequest(type="MEMORY_TURN", payload={"allow": True}, confidence=0.9, source="nlu"))

    # ---- MEMORY delete (exact + fuzzy)
    m = _RE_MEM_DELETE_EXACT.search(s)
    if m:
        mtype = m.group(2).lower().strip()
        key = m.group(3).strip()
        if key:
            actions.append(ActionRequest(type="MEMORY_DELETE", payload={"mtype": mtype, "key": key}, confidence=0.95, source="nlu"))
            strip(_RE_MEM_DELETE_EXACT_STRIP)

    for pattern, group_idx in ([] if dont_forget else _FUZZY_DELETE_PATTERNS):
        mm = pattern.search(s)
        if mm:
            query = (mm.group(group_idx) or "").strip()
            query = _RE_FUZZY_QUERY_PREFIX.sub("", query).strip()
            query = _normalize_delete_query(query)
            if len(query) >= 3:
                actions.append(ActionRequest(type="MEMORY_DELETE_FUZZY", payload={"query": query}, confidence=0.85, source="nlu"))
                strip(pattern)
            break

    # ---- MEMORY list/search
    if ("today" in s) and _RE_TODAY_MEM.search(s):
        actions.append(ActionRequest(type="MEMORY_SEARCH", payload={"query": "today"}, confidence=0.9, source="nlu"))
        strip(_RE_TODAY_MEM_STRIP)

    if _RE_TODAY_DIGEST_MATCH.search(s):
        actions.append(ActionRequest(type="MEMORY_SEARCH", payload={"query": "today summary"}, confidence=0.9, source="nlu"))
        strip(_RE_TODAY_DIGEST_STRIP)

    m = _RE_MEM_SEARCH_MATCH.search(s)
    if m and not any(a.type == "MEMORY_SEARCH" for a in actions):
        query = m.group(2).strip()
        if query:
            actions.append(ActionRequest(type="MEMORY_SEARCH", payload={"query": query}, confidence=0.9, source="nlu"))
            strip(_RE_MEM_SEARCH_STRIP)

    if not any(a.type == "MEMORY_SEARCH" for a in actions):
        if any(p.search(s) for p in _RE_MEM_LIST):
            actions.append(ActionRequest(type="MEMORY_LIST", payload={}, confidence=0.9, source="nlu"))
            strip(_RE_MEM_LIST_STRIP)

    m = _RE_RAG_DEBUG_MATCH.search(s)
    if m:
        query = m.group(4).strip()
        if query:
            actions.append(ActionRequest(type="MEMORY_RAG_DEBUG", payload={"query": query}, confidence=0.9, source="nlu"))
            strip(_RE_RAG_DEBUG_STRIP)

    if any(p.search(s) for p in _RE_INDEX_STATE):
        actions.append(ActionRequest(type="MEMORY_INDEX_STATE", payload={}, confidence=0.9, source="nlu"))
        strip(_RE_INDEX_STATE_STRIP)

    m = _RE_INDEX_STATE_USER_MATCH.search(s)
    if m:
        actions.append(ActionRequest(type="MEMORY_INDEX_STATE_USER", payload={"user_id": m.group(2)}, confidence=0.9, source="nlu"))
        strip(_RE_INDEX_STATE_USER_STRIP)

    m = _RE_RAG_REBUILD_MATCH.search(s)
    if m:
        payload: Dict[str, Any] = {}
        if m.group(1):
            payload["user_id"] = m.group(1)
        actions.append(ActionRequest(type="MEMORY_RAG_REBUILD", payload=payload, confidence=0.9, source="nlu"))
        strip(_RE_RAG_REBUILD_STRIP)

    if _RE_SYSTEM_STATUS_MATCH.search(s):
        actions.append(ActionRequest(type="SYSTEM_STATUS", payload={}, confidence=0.9, source="nlu"))
        strip(_RE_SYSTEM_STATUS_STRIP)

    # ---- MEMORY provisional review
    if _RE_PROV_LIST_MATCH.search(s):
        actions.append(ActionRequest(type="MEMORY_LIST_PROVISIONAL", payload={}, confidence=0.9, source="nlu"))
        strip(_RE_PROV_LIST_STRIP)

    m = _RE_APPROVE_NUM_MATCH.search(s)
    if m:
        actions.append(ActionRequest(type="MEMORY_APPROVE", payload={"index": int(m.group(3))}, confidence=0.9, source="nlu"))
        strip(_RE_APPROVE_NUM_STRIP)

    m = _RE_APPROVE_NUMBER_WORD_MATCH.search(s)
    if m:
        idxs = _parse_indices(m.group(2))
        if idxs:
            actions.append(ActionRequest(type="MEMORY_APPROVE", payload={"index": idxs[0]}, confidence=0.9, source="nlu"))
            strip(_RE_APPROVE_NUMBER_WORD_STRIP)

    m = _RE_REJECT_NUM_MATCH.search(s)
    if m:
        actions.append(ActionRequest(type="MEMORY_REJECT", payload={"index": int(m.group(3))}, confidence=0.9, source="nlu"))
        strip(_RE_REJECT_NUM_STRIP)

    m = _RE_REJECT_NUMBER_WORD_MATCH.search(s)
    if m:
        idxs = _parse_indices(m.group(2))
        if idxs:
            actions.append(ActionRequest(type="MEMORY_REJECT", payload={"index": idxs[0]}, confidence=0.9, source="nlu"))
            strip(_RE_REJECT_NUMBER_WORD_STRIP)

    if _RE_APPROVE_ALL_MATCH.search(s):
        actions.append(ActionRequest(type="MEMORY_APPROVE_ALL", payload={}, confidence=0.9, source="nlu"))
        strip(_RE_APPROVE_ALL_STRIP)

    if _RE_REJECT_ALL_MATCH.search(s):
        actions.append(ActionRequest(type="MEMORY_REJECT_ALL", payload={}, confidence=0.9, source="nlu"))
        strip(_RE_REJECT_ALL_STRIP)

    m = _RE_APPROVE_LIST_MATCH.search(s)
    if m:
        indices = _parse_indices(m.group(2))
        if indices:
            actions.append(ActionRequest(type="MEMORY_APPROVE_LIST", payload={"indices": indices}, confidence=0.9, source="nlu"))
            strip(_RE_APPROVE_LIST_STRIP)

    m = _RE_REJECT_LIST_MATCH.search(s)
    if m:
        indices = _parse_indices(m.group(2))
        if indices:
            actions.append(ActionRequest(type="MEMORY_REJECT_LIST", payload={"indices": indices}, confidence=0.9, source="nlu"))
            strip(_RE_REJECT_LIST_STRIP)

    m = _RE_APPROVE_REJECT_MATCH.search(s)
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
            strip(_RE_APPROVE_REJECT_STRIP)

    # ---- MEMORY vacuum
    if any(p.search(s) for p in _RE_VACUUM_MATCH):
        actions.append(ActionRequest(type="MEMORY_VACUUM", payload={}, confidence=0.9, source="nlu"))
        strip(_RE_VACUUM_STRIP)

    is_question = ("?" in raw) or any(w in s for w in _QUESTION_WORDS)

    return NLUResult(
        trace_id=trace_id,
        actions=actions,
        residual_text=residual.strip(),
        is_question=is_question,
        confidence=0.95 if actions else 0.60,
    )

