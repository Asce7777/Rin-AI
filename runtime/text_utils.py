# runtime/text_utils.py
"""Pure text cleaning, normalization, and validation helpers.

Extracted from text_turn.py for reuse across modules.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from contracts import RuntimeState


_WS_NORMALIZE_RE = re.compile(r"\s+")


def normalize_text(t: str) -> str:
    s = (t or "").strip()
    return _WS_NORMALIZE_RE.sub(" ", s)


def stt_mode_label(mode: str) -> str:
    return "LOCAL (Whisper)" if mode == "local" else "CLOUD (OpenAI Realtime)"


def clean_path_text(raw: str) -> str:
    s = normalize_text(raw)
    s = re.sub(r"^[\"'`]+|[\"'`]+$", "", s)
    s = re.sub(r"^[^\w]+|[^\w.\\/]+$", "", s)
    s = re.sub(r"^a\s+file\s+(called|named)\s+", "", s, flags=re.IGNORECASE)
    s = s.replace(" ", "")
    s = re.sub(r"^file[:\s]+", "", s, flags=re.IGNORECASE)
    s = s.strip()
    return s


def clean_content_text(raw: str) -> str:
    s = normalize_text(raw)
    s = re.sub(r"^[\"'`]+|[\"'`]+$", "", s)
    s = re.sub(r"^[.:\-\u2013\u2014\s]+", "", s)
    return s.strip()


def clean_url_text(raw: str) -> str:
    s = normalize_text(raw)
    s = re.sub(r"^[\"'`]+|[\"'`]+$", "", s)
    s = re.sub(r"[.?!]+$", "", s)
    s = re.sub(r"\s+(?:please|pls|thanks|thank\s+you)\s*$", "", s, flags=re.IGNORECASE)
    s = s.strip()
    if re.match(r"^\w+\.\w+", s) and not re.match(r"^https?://", s):
        s = "https://" + s
    return s


def strip_leading_filler(text: str) -> str:
    s = (text or "").strip()
    while True:
        new = re.sub(
            r"^(?:hey\s+)?(?:rin|rinn|ren|a\s+rin|a\s+ren|aaron|erin)\b[\s,]*",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip()
        new = re.sub(
            r"^(?:please\s+)?(?:okay|ok|now|so|then|and)\b[\s,]*",
            "",
            new,
            flags=re.IGNORECASE,
        ).strip()
        if new == s:
            break
        s = new
    return s


def normalize_summary_sentence(sentence: str) -> str:
    s = (sentence or "").strip().replace("\u2019", "'")
    s = re.sub(r"\s+'s\b", "'s", s)
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def dedupe_key(sentence: str) -> str:
    s = (sentence or "").lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_delete_query(query: str) -> str:
    s = normalize_text(query or "")
    s = re.sub(r"^(i\s+)?(like|love|prefer)\s+", "", s)
    s = re.sub(r"\b(memory|memories)\b", "", s)
    s = re.sub(r"\b(of|about|that|the|my)\b", "", s)
    s = re.sub(r"\b(me\s+(saying|telling|mentioning|seeing))\b", "", s)
    s = re.sub(r"\b(alright|yeah|please|ok|okay)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def reply_lines(text: str) -> Iterator[Tuple[str, bool]]:
    """Yield (line, inside_code), including fenced and indented code.

    Protocol examples and role labels in code must remain inert and copyable.
    """
    fence = ""
    for line in (text or "").splitlines():
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
        if fence:
            yield line, True
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = ""
        elif marker:
            fence = marker[1]
            yield line, True
        elif line.startswith(("    ", "\t")):
            yield line, True
        else:
            yield line, False


def prose_only(text: str) -> str:
    return "\n".join(line for line, in_code in reply_lines(text) if not in_code)


def sanitize_model_reply(text: str) -> Tuple[str, List[str]]:
    removed: List[str] = []
    cleaned_lines: List[str] = []
    for line, in_code in reply_lines(text):
        if in_code:
            cleaned_lines.append(line)
            continue
        s = line.strip()
        if re.match(r"^ACTION:", s, re.IGNORECASE):
            removed.append(line)
            continue
        if re.match(r"^(USER|ASSISTANT)\s*:", s, re.IGNORECASE):
            removed.append(line)
            continue
        cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines).strip()
    return (cleaned, removed)


def safe_json_loads(s: str) -> Optional[Dict[str, Any]]:
    if not s:
        return None
    s = s.strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    a = s.find("{")
    b = s.rfind("}")
    if a >= 0 and b > a:
        try:
            obj = json.loads(s[a : b + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


_QUESTION_START_RE = re.compile(
    r"^(are|is|was|were|do|does|did|can|could|would|should|will|what|which|why|how|who|where|when)\b")
_HEDGE_RE = re.compile(r"\b(but|wait|first|before|hold on|unless|what|which|why|how)\b")
# Every word a plain confirmation is made of ("yes please delete it", "that is correct").
_GO_AHEAD_WORDS = frozenset(
    "yes yep yeah yup sure ok okay confirm confirmed correct absolutely definitely alright fine right exactly "
    "please thanks thank you go ahead do it that that's this is it's i'm am and then now already just so "
    "delete open send run read write save remove create make the a new file profile one them all of for me "
    "i i'd would like want to".split())
# The whole reply is a go-ahead, even though "do it" and "why not" start like questions.
_GO_AHEAD_RE = re.compile(
    r"^(?:(?:yes|yeah|yep|yup|ok|okay|sure|alright|fine)[,.!]?\s+)?(?:please\s+)?"
    r"(?:do it|do that|do so|go for it|go ahead|go on|please do|delete it|send it|run it|why not|make it so)"
    r"(?:\s+(?:please|then|now|already))?[.!]*$")


def is_affirmation(text: str) -> bool:
    """True only for a short, plain go-ahead.

    This answers "did the user just confirm the staged action?" (deleting a file,
    forgetting a memory). A question or a hedge that happens to contain "sure",
    "ok" or "correct" - "are you sure that's the right file?", "ok but what is in
    it first" - is not a confirmation.
    """
    s = normalize_text(text or "").lower()
    if not s or is_negation(s):
        return False
    if re.search(r"\b(do\s+not|don't|no|not)\s+confirm\b", s):
        return False
    if _GO_AHEAD_RE.match(s):
        return True
    if "?" in s or _QUESTION_START_RE.match(s) or _HEDGE_RE.search(s) or len(s.split()) > 8:
        return False
    # The reply has to be nothing but the go-ahead. "Okay, play some music" opens with a
    # yes-word and is a new request, which must not run whatever was staged before it.
    words = re.findall(r"[a-z']+", s)
    if any(word not in _GO_AHEAD_WORDS for word in words):
        return False
    if re.search(r"\b(yes|yep|yeah|yup|sure|ok|okay|confirm|confirmed|correct|absolutely)\b", s):
        return True
    return any(p in s for p in ["do it", "delete it", "go ahead"])


def is_negation(text: str) -> bool:
    s = normalize_text(text or "").lower()
    if re.search(r"\b(no|nope|nah|cancel|never mind|nevermind|stop|no thanks|no thank you|not really|not now)\b", s):
        return True
    return any(p in s for p in ["don't", "do not", "no thanks"])


_ABOUT_RIN_RE = re.compile(
    r"\b(?:are|were)\s+you\s+(?:\w+\s+)?(?:using|running|on|in)\b|\byou(?:'re|\s+are)?\s+(?:currently\s+)?(?:using|running)\b"
    r"|\b(?:what|which)\b[^?]{0,40}\b(?:are\s+you|you're|do\s+you)\s+(?:\w+\s+)?(?:using|running|use|run|on|in)\b"
    r"|\bis\s+(?:your|the)\s+[\w\s-]{0,30}\b(?:enabled|active|on|off)\b|\bis\s+[\w\s-]{0,24}\b(?:enabled|active)\b")


def handle_runtime_query(text: str, state: "RuntimeState") -> Optional[str]:
    """Answer simple runtime state questions locally, bypassing the LLM.

    Returns a short answer string if the query matches, or None to fall through
    to the normal brain pipeline.  Only triggers when the user explicitly asks
    about *current* state (e.g. "are you using local whisper right now?").
    """
    s = (text or "").lower().strip()

    _CURRENT_INDICATORS = (
        "are you using", "you using", "is active", "is enabled",
        "right now", "currently using", "at the moment",
    )
    if not any(ind in s for ind in _CURRENT_INDICATORS):
        return None
    # It has to be a question about Rin herself. "My brain is fried right now" and "what's the
    # best model for coding right now?" mention the same words and belong to the conversation.
    if not _ABOUT_RIN_RE.search(s):
        return None

    _STT_KW = ("stt", "speech to text", "speech-to-text", "transcription", "whisper", "realtime")
    if any(k in s for k in _STT_KW):
        mode = "local Whisper" if state.stt_mode == "local" else "OpenAI Realtime cloud"
        return f"I'm currently using {mode} for speech-to-text."

    _BRAIN_KW = ("brain", "model", "llm", "chat mode")
    if any(k in s for k in _BRAIN_KW):
        from config import LOCAL_MODEL_NAME, NATIVE_TOOLS_ENABLED, OPENAI_CHAT_MODEL
        if state.chat_mode == "auto" and NATIVE_TOOLS_ENABLED:
            from brains.expert import describe_expert_config
            expert = describe_expert_config()
            tail = f" and call in my expert ({expert}) for the hard stuff" if expert else ""
            return f"I'm in auto mode — I think with local Ollama ({LOCAL_MODEL_NAME}){tail}."
        if state.chat_mode == "auto":
            return (
                f"I'm in auto mode — I route simple queries to local Ollama "
                f"({LOCAL_MODEL_NAME}) and complex ones to OpenAI ({OPENAI_CHAT_MODEL})."
            )
        if state.chat_mode == "local":
            return f"I'm using the local Ollama brain with {LOCAL_MODEL_NAME}."
        return f"I'm using the OpenAI cloud brain with {OPENAI_CHAT_MODEL}."

    _MEM_KW = ("memory", "memories")
    if any(k in s for k in _MEM_KW):
        write_state = "enabled" if state.memory_write_enabled else "disabled"
        read_state = "enabled" if state.memory_read_enabled else "disabled"
        return f"Memory write is {write_state} and memory read is {read_state}."

    return None


# Phrases where Rin says she is doing / did a web action. The verb has to be
# the action itself: "I'm always open to a debate" or "let me know if you want
# the web version" are not tool claims.
_TOOL_CLAIM_RES = (
    re.compile(
        r"\b(?:I'?ll|I\s+will|let\s+me|I'?m\s+going\s+to|I'?m\s+gonna)\s+(?:go\s+ahead\s+and\s+)?"
        r"(?:open|search|look\s+(?:it\s+|that\s+)?up|google|pull\s+up|browse"
        r"|check\s+(?:the\s+)?(?:web|internet|online))\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI'?m\s+(?:now\s+)?(?:opening|searching|looking\s+(?:it\s+|that\s+)?up|googling|pulling\s+up|browsing)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bI(?:'ve|\s+have)?\s+(?:just\s+)?(?:opened|searched|looked\s+(?:it\s+|that\s+)?up|googled|pulled\s+up)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:^|[.!?]\s+)(?:Opening|Searching|Googling|Pulling\s+up|Looking\s+up)\b"),
)


def reply_claims_tool_use(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if re.search(r"\b(can't|cannot|unable|won't|not able|can't access|don't have)\b", s, re.IGNORECASE):
        return False
    if re.search(r"\b(do you want|should I|would you like|can I|I can do that|proceed\?)\b", s, re.IGNORECASE):
        return False
    return any(p.search(s) for p in _TOOL_CLAIM_RES)
