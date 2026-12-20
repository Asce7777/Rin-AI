"""Speech effects for Rin — filler words and emotional expressiveness.

Post-processes LLM output to occasionally add natural speech disfluencies that
make Rin sound less like a perfect AI and more like a real person.  Effects are
disabled by default and can be toggled via RIN_ENABLE_SPEECH_EFFECTS.

Design principles:
- Optional fillers belong only at the start of a response, never between chunks.
- A skip-pattern prevents double-stacking (e.g. "oh, oh that's cool").
- Probabilities are mood/tone aware: higher energy = more fillers, serious/sad = none.
- Self-interruptions are NOT applied (random mid-sentence edits sound robotic).
"""
from __future__ import annotations

import random
import re


# --- Filler word pools, grouped by energy level --------------------------

_FILLERS_CALM = [
    "well, ", "hmm, ", "I mean, ",
]

_FILLERS_NORMAL = [
    "well, ", "oh, ", "so, ", "hmm, ", "I mean, ",
]

_FILLERS_ENERGETIC = [
    "oh, ", "ooh, ", "so, ", "okay so, ", "right, ",
]


# Sentence-start patterns where a filler would sound wrong or redundant
_FILLER_SKIP_STARTS = re.compile(
    r"^(?:(?:yes|no|yeah|nah|nope|sure|right|okay|ok|alright|oh|ooh|hmm|hm|uh|um|ah|well|so|hey|hi|hello)\b|"
    r"I'm |I am |I don't|I can't|I won't|don't |let me|that's |it's |"
    r"I mean|ACTION:)",
    re.IGNORECASE,
)


def can_add_filler(text: str) -> bool:
    """Whether a response opener can accept an optional vocal interjection.

    Callers must also check that this is the first spoken chunk. A chunk
    boundary is not necessarily a sentence boundary (newlines can split one).
    """
    text = (text or "").lstrip()
    return bool(
        len(text) >= 15
        and not text.startswith(("ACTION:", "(", "```", '"', "'", "“", "‘"))
        and not _FILLER_SKIP_STARTS.match(text.lstrip(".…—–- "))
    )


def _pick_filler_pool(mood_energy: float) -> list[str]:
    if mood_energy > 0.7:
        return _FILLERS_ENERGETIC
    if mood_energy < 0.3:
        return _FILLERS_CALM
    return _FILLERS_NORMAL


def apply_filler_words(
    text: str,
    probability: float = 0.06,
    mood_energy: float = 0.5,
) -> str:
    """Occasionally prepend a filler to the opening of a complete response."""
    if not can_add_filler(text):
        return text
    if random.random() < probability:
        pool = _pick_filler_pool(mood_energy)
        filler = random.choice(pool)
        # Preserve proper nouns, acronyms and "I"; random lowercasing changes
        # names ("Python") and pronunciation ("NASA").
        return filler + text
    return text


def apply_speech_effects(
    text: str,
    *,
    mood_energy: float = 0.5,
    mood_valence: float = 0.0,
    tone_name: str = "NEUTRAL",
    allow_filler: bool = True,
) -> str:
    """Apply optional opening effects; continuation chunks disable fillers."""
    if not text or text.startswith("ACTION:"):
        return text

    base_filler = 0.06

    if tone_name in {"EXCITED", "PLAYFUL"}:
        base_filler = 0.12
    elif tone_name in {"CURIOUS"}:
        base_filler = 0.08
    elif tone_name in {"SERIOUS", "SAD", "FRUSTRATED"}:
        base_filler = 0.0

    if mood_energy > 0.7:
        base_filler *= 1.3
    elif mood_energy < 0.3:
        base_filler *= 0.6

    if allow_filler:
        text = apply_filler_words(text, probability=base_filler, mood_energy=mood_energy)
    text = strip_emojis(text)

    return text


# --- Emoji stripping (TTS reads emojis literally) -------------------------

_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U0001FA00-\U0001FA6F"  # chess symbols
    "\U0001FA70-\U0001FAFF"  # symbols extended-A
    "\U00002702-\U000027B0"  # dingbats
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"             # zero width joiner
    "\U000023CF-\U000023F3"  # misc technical
    "\U0000231A-\U0000231B"  # watch/hourglass
    "\U00002600-\U000026FF"  # misc symbols
    "\U00002B50-\U00002B55"  # stars
    "]+",
    flags=re.UNICODE,
)


def strip_emojis(text: str) -> str:
    """Remove emoji characters that TTS would read literally."""
    if not text:
        return text
    cleaned = _EMOJI_RE.sub("", text)
    cleaned = re.sub(r"  +", " ", cleaned).strip()
    return cleaned


# Markdown and math markup the LLM emits despite the persona ("*stops
# beating*", "### 1.", "$17^5$"). Math rules run first; a "$" pair only counts
# as math when it wraps an operator, so currency ("$5 and $10") is untouched.
_MARKDOWN_RULES = (
    (re.compile(r"\$([^$\n]{0,80}?[\\^_=][^$\n]{0,80}?)\$"), r"\1"),  # $math$ -> math
    (re.compile(r"(\w+)\s*\^\s*\{?(\w+)\}?"), r"\1 to the power of \2"),
    (re.compile(r"\\(?:times|cdot)"), " times "),
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),            # [text](url) -> text
    (re.compile(r"`{1,3}"), ""),                               # code ticks
    (re.compile(r"\*\*|__"), ""),                              # bold markers
    (re.compile(r"(?<!\w)[*_](?=\S)|(?<=\S)[*_](?!\w)"), ""),  # *emphasis* / _emphasis_
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE), ""),      # headings
    (re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE), ""),  # list bullets
    (re.compile(r"^\s*-{3,}\s*$", re.MULTILINE), ""),          # horizontal rules
)

_CODE_SPAN_RE = re.compile(r"```(?:[\w+-]+[ \t]*\n)?(.*?)```|`([^`\n]+)`", re.DOTALL)


def clean_for_speech(text: str) -> str:
    """Strip presentation markup while preserving literal code and identifiers."""
    if not text:
        return text
    # Markdown rules must not turn __init__ into init or Python's ** into
    # nothing when the user explicitly asks to hear a command/code example.
    code_spans: list[str] = []
    marker = "\x00RIN_CODE_"
    while marker in text:
        marker += "_"

    def protect_code(match: re.Match) -> str:
        code_spans.append(match.group(1) if match.group(1) is not None else match.group(2))
        return f"{marker}{len(code_spans) - 1}\x00"

    cleaned = _CODE_SPAN_RE.sub(protect_code, text)
    for pattern, repl in _MARKDOWN_RULES:
        cleaned = pattern.sub(repl, cleaned)
    for index, code in enumerate(code_spans):
        cleaned = cleaned.replace(f"{marker}{index}\x00", code)
    return re.sub(r"[ \t]{2,}", " ", strip_emojis(cleaned)).strip()
