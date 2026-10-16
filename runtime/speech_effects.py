"""Speech effects for Rin — filler words and emotional expressiveness.

Post-processes LLM output to occasionally add natural speech disfluencies that
make Rin sound less like a perfect AI and more like a real person.  Effects are
disabled by default and can be toggled via RIN_ENABLE_SPEECH_EFFECTS.

Design principles:
- Fillers are only prepended to sentences where they fit grammatically.
- A skip-pattern prevents double-stacking (e.g. "oh, oh that's cool").
- Probabilities are mood/tone aware: higher energy = more fillers, serious/sad = none.
- Self-interruptions are NOT applied (random mid-sentence edits sound robotic).
"""
from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.mood import MoodState
    from runtime.conversation_manager import EmotionalTone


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
    r"^(yes|no|yeah|nah|nope|sure|right|okay|oh|ooh|hmm|well|so|hey|hi|hello|"
    r"I'm |I am |I don't|I can't|I won't|don't |let me|that's |it's |"
    r"I mean|ACTION:)",
    re.IGNORECASE,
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
    """Occasionally prepend a natural filler word to a sentence."""
    if not text or len(text) < 15:
        return text
    if text.startswith("ACTION:") or text.startswith("("):
        return text
    if _FILLER_SKIP_STARTS.match(text):
        return text
    if random.random() < probability:
        pool = _pick_filler_pool(mood_energy)
        filler = random.choice(pool)
        if text[0].isupper():
            text = text[0].lower() + text[1:]
        return filler + text
    return text


def apply_speech_effects(
    text: str,
    *,
    mood_energy: float = 0.5,
    mood_valence: float = 0.0,
    tone_name: str = "NEUTRAL",
) -> str:
    """Apply speech effects based on mood and emotional context."""
    if not text or text.startswith("ACTION:"):
        return text

    base_filler = 0.06

    if tone_name in {"EXCITED", "PLAYFUL"}:
        base_filler = 0.12
    elif tone_name in {"CURIOUS"}:
        base_filler = 0.08
    elif tone_name in {"SERIOUS", "SAD"}:
        base_filler = 0.0

    if mood_energy > 0.7:
        base_filler *= 1.3
    elif mood_energy < 0.3:
        base_filler *= 0.6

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


def clean_for_speech(text: str) -> str:
    """Strip emojis and Markdown so TTS doesn't read symbols aloud."""
    if not text:
        return text
    cleaned = strip_emojis(text)
    for pattern, repl in _MARKDOWN_RULES:
        cleaned = pattern.sub(repl, cleaned)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()
