"""SSML voice modulation for emotional TTS.

Maps EmotionalTone to Azure SSML prosody parameters so Rin's voice
changes pitch, rate, and volume based on the detected conversation mood.

Enhanced with:
- Mood-aware modulation (combines reactive tone with internal mood state)
- Intensity scaling (energy level affects prosody magnitude)
- Per-sentence variation (slight random jitter avoids robotic monotone)
- Emphasis markers (key words wrapped in SSML <emphasis> tags)
"""
from __future__ import annotations

import random
import re
from typing import Dict, Optional, Tuple

from runtime.conversation_manager import EmotionalTone


# ---------------------------------------------------------------------------
# Base tone presets
# ---------------------------------------------------------------------------

TONE_SSML_MAP: Dict[EmotionalTone, Dict[str, str]] = {
    EmotionalTone.NEUTRAL:    {"rate": "1.0",  "pitch": "+0%",  "volume": "medium"},
    EmotionalTone.EXCITED:    {"rate": "1.15", "pitch": "+8%",  "volume": "loud"},
    EmotionalTone.FRUSTRATED: {"rate": "0.95", "pitch": "-3%",  "volume": "medium"},
    EmotionalTone.PLAYFUL:    {"rate": "1.10", "pitch": "+5%",  "volume": "medium"},
    EmotionalTone.SERIOUS:    {"rate": "0.90", "pitch": "-5%",  "volume": "soft"},
    EmotionalTone.SAD:        {"rate": "0.85", "pitch": "-8%",  "volume": "x-soft"},
    EmotionalTone.CURIOUS:    {"rate": "1.05", "pitch": "+3%",  "volume": "medium"},
}

# Volume ordering for scaling
_VOLUME_LEVELS = ["x-soft", "soft", "medium", "loud", "x-loud"]


# ---------------------------------------------------------------------------
# XML escaping
# ---------------------------------------------------------------------------

def _escape_ssml(text: str) -> str:
    """Escape XML special characters in text for SSML."""
    text = text.replace("&", "&amp;")
    text = text.replace("<", "&lt;")
    text = text.replace(">", "&gt;")
    text = text.replace('"', "&quot;")
    text = text.replace("'", "&apos;")
    return text


# ---------------------------------------------------------------------------
# Mood-aware modulation
# ---------------------------------------------------------------------------

def _compute_modulated_params(
    tone: EmotionalTone,
    *,
    mood_energy: float = 0.5,
    mood_valence: float = 0.0,
) -> Dict[str, str]:
    """Combine the base tone preset with Rin's internal mood state.

    Higher energy -> faster rate, louder volume, more pitch variation.
    Positive valence -> slightly brighter pitch.
    Negative valence -> slightly lower pitch.
    """
    base = TONE_SSML_MAP.get(tone, TONE_SSML_MAP[EmotionalTone.NEUTRAL])
    base_rate = float(base["rate"])
    base_pitch_str = base["pitch"]
    base_volume = base["volume"]

    # Parse base pitch percentage
    pitch_match = re.match(r"([+-]?\d+(?:\.\d+)?)%", base_pitch_str)
    base_pitch = float(pitch_match.group(1)) if pitch_match else 0.0

    # Intensity scaling: energy [0,1] maps to scaling factor [0.5, 1.5]
    intensity = 0.5 + mood_energy  # range: 0.5 to 1.5

    # Scale rate: push further from 1.0 based on intensity
    rate_delta = (base_rate - 1.0) * intensity
    new_rate = 1.0 + rate_delta
    new_rate = max(0.7, min(1.4, new_rate))

    # Scale pitch: amplify/reduce the pitch offset + valence adjustment
    valence_offset = mood_valence * 3.0  # ±3% from valence
    new_pitch = base_pitch * intensity + valence_offset
    new_pitch = max(-15.0, min(15.0, new_pitch))

    # Scale volume: shift up/down based on energy
    vol_idx = _VOLUME_LEVELS.index(base_volume) if base_volume in _VOLUME_LEVELS else 2
    if mood_energy > 0.7:
        vol_idx = min(vol_idx + 1, len(_VOLUME_LEVELS) - 1)
    elif mood_energy < 0.3:
        vol_idx = max(vol_idx - 1, 0)
    new_volume = _VOLUME_LEVELS[vol_idx]

    return {
        "rate": f"{new_rate:.2f}",
        "pitch": f"{new_pitch:+.0f}%",
        "volume": new_volume,
    }


# ---------------------------------------------------------------------------
# Per-sentence jitter
# ---------------------------------------------------------------------------

def _apply_jitter(params: Dict[str, str], jitter_amount: float = 0.03) -> Dict[str, str]:
    """Add slight random variation to rate and pitch to avoid monotone.

    The jitter is small enough to be imperceptible as wrong, but large
    enough to keep longer responses from sounding robotic.
    """
    rate = float(params["rate"])
    rate += random.uniform(-jitter_amount, jitter_amount)
    rate = max(0.7, min(1.4, rate))

    pitch_match = re.match(r"([+-]?\d+(?:\.\d+)?)%", params["pitch"])
    pitch = float(pitch_match.group(1)) if pitch_match else 0.0
    pitch += random.uniform(-1.5, 1.5)
    pitch = max(-15.0, min(15.0, pitch))

    return {
        "rate": f"{rate:.2f}",
        "pitch": f"{pitch:+.0f}%",
        "volume": params["volume"],
    }


# ---------------------------------------------------------------------------
# Emphasis markers
# ---------------------------------------------------------------------------

_EMPHASIS_WORDS = {
    "really", "never", "always", "absolutely", "definitely", "incredibly",
    "amazing", "terrible", "awesome", "worst", "best", "huge", "tiny",
    "love", "hate", "must", "impossible", "actually", "exactly",
}


def _add_emphasis(text: str) -> str:
    """Wrap key words in SSML <emphasis> tags for natural vocal stress.

    Input text should NOT be XML-escaped yet (we'll escape the parts around
    the emphasis tags later).
    """
    if not text:
        return text

    def _maybe_emphasize(match: re.Match) -> str:
        word = match.group(0)
        if word.lower().rstrip(".,!?;:") in _EMPHASIS_WORDS:
            clean = _escape_ssml(word)
            return f'<emphasis level="moderate">{clean}</emphasis>'
        return _escape_ssml(word)

    # Split on words while preserving whitespace
    parts = re.split(r"(\S+)", text)
    result = []
    for part in parts:
        if part and not part.isspace():
            result.append(_maybe_emphasize(re.match(r"(.+)", part)))
        else:
            result.append(part)
    return "".join(result)


def _add_emphasis_to_escaped(escaped_text: str) -> str:
    """Add emphasis to already-escaped SSML text.

    We look for emphasis words in the escaped text and wrap them.
    Since the text is already escaped, we just need to be careful
    not to double-escape.
    """
    if not escaped_text:
        return escaped_text

    def _wrap_emphasis(match: re.Match) -> str:
        word = match.group(0)
        bare = re.sub(r"[.,!?;:]$", "", word)
        if bare.lower() in _EMPHASIS_WORDS:
            return f'<emphasis level="moderate">{word}</emphasis>'
        return word

    return re.sub(r"\b\w+\b", _wrap_emphasis, escaped_text)


# ---------------------------------------------------------------------------
# Detect user names for emphasis
# ---------------------------------------------------------------------------

def _detect_names_for_emphasis(text: str, user_names: Optional[set] = None) -> str:
    """Optionally emphasize user names in text."""
    if not user_names or not text:
        return text
    for name in user_names:
        if name.lower() in text.lower():
            pattern = re.compile(re.escape(name), re.IGNORECASE)
            text = pattern.sub(f'<emphasis level="strong">{_escape_ssml(name)}</emphasis>', text)
    return text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def wrap_ssml(text: str, tone: EmotionalTone, voice_name: str) -> str:
    """Wrap plain text in SSML with prosody matching the given emotional tone.

    This is the basic version for backward compatibility.
    """
    params = TONE_SSML_MAP.get(tone, TONE_SSML_MAP[EmotionalTone.NEUTRAL])
    escaped = _escape_ssml(text)
    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        f'<voice name="{voice_name}">'
        f'<prosody rate="{params["rate"]}" pitch="{params["pitch"]}" volume="{params["volume"]}">'
        f'{escaped}'
        '</prosody>'
        '</voice>'
        '</speak>'
    )


def wrap_ssml_enhanced(
    text: str,
    tone: EmotionalTone,
    voice_name: str,
    *,
    mood_energy: float = 0.5,
    mood_valence: float = 0.0,
    add_jitter: bool = True,
    add_emphasis_markers: bool = True,
    sentence_index: int = 0,
) -> str:
    """Wrap text in SSML with full mood-aware modulation.

    This enhanced version combines:
    - Base emotional tone preset
    - Mood-based intensity scaling
    - Per-sentence random jitter
    - Emphasis markers on key words

    Args:
        text: Plain text to wrap.
        tone: Detected emotional tone of the response.
        voice_name: Azure TTS voice name.
        mood_energy: Rin's current energy level [0, 1].
        mood_valence: Rin's current valence [-1, 1].
        add_jitter: Whether to add per-sentence random variation.
        add_emphasis_markers: Whether to wrap key words in <emphasis>.
        sentence_index: Index of this sentence within the response
                       (used to vary jitter seed for consistency).
    """
    params = _compute_modulated_params(tone, mood_energy=mood_energy, mood_valence=mood_valence)
    if add_jitter:
        params = _apply_jitter(params)

    if add_emphasis_markers:
        escaped = _escape_ssml(text)
        body = _add_emphasis_to_escaped(escaped)
    else:
        body = _escape_ssml(text)

    return (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        f'<voice name="{voice_name}">'
        f'<prosody rate="{params["rate"]}" pitch="{params["pitch"]}" volume="{params["volume"]}">'
        f'{body}'
        '</prosody>'
        '</voice>'
        '</speak>'
    )
