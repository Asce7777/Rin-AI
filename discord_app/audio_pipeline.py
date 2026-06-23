"""Audio-pipeline scaffolding for the Discord bot (audit REF-1).

Holds the singleton ``AudioPreprocessor`` configured for 48 kHz stereo
Discord input + 16 kHz mono Whisper output, plus the small ``VoiceSegment``
dataclass that flows through the router queue and the thin wrappers
around ``voice.thresholds.*`` that the router uses.

These all used to live at module scope in ``discord_bot.py``. Pulling
them out lets the voice-router module import them without dragging in
the entire bot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING

import numpy as np

from audio.preprocessing import AudioPreprocessor
from config import (
    DISCORD_AUDIO_HIGH_PASS,
    DISCORD_AUDIO_HIGH_PASS_CUTOFF,
    DISCORD_AUDIO_NOISE_GATE,
    DISCORD_AUDIO_NOISE_GATE_THRESHOLD,
    DISCORD_AUDIO_NORMALIZE,
)
from voice.thresholds import (
    calibrated_threshold as _calibrated_threshold_impl,
    voice_threshold as _voice_threshold_impl,
)

if TYPE_CHECKING:
    from voice import VoiceRecognizer
    from voice.store import VoiceProfile


# Shared audio preprocessor instance for Discord -> STT pipeline.
discord_audio_preprocessor: AudioPreprocessor = AudioPreprocessor(
    target_sample_rate=16000,
    enable_high_pass=DISCORD_AUDIO_HIGH_PASS,
    high_pass_cutoff_hz=DISCORD_AUDIO_HIGH_PASS_CUTOFF,
    enable_noise_gate=DISCORD_AUDIO_NOISE_GATE,
    noise_gate_threshold_rms=DISCORD_AUDIO_NOISE_GATE_THRESHOLD,
    enable_normalize=DISCORD_AUDIO_NORMALIZE,
)


@dataclass
class VoiceSegment:
    """A single speaker's utterance, queued for the router worker."""

    user_id: str
    audio_i16: np.ndarray
    rms: float
    ts: float


def voice_threshold(voice_recognizer: "Optional[VoiceRecognizer]", kind: str) -> float:
    """Wrapper around ``voice.thresholds.voice_threshold`` for callers that
    only have a recognizer + kind in scope."""
    return _voice_threshold_impl(voice_recognizer, kind)


def calibrated_threshold(
    prof: "VoiceProfile",
    *,
    kind: str,
    voice_recognizer: "Optional[VoiceRecognizer]",
) -> float:
    """Wrapper around ``voice.thresholds.calibrated_threshold`` matching the
    keyword convention the router uses."""
    return _calibrated_threshold_impl(prof, kind=kind, recognizer=voice_recognizer)


__all__ = (
    "VoiceSegment",
    "calibrated_threshold",
    "discord_audio_preprocessor",
    "voice_threshold",
)
