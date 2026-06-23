"""Shared voice-ID threshold helpers.

Both `main.py` (CLI) and `discord_bot.py` used to carry their own copy of the
`_voice_threshold` / `_calibrated_threshold` logic. They differed only in how
the VoiceRecognizer was passed in (closure vs explicit arg); the actual
threshold mapping was identical. This module is the single source of truth.
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING

from config import (
    TOOLS_MIN_VOICE_SCORE,
    TOOLS_MIN_VOICE_SCORE_ECAPA,
    VOICE_CALIB_SIGMA,
    VOICE_MATCH_THRESHOLD,
    VOICE_MATCH_THRESHOLD_ECAPA,
    VOICE_MATCH_THRESHOLD_GUARD,
    VOICE_MATCH_THRESHOLD_GUARD_ECAPA,
    VOICE_MATCH_THRESHOLD_MAX,
    VOICE_MATCH_THRESHOLD_MAX_ECAPA,
)

if TYPE_CHECKING:
    from voice.recognizer import VoiceRecognizer


ThresholdKind = str  # "match" | "max" | "guard" | "tools"


def voice_threshold(recognizer: Optional["VoiceRecognizer"], kind: ThresholdKind) -> float:
    """Return the configured base threshold for *kind*, backend-aware."""
    is_ecapa = bool(recognizer and recognizer.backend_name() == "ecapa")
    if kind == "match":
        return VOICE_MATCH_THRESHOLD_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD
    if kind == "max":
        return VOICE_MATCH_THRESHOLD_MAX_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD_MAX
    if kind == "guard":
        return VOICE_MATCH_THRESHOLD_GUARD_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD_GUARD
    if kind == "tools":
        return TOOLS_MIN_VOICE_SCORE_ECAPA if is_ecapa else TOOLS_MIN_VOICE_SCORE
    raise ValueError(f"unknown_threshold_kind: {kind}")


def calibrated_threshold(prof, *, kind: ThresholdKind, recognizer: Optional["VoiceRecognizer"]) -> float:
    """Apply per-profile calibration on top of the base threshold.

    *prof* is expected to expose `calib_mean` and `calib_std`. If calibration
    is missing (either attribute is None), fall back to the base threshold.
    """
    base = voice_threshold(recognizer, kind)
    if prof is None or prof.calib_mean is None or prof.calib_std is None:
        return base
    if kind == "match":
        thresh = prof.calib_mean - (VOICE_CALIB_SIGMA * prof.calib_std)
        return max(base, float(thresh))
    if kind == "guard":
        thresh = (prof.calib_mean - (VOICE_CALIB_SIGMA * prof.calib_std)) - 0.05
        return max(base, float(thresh))
    if kind == "max":
        thresh = (prof.calib_mean - (VOICE_CALIB_SIGMA * prof.calib_std)) + 0.05
        return max(base, float(thresh))
    # "tools" has no per-profile calibration
    return base
