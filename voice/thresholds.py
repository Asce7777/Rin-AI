"""Shared voice-ID threshold helpers.

Both `main.py` (CLI) and `discord_bot.py` used to carry their own copy of the
`_voice_threshold` / `_calibrated_threshold` logic. They differed only in how
the VoiceRecognizer was passed in (closure vs explicit arg); the actual
threshold mapping was identical. This module is the single source of truth.
"""
from __future__ import annotations

from typing import Optional, TYPE_CHECKING
import math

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
    if not math.isfinite(base) or not 0.0 <= base <= 1.0:
        raise ValueError(f"invalid_voice_threshold:{kind}")
    if prof is None or prof.calib_mean is None or prof.calib_std is None or getattr(prof, "calib_count", 0) < 3:
        return base
    mean, std = float(prof.calib_mean), float(prof.calib_std)
    if not math.isfinite(mean) or not math.isfinite(std) or not -1.0 <= mean <= 1.0 or std < 0:
        return base
    # A handful of similar enrollment phrases cannot establish zero natural
    # variation. Keep a small variance floor and leave headroom below 1.0;
    # the configured acceptance/tool thresholds remain absolute floors.
    threshold = mean - (VOICE_CALIB_SIGMA * max(std, 0.03))
    if kind == "match":
        return max(base, min(0.95, threshold))
    if kind == "guard":
        return max(base, min(0.95, threshold - 0.05))
    if kind == "max":
        return max(base, min(0.95, threshold + 0.05))
    # "tools" has no per-profile calibration
    return base
