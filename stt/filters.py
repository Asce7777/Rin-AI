# stt/filters.py
"""
Smart Whisper hallucination filter.

Uses MULTIPLE signals to decide if a transcription is a real utterance vs a
Whisper hallucination.  This is intentionally conservative — it only rejects
text when several signals agree that it's not real speech.

Signals used:
  1. Known hallucination phrases (exact match AND must combine with other signals)
  2. Audio energy (RMS) — hallucinations often come from near-silence
  3. Whisper no_speech_prob — high values indicate the model thinks it's not speech
  4. Whisper avg_logprob — low values indicate the model is uncertain
  5. Audio duration vs text length — hallucinations produce long text from tiny audio
  6. Repetition detection — repeated "Thank you" etc. in quick succession

IMPORTANT DESIGN PRINCIPLE:
  Short *real* answers like "yes", "no", "dude", "hard" MUST pass through.
  The filter targets phantom hallucinations that appear when Whisper tries to
  transcribe silence/noise, NOT legitimate short utterances.  The key
  differentiator is audio energy: real words have clear energy spikes, while
  hallucinations come from near-silence or pure noise.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class FilterVerdict:
    """Result of the hallucination filter."""
    text: str
    is_hallucination: bool = False
    reason: str = ""
    confidence: float = 0.0  # 0 = definitely real, 1 = definitely hallucination
    signals: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Known hallucination patterns
# ---------------------------------------------------------------------------

# These phrases are EXTREMELY common Whisper hallucinations from silence/noise.
# They only get filtered when combined with low audio energy or high no_speech_prob.
_HALLUCINATION_EXACT: set[str] = {
    "thank you.",
    "thanks.",
    "thank you for watching.",
    "thanks for watching.",
    "thanks for watching!",
    "please subscribe.",
    "subscribe.",
    "like and subscribe.",
    "please like and subscribe.",
    "thank you for listening.",
    "you",
    "bye.",
    "bye-bye.",
    "bye bye.",
    "good bye.",
    "goodbye.",
    "the end.",
    "okay.",
    "so,",
    "hmm.",
    "uh.",
    "oh.",
    "ah.",
}

# Patterns that when they appear AND audio energy is low, are almost certainly hallucinated
_HALLUCINATION_PATTERNS: list[re.Pattern] = [
    re.compile(r"^(thank you\.?\s*){2,}$", re.IGNORECASE),  # repeated "thank you"
    re.compile(r"^(bye\.?\s*){3,}$", re.IGNORECASE),  # repeated "bye"
    re.compile(r"^[\s♪🎵🎶()\[\]]+$"),  # music symbols or empty brackets
    re.compile(r"^\(.*?(music|applause|laughter|silence)\.*\)$", re.IGNORECASE),
    re.compile(r"^\.+$"),  # just dots
]

# Phrases that are NEVER filtered even if energy is low (legitimate short answers)
_ALWAYS_ALLOW: set[str] = {
    "yes", "yes.", "no", "no.", "yeah", "yeah.", "yep", "yep.", "nah", "nah.",
    "sure", "sure.", "okay", "ok", "nope", "nope.",
    "what", "what?", "why", "why?", "how", "how?", "when", "when?", "where", "where?",
    "really", "really?", "seriously", "seriously?",
    "dude", "dude.", "bro", "bro.", "nice", "nice.", "cool", "cool.",
    "same", "same.", "true", "true.", "right", "right.", "facts", "facts.",
    "bet", "bet.", "damn", "damn.", "wait", "wait.",
    "stop", "stop.", "go", "go.", "run", "run.",
}


class TranscriptFilter:
    """
    Multi-signal hallucination filter.

    Usage:
        filt = TranscriptFilter()
        verdict = filt.check(
            text="Thank you.",
            audio_rms=25.0,          # low energy -> suspicious
            audio_duration_s=0.3,    # short audio
            no_speech_prob=0.85,     # Whisper thinks it's not speech
            avg_logprob=-1.2,        # low confidence
        )
        if verdict.is_hallucination:
            # skip this transcription
    """

    def __init__(
        self,
        *,
        energy_threshold: float = 50.0,
        no_speech_prob_threshold: float = 0.6,
        avg_logprob_threshold: float = -0.8,
        min_signals_to_reject: int = 2,
        repetition_window_s: float = 5.0,
        repetition_count: int = 3,
    ):
        self.energy_threshold = energy_threshold
        self.no_speech_prob_threshold = no_speech_prob_threshold
        self.avg_logprob_threshold = avg_logprob_threshold
        self.min_signals_to_reject = min_signals_to_reject
        self.repetition_window_s = repetition_window_s
        self.repetition_count = repetition_count

        # Track recent transcripts for repetition detection
        self._recent: List[Tuple[float, str]] = []
        self._max_recent = 50

    def check(
        self,
        text: str,
        *,
        audio_rms: float = -1.0,
        audio_duration_s: float = -1.0,
        no_speech_prob: Optional[float] = None,
        avg_logprob: Optional[float] = None,
    ) -> FilterVerdict:
        """
        Evaluate a transcription for hallucination signals.

        Returns a FilterVerdict with is_hallucination=True only when
        multiple signals agree the text is not real speech.
        """
        text_clean = (text or "").strip()
        if not text_clean:
            return FilterVerdict(text="", is_hallucination=True, reason="empty", confidence=1.0)

        text_lower = text_clean.lower().strip()

        # Digital silence cannot contain a spoken confirmation. Keep the
        # short-answer allowance for quiet or uncertain speech, but do not
        # let a hallucinated "yes" on an all-zero buffer authorize a turn.
        if audio_rms == 0:
            return FilterVerdict(text=text_clean, is_hallucination=True,
                                 reason="silent_audio", confidence=1.0,
                                 signals={"low_energy": 1.0})

        # Never filter known legitimate short answers
        if text_lower.rstrip(".!?,") in _ALWAYS_ALLOW or text_lower in _ALWAYS_ALLOW:
            self._record(text_lower)
            return FilterVerdict(text=text_clean, is_hallucination=False, reason="always_allow")

        signals: Dict[str, float] = {}
        reject_signals = 0

        # --- Signal 1: Known hallucination phrase ---
        is_known_hallucination = text_lower in _HALLUCINATION_EXACT
        if not is_known_hallucination:
            for pat in _HALLUCINATION_PATTERNS:
                if pat.match(text_lower):
                    is_known_hallucination = True
                    break
        if is_known_hallucination:
            signals["known_phrase"] = 1.0
            reject_signals += 1

        # --- Signal 2: Low audio energy ---
        if audio_rms >= 0:
            if audio_rms < self.energy_threshold:
                signals["low_energy"] = 1.0
                reject_signals += 1
            else:
                signals["low_energy"] = 0.0

        # --- Signal 3: High no_speech_prob ---
        if no_speech_prob is not None:
            if no_speech_prob > self.no_speech_prob_threshold:
                signals["no_speech_prob"] = no_speech_prob
                reject_signals += 1
            else:
                signals["no_speech_prob"] = no_speech_prob

        # --- Signal 4: Low avg_logprob ---
        if avg_logprob is not None:
            if avg_logprob < self.avg_logprob_threshold:
                signals["low_logprob"] = avg_logprob
                reject_signals += 1
            else:
                signals["low_logprob"] = avg_logprob

        # --- Signal 5: Text length vs audio duration mismatch ---
        if audio_duration_s > 0:
            words = len(text_clean.split())
            expected_min_duration = words * 0.15  # ~150ms per word minimum
            if audio_duration_s < expected_min_duration and words > 3:
                signals["duration_mismatch"] = 1.0
                reject_signals += 1
            else:
                signals["duration_mismatch"] = 0.0

        # --- Signal 6: Rapid repetition ---
        if self._is_rapid_repeat(text_lower):
            signals["repetition"] = 1.0
            reject_signals += 1
        else:
            signals["repetition"] = 0.0

        self._record(text_lower)

        # --- Decision ---
        # Only reject when enough signals agree
        is_hallucination = reject_signals >= self.min_signals_to_reject

        # Special case: known hallucination phrase + any one other signal = reject
        if is_known_hallucination and reject_signals >= 2:
            is_hallucination = True

        # Special case: very high no_speech_prob alone is strong enough
        if no_speech_prob is not None and no_speech_prob > 0.9 and audio_rms >= 0 and audio_rms < self.energy_threshold:
            is_hallucination = True

        confidence = min(1.0, reject_signals / max(1, self.min_signals_to_reject + 1))
        reason = ", ".join(
            k for k, v in signals.items()
            if (isinstance(v, (int, float)) and v != 0.0 and k in {
                "known_phrase", "low_energy", "no_speech_prob",
                "low_logprob", "duration_mismatch", "repetition",
            })
        )

        return FilterVerdict(
            text=text_clean,
            is_hallucination=is_hallucination,
            reason=reason or "passed",
            confidence=confidence,
            signals=signals,
        )

    def _record(self, text_lower: str) -> None:
        """Record a transcript for repetition tracking."""
        now = time.time()
        self._recent.append((now, text_lower))
        # Trim old entries
        cutoff = now - (self.repetition_window_s * 3)
        self._recent = [(t, s) for t, s in self._recent if t > cutoff]
        if len(self._recent) > self._max_recent:
            self._recent = self._recent[-self._max_recent:]

    def _is_rapid_repeat(self, text_lower: str) -> bool:
        """Check if this same text appeared too many times recently."""
        now = time.time()
        cutoff = now - self.repetition_window_s
        count = sum(1 for t, s in self._recent if t > cutoff and s == text_lower)
        return count >= self.repetition_count
