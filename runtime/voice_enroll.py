"""Shared voice-enrollment state machine (audit REF-3 follow-up).

The CLI loop (``main.py``) and the Discord voice router
(``discord_bot.DiscordVoiceRouter._handle_segment``) both maintain a
"please record N phrases for me" state on ``RuntimeState.pending_voice_enroll``.
They used to use slightly different stage names and duplicate the
embedding-collection logic, which made it easy for one surface to drift
from the other (audit REF-3).

This module owns the *shared* transitions:

* ``extract_name`` — pull a usable display name out of a spoken sentence
  (was buried in ``main.py``).
* ``start_capture`` — build the standard "capture phrase" pending dict
  with a known name (used by Discord ``!voice_enroll`` and by the CLI's
  ``confirm_new`` -> ``capture_phrase`` transition).
* ``step_capture_phrase`` — given an embedding (or ``None`` for "audio
  too short"), advance the capture-phrase stage by one step. Returns a
  ``CaptureStepResult`` with the next reply, the updated pending dict
  (or ``None`` to clear), and — once enough phrases are collected —
  the averaged embedding so the caller can write it to ``voice_store``.

Surface-specific dialog stages (``ask_name``, ``verify_existing``,
``confirm_new``) stay in ``main.py`` for now since they're tightly
coupled to TTS prompts and the CLI's UX state machine. They still use
the canonical stage name ``capture_phrase`` once they hand off to the
phrase-capture loop, so both surfaces converge on the same code path.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np

from runtime.text_utils import normalize_text
from voice.ops import average_embeddings, normalize_embedding

# Standardized stage names (the keys that show up in
# ``RuntimeState.pending_voice_enroll['stage']``). Both CLI and Discord
# use ``CAPTURE_PHRASE`` once they enter the phrase-collection loop.
STAGE_ASK_NAME = "ask_name"
STAGE_CONFIRM_NEW = "confirm_new"
STAGE_VERIFY_EXISTING = "verify_existing"
STAGE_CAPTURE_PHRASE = "capture_phrase"


_NAME_PREFIX_RE = re.compile(
    r"^(this is|it's|it is|i am|im|i'm|my name is|name is)\s+",
    re.IGNORECASE,
)
_NAME_FILLER_RE = re.compile(r"^(still|just)\s+", re.IGNORECASE)
_NAME_TAIL_RE = re.compile(
    r"\b(?:but|and|please|thanks|thank you|kindly)\b",
    re.IGNORECASE,
)
_NAME_PUNCT_RE = re.compile(r"[^a-zA-Z0-9'\- ]+")
_WHITESPACE_RE = re.compile(r"\s+")


def extract_name(text: str) -> str:
    """Pull a usable display name out of a spoken phrase.

    Strips common conversational prefixes ("my name is", "this is"),
    filler words, trailing clauses ("but call me", "and please ..."),
    and punctuation. Returns "" if nothing usable is left.
    """
    s = normalize_text(text)
    if not s:
        return ""
    s = _NAME_PREFIX_RE.sub("", s)
    s = _NAME_FILLER_RE.sub("", s)
    parts = _NAME_TAIL_RE.split(s, maxsplit=1)
    s = parts[0]
    s = _NAME_PUNCT_RE.sub("", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def start_capture(
    *,
    name: str,
    max_phrases: int,
    initial_embeddings: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, Any]:
    """Build the canonical ``pending_voice_enroll`` dict for phrase capture.

    Both ``!voice_enroll`` (Discord) and the CLI's ``confirm_new`` -> 
    ``capture_phrase`` transition produce a dict in this shape so the
    rest of the pipeline can treat them identically.
    """
    return {
        "stage": STAGE_CAPTURE_PHRASE,
        "pending_name": name,
        "remaining": max(1, int(max_phrases)),
        "embeddings": list(initial_embeddings) if initial_embeddings else [],
        "prompted_at": time.time(),
    }


@dataclass
class CaptureStepResult:
    """Outcome of one ``step_capture_phrase`` call.

    Attributes:
        reply: User-facing message the surface should send/speak.
        pending: Updated pending dict to assign back to
            ``state.pending_voice_enroll``. ``None`` means clear it
            (terminal state).
        finalized: ``True`` once enough phrases were captured and the
            caller should now persist the profile. The averaged
            embedding is in ``avg_embedding``.
        avg_embedding: Mean of all captured embeddings; only set when
            ``finalized`` is ``True``.
        too_short: ``True`` if the latest audio was rejected for being
            below ``min_seconds``. Pending is unchanged in that case.
    """

    reply: str
    pending: Optional[Dict[str, Any]]
    finalized: bool = False
    avg_embedding: Optional[np.ndarray] = None
    too_short: bool = False


def step_capture_phrase(
    pending: Dict[str, Any],
    *,
    embedding: Optional[np.ndarray],
    audio_seconds: float,
    min_seconds: float,
    min_similarity: float = 0.60,
) -> CaptureStepResult:
    """Advance the capture-phrase stage by one step.

    The caller has already extracted ``embedding`` (may be ``None`` if
    the recognizer rejected the audio) and the duration in seconds.

    The surface picks the wording for "say a phrase" / "thanks" — only
    the *flow* is shared. Reply strings here are deliberately plain so
    both CLI (TTS) and Discord (text channel) can speak them as-is.
    """
    if not np.isfinite(audio_seconds) or audio_seconds < min_seconds:
        return CaptureStepResult(
            reply="Please speak a little longer so I can capture your voice.",
            pending=pending,
            too_short=True,
        )

    vector = normalize_embedding(embedding)
    if vector is None:
        return CaptureStepResult(
            reply="I couldn't capture that phrase. Try again.",
            pending=pending,
        )

    embeddings = list(pending.get("embeddings", []))
    if embeddings:
        centroid = average_embeddings(embeddings)
        if centroid is None or centroid.shape != vector.shape:
            return CaptureStepResult(
                reply="The voice samples aren't compatible. Please restart voice enrollment.",
                pending=None,
            )
        if float(np.dot(centroid, vector)) < min_similarity:
            return CaptureStepResult(
                reply="That phrase sounds different from the earlier samples. Please try again with just your voice and a quiet microphone.",
                pending=pending,
            )
    embeddings.append(vector)
    remaining = max(0, int(pending.get("remaining", 1)) - 1)
    pending["embeddings"] = embeddings
    pending["remaining"] = remaining

    if remaining > 0:
        return CaptureStepResult(
            reply=f"Thanks. Please say another phrase ({remaining} more).",
            pending=pending,
        )

    # All phrases collected — average the embeddings and signal done.
    avg = average_embeddings(embeddings)
    if avg is None:
        return CaptureStepResult(
            reply="I couldn't capture a clear voiceprint. Please try again.",
            pending=None,
        )
    return CaptureStepResult(
        reply="",
        pending=None,
        finalized=True,
        avg_embedding=avg,
    )


__all__ = (
    "STAGE_ASK_NAME",
    "STAGE_CAPTURE_PHRASE",
    "STAGE_CONFIRM_NEW",
    "STAGE_VERIFY_EXISTING",
    "CaptureStepResult",
    "extract_name",
    "start_capture",
    "step_capture_phrase",
)
