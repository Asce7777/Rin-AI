"""Shared voice-identity helpers (audit REF-3).

The accept-or-reject decision and the "apply this match to RuntimeState"
bookkeeping were previously copy-pasted between ``main.py`` and
``discord_bot.py``. They now live here.

The actual *embedding* + *match against profiles* still happens in the
caller because the two transports have different cancellation semantics
(per-PID cache in Discord, per-segment in CLI), but everything downstream
of "we got back ``(prof, score_max, score_avg)``" is centralized.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from contracts import RuntimeState
    from voice.store import VoiceProfile, VoiceProfileStore
    from voice.recognizer import VoiceRecognizer
    from runtime.identity import IdentityMap


def compute_acceptance_thresholds(
    prof: "VoiceProfile",
    *,
    recognizer: Optional["VoiceRecognizer"],
) -> Tuple[float, float, float]:
    """Return (t_avg, t_max, t_guard) for ``prof``.

    Wraps ``voice.thresholds.calibrated_threshold`` so callers don't have
    to import three names just to get a tuple.
    """
    from voice.thresholds import calibrated_threshold
    return (
        calibrated_threshold(prof, kind="match", recognizer=recognizer),
        calibrated_threshold(prof, kind="max", recognizer=recognizer),
        calibrated_threshold(prof, kind="guard", recognizer=recognizer),
    )


def should_accept_voice_match(
    *,
    score_avg: Optional[float],
    score_max: Optional[float],
    t_avg: float,
    t_max: float,
    t_guard: float,
) -> bool:
    """Standard "two-rail" voice match acceptance rule.

    Accept if ``score_avg`` clears the average threshold OR if a single
    embedding spike clears the strict ``t_max`` while still staying above
    the guard floor on average. Mirrors the original inline logic in both
    entry points exactly.
    """
    if score_avg is None or score_max is None:
        return False
    return (score_avg >= t_avg) or (score_max >= t_max and score_avg >= t_guard)


def apply_voice_match_to_state(
    state: "RuntimeState",
    *,
    prof: "VoiceProfile",
    score_avg: float,
    t_avg: float,
    score_max: Optional[float],
    embedding: Any,
    voice_store: "VoiceProfileStore",
    identity: "IdentityMap",
    identity_kwargs: dict,
    update_min_score: float,
    history_size: int,
) -> str:
    """Apply an accepted voice match to ``state`` and persist side-effects.

    Returns the canonical user_id resolved through ``identity``. Used by
    both CLI and Discord segment handlers.

    ``identity_kwargs`` is forwarded to ``identity.resolve`` and lets the
    caller pin the transport-specific fields (``transport="local"``
    vs. ``transport="discord"`` + ``discord_user_id``).
    """
    import time as _time
    canonical = identity.resolve(local_voice_id=prof.user_id, **identity_kwargs)
    state.user_id = canonical
    state.recognized_voice_id = prof.user_id
    state.recognized_voice_score = float(score_avg)
    state.recognized_voice_threshold = float(t_avg)
    # Hysteresis bookkeeping: remember WHEN we last accepted this user so a
    # subsequent borderline frame doesn't immediately drop tool access.
    try:
        state.last_voice_match_at = _time.time()
        state.last_voice_match_user_id = canonical
    except AttributeError:
        pass
    try:
        state.unknown_voice_count = 0
    except AttributeError:
        # Discord's RuntimeState shares the same dataclass so this should
        # always succeed; guard kept for forward-compat with subclasses.
        pass
    voice_store.update_last_seen(prof.user_id)
    if (
        score_max is not None
        and score_max >= update_min_score
        and embedding is not None
    ):
        voice_store.merge_embedding(prof.user_id, embedding, max_history=history_size)
    return canonical


__all__ = (
    "compute_acceptance_thresholds",
    "should_accept_voice_match",
    "apply_voice_match_to_state",
)
