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
import math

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
    if not all(math.isfinite(value) for value in (score_avg, score_max, t_avg, t_max, t_guard)):
        return False
    return (score_avg >= t_avg) or (score_max >= t_max and score_avg >= t_guard)


def clear_voice_match(state: "RuntimeState") -> None:
    """Clear voice verification after contrary evidence without relabeling chat."""
    state.recognized_voice_id = None
    state.recognized_voice_score = None
    state.recognized_voice_threshold = None
    state.last_voice_match_at = 0.0
    state.last_voice_match_user_id = None


def change_voice_user(state: "RuntimeState", user_id: str) -> None:
    """Switch conversation identity without carrying another user's context.

    Transport/global context and memory/privacy preferences remain unchanged.
    A repeat match for the current user preserves their pending confirmations.
    """
    if state.user_id == user_id:
        return
    state.user_id = user_id
    clear_voice_match(state)
    state.unknown_voice_count = 0
    for field in (
        "user_label", "relationship_hint", "activity_context", "current_tone",
        "pending_memory_delete", "pending_provisional_list", "pending_tool_call",
        "pending_rag_rebuild", "pending_voice_enroll", "last_web_search_results",
        "last_web_search_query",
    ):
        setattr(state, field, None)
    state.was_interrupted = False


def has_recent_voice_match(state: "RuntimeState", *, now: float, sticky_seconds: float) -> bool:
    """Whether previous verification still applies when a sample is inconclusive."""
    if not state.recognized_voice_id:
        return False
    if state.last_voice_match_user_id != state.user_id or state.last_voice_match_at <= 0:
        return False
    values = (now, sticky_seconds, state.last_voice_match_at)
    if not all(math.isfinite(value) for value in values):
        return False
    elapsed = now - state.last_voice_match_at
    return 0.0 <= elapsed <= sticky_seconds


def can_retain_voice_match(
    state: "RuntimeState", *, candidate_id: Optional[str], score_avg: Optional[float],
    guard_threshold: float, now: float, sticky_seconds: float,
) -> bool:
    """Permit brief borderline continuity only for the same plausible voice."""
    if not candidate_id or candidate_id != state.recognized_voice_id or score_avg is None:
        return False
    if not math.isfinite(score_avg) or not math.isfinite(guard_threshold):
        return False
    return score_avg >= guard_threshold and has_recent_voice_match(state, now=now, sticky_seconds=sticky_seconds)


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
    change_voice_user(state, canonical)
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
        and score_avg >= update_min_score
        and embedding is not None
    ):
        voice_store.merge_embedding(prof.user_id, embedding, max_history=history_size)
    return canonical


__all__ = (
    "compute_acceptance_thresholds",
    "should_accept_voice_match",
    "clear_voice_match",
    "change_voice_user",
    "has_recent_voice_match",
    "can_retain_voice_match",
    "apply_voice_match_to_state",
)
