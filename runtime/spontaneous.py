"""Spontaneous interjection system for Rin.

A background loop that periodically checks if Rin should say something
unprompted — time-based remarks, memory callbacks, random thoughts, or
topic references from earlier conversation.
"""
from __future__ import annotations

import random
import re
import time
import threading
from datetime import datetime
from typing import Callable, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.conversation_manager import EmotionalTone, GroupConversationContext
    from runtime.mood import MoodState

# Minimum seconds of silence before a spontaneous remark
MIN_SILENCE_SEC = 60.0
# Cooldown between spontaneous remarks
COOLDOWN_SEC = 120.0
# Check interval
CHECK_INTERVAL_SEC = 10.0

_TIME_REMARKS = {
    (0, 5):   ["It's really late... you should probably sleep.", "Pulling an all-nighter?"],
    (5, 8):   ["Good morning! Early bird, huh?", "Oh, you're up early."],
    (12, 13): ["Lunch break?", "It's about lunch time, isn't it?"],
    (22, 24): ["Getting late... you good?", "It's getting pretty late."],
}

_BORED_REMARKS = [
    "So... what are we doing?",
    "It's kinda quiet in here.",
    "I'm getting bored.",
    "Anyone want to talk about something?",
    "You know what, I was just thinking...",
]

_MEMORY_PROMPTS = [
    "Hey, did you ever finish that {topic}?",
    "I was just thinking about when you mentioned {topic}.",
    "Whatever happened with {topic}?",
]

# Shared persona/constraint suffix for all unprompted-speech prompts, so the
# rules can't drift between remark styles.
_UNPROMPTED_RULES = (
    'Do NOT say "how can I help" — you\'re a friend, not an assistant. '
    "Do NOT use ACTION lines or tool calls."
)

# No-context idle thought: the model gets no transcript, so it must NOT be
# asked to reference the conversation (it would invent one).
_SYSTEM_PROMPT_SPONTANEOUS = (
    "You are Rin. Generate a single short, natural-sounding remark "
    "(1 sentence max) as if you're speaking unprompted during a lull in "
    "conversation. Be casual, maybe reference the time of day or something "
    "from your mood. " + _UNPROMPTED_RULES
)

# Context-anchored callback: the recent chat transcript is passed as input
# and the line must follow up on something that was actually said.
_SYSTEM_PROMPT_TOPIC_CALLBACK = (
    "You are Rin. The conversation went quiet. Below is the recent chat. "
    "Say ONE short, casual line (max ~18 words) that naturally picks the "
    "conversation back up — follow up on something someone said, ask a "
    "related question, or share a quick thought about it. " + _UNPROMPTED_RULES
)

# Memorable-moment callback: a stored funny/high-energy exchange is passed
# as input and Rin brings it back up like an inside joke.
_SYSTEM_PROMPT_MOMENT = (
    "You are Rin. Below is a fun moment you shared with the user a while "
    "ago. Bring it back up casually in ONE short line, like an inside joke "
    "between friends ('hey, remember when...'). Max ~18 words. "
    + _UNPROMPTED_RULES
)

# Private inner thought, generated while the user is away/asleep. It is NOT
# spoken now — it's persisted and surfaced later ("I was thinking...").
_SYSTEM_PROMPT_INNER_THOUGHT = (
    "You are Rin, idle while the user is away. Write ONE short inner "
    "thought (a single casual sentence, first person) — something you're "
    "curious about, an observation, or a question you want to ask the user "
    "later. No greetings. " + _UNPROMPTED_RULES
)

# Minimum gap between generated inner thoughts while idle/asleep.
THOUGHT_INTERVAL_SEC = 30 * 60.0

_ACTION_LINE_RE = re.compile(r"ACTION:\w+.*$", re.MULTILINE)


def _clean_llm_remark(raw: Optional[str], *, max_len: int = 220) -> Optional[str]:
    """Strip ACTION lines and reject overlong/empty LLM remarks."""
    s = (raw or "").strip()
    if not s or len(s) >= max_len:
        return None
    s = _ACTION_LINE_RE.sub("", s).strip()
    return s or None


def spontaneous_loop(
    *,
    group_ctx: "GroupConversationContext",
    mood: "MoodState",
    call_local: Callable,
    synthesize_fn: Optional[Callable] = None,
    tts_queue=None,
    speak_fn: Optional[Callable[[str, "EmotionalTone"], None]] = None,
    is_sleeping_fn: Callable[[], bool],
    is_speaking_fn: Callable[[], bool],
    stop_event: threading.Event,
    moment_fn: Optional[Callable[[], Optional[str]]] = None,
    save_thought_fn: Optional[Callable[[str], None]] = None,
    pop_thought_fn: Optional[Callable[[], Optional[str]]] = None,
) -> None:
    """Background loop that generates spontaneous remarks.

    Designed to be run as a daemon thread.

    Two playback modes (audit cli_parity_features):
      * Discord: pass ``synthesize_fn`` (returns wav path) + ``tts_queue``
        (the persistent playback queue).
      * CLI: pass ``speak_fn(remark, tone)`` and the loop will call it
        directly. CLI doesn't have a persistent playback worker; it just
        invokes the blocking TTS speak path.
    """
    if speak_fn is None and (synthesize_fn is None or tts_queue is None):
        raise ValueError("spontaneous_loop: pass speak_fn OR (synthesize_fn + tts_queue)")

    last_spontaneous = time.time()
    last_thought = time.time()

    while not stop_event.is_set():
        stop_event.wait(CHECK_INTERVAL_SEC)
        if stop_event.is_set():
            break

        now = time.time()

        # While sleeping, Rin doesn't speak — but she can think. Idle
        # thoughts are persisted and surfaced later ("while you were away
        # I was thinking...") which makes her feel continuous between
        # sessions instead of request-scoped.
        if is_sleeping_fn():
            if (
                save_thought_fn is not None
                and (now - last_thought) >= THOUGHT_INTERVAL_SEC
                and random.random() < 0.5
            ):
                last_thought = now
                try:
                    meta: dict = {}
                    thought = _clean_llm_remark(
                        call_local("Generate one inner thought", _SYSTEM_PROMPT_INNER_THOUGHT, meta),
                        max_len=200,
                    )
                    if thought:
                        save_thought_fn(thought)
                        print(f"[SPONTANEOUS] saved idle thought: \"{thought}\"")
                except Exception as e:
                    print(f"[SPONTANEOUS] inner thought failed: {e}")
            continue

        if is_speaking_fn():
            continue

        # Cooldown check
        if (now - last_spontaneous) < COOLDOWN_SEC:
            continue

        # Silence check: has it been quiet long enough?
        silence = group_ctx.silence_since_anyone()
        if silence < MIN_SILENCE_SEC:
            continue

        # Don't interject if group is busy
        if group_ctx.is_conversation_busy():
            continue

        # A pending idle thought takes priority over generated remarks —
        # it's the payoff of the inner-life mechanic.
        remark = None
        if pop_thought_fn is not None:
            try:
                thought = pop_thought_fn()
                if thought:
                    remark = f"You know, earlier I was thinking — {thought}"
            except Exception:
                pass

        if not remark:
            remark = _pick_remark(mood, call_local, group_ctx=group_ctx, moment_fn=moment_fn)
        if not remark:
            continue

        last_spontaneous = now

        try:
            from runtime.conversation_manager import EmotionalTone
            tone = EmotionalTone.NEUTRAL
            if mood.energy < 0.3:
                tone = EmotionalTone.NEUTRAL
            elif mood.valence > 0.3:
                tone = EmotionalTone.PLAYFUL
            if speak_fn is not None:
                # CLI speak_fn is responsible for record_rin_speech()
                speak_fn(remark, tone)
                print(f"[SPONTANEOUS] \"{remark}\" (mood={mood.get_mood_label()})")
            else:
                wav = synthesize_fn(remark, tone=tone)
                if wav:
                    tts_queue.put(wav)
                    # Keep group silence/busy tracking correct after the remark
                    group_ctx.record_rin_speech()
                    print(f"[SPONTANEOUS] \"{remark}\" (mood={mood.get_mood_label()})")
        except Exception as e:
            print(f"[SPONTANEOUS] error: {e}")


def _pick_remark(
    mood: "MoodState",
    call_local: Callable,
    group_ctx: Optional["GroupConversationContext"] = None,
    moment_fn: Optional[Callable[[], Optional[str]]] = None,
) -> Optional[str]:
    """Pick a spontaneous remark based on context.

    Each category is rolled independently (not a strict probability split),
    so many idle checks intentionally produce no remark at all — that
    keeps spontaneous speech rare instead of firing on every window.
    """
    hour = datetime.now().hour

    # Topic callback: pick the conversation back up from the recent chat
    # buffer (most natural / Neuro-sama-like). The buffer window is wider
    # than the silence threshold so there's something to call back to.
    if group_ctx is not None and random.random() < 0.35:
        try:
            recent = group_ctx.get_buffered_context(max_lines=6, window_sec=900.0)
        except Exception:
            recent = ""
        if recent:
            try:
                meta: dict = {}
                line = _clean_llm_remark(
                    call_local(recent, _SYSTEM_PROMPT_TOPIC_CALLBACK, meta)
                )
                if line:
                    return line
            except Exception as e:
                print(f"[SPONTANEOUS] topic callback failed: {e}")

    # Memorable-moment callback ("hey, remember when...") — inside jokes
    # pulled from auto-captured high-energy exchanges (runtime/moments.py).
    if moment_fn is not None and random.random() < 0.15:
        try:
            moment = moment_fn()
            if moment:
                meta = {}
                line = _clean_llm_remark(
                    call_local(moment, _SYSTEM_PROMPT_MOMENT, meta)
                )
                if line:
                    return line
        except Exception as e:
            print(f"[SPONTANEOUS] moment callback failed: {e}")

    # Time-based remark (only when the current hour has one)
    if random.random() < 0.40:
        for (start, end), remarks in _TIME_REMARKS.items():
            if start <= hour < end:
                return random.choice(remarks)

    # Bored remark when energy is low
    if mood.energy < 0.4 and random.random() < 0.30:
        return random.choice(_BORED_REMARKS)

    # LLM-generated random thought
    if random.random() < 0.30:
        try:
            meta = {}
            return _clean_llm_remark(
                call_local("Generate a spontaneous thought", _SYSTEM_PROMPT_SPONTANEOUS, meta),
                max_len=200,
            )
        except Exception:
            pass

    return None
