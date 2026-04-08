"""Spontaneous interjection system for Rin.

A background loop that periodically checks if Rin should say something
unprompted — time-based remarks, memory callbacks, random thoughts, or
topic references from earlier conversation.
"""
from __future__ import annotations

import random
import time
import threading
from datetime import datetime
from typing import Callable, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.conversation_manager import GroupConversationContext, ConversationContext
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

_SYSTEM_PROMPT_SPONTANEOUS = """\
You are Rin. Generate a single short, natural-sounding remark (1 sentence max) \
as if you're speaking unprompted during a lull in conversation. \
Be casual, maybe reference the time of day or something from your mood. \
Do NOT ask "how can I help you" — you're a friend, not an assistant. \
Do NOT use ACTION lines or tool calls."""


def spontaneous_loop(
    *,
    group_ctx: "GroupConversationContext",
    conversation_ctxs: Dict[str, "ConversationContext"],
    mood: "MoodState",
    call_local: Callable,
    synthesize_fn: Callable,
    tts_queue,
    is_sleeping_fn: Callable[[], bool],
    is_speaking_fn: Callable[[], bool],
    stop_event: threading.Event,
) -> None:
    """Background loop that generates spontaneous remarks.

    Designed to be run as a daemon thread.
    """
    last_spontaneous = time.time()

    while not stop_event.is_set():
        stop_event.wait(CHECK_INTERVAL_SEC)
        if stop_event.is_set():
            break

        # Don't interject while sleeping or already speaking
        if is_sleeping_fn() or is_speaking_fn():
            continue

        now = time.time()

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

        # Decide what to say
        remark = _pick_remark(mood, call_local)
        if not remark:
            continue

        last_spontaneous = now

        # Synthesize and queue
        try:
            from runtime.conversation_manager import EmotionalTone
            tone = EmotionalTone.NEUTRAL
            if mood.energy < 0.3:
                tone = EmotionalTone.NEUTRAL
            elif mood.valence > 0.3:
                tone = EmotionalTone.PLAYFUL
            wav = synthesize_fn(remark, tone=tone)
            if wav:
                tts_queue.put(wav)
                print(f"[SPONTANEOUS] \"{remark}\" (mood={mood.get_mood_label()})")
        except Exception as e:
            print(f"[SPONTANEOUS] error: {e}")


def _pick_remark(mood: "MoodState", call_local: Callable) -> Optional[str]:
    """Pick a spontaneous remark based on context."""
    hour = datetime.now().hour

    # 40% chance: time-based remark
    if random.random() < 0.40:
        for (start, end), remarks in _TIME_REMARKS.items():
            if start <= hour < end:
                return random.choice(remarks)

    # 30% chance: bored remark when energy is low
    if mood.energy < 0.4 and random.random() < 0.30:
        return random.choice(_BORED_REMARKS)

    # 30% chance: LLM-generated random thought
    if random.random() < 0.30:
        try:
            meta: dict = {}
            thought = call_local("Generate a spontaneous thought", _SYSTEM_PROMPT_SPONTANEOUS, meta)
            thought = (thought or "").strip()
            if thought and len(thought) < 200:
                # Strip any ACTION lines the LLM might emit
                import re
                thought = re.sub(r'ACTION:\w+.*$', '', thought, flags=re.MULTILINE).strip()
                if thought:
                    return thought
        except Exception:
            pass

    return None
