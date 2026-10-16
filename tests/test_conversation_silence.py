"""Silence follow-ups and the stock 'what's on your mind?' closer."""
import queue

from runtime.conversation_manager import (
    ConversationContext,
    FloorState,
    decide_interjection,
    is_rin_question,
    is_stock_closer,
    listen_timeout_for_interjection,
    strip_trailing_stock_closer,
)
from runtime.streaming_tts import StreamingSentenceCallback, StreamingTTSConfig


def _ready(ctx: ConversationContext, *, ago: float, question: bool = False) -> None:
    """Both sides finished talking ``ago`` seconds before t=1000."""
    ctx.last_user_speech_at = 1000.0 - ago
    ctx.last_rin_speech_at = 1000.0 - ago
    ctx.last_user_text = "what do you see on my screen?"
    ctx.last_rin_text = "You're in the Rin project."
    ctx.floor_state = FloorState.FREE
    ctx.pending_question = question


def test_open_pause_does_not_fire_at_the_old_three_second_mark():
    ctx = ConversationContext()
    _ready(ctx, ago=3.0)
    kind, line = decide_interjection(ctx, now=1000.0)
    assert kind == "none"
    assert line == ""
    assert listen_timeout_for_interjection(ctx, now=1000.0) > 10


def test_open_pause_picks_the_topic_back_up_and_then_waits_longer():
    ctx = ConversationContext()
    _ready(ctx, ago=22.0)
    kind, _ = decide_interjection(ctx, now=1000.0)
    assert kind == "continue_topic"

    ctx.note_silence_followup()
    ctx.floor_state = FloorState.FREE
    ctx.last_rin_speech_at = 1000.0
    # 22s later is not enough for the second attempt.
    ctx.last_user_speech_at = 900.0
    assert decide_interjection(ctx, now=1022.0)[0] == "none"
    assert decide_interjection(ctx, now=1036.0)[0] == "continue_topic"

    ctx.note_silence_followup()
    ctx.floor_state = FloorState.FREE
    ctx.last_rin_speech_at = 1036.0
    assert decide_interjection(ctx, now=1101.0)[0] == "continue_topic"

    ctx.note_silence_followup()
    ctx.floor_state = FloorState.FREE
    ctx.last_rin_speech_at = 1101.0
    assert decide_interjection(ctx, now=1300.0)[0] == "none"
    assert listen_timeout_for_interjection(ctx, now=1300.0) == 0.0


def test_a_real_question_nudges_sooner_but_not_immediately():
    ctx = ConversationContext()
    _ready(ctx, ago=14.0, question=True)
    assert decide_interjection(ctx, now=1000.0 - 2)[0] == "none"
    assert decide_interjection(ctx, now=1000.0)[0] == "nudge"


def test_stock_closer_is_not_treated_as_a_question_she_is_waiting_on():
    reply = (
        "Looks like you're fine-tuning an AI chatbot — probably for Discord! "
        "What's on your mind?"
    )
    assert is_stock_closer("What's on your mind?")
    assert not is_rin_question(reply)
    assert strip_trailing_stock_closer(reply).endswith("Discord!")
    assert "mind" not in strip_trailing_stock_closer(reply).lower()


def test_a_specific_question_is_kept():
    reply = "What do you think about leaving the threshold at 0.65?"
    assert not is_stock_closer(reply)
    assert is_rin_question(reply)
    assert strip_trailing_stock_closer(reply) == reply


def test_user_speaking_resets_the_lull_and_a_signoff_stays_quiet():
    ctx = ConversationContext()
    _ready(ctx, ago=30.0)
    ctx.silence_followups = 2
    ctx.set_user_spoke("yeah I'm here")
    assert ctx.silence_followups == 0
    assert not ctx.user_asked_for_time

    ctx.set_user_spoke("hold on")
    assert ctx.user_asked_for_time
    ctx.last_rin_speech_at = 1000.0
    ctx.last_user_speech_at = 1000.0
    ctx.floor_state = FloorState.FREE
    # 22s would have been enough without the extra hold.
    assert decide_interjection(ctx, now=1022.0)[0] == "none"

    ctx.last_rin_text = "Goodnight! Sleep well."
    ctx.user_asked_for_time = False
    assert decide_interjection(ctx, now=1200.0)[0] == "none"


def test_streamed_stock_closer_is_not_spoken_after_a_real_sentence():
    spoken: list[str] = []

    def _synth(text: str, _tone):
        spoken.append(text)
        return None

    cb = StreamingSentenceCallback(
        synthesize_fn=_synth,
        audio_queue=queue.Queue(),
        config=StreamingTTSConfig(enable_speech_effects=False, enable_reactions=False),
    )
    try:
        cb("You're looking at the Rin project.")
        cb("What's on your mind?")
        cb.finish()
    finally:
        cb.finish()
    assert cb.sentence_count == 1
    assert spoken == ["You're looking at the Rin project."]
