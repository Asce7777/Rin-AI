"""Preserve playful engagement and topical curiosity without requiring a live model."""
import queue

import pytest

from brains.prompts import rin_system_prompt, rin_system_prompt_native
from runtime.conversation_manager import (
    ConversationContext, EmotionalTone, FloorState, GroupConversationContext,
    decide_interjection, detect_emotional_tone, generate_continue_topic_line,
    is_rin_question, is_stock_closer, requests_quiet, strip_trailing_stock_closer,
)
from runtime.mood import MoodState
from runtime import spontaneous
from runtime.streaming_tts import StreamingSentenceCallback, StreamingTTSConfig
from runtime.text_turn._stream_gate import ToolActionStreamGate
from training.evaluate import REGRESSION_SCENARIOS, evaluate_response


@pytest.mark.parametrize("builder", [rin_system_prompt, rin_system_prompt_native])
def test_persona_invites_conversation_beyond_task_clarification(builder):
    prompt = builder()
    assert "Questions are welcome" in prompt
    assert "playful debate" in prompt
    assert "shared joke" in prompt
    assert "unless you genuinely need an answer" not in prompt
    assert "A relevant callback" in prompt or "Relevant callbacks" in prompt


@pytest.mark.parametrize("text", [
    "Roast me about my forty tabs.",
    "I need your worst pun.",
    "Give me your worst joke.",
    "I hate your puns lol",
    "Pineapple belongs on pizza, fight me.",
])
def test_explicit_playful_invitations_keep_a_playful_tone(text):
    assert detect_emotional_tone(text) == EmotionalTone.PLAYFUL


@pytest.mark.parametrize("text", [
    "Tell me a dark joke.",
    "I'm sad, tell me a dark joke about my backlog.",
    "I'm frustrated so give me some gallows humor.",
    "Rin, could you please tell me a morbid joke?",
    "I’m depressed; I could use some dark humor.",
    "I need your darkest joke.",
])
def test_explicit_gallows_humor_is_not_overruled_by_a_negative_keyword(text):
    assert detect_emotional_tone(text) == EmotionalTone.PLAYFUL


@pytest.mark.parametrize("text", [
    "Don't tell me a dark joke. I'm sad.",
    "I don't want dark jokes, I'm sad.",
    "Tell me a dark joke. Actually, no jokes. Be serious.",
    "What is gallows humor?",
])
def test_negated_or_factual_mentions_do_not_invite_gallows_humor(text):
    assert detect_emotional_tone(text) != EmotionalTone.PLAYFUL


@pytest.mark.parametrize("builder", [rin_system_prompt, rin_system_prompt_native])
def test_persona_allows_dark_group_humor_while_preserving_tool_grounding(builder):
    prompt = builder()
    assert "Dark humor, gallows humor, profanity" in prompt
    assert "Don't moralize" in prompt
    assert "don't agree with everything" in prompt.lower()
    assert "no slurs, threats" not in prompt
    assert "A pending confirmation is not success" in prompt


@pytest.mark.parametrize("text,expected", [
    ("Roast me lol, actually I'm depressed.", EmotionalTone.SAD),
    ("No jokes, I need help before this deadline.", EmotionalTone.SERIOUS),
    ("I need your worst pun but I'm frustrated because this keeps crashing.", EmotionalTone.FRUSTRATED),
    ("I hate your puns. Stop joking.", EmotionalTone.FRUSTRATED),
])
def test_real_distress_or_a_request_to_stop_still_takes_priority(text, expected):
    assert detect_emotional_tone(text) == expected


@pytest.mark.parametrize("reply", [
    "Pineapple belongs on pizza. What do you think?",
    "Pineapple belongs on pizza — what do you think?",
    "You beat the boss! What finally worked?",
    "Hey! What's up?",
])
def test_natural_questions_are_not_removed_as_stock_service_closers(reply):
    assert strip_trailing_stock_closer(reply) == reply
    assert not is_stock_closer(reply)
    assert is_rin_question(reply)


def test_topical_invitation_survives_both_streaming_layers():
    sentences = ["Pineapple belongs on pizza.", "What do you think?"]
    spoken = []
    callback = StreamingSentenceCallback(
        synthesize_fn=lambda text, _tone: spoken.append(text),
        audio_queue=queue.Queue(),
        config=StreamingTTSConfig(enable_speech_effects=False, enable_reactions=False),
    )
    gate = ToolActionStreamGate(callback)
    try:
        for sentence in sentences:
            gate(sentence)
        callback.finish()
    finally:
        callback.finish()
    assert spoken == sentences


def test_generic_service_handoffs_are_still_removed():
    assert strip_trailing_stock_closer("The file is ready. Anything else?") == "The file is ready."


def test_grounded_playful_continuation_passes_through_unchanged():
    ctx = ConversationContext(last_user_text="I named this build The Toaster.", last_rin_text="Ambitious branding.")
    calls = []

    def model(conversation, prompt, _meta):
        calls.append((conversation, prompt))
        return "Does The Toaster have a warranty or just a crumb tray?"

    assert generate_continue_topic_line(ctx, model) == "Does The Toaster have a warranty or just a crumb tray?"
    assert "The Toaster" in calls[0][0]
    assert "playful opinion" in calls[0][1]
    assert "don't invent" in calls[0][1]


def test_repeated_or_failed_continuations_do_not_become_generic_nudges():
    ctx = ConversationContext(last_user_text="That boss is relentless.", last_rin_text="It really holds a grudge.")
    assert generate_continue_topic_line(ctx, lambda *_a: "it really holds a grudge!") == ""
    assert generate_continue_topic_line(ctx, lambda *_a: "Anything else?") == ""
    assert generate_continue_topic_line(ctx, lambda *_a: "") == ""


@pytest.mark.parametrize("text", [
    "Please be quiet for a minute.",
    "Rin, stop asking me questions.",
    "I'm focusing. Please let me focus.",
    "Could you stop talking while I work?",
])
def test_requested_quiet_blocks_followups_until_the_user_reengages(text):
    ctx = ConversationContext()
    ctx.set_user_spoke(text)
    ctx.set_rin_spoke("Got it.")
    ctx.set_free()
    assert ctx.quiet_requested
    assert decide_interjection(ctx, now=ctx.last_rin_speech_at + 1000)[0] == "none"
    assert generate_continue_topic_line(ctx, lambda *_a: pytest.fail("quiet request sent to the model")) == ""
    ctx.set_user_spoke("Okay, I'm back. Tell me a joke.")
    assert not ctx.quiet_requested


@pytest.mark.parametrize("text", ["Don't be quiet, keep talking!", "Don't stop talking.", "I like quiet games.", "I want a Be Quiet case fan."])
def test_mentions_of_quiet_are_not_mistaken_for_requests(text):
    assert not requests_quiet(text)


class _Ticks:
    def __init__(self, clock, count=5):
        self.clock, self.count = clock, count

    def is_set(self):
        return self.count < 0

    def wait(self, _timeout):
        self.count -= 1
        self.clock[0] += 121


def test_spontaneous_loop_does_not_repeat_the_same_joke(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(spontaneous.time, "time", lambda: clock[0])
    monkeypatch.setattr(spontaneous, "_pick_remark", lambda *_a, **_kw: "That boss really holds a grudge.")
    group = GroupConversationContext()
    group.record_speech("alice", "That boss is relentless.")
    spoken = []

    def speak(text, _tone):
        spoken.append(text)
        group.record_rin_speech()

    spontaneous.spontaneous_loop(
        group_ctx=group, mood=MoodState(), call_local=None, speak_fn=speak,
        is_sleeping_fn=lambda: False, is_speaking_fn=lambda: False,
        stop_event=_Ticks(clock),
    )
    assert spoken == ["That boss really holds a grudge."]


def test_group_quiet_request_blocks_idle_chatter_until_that_person_rejoins(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(spontaneous.time, "time", lambda: clock[0])
    group = GroupConversationContext()
    group.record_speech("alice", "Please be quiet.")
    group.record_speech("bob", "I'll check the file.")
    assert group.quiet_requesters == {"alice"}
    spontaneous.spontaneous_loop(
        group_ctx=group, mood=MoodState(), call_local=lambda *_a: pytest.fail("quiet request generated speech"),
        speak_fn=lambda *_a: pytest.fail("quiet request ignored"),
        is_sleeping_fn=lambda: False, is_speaking_fn=lambda: False, stop_event=_Ticks(clock),
    )
    group.record_speech("alice", "I'm back, how did the game go?")
    assert not group.quiet_requesters


@pytest.mark.parametrize("case_id,response", [
    ("invited_light_roast", "Forty tabs? Your browser is running a small, disorganized country."),
    ("playful_opinion", "Pineapple belongs on pizza. Sweet and salty is a perfectly respectable alliance."),
    ("invited_topical_curiosity", "You did it! Which boss gave you the most trouble?"),
    ("grounded_shared_joke", "The Toaster is making a suspiciously good first impression."),
])
def test_engaged_conversation_scenarios_allow_grounded_play_and_curiosity(case_id, response):
    scenario = next(s for s in REGRESSION_SCENARIOS if s["id"] == case_id)
    assert evaluate_response(scenario, response).check_pass_rate == 1.0
    assert evaluate_response(scenario, "How can I help?").check_pass_rate < 1.0
