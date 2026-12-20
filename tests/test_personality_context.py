"""Conversation and idle-speech regressions; no models, audio, or persistent data."""
import queue

import pytest

from runtime.conversation_manager import (
    ConversationContext,
    EmotionalTone,
    GroupConversationContext,
    detect_emotional_tone,
    is_addressed_to_rin,
)
from runtime.mood import MoodState
from runtime.relationships import UserRelationship
from runtime.speech_effects import apply_filler_words, apply_speech_effects
from runtime import spontaneous


@pytest.mark.parametrize("text", [
    "bring the controller", "during the game", "this is boring", "a string value",
])
def test_group_address_does_not_match_rin_inside_other_words(text):
    assert not is_addressed_to_rin(text, "alice", GroupConversationContext(), address_keywords=["rin"])


@pytest.mark.parametrize("text", ["Rin?", "hey, RIN!", "Rin's answer was right."])
def test_group_address_matches_name_with_punctuation(text):
    assert is_addressed_to_rin(text, "alice", GroupConversationContext(), address_keywords=[" Rin "])


def test_empty_address_keyword_never_addresses_every_message():
    assert not is_addressed_to_rin("hello", "alice", GroupConversationContext(), address_keywords=["", " "])


@pytest.mark.parametrize("text,expected", [
    ("lol I'm depressed!!", EmotionalTone.SAD),
    ("haha this keeps crashing!!", EmotionalTone.FRUSTRATED),
    ("bro please help me with this deadline!!", EmotionalTone.SERIOUS),
    ("lol", EmotionalTone.PLAYFUL),
    ("I lost my keys", EmotionalTone.NEUTRAL),
    ("I miss my friend", EmotionalTone.SAD),
    ("I lost my father", EmotionalTone.SAD),
])
def test_distress_is_not_masked_by_laughter_or_confused_with_lost_objects(text, expected):
    assert detect_emotional_tone(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("I'm not sad, I'm excited!!", EmotionalTone.EXCITED),
    ("I’m not really feeling depressed today.", EmotionalTone.NEUTRAL),
    ("I don't hate it lol", EmotionalTone.PLAYFUL),
    ("It isn't broken. How does this work?", EmotionalTone.CURIOUS),
    ("I'm no longer upset.", EmotionalTone.NEUTRAL),
    ("I'm not sad, but I am lonely.", EmotionalTone.SAD),
    ("I'm not only sad, I'm heartbroken.", EmotionalTone.SAD),
    ("I'm not okay lol", EmotionalTone.SAD),
    ("I'm not very sad, but this keeps crashing.", EmotionalTone.FRUSTRATED),
    ("This doesn’t work!!", EmotionalTone.FRUSTRATED),
])
def test_denied_feelings_do_not_become_emotional_instructions(text, expected):
    assert detect_emotional_tone(text) == expected


@pytest.mark.parametrize("text,thinking", [
    ("Wait.", True),
    ("Rin, please wait!", True),
    ("Hold on, let me check.", True),
    ("Give me a second to read this.", True),
    ("hmm", True),
    ("I can't wait to try it lol", False),
    ("How long should I wait for the download?", False),
    ("Um, tell me about this game.", False),
    ("I said wait yesterday.", False),
])
def test_only_requests_to_pause_claim_extra_thinking_time(text, thinking):
    ctx = ConversationContext()
    ctx.set_user_spoke(text)
    assert ctx.user_asked_for_time is thinking


def test_current_distress_overrides_a_playful_conversation():
    ctx = ConversationContext()
    ctx.set_user_spoke("haha")
    ctx.set_user_spoke("lol")
    ctx.set_user_spoke("I'm frustrated with this")
    assert ctx.get_dominant_tone() == EmotionalTone.FRUSTRATED


def test_tone_ties_favor_the_latest_turn():
    ctx = ConversationContext(
        current_tone=EmotionalTone.CURIOUS,
        tone_history=[EmotionalTone.PLAYFUL, EmotionalTone.PLAYFUL, EmotionalTone.CURIOUS],
    )
    assert ctx.get_dominant_tone() == EmotionalTone.CURIOUS


def test_rin_speech_resets_silence_without_active_humans(monkeypatch):
    monkeypatch.setattr("runtime.conversation_manager.time.time", lambda: 1000.0)
    group = GroupConversationContext(last_rin_speech_at=995.0)
    assert group.silence_since_anyone() == 5.0


def test_utterance_history_is_pruned_without_busyness_queries(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("runtime.conversation_manager.time.time", lambda: clock[0])
    group = GroupConversationContext()
    group.record_speech("alice", "earlier")
    clock[0] = 200.0
    group.record_speech("alice", "now")
    assert group._recent_utterances == [("alice", 200.0)]
    assert group.get_buffered_context(max_lines=0) == ""


def test_old_mood_and_reason_decay_before_they_reach_the_prompt(monkeypatch):
    monkeypatch.setattr("runtime.mood.time.time", lambda: 4000.0)
    mood = MoodState(valence=0.5, energy=0.8, last_updated=100.0, last_reason="we've been joking around")
    assert mood.get_mood_instruction() == ""
    assert mood.last_reason == ""


def test_relationship_stops_teasing_when_a_regular_banter_partner_is_upset():
    relationship = UserRelationship("alice", familiarity=0.9, banter_level=0.9)
    relationship.update_from_interaction(EmotionalTone.FRUSTRATED)
    hint = relationship.get_relationship_instruction()
    assert "feel free to tease" not in hint
    assert "Set teasing aside" in hint
    assert "only when supplied in context" in hint
    assert relationship.banter_level < 0.9


def test_fillers_do_not_alter_names_or_acronyms(monkeypatch):
    monkeypatch.setattr("runtime.speech_effects.random.random", lambda: 0.0)
    monkeypatch.setattr("runtime.speech_effects.random.choice", lambda _: "well, ")
    assert apply_filler_words("NASA launched the rocket.") == "well, NASA launched the rocket."
    assert apply_filler_words("Python handles that.") == "well, Python handles that."
    # The prefix "no" must not treat "Nothing" as a negative acknowledgement.
    assert apply_filler_words("Nothing needs changing.") == "well, Nothing needs changing."
    assert apply_speech_effects("The process failed again.", tone_name="FRUSTRATED") == "The process failed again."


@pytest.mark.parametrize("raw", [
    'ACTION:TOOL name=open_url args={}\nDone, opened it.',
    'action : exit\nGoodbye.',
    'I did it. ACTION:TOOL name=delete_file args={}',
])
def test_spontaneous_action_output_is_rejected_including_its_confirmation(raw):
    assert spontaneous._clean_llm_remark(raw) is None


def test_spontaneous_remark_is_cleaned_for_tts():
    assert spontaneous._clean_llm_remark('"**That was close.**"') == "That was close."


class _TickStop:
    """Advance a fake clock in place of sleeping in the background thread."""

    def __init__(self, clock, ticks, on_tick=None):
        self.clock = clock
        self.remaining = ticks
        self.stopped = False
        self.on_tick = on_tick

    def is_set(self):
        return self.stopped

    def wait(self, _timeout):
        if self.remaining <= 0:
            self.stopped = True
            return
        self.remaining -= 1
        self.clock[0] += 121.0
        if self.on_tick:
            self.on_tick()


@pytest.mark.parametrize("phase,event", [
    ("generation", "user"), ("generation", "sleep"), ("generation", "stop"),
    ("synthesis", "user"), ("synthesis", "sleep"), ("synthesis", "stop"),
])
def test_idle_speech_is_discarded_when_context_changes_during_slow_work(monkeypatch, phase, event):
    clock = [1000.0]
    monkeypatch.setattr(spontaneous.time, "time", lambda: clock[0])
    group = GroupConversationContext()
    group.record_speech("alice", "hello")
    stop = _TickStop(clock, ticks=1)
    sleeping = [False]
    audio = queue.Queue()

    def interrupt():
        if event == "user":
            group.record_speech("alice", "I'm talking again")
            clock[0] += 80.0  # A slow model can outlast even the silence threshold.
        elif event == "sleep":
            sleeping[0] = True
        else:
            stop.stopped = True

    def generate(*_args, **_kwargs):
        if phase == "generation":
            interrupt()
        return "That was a fun game."

    def synthesize(*_args, **_kwargs):
        if phase == "synthesis":
            interrupt()
        return "unused-test-audio.wav"

    monkeypatch.setattr(spontaneous, "_pick_remark", generate)
    spontaneous.spontaneous_loop(
        group_ctx=group, mood=MoodState(), call_local=None,
        synthesize_fn=synthesize, tts_queue=audio,
        is_sleeping_fn=lambda: sleeping[0], is_speaking_fn=lambda: False, stop_event=stop,
    )
    assert audio.empty()
    assert group.last_rin_speech_at == 0.0


def test_idle_remarks_stop_after_two_unanswered_interjections(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(spontaneous.time, "time", lambda: clock[0])
    remarks = iter(["That was a fun game.", "That last boss had a serious grudge."])
    monkeypatch.setattr(spontaneous, "_pick_remark", lambda *_a, **_kw: next(remarks))
    group = GroupConversationContext()
    group.record_speech("alice", "hello")
    spoken = []

    def speak(text, _tone):
        spoken.append(text)
        group.record_rin_speech()

    spontaneous.spontaneous_loop(
        group_ctx=group, mood=MoodState(), call_local=None, speak_fn=speak,
        is_sleeping_fn=lambda: False, is_speaking_fn=lambda: False,
        stop_event=_TickStop(clock, ticks=6),
    )
    assert len(spoken) == 2


def test_idle_remarks_wait_for_a_real_conversation(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(spontaneous.time, "time", lambda: clock[0])
    monkeypatch.setattr(spontaneous, "_pick_remark", lambda *_a, **_kw: pytest.fail("No one spoke yet"))
    group = GroupConversationContext()
    group.seed_members(["alice"])
    spontaneous.spontaneous_loop(
        group_ctx=group, mood=MoodState(), call_local=None,
        speak_fn=lambda *_a: pytest.fail("No one spoke yet"),
        is_sleeping_fn=lambda: False, is_speaking_fn=lambda: False,
        stop_event=_TickStop(clock, ticks=3),
    )
