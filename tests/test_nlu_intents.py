import pytest

from nlu.parser import nlu_parse
from runtime.text_utils import reply_claims_tool_use


def _types(text: str) -> list[str]:
    return [a.type for a in nlu_parse(text, trace_id="t").actions]


@pytest.mark.parametrize("text", [
    "I'm gonna rage quit this game",
    "Where's the exit in this level?",
    "Should I quit Valorant?",
    "I didn't sleep well last night",
    "How much sleep do I need?",
    "Thanks Rin, what time is it in Tokyo?",
    "Thanks Rin. What time is it in Tokyo?",
])
def test_everyday_speech_does_not_exit_or_sleep(text):
    types = _types(text)
    assert "EXIT" not in types
    assert "SLEEP" not in types


@pytest.mark.parametrize("text", [
    "Okay, please quit.",
    "quit",
    "Rin, exit.",
    "Stop listening.",
    "Can you shut down now?",
])
def test_exit_commands(text):
    assert "EXIT" in _types(text)


@pytest.mark.parametrize("text", [
    "That's enough. Please go to sleep.",
    "Go to sleep.",
    "Rin, go to sleep. Goodnight!",
    "Thanks Rin",
    "sleep mode",
])
def test_sleep_commands(text):
    assert "SLEEP" in _types(text)


@pytest.mark.parametrize("text", [
    "Can we do a private match tonight?",
    "I don't remember the name of that movie",
    "The distance between us is huge",
])
def test_privacy_latch_ignores_ordinary_speech(text):
    actions = nlu_parse(text, trace_id="t").actions
    assert not any(a.type == "MEMORY_TURN" and a.payload.get("allow") is False for a in actions)


@pytest.mark.parametrize("text", [
    "Keep this private.",
    "Off the record, I hate my job.",
    "Don't remember this.",
    "Just between you and me, I'm nervous.",
])
def test_privacy_latch_phrases(text):
    actions = nlu_parse(text, trace_id="t").actions
    assert any(a.type == "MEMORY_TURN" and a.payload.get("allow") is False for a in actions)


@pytest.mark.parametrize("text", [
    "Don't forget that my mom has a birthday on Friday",
    "My mom's birthday is Friday, don't forget that.",
])
def test_dont_forget_means_remember(text):
    actions = nlu_parse(text, trace_id="t").actions
    assert not any(a.type == "MEMORY_DELETE_FUZZY" for a in actions)
    assert any(a.type == "MEMORY_TURN" and a.payload.get("allow") is True for a in actions)


def test_forget_that_still_deletes():
    assert "MEMORY_DELETE_FUZZY" in _types("Forget that I like pineapple pizza")


def test_today_memory_search_needs_a_question():
    assert "MEMORY_SEARCH" not in _types("Remember I have a dentist appointment today")
    assert "MEMORY_SEARCH" in _types("What do you remember from today?")


@pytest.mark.parametrize("reply", [
    "I'm always open to a good debate!",
    "Let me know if you want the web version.",
    "I'm a huge fan of that browser game.",
])
def test_tool_claim_detector_ignores_ordinary_replies(reply):
    assert not reply_claims_tool_use(reply)


@pytest.mark.parametrize("reply", [
    "Let me search that for you.",
    "Opening YouTube now.",
    "I opened Google for you.",
    "I'll look up the weather.",
])
def test_tool_claim_detector_catches_claims(reply):
    assert reply_claims_tool_use(reply)
