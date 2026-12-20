import pytest

from audio.reactions import REACTION_DIR, is_reaction_clip
from brains.stream_split import SentenceStreamer, pop_sentences
from runtime.speech_effects import clean_for_speech
from runtime.text_turn._stream_gate import ToolActionStreamGate


def _stream(text: str, first_min_chars: int = 0, min_chars: int = 0) -> list[str]:
    out: list[str] = []
    splitter = SentenceStreamer(out.append, first_min_chars, min_chars)
    for ch in text:  # worst case: one character per token
        splitter.feed(ch)
    splitter.flush()
    return out


@pytest.mark.parametrize("text", [
    "It costs 3.50 today.",
    "Python 3.12 is out.",
    "Open youtube.com for me.",
    "Ask Dr. Smith about it.",
    "J. K. Rowling wrote it.",
])
def test_streaming_keeps_numbers_urls_and_abbreviations_whole(text):
    assert _stream(text) == [text]


@pytest.mark.parametrize("text,expected", [
    ('She said, “Try it.” Then it worked!', ['She said, “Try it.”', 'Then it worked!']),
    ("Ask J. K. Smith in the U.S. office. Next question?", ["Ask J. K. Smith in the U.S. office.", "Next question?"]),
    ("Ask dr. Smith. Next question?", ["Ask dr. Smith.", "Next question?"]),
    ("100. Read this first. Then continue.", ["100. Read this first.", "Then continue."]),
    ("First step\nSecond step", ["First step", "Second step"]),
    ("Thinking… Okay!", ["Thinking…", "Okay!"]),
    ("Price: 3.50. Python 3.12. End", ["Price: 3.50.", "Python 3.12.", "End"]),
])
def test_live_and_fallback_speech_share_boundaries_without_changing_words(text, expected):
    from runtime.streaming_tts import split_into_sentences
    assert _stream(text) == expected
    assert split_into_sentences(text) == expected


def test_streaming_splits_real_sentences_and_newlines():
    assert _stream("Hey there! How are you?\nACTION:TOOL name=x args={}") == [
        "Hey there!",
        "How are you?",
        "ACTION:TOOL name=x args={}",
    ]


def test_list_marker_is_not_its_own_sentence():
    sentences, rest = pop_sentences("1. Preheat the oven. ")
    assert sentences == ["1. Preheat the oven."]
    assert rest == ""


def test_short_first_sentence_is_merged():
    assert _stream("Yes. That works fine.", first_min_chars=10) == ["Yes. That works fine."]


def test_short_followup_sentences_are_merged_into_one_clip():
    # Same shape as the live joke / math replies: two short lines that used
    # to each cost an Azure trip and a pause between them.
    joke = "What do you call a fake noodle?\nAn impasta!"
    assert _stream(joke, first_min_chars=40) == [
        "What do you call a fake noodle? An impasta!",
    ]
    math = "Let me calculate that for you... It's 28!"
    assert _stream(math, first_min_chars=40) == [math]


def test_streaming_sentences_uses_config_hold_limits():
    from brains.stream_split import sentence_hold_limits, streaming_sentences
    first, later = sentence_hold_limits()
    assert first >= 40 and later >= 72
    chunks: list[str] = []
    s = streaming_sentences(chunks.append)
    s.feed("What do you call a fake noodle? ")
    s.feed("An impasta!\n")
    s.flush()
    assert chunks == ["What do you call a fake noodle? An impasta!"]


def test_later_short_sentences_merge_without_delaying_a_long_opener():
    long = "So the long version is that this file is the one that actually loads the model."
    assert _stream(f"{long} Hope that helps. Anytime.", min_chars=72) == [
        long,
        "Hope that helps. Anytime.",
    ]


def test_gate_drops_a_trailing_stock_closer():
    spoken: list[str] = []
    gate = ToolActionStreamGate(spoken.append)
    gate("You're looking at the Rin project.")
    gate("What's on your mind?")
    assert spoken == ["You're looking at the Rin project."]


def test_gate_holds_back_text_after_tool_call():
    spoken: list[str] = []
    gate = ToolActionStreamGate(spoken.append)
    gate("Sure, one sec.")
    gate('ACTION:TOOL name=set_reminder args={"text": "pizza", "in_minutes": 20}')
    gate("Done, reminder set!")
    gate.followup("Reminder set for 20 minutes.")
    assert spoken == ["Sure, one sec.", "Reminder set for 20 minutes."]


def test_gate_remainder_skips_already_spoken_text():
    gate = ToolActionStreamGate(lambda _s: None)
    gate("Sure, one sec.")
    gate("ACTION:TOOL name=open_url args={}")
    assert gate.held_back
    assert gate.remainder_of("Sure, one sec.\nI couldn't open that.") == "I couldn't open that."


@pytest.mark.parametrize("raw, expected", [
    ("The main heart actually *stops beating* when they swim.",
     "The main heart actually stops beating when they swim."),
    ("### 1. **Discord Window**", "Discord Window"),
    ("Use `pip install` and see [the docs](https://x.y).", "Use pip install and see the docs."),
    ("Keep 5*3 and rin_workspace as-is.", "Keep 5*3 and rin_workspace as-is."),
    ("First, $17^5$ equals **1,419,857**.", "First, 17 to the power of 5 equals 1,419,857."),
    ("It costs $5 and the other is $10.", "It costs $5 and the other is $10."),
])
def test_clean_for_speech(raw, expected):
    assert clean_for_speech(raw) == expected


def test_reaction_clips_are_recognized(tmp_path):
    assert is_reaction_clip(str(REACTION_DIR / "curious_huh.wav"))
    assert not is_reaction_clip(str(tmp_path / "tts_123.wav"))


@pytest.mark.parametrize("mode,expected_count", [("sentence", 3), ("grouped", 2), ("full", 1)])
def test_tts_chunk_modes_preserve_all_text(monkeypatch, mode, expected_count):
    import config
    from brains.stream_split import streaming_sentences
    monkeypatch.setattr(config, "TTS_CHUNK_MODE", mode)
    monkeypatch.setattr(config, "TTS_FIRST_SENTENCE_MIN_CHARS", 20)
    monkeypatch.setattr(config, "TTS_SENTENCE_MIN_CHARS", 60)
    text = "This is the first complete sentence. Here is another sentence. This is the final sentence."
    chunks = []
    splitter = streaming_sentences(chunks.append, first_min_chars=0 if mode == "full" else None)
    for token in text.split(" "):
        splitter.feed(token + " ")
    if mode == "full":
        assert chunks == []
    splitter.flush()
    assert len(chunks) == expected_count
    assert " ".join(chunks) == text
