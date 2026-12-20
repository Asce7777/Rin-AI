"""Speech effects must respect response boundaries and playback ordering."""
import queue
import threading
import time

import pytest

from audio import reactions
from runtime import speech_effects
from runtime.streaming_tts import StreamingSentenceCallback, StreamingTTSConfig


def force_filler(monkeypatch):
    monkeypatch.setattr(speech_effects.random, "random", lambda: 0.0)
    monkeypatch.setattr(speech_effects.random, "choice", lambda _pool: "hmm, ")


def spoken_chunks(chunks, *, config=None):
    audio = queue.Queue()
    callback = StreamingSentenceCallback(
        synthesize_fn=lambda text, _tone: text,
        audio_queue=audio,
        config=config or StreamingTTSConfig(),
    )
    try:
        for chunk in chunks:
            callback(chunk)
    finally:
        callback.finish()
    return list(audio.queue)


def test_optional_filler_only_precedes_the_response_not_continuation_chunks(monkeypatch):
    force_filler(monkeypatch)
    chunks = ["The funny part is that", "the scarecrow won an award.", "Because he was outstanding in his field."]
    assert spoken_chunks(chunks, config=StreamingTTSConfig(enable_speech_effects=True)) == [
        "hmm, " + chunks[0], chunks[1], chunks[2],
    ]


@pytest.mark.parametrize("opener", [
    "Hmm, the player is being stubborn.",
    "**Hmm,** the player is being stubborn.",
    "  Well, that explains the problem.",
    "—oh, go ahead. You were saying?",
    "...Hmm, that is an interesting question.",
    "Let me check the actual result.",
    "Um, this sounds like a challenge.",
])
def test_existing_opener_is_not_doubled_by_a_filler_or_reaction(monkeypatch, opener):
    force_filler(monkeypatch)
    reaction_requests = []
    monkeypatch.setattr(reactions, "get_reaction_sound", lambda _tone: reaction_requests.append(True) or "reaction.wav")
    continuation = "The rest should sound exactly like this."
    rendered = spoken_chunks([opener, continuation], config=StreamingTTSConfig(
        enable_speech_effects=True, enable_reactions=True, tone_name="PLAYFUL",
    ))
    assert rendered == [speech_effects.clean_for_speech(opener), continuation]
    assert reaction_requests == []


def test_reaction_replaces_optional_lexical_filler_and_only_precedes_first_chunk(monkeypatch):
    force_filler(monkeypatch)
    requests = []
    monkeypatch.setattr(reactions, "get_reaction_sound", lambda tone: requests.append(tone) or "reaction.wav")
    chunks = ["That browser tab collection is becoming a museum.", "The gift shop opens tomorrow."]
    assert spoken_chunks(chunks, config=StreamingTTSConfig(
        enable_speech_effects=True, enable_reactions=True, tone_name="PLAYFUL",
    )) == ["reaction.wav", *chunks]
    assert len(requests) == 1


def test_disabled_effects_keep_playful_model_words_without_injecting_audio(monkeypatch):
    force_filler(monkeypatch)
    monkeypatch.setattr(reactions, "get_reaction_sound", lambda _tone: pytest.fail("Reactions are disabled"))
    chunks = ["Your browser has more tabs than a guitar tutorial.", "Hmm, that one might have been too accurate."]
    assert spoken_chunks(chunks) == chunks


def test_emoji_only_chunk_does_not_consume_the_response_opening(monkeypatch):
    force_filler(monkeypatch)
    assert spoken_chunks(["😂", "The plot has officially thickened.", "and now we need a spoon."],
                         config=StreamingTTSConfig(enable_speech_effects=True)) == [
        "hmm, The plot has officially thickened.", "and now we need a spoon.",
    ]


@pytest.mark.parametrize("tone", ["SERIOUS", "SAD", "FRUSTRATED"])
def test_supportive_response_does_not_gain_a_filler(monkeypatch, tone):
    force_filler(monkeypatch)
    chunks = ["That sounds exhausting.", "We can take this one step at a time."]
    assert spoken_chunks(chunks, config=StreamingTTSConfig(enable_speech_effects=True, tone_name=tone)) == chunks


def test_out_of_order_synthesis_completion_keeps_original_playback_order():
    audio = queue.Queue()
    release_first = threading.Event()
    later_finished = threading.Event()
    texts = ["First spoken chunk.", "Second spoken chunk.", "Third spoken chunk."]

    def synthesize(text, _tone):
        if text == texts[0]:
            assert release_first.wait(timeout=2)
        else:
            later_finished.set()
        return text

    callback = StreamingSentenceCallback(synthesize_fn=synthesize, audio_queue=audio, config=StreamingTTSConfig())
    try:
        for text in texts:
            callback(text)
        assert later_finished.wait(timeout=2)
        assert audio.empty(), "A later sentence must not overtake the first one"
    finally:
        release_first.set()
        callback.finish()
    assert list(audio.queue) == texts


def test_cancelled_response_does_not_add_reaction_or_synthesize(monkeypatch):
    monkeypatch.setattr(reactions, "get_reaction_sound", lambda _tone: pytest.fail("Already cancelled"))
    audio = queue.Queue()
    callback = StreamingSentenceCallback(
        synthesize_fn=lambda *_args: pytest.fail("Already cancelled"), audio_queue=audio,
        config=StreamingTTSConfig(enable_reactions=True), cancel_flag=lambda: True,
    )
    callback("This response was already interrupted.")
    callback.finish()
    assert audio.empty() and callback.sentence_count == 0


def test_explicit_continuation_mode_preserves_text_even_with_forced_probability(monkeypatch):
    force_filler(monkeypatch)
    text = "and the rest of this sentence still belongs together."
    assert speech_effects.apply_speech_effects(text, allow_filler=False, tone_name="PLAYFUL") == text


def test_barge_in_does_not_wait_for_synthesis_and_cleans_its_late_file(tmp_path):
    audio = queue.Queue()
    cancel = threading.Event()
    started = threading.Event()
    release = threading.Event()
    cleaned = threading.Event()
    path = tmp_path / "cancelled.wav"

    def synthesize(*_args):
        started.set()
        assert release.wait(timeout=3)
        path.write_bytes(b"late audio")
        return str(path)

    callback = StreamingSentenceCallback(
        synthesize_fn=synthesize, audio_queue=audio, config=StreamingTTSConfig(),
        cancel_flag=cancel.is_set,
    )
    discard = callback._discard_wav

    def discard_and_signal(wav):
        discard(wav)
        cleaned.set()

    callback._discard_wav = discard_and_signal
    try:
        callback("This request is already in Azure.")
        assert started.wait(timeout=2)
        cancel.set()
        before = time.monotonic()
        callback.finish()
        assert time.monotonic() - before < 0.75
        assert not callback._synth_thread.is_alive()
        # A shared flag reset for a later response must never resurrect this one.
        cancel.clear()
        callback("This late sentence must also be discarded.")
        release.set()
        assert cleaned.wait(timeout=2)
        assert not path.exists()
        assert audio.empty()
        assert callback.sentence_count == 1
    finally:
        release.set()
        callback.cancel()
        callback.finish()


def test_cancel_cleans_completed_out_of_order_files_and_stops_prefetch(tmp_path):
    audio = queue.Queue()
    first_started = threading.Event()
    second_completed = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    submitted = []
    cleaned = []
    all_cleaned = threading.Event()

    def synthesize(text, _tone):
        with lock:
            submitted.append(text)
        if text == "Sentence 0.":
            first_started.set()
            assert release.wait(timeout=3)
        path = tmp_path / (text.replace(" ", "_") + "wav")
        path.write_bytes(b"synthetic audio")
        if text == "Sentence 1.":
            second_completed.set()
        return str(path)

    callback = StreamingSentenceCallback(synthesize_fn=synthesize, audio_queue=audio, config=StreamingTTSConfig())
    discard = callback._discard_wav

    def discard_and_signal(path):
        discard(path)
        with lock:
            cleaned.append(path)
            if len(cleaned) == len(submitted):
                all_cleaned.set()

    callback._discard_wav = discard_and_signal
    try:
        for number in range(33):
            callback(f"Sentence {number}.")
        assert first_started.wait(timeout=2)
        assert second_completed.wait(timeout=2)
        assert audio.empty()
        callback.cancel()
        callback.finish()
        assert len(submitted) <= callback.PREFETCH_WORKERS
        release.set()
        assert all_cleaned.wait(timeout=2)
        assert not list(tmp_path.glob("*.wav"))
        assert audio.empty()
    finally:
        release.set()
        callback.cancel()
        callback.finish()


def test_repeated_cancelled_responses_do_not_cancel_the_next_reply():
    for _ in range(4):
        audio = queue.Queue()
        callback = StreamingSentenceCallback(
            synthesize_fn=lambda text, _tone: text, audio_queue=audio, config=StreamingTTSConfig(),
        )
        callback.cancel()
        callback("Interrupted response.")
        callback.finish()
        assert audio.empty()
        assert spoken_chunks(["New reply, ready to listen again."]) == ["New reply, ready to listen again."]


def test_finish_is_idempotent_and_rejects_late_sentences():
    audio = queue.Queue()
    callback = StreamingSentenceCallback(
        synthesize_fn=lambda text, _tone: text, audio_queue=audio, config=StreamingTTSConfig(),
    )
    callback("A complete response.")
    callback.finish()
    callback.finish()
    callback("Stale callback invocation.")
    assert list(audio.queue) == ["A complete response."]
    assert callback.sentence_count == 1
