import sys
from types import SimpleNamespace

import numpy as np
import pytest

import local_stt_faster_whisper as local_stt
from stt.filters import TranscriptFilter


def segment(text="hello there", *, start=0, end=1, logprob=-0.1, no_speech=0.01):
    return SimpleNamespace(text=text, start=start, end=end, avg_logprob=logprob,
                           no_speech_prob=no_speech)


class FakeModel:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio.copy(), kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return iter(outcome), None


def make_stt(model, **kwargs):
    stt = local_stt.FasterWhisperSTT(**kwargs)
    stt._model = model
    return stt


def audio(seconds=0.3, amplitude=500):
    return np.full(round(seconds * 16000), amplitude, dtype=np.int16)


def test_commit_consumes_audio_once_and_copies_callback_buffer():
    model = FakeModel([segment()])
    stt = make_stt(model)
    frame = audio()
    stt.append_frame_16k(frame)
    frame[:] = 0
    assert stt.commit_and_wait_final() == "hello there"
    assert stt.commit_and_wait_final() == ""
    assert len(model.calls) == 1
    assert np.all(model.calls[0][0] > 0)


def test_primary_inference_failure_uses_cpu_even_for_short_turn_and_times_fallback(monkeypatch):
    primary = FakeModel(RuntimeError("GPU unavailable"))
    fallback = FakeModel([segment("yes")])
    constructors = []

    def factory(*args, **kwargs):
        constructors.append(kwargs)
        return fallback

    monkeypatch.setattr(local_stt, "WhisperModel", factory)
    ticks = iter([10.0, 12.0])
    monkeypatch.setattr(local_stt.time, "perf_counter", lambda: next(ticks))
    stt = make_stt(primary, hotwords="Rin, Kubernetes", fallback_min_seconds=1.0)
    stt.append_frame_16k(audio(0.3))
    result = stt.commit_and_wait_final_rich(initial_prompt="Technical conversation")
    assert result.text == "yes"
    assert result.transcribe_time_s == stt.last_transcribe_s == 2.0
    assert constructors == [{"device": "cpu", "compute_type": "int8"}]
    assert fallback.calls[0][1]["hotwords"] == "Rin, Kubernetes"
    assert fallback.calls[0][1]["initial_prompt"] == "Technical conversation"


def test_failed_commit_does_not_retry_stale_audio_when_fallback_disabled():
    model = FakeModel(RuntimeError("decoder failed"))
    stt = make_stt(model, fallback_to_cpu=False)
    stt.append_frame_16k(audio())
    with pytest.raises(RuntimeError, match="decoder failed"):
        stt.commit_and_wait_final()
    assert stt.commit_and_wait_final() == ""
    assert len(model.calls) == 1


def test_empty_audible_short_answer_gets_one_targeted_same_model_retry():
    model = FakeModel([], [segment("yes", end=0.3, logprob=-1.5, no_speech=0.8)])
    stt = make_stt(model, fallback_to_cpu=False, vad_filter=True)
    stt.append_frame_16k(audio())
    result = stt.commit_and_wait_final_rich()
    assert result.text == "yes" and not result.was_filtered
    assert len(model.calls) == 2
    assert model.calls[0][1]["vad_filter"] is True
    assert model.calls[1][1]["no_speech_threshold"] is None
    assert model.calls[1][1]["vad_filter"] is False


def test_short_silence_does_not_trigger_recovery_decode():
    model = FakeModel([])
    stt = make_stt(model, fallback_to_cpu=False)
    stt.append_frame_16k(audio(amplitude=0))
    assert stt.commit_and_wait_final() == ""
    assert len(model.calls) == 1


def test_long_quiet_empty_turn_does_not_load_second_cpu_model(monkeypatch):
    model = FakeModel([])
    stt = make_stt(model, fallback_to_cpu=True)
    monkeypatch.setattr(local_stt, "WhisperModel", lambda *args, **kwargs: pytest.fail("silence loaded a CPU model"))
    stt.append_frame_16k(audio(3, amplitude=0))
    assert stt.commit_and_wait_final() == ""
    assert len(model.calls) == 1


def test_confidence_weights_spoken_segments_instead_of_worst_trailing_segment():
    model = FakeModel([
        segment("Explain the code", end=2, logprob=-0.1, no_speech=0.01),
        segment(".", start=2, end=2.02, logprob=-3, no_speech=0.99),
        segment(" ", start=2.02, end=10, logprob=-5, no_speech=1.0),
    ])
    stt = make_stt(model)
    stt.append_frame_16k(audio(3))
    result = stt.commit_and_wait_final_rich()
    assert result.text == "Explain the code."
    assert result.avg_logprob == pytest.approx((-0.1 * 2 - 3 * 0.02) / 2.02)
    assert result.no_speech_prob == pytest.approx((0.01 * 2 + 0.99 * 0.02) / 2.02)
    assert not result.was_filtered


def test_start_falls_back_once_without_replacing_the_configured_model(monkeypatch):
    model, calls = FakeModel(), []

    def factory(model_size, **kwargs):
        calls.append((model_size, kwargs))
        if kwargs["device"] == "cuda":
            raise RuntimeError("CUDA driver missing")
        return model

    monkeypatch.setattr(local_stt, "WhisperModel", factory)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    stt = local_stt.FasterWhisperSTT(model_size="small")
    stt.start()
    stt.start()
    assert stt._model is model and stt._active_device == "cpu"
    assert calls == [("small", {"device": "cuda", "compute_type": "float16"}),
                     ("small", {"device": "cpu", "compute_type": "int8"})]


@pytest.mark.parametrize("word", ["yes", "no", "okay!", "stop."])
def test_short_real_answers_pass_low_confidence_but_digital_silence_does_not(word):
    filter_ = TranscriptFilter()
    assert not filter_.check(word, audio_rms=10, audio_duration_s=0.2,
                             avg_logprob=-1.5, no_speech_prob=0.8).is_hallucination
    assert filter_.check(word, audio_rms=0, audio_duration_s=0.2).is_hallucination
