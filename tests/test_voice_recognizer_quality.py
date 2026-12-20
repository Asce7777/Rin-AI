"""Synthetic audio and fake encoders; no voice models or profiles are loaded."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from voice import recognizer as module


def _speech(seconds=2.0, rate=16000, amplitude=0.1):
    return (amplitude * np.sin(2 * np.pi * 220 * np.arange(int(seconds * rate)) / rate)).astype(np.float32)


@pytest.fixture
def fake_vad(monkeypatch):
    import webrtcvad
    monkeypatch.setattr(webrtcvad, "Vad", lambda mode: SimpleNamespace(is_speech=lambda data, rate: True))
    return webrtcvad


@pytest.fixture
def recognizer(monkeypatch, fake_vad):
    calls = []
    encoder = SimpleNamespace(embed_utterance=lambda wav: calls.append(wav.copy()) or np.array([3.0, 4.0], dtype=np.float32))
    monkeypatch.setattr(module, "_ensure_resemblyzer_loaded", lambda: None)
    monkeypatch.setattr(module, "VoiceEncoder", lambda **kwargs: encoder)
    monkeypatch.setattr(module, "preprocess_wav", lambda wav, source_sr: wav)
    recognizer = module.VoiceRecognizer(backend="resemblyzer", min_seconds=1.0)
    return recognizer, calls


@pytest.mark.parametrize("samples,error", [
    (np.zeros(32000, dtype=np.int16), "audio_too_quiet"),
    (np.full(32000, 1000, dtype=np.int16), "audio_too_quiet"),
    (np.tile(np.array([32767, -32768], dtype=np.int16), 16000), "audio_clipped"),
    (np.full(32000, np.nan, dtype=np.float32), "audio_invalid_values"),
    (np.ones((16000, 2), dtype=np.int16), "audio_not_mono"),
    (np.ones(1000, dtype=np.int16), "audio_too_short"),
])
def test_bad_audio_never_reaches_the_encoder(recognizer, samples, error):
    recognizer, calls = recognizer
    assert recognizer.embed(samples) is None
    assert recognizer.last_embedding_error() == error
    assert calls == []


def test_quiet_clean_audio_and_loud_audio_have_equal_gain_normalized_input(recognizer):
    recognizer, calls = recognizer
    quiet = recognizer.embed(_speech(amplitude=0.002))
    loud = recognizer.embed(_speech(amplitude=0.2))
    assert np.allclose(quiet, [0.6, 0.8])
    assert np.allclose(quiet, loud)
    assert np.allclose(calls[0], calls[1], atol=1e-6)
    assert recognizer.last_embedding_error() is None


def _amplitude_vad(fake_vad, monkeypatch):
    monkeypatch.setattr(fake_vad, "Vad", lambda mode: SimpleNamespace(
        is_speech=lambda data, rate: np.max(np.abs(np.frombuffer(data, dtype=np.int16))) > 100,
    ))


def test_silence_padding_does_not_change_encoder_speech_gain(recognizer, fake_vad, monkeypatch):
    recognizer, calls = recognizer
    _amplitude_vad(fake_vad, monkeypatch)
    speech = _speech()
    recognizer.embed(speech)
    unpadded_quality = recognizer.last_audio_quality()
    recognizer.embed(np.pad(speech, (16000, 16000)))
    padded_quality = recognizer.last_audio_quality()
    # Both preserve 100 ms of available boundary context, but the speech
    # itself must not become sqrt(2) louder just because silence was added.
    assert np.allclose(calls[0], calls[1][1600:-1600], atol=1e-6)
    assert padded_quality["gain"] == pytest.approx(unpadded_quality["gain"])
    assert padded_quality["voiced_seconds"] == unpadded_quality["voiced_seconds"] == 2.0
    assert padded_quality["duration_seconds"] == 4.0
    assert padded_quality["retained_seconds"] == 2.2


def test_quality_diagnostics_reset_and_do_not_expose_audio(recognizer, fake_vad, monkeypatch):
    recognizer, _ = recognizer
    _amplitude_vad(fake_vad, monkeypatch)
    recognizer.embed(_speech())
    quality = recognizer.last_audio_quality()
    assert all(isinstance(value, float) for value in quality.values())
    quality["voiced_seconds"] = -1.0
    assert recognizer.last_audio_quality()["voiced_seconds"] == 2.0
    recognizer.embed(_speech(seconds=0.2))
    assert recognizer.last_audio_quality() == {"duration_seconds": 0.2}
    assert recognizer.last_embedding_error() == "audio_too_short"


def test_quality_diagnostics_explain_padded_short_sound(recognizer, fake_vad, monkeypatch):
    recognizer, calls = recognizer
    _amplitude_vad(fake_vad, monkeypatch)
    recognizer.embed(np.pad(_speech(seconds=0.1), (0, 30400)))
    quality = recognizer.last_audio_quality()
    assert quality["duration_seconds"] == 2.0
    assert quality["voiced_seconds"] == 0.1
    assert quality["required_voiced_seconds"] == 0.5
    assert "retained_seconds" not in quality
    assert calls == []


def test_long_internal_silence_is_compacted_with_quiet_boundary_context(recognizer, fake_vad, monkeypatch):
    recognizer, calls = recognizer
    _amplitude_vad(fake_vad, monkeypatch)
    speech = _speech(seconds=1.0)
    quiet_boundary = _speech(seconds=0.12, amplitude=0.0005)
    samples = np.concatenate([speech, quiet_boundary, np.zeros(16000, np.float32), quiet_boundary, speech])
    original = samples.copy()
    assert recognizer.embed(samples) is not None
    quality = recognizer.last_audio_quality()
    assert quality["voiced_seconds"] == 2.0
    assert quality["speech_regions"] == 2.0
    assert quality["retained_seconds"] == 2.2
    assert quality["removed_silence_seconds"] == pytest.approx(1.04)
    expected = np.concatenate([speech, quiet_boundary[:1600], quiet_boundary[-1600:], speech])
    assert np.allclose(calls[0], expected * quality["gain"], atol=1e-6)
    assert np.array_equal(samples, original)


def test_short_internal_pause_is_preserved_and_samples_are_not_accumulated(recognizer, fake_vad, monkeypatch):
    recognizer, calls = recognizer
    _amplitude_vad(fake_vad, monkeypatch)
    samples = np.concatenate([_speech(seconds=1.0), np.zeros(1600, np.float32), _speech(seconds=1.0)])
    assert recognizer.embed(samples) is not None
    quality = recognizer.last_audio_quality()
    assert quality["speech_regions"] == 1.0
    assert quality["retained_seconds"] == 2.1
    assert np.allclose(calls[0], samples * quality["gain"], atol=1e-6)
    # A separate short sample remains short even after a successful turn.
    assert recognizer.embed(_speech(seconds=0.2)) is None
    assert recognizer.last_embedding_error() == "audio_too_short"
    assert len(calls) == 1


def test_padding_a_brief_sound_with_silence_is_not_enough_speech(recognizer, fake_vad, monkeypatch):
    recognizer, calls = recognizer
    fake_vad_cls = lambda mode: SimpleNamespace(is_speech=lambda data, rate: np.max(np.abs(np.frombuffer(data, dtype=np.int16))) > 100)
    monkeypatch.setattr(fake_vad, "Vad", fake_vad_cls)
    audio = np.concatenate([_speech(seconds=0.1), np.zeros(30400, dtype=np.float32)])
    assert recognizer.embed(audio) is None
    assert recognizer.last_embedding_error() == "insufficient_speech"
    assert calls == []


def test_vad_rejected_noise_never_reaches_encoder(recognizer, fake_vad, monkeypatch):
    recognizer, calls = recognizer
    monkeypatch.setattr(fake_vad, "Vad", lambda mode: SimpleNamespace(is_speech=lambda data, rate: False))
    noise = np.random.default_rng(42).normal(0, 0.1, 32000).astype(np.float32)
    assert recognizer.embed(noise) is None
    assert recognizer.last_embedding_error() == "insufficient_speech"
    assert calls == []


def test_encoder_never_receives_silence_from_backend_preprocessing(recognizer, monkeypatch):
    recognizer, calls = recognizer
    monkeypatch.setattr(module, "preprocess_wav", lambda *a, **k: np.array([], dtype=np.float32))
    assert recognizer.embed(_speech()) is None
    assert calls == []


def test_invalid_encoder_vector_is_not_returned(recognizer):
    recognizer, _ = recognizer
    recognizer._encoder.embed_utterance = lambda wav: np.array([np.nan, 1.0])
    assert recognizer.embed(_speech()) is None
    assert recognizer.last_embedding_error() == "embedding_invalid"


def test_shared_encoder_inference_is_serialized(recognizer):
    recognizer, _ = recognizer
    active = 0
    peak = 0
    guard = threading.Lock()

    def embed(wav):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.02)
        with guard:
            active -= 1
        return np.ones(192, dtype=np.float32)

    recognizer._encoder.embed_utterance = embed
    with ThreadPoolExecutor(max_workers=4) as workers:
        results = list(workers.map(recognizer.embed, [_speech()] * 4))
    assert peak == 1
    assert all(result is not None for result in results)


def test_ecapa_resamples_to_16k_and_uses_inference_mode(monkeypatch, fake_vad):
    inference_active = False
    received = []

    class Tensor:
        def __init__(self, data):
            self.data = data
        def unsqueeze(self, dim):
            return Tensor(np.expand_dims(self.data, dim))
        def squeeze(self):
            return Tensor(self.data.squeeze())
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self.data

    @contextmanager
    def inference_mode():
        nonlocal inference_active
        inference_active = True
        try:
            yield
        finally:
            inference_active = False

    def encode(tensor):
        assert inference_active
        received.append(tensor.data)
        return Tensor(np.array([[[3.0, 4.0]]], dtype=np.float32))

    monkeypatch.setattr(module, "_ensure_torch_loaded", lambda: None)
    monkeypatch.setattr(module, "_ensure_speechbrain_loaded", lambda: None)
    monkeypatch.setattr(module, "torch", SimpleNamespace(from_numpy=Tensor, inference_mode=inference_mode, cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setattr(module, "EncoderClassifier", SimpleNamespace(from_hparams=lambda **k: SimpleNamespace(encode_batch=encode)))
    recognizer = module.VoiceRecognizer(sample_rate=48000)
    result = recognizer.embed(_speech(rate=48000))
    assert np.allclose(result, [0.6, 0.8])
    assert received[0].shape == (1, 32000)
    assert inference_active is False
