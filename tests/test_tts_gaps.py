import io
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from audio import azure_tts, playback
from audio.trim import sentence_pause_s, trim_silence

SR = 16000


def _padded_clip(lead_s=0.15, speech_s=0.5, tail_s=1.2) -> np.ndarray:
    """Shaped like an Azure clip: silence, speech, long trailing silence."""
    speech = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(SR * speech_s)) / SR)
    return np.concatenate([np.zeros(int(SR * lead_s)), speech, np.zeros(int(SR * tail_s))]).astype(np.float32)


def _write_wav(path, samples) -> str:
    sf.write(str(path), samples, SR, subtype="PCM_16")
    return str(path)


class FakeStream:
    """Stands in for sounddevice.OutputStream; records what would be played."""

    instances: list = []
    on_write = None

    def __init__(self, samplerate, channels, dtype, device=None):
        self.samplerate, self.channels = samplerate, channels
        self.device = device
        self.frames = 0
        self.events = []
        FakeStream.instances.append(self)

    def start(self):
        self.events.append("start")

    def write(self, data):
        self.frames += len(data)
        if FakeStream.on_write:
            FakeStream.on_write()

    def stop(self):
        self.events.append("stop")

    def abort(self):
        self.events.append("abort")

    def close(self):
        self.events.append("close")


def _fake_device(monkeypatch, on_write=None):
    FakeStream.instances = []
    FakeStream.on_write = on_write
    monkeypatch.setattr(playback.sd, "OutputStream", FakeStream)


def test_trim_leaves_only_the_sentence_pause():
    out = trim_silence(_padded_clip(), SR, pause_s=0.25)
    assert abs(len(out) / SR - (0.04 + 0.5 + 0.21)) < 0.02
    assert np.array_equal(trim_silence(out, SR, pause_s=0.25), out)

    stereo = np.stack([_padded_clip()] * 2, axis=1)
    assert len(trim_silence(stereo, SR, pause_s=0.25)) == len(out)

    silent = np.zeros(SR, dtype=np.float32)
    assert trim_silence(silent, SR, pause_s=0.25) is silent


def test_reply_plays_back_to_back_on_one_stream(monkeypatch, tmp_path):
    _fake_device(monkeypatch)
    q: queue.Queue = queue.Queue()
    paths = [_write_wav(tmp_path / f"s{i}.wav", _padded_clip()) for i in range(3)]
    for p in paths:
        q.put(p)
    q.put(playback.SENTINEL_DONE)

    playback.playback_worker(q, threading.Event(), cleanup=True)

    assert len(FakeStream.instances) == 1
    stream = FakeStream.instances[0]
    assert stream.events == ["start", "stop", "close"]  # drained, not cut off
    one = len(trim_silence(_padded_clip(), SR, pause_s=sentence_pause_s()))
    assert stream.frames == 3 * one
    assert not any((tmp_path / f"s{i}.wav").exists() for i in range(3))


def test_playback_routes_audio_to_configured_speaker(monkeypatch):
    import config
    monkeypatch.setattr(config, "AUDIO_OUTPUT_DEVICE", "Speakerphone, MME")
    _fake_device(monkeypatch)
    player = playback._ClipPlayer()
    try:
        player.play(np.zeros((320, 1), dtype=np.float32), SR, None)
        assert FakeStream.instances[0].device == "Speakerphone, MME"
    finally:
        player.finish()


def test_barge_in_cuts_playback_and_discards_the_rest(monkeypatch, tmp_path):
    cancel = threading.Event()
    _fake_device(monkeypatch, on_write=cancel.set)
    q: queue.Queue = queue.Queue()
    for i in range(3):
        q.put(_write_wav(tmp_path / f"s{i}.wav", _padded_clip()))
    q.put(playback.SENTINEL_DONE)

    playback.playback_worker(q, cancel, cleanup=True)

    stream = FakeStream.instances[0]
    assert "abort" in stream.events and "stop" not in stream.events
    assert stream.frames == int(SR * playback._WRITE_SLICE_S)
    assert not any((tmp_path / f"s{i}.wav").exists() for i in range(3))


def test_play_wav_does_not_pad_extra_wait(monkeypatch, tmp_path):
    _fake_device(monkeypatch)
    path = _write_wav(tmp_path / "one.wav", _padded_clip(speech_s=1.0))
    t0 = time.perf_counter()
    playback.play_wav(path)
    assert time.perf_counter() - t0 < 0.2  # used to sleep clip length + 0.5 s


def test_cancel_before_first_clip_cleans_popped_and_queued_files(monkeypatch, tmp_path):
    _fake_device(monkeypatch)
    cancel = threading.Event()
    cancel.set()
    q = queue.Queue()
    paths = [tmp_path / f"pre_cancel_{i}.wav" for i in range(3)]
    for path in paths:
        q.put(_write_wav(path, _padded_clip()))
    q.put(playback.SENTINEL_DONE)
    playback.playback_worker(q, cancel)
    assert not FakeStream.instances
    assert not any(path.exists() for path in paths)
    assert q.empty()


def test_cancel_sentinel_aborts_buffered_audio_without_external_event(monkeypatch, tmp_path):
    _fake_device(monkeypatch)
    q = queue.Queue()
    q.put(_write_wav(tmp_path / "spoken.wav", _padded_clip()))
    q.put(playback.SENTINEL_CANCEL)
    q.put(_write_wav(tmp_path / "discard.wav", _padded_clip()))
    playback.playback_worker(q, threading.Event())
    assert FakeStream.instances[0].events == ["start", "abort", "close"]
    assert not list(tmp_path.glob("*.wav"))


def test_each_new_reply_can_be_interrupted_at_a_later_sentence(monkeypatch, tmp_path):
    for target_sentence in range(3):
        cancel = threading.Event()
        written = []

        def on_write():
            written.append(1)
            if len(written) == target_sentence + 1:
                cancel.set()

        _fake_device(monkeypatch, on_write=on_write)
        # One slice per sentence makes the interruption position deterministic.
        monkeypatch.setattr(playback, "_load_clip", lambda _path: (np.ones((400, 1), dtype=np.float32), SR))
        q = queue.Queue()
        for sentence in range(3):
            path = tmp_path / f"reply{target_sentence}_{sentence}.wav"
            path.write_bytes(b"clip")
            q.put(str(path))
        q.put(playback.SENTINEL_DONE)
        playback.playback_worker(q, cancel)
        assert len(written) == target_sentence + 1
        assert FakeStream.instances[0].events == ["start", "abort", "close"]
        assert not list(tmp_path.glob("*.wav"))
        assert not playback.playback_meter.active


def test_meter_remains_active_while_final_output_buffer_drains(monkeypatch, tmp_path):
    _fake_device(monkeypatch)
    original_stop = FakeStream.stop

    def stop(self):
        assert playback.playback_meter.active
        original_stop(self)

    monkeypatch.setattr(FakeStream, "stop", stop)
    q = queue.Queue()
    q.put(_write_wav(tmp_path / "last.wav", _padded_clip()))
    q.put(playback.SENTINEL_DONE)
    playback.playback_worker(q, threading.Event())
    assert not playback.playback_meter.active


def test_synthesis_reuses_pooled_synthesizer_and_writes_trimmed_wav(tmp_path, monkeypatch):
    import azure.cognitiveservices.speech as speechsdk

    buf = io.BytesIO()
    sf.write(buf, _padded_clip(tail_s=1.0), SR, format="WAV", subtype="PCM_16")
    done = SimpleNamespace(reason=speechsdk.ResultReason.SynthesizingAudioCompleted, audio_data=buf.getvalue())
    from audio import ssml
    def unexpected_jitter(_params):
        raise AssertionError("Independent chunks must not randomize the voice")
    monkeypatch.setattr(ssml, "_apply_jitter", unexpected_jitter)

    class FakeSynth:
        def speak_ssml_async(self, ssml):
            return SimpleNamespace(get=lambda: done)

    cfg, synth = object(), FakeSynth()
    azure_tts._release_synthesizer(cfg, synth)

    path = azure_tts.synthesize_to_wav_file(cfg, "Hello there.", tmp_path, voice="v", tone="NEUTRAL")

    samples, rate = sf.read(path)
    expected_s = 0.5 + sentence_pause_s()  # speech + configured tail (lead is inside it)
    assert rate == SR and abs(len(samples) / SR - expected_s) < 0.03
    assert azure_tts._acquire_synthesizer(cfg) is synth  # kept warm for the next sentence
