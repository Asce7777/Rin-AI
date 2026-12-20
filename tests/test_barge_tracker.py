"""Barge-in should hear the user over speaker bleed, and not her own voice."""
import pytest

from runtime.barge_in import BargeTracker


def _run(tracker: BargeTracker, frames) -> bool:
    fired = False
    for mic, vad, play in frames:
        fired = tracker.push(mic, vad, play) or fired
    return fired


def test_steady_speaker_bleed_does_not_barge():
    tracker = BargeTracker(calibrate_frames=10, hold_frames=8, hangover_frames=4)
    bleed = [(400.0, True, 0.2)] * 40
    assert _run(tracker, bleed) is False
    assert tracker.calibrated


def test_user_talking_over_her_does_barge():
    tracker = BargeTracker(calibrate_frames=10, hold_frames=8, hangover_frames=4)
    bleed = [(400.0, True, 0.2)] * 12
    user = [(1400.0, True, 0.2)] * 8
    assert _run(tracker, bleed) is False
    assert _run(tracker, user) is True


def test_a_short_spike_does_not_barge():
    tracker = BargeTracker(calibrate_frames=10, hold_frames=8, hangover_frames=4)
    assert _run(tracker, [(400.0, True, 0.2)] * 12) is False
    assert _run(tracker, [(1400.0, True, 0.2)] * 3) is False
    assert tracker.run < 8


def test_loud_non_speech_noise_cannot_barge_even_above_the_energy_threshold():
    tracker = BargeTracker(coupling=100.0, room=20.0, hold_frames=4)
    assert not _run(tracker, [(2000.0, False, 0.2)] * 100)
    assert _run(tracker, [(2000.0, True, 0.2)] * 4)


def test_playback_onset_during_calibration_does_not_barge():
    tracker = BargeTracker(calibrate_frames=16, hold_frames=8)
    quiet = [(40.0, False, 0.0)] * 5
    onset = [(500.0, True, 0.25)] * 16
    assert _run(tracker, quiet + onset) is False


def test_speaker_tail_after_playback_does_not_barge():
    tracker = BargeTracker(calibrate_frames=8, hold_frames=6, hangover_frames=10)
    assert _run(tracker, [(400.0, True, 0.2)] * 10) is False
    # Mic still loud, but the reference just went away (speaker tail).
    assert _run(tracker, [(400.0, True, 0.0)] * 10) is False


def test_user_in_a_quiet_room_with_no_playback_can_barge():
    tracker = BargeTracker(hold_frames=6, room_ratio=2.2, min_mic=160)
    assert _run(tracker, [(50.0, False, 0.0)] * 8) is False
    assert _run(tracker, [(500.0, True, 0.0)] * 6) is True


def test_quiet_voice_uses_measured_room_floor_without_learning_speech_as_noise():
    tracker = BargeTracker(hold_frames=6)
    assert not _run(tracker, [(20.0, False, 0.0)] * 8)
    assert _run(tracker, [(110.0, True, 0.0)] * 6)
    assert tracker.room == 20.0


def test_lower_quiet_voice_floor_requires_vad_and_a_measured_quiet_room():
    quiet = BargeTracker(hold_frames=6)
    quiet.observe_room(20.0, False)
    assert not _run(quiet, [(110.0, False, 0.0)] * 30)
    assert not _run(BargeTracker(hold_frames=6), [(110.0, True, 0.0)] * 30)
    noisy = BargeTracker(hold_frames=6)
    noisy.observe_room(100.0, False)
    assert not _run(noisy, [(150.0, True, 0.0)] * 30)


def test_quiet_voice_threshold_does_not_lower_speaker_echo_protection():
    tracker = BargeTracker(coupling=2000.0, room=20.0, hold_frames=6)
    assert not _run(tracker, [(400.0, True, 0.2)] * 30)
    assert not _run(tracker, [(500.0, True, 0.2)] * 30)
    assert _run(tracker, [(1000.0, True, 0.2)] * 6)


def test_reused_coupling_arms_each_reply_without_reusing_previous_hit_count():
    coupling = None
    for _ in range(4):
        tracker = BargeTracker(coupling=coupling, room=20.0, hold_frames=6, calibrate_frames=8)
        if coupling is None:
            assert not _run(tracker, [(30.0, False, 0.2)] * 8)
        assert not _run(tracker, [(110.0, True, 0.2)] * 5)
        assert tracker.push(110.0, True, 0.2)
        coupling = tracker.coupling


def test_monitor_keeps_quiet_voice_and_rearms_across_consecutive_replies(monkeypatch):
    """No hardware: exercise actual monitor/VAD/capture/cache handoff three times."""
    import threading
    from types import SimpleNamespace
    import numpy as np
    import config
    from audio import playback
    from runtime import barge_in

    monkeypatch.setattr(config, "BARGE_HOLD_FRAMES", 4)
    monkeypatch.setattr(config, "BARGE_CALIBRATE_SEC", 4 * config.FRAME_MS / 1000)
    meter = SimpleNamespace(active=False, value=0.0)
    meter.recent = lambda: meter.value
    monkeypatch.setattr(playback, "playback_meter", meter)
    monkeypatch.setattr(barge_in, "webrtcvad", SimpleNamespace(Vad=lambda _mode: SimpleNamespace(
        is_speech=lambda raw, _rate: np.frombuffer(raw, dtype=np.int16)[0] >= 80,
    )))
    ux = {}
    hits = []
    for reply in range(3):
        stop = threading.Event()
        frames = [(20, 0.0, False)] * 8
        if reply == 0:
            frames += [(30, 0.2, True)] * 4
        frames += [(110, 0.2, True)] * 8 + [(20, 0.0, False)] * 30

        class Stream:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def read(self, count):
                assert frames, "Monitor failed to detect the quiet interruption"
                amplitude, meter.value, meter.active = frames.pop(0)
                return np.full((count, 1), amplitude, dtype=np.int16), False

        monkeypatch.setattr(barge_in, "sd", SimpleNamespace(
            InputStream=lambda **_kwargs: Stream(),
            query_devices=lambda *, kind: {"index": 1 if kind == "input" else 2, "hostapi": 0, "name": kind},
        ))

        def on_barge():
            hits.append(reply)
            stop.set()

        assert barge_in.monitor_barge_in(stop, on_barge, ux=ux)
        # Capture continues after playback is stopped, retaining the user's words.
        assert sum(frame[0] == 110 for frame in ux["barge_utterance"]) == 8
        assert ux["interrupted"] is True
        assert ux["_barge_calibration"]["room"] == 20
    assert hits == [0, 1, 2]


@pytest.mark.parametrize("change", ["input", "output", "same_index_new_name", "unavailable", "expired"])
def test_monitor_recalibrates_changed_or_unknown_audio_devices(monkeypatch, change):
    import threading
    import time
    from types import SimpleNamespace
    import numpy as np
    import config
    from audio import playback
    from runtime import barge_in

    monkeypatch.setattr(config, "BARGE_HOLD_FRAMES", 4)
    monkeypatch.setattr(config, "BARGE_CALIBRATE_SEC", 4 * config.FRAME_MS / 1000)
    devices = {
        "input": {"index": 1, "hostapi": 0, "name": "Microphone"},
        "output": {"index": 2, "hostapi": 0, "name": "Headphones"},
    }
    old_key = tuple((info["index"], info["hostapi"], info["name"]) for info in devices.values())
    if change in ("input", "output"):
        devices[change]["index"] = 3
    elif change == "same_index_new_name":
        devices["output"]["name"] = "Speakers"

    def query_devices(*, kind):
        if change == "unavailable":
            raise RuntimeError("Endpoint temporarily unavailable")
        return devices[kind]

    ux = {"_barge_calibration": {
        "coupling": 150.0, "room": 20.0, "devices": old_key,
        "at": time.monotonic() - (121 if change == "expired" else 0),
    }}
    meter = SimpleNamespace(active=False, value=0.0)
    meter.recent = lambda: meter.value
    monkeypatch.setattr(playback, "playback_meter", meter)
    monkeypatch.setattr(barge_in, "webrtcvad", SimpleNamespace(Vad=lambda _mode: SimpleNamespace(
        is_speech=lambda raw, _rate: np.frombuffer(raw, dtype=np.int16)[0] >= 80,
    )))
    # Speaker bleed is far above the old headphone calibration. It must be
    # relearned, not mistaken for an interruption at the start of the reply.
    frames = [(20, 0.0, False)] * 8 + [(400, 0.2, True)] * 20
    frames += [(1400, 0.2, True)] * 8 + [(20, 0.0, False)] * 30
    seen = []

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def read(self, count):
            assert frames
            amplitude, meter.value, meter.active = frames.pop(0)
            seen.append(amplitude)
            return np.full((count, 1), amplitude, dtype=np.int16), False

    monkeypatch.setattr(barge_in, "sd", SimpleNamespace(InputStream=lambda **_kwargs: Stream(), query_devices=query_devices))
    stop = threading.Event()
    hits = []

    def on_barge():
        hits.append(seen[-1])
        stop.set()

    assert barge_in.monitor_barge_in(stop, on_barge, ux=ux)
    assert hits == [1400], "New speaker bleed must not trigger the user's interruption"
    if change == "unavailable":
        assert "_barge_calibration" not in ux
    else:
        assert ux["_barge_calibration"]["coupling"] == pytest.approx(2000)
        assert ux["_barge_calibration"]["devices"] == tuple(
            (info["index"], info["hostapi"], info["name"]) for info in devices.values()
        )


def test_preplayback_noise_floor_shift_recalibrates_without_learning_user_speech_as_echo():
    tracker = BargeTracker(coupling=150.0, room=20.0, calibrate_frames=4)
    # A user speaking softly before playback must not reset calibration.
    for _ in range(8):
        tracker.observe_room(100, True, before_playback=True)
    assert tracker.calibrated and tracker.room == 20
    # Sustained changed non-speech floor before playback signals new acoustics.
    for _ in range(4):
        tracker.observe_room(100, False, before_playback=True)
    assert not tracker.calibrated
    assert tracker.room == 100
    assert not _run(tracker, [(400.0, True, 0.2)] * 16)
    assert tracker.calibrated and tracker.coupling == pytest.approx(2000)


def test_louder_user_after_playback_starts_never_becomes_new_echo_calibration():
    tracker = BargeTracker(coupling=150.0, room=20.0, hold_frames=4)
    assert _run(tracker, [(1400.0, True, 0.2)] * 4)
    assert tracker.coupling == 150
