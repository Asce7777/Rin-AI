"""Barge-in should hear the user over speaker bleed, and not her own voice."""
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
