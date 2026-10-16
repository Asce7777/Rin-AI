"""Barge-in: stop Rin when the user talks over her, and keep what they said.

The mic hears the speakers, so a raw loudness threshold either never arms or
cuts her off with her own voice. This compares the mic to the playback
signal (see audio.playback.playback_meter) and only fires when the mic stays
well above that bleed.

After a hit, the same input stream keeps recording until the user pauses, and
the frames are stashed on ``ux["barge_utterance"]`` for the next listen.
"""
from __future__ import annotations

import threading
from typing import Callable, List, Optional

import numpy as np

try:
    import sounddevice as sd
except ImportError:  # tests can still construct BargeTracker without audio
    sd = None  # type: ignore

try:
    import webrtcvad
except ImportError:
    webrtcvad = None  # type: ignore


class BargeTracker:
    """Pure frame-by-frame decision. ``push`` returns True on the firing frame.

    ``playback_rms`` is the reference signal in the same units the meter
    reports (float-sample RMS). ``mic_rms`` is int16 RMS. Coupling between
    them is learned from the first stretch of playback.
    """

    def __init__(
        self,
        *,
        ratio: float = 1.75,
        min_mic: float = 160.0,
        hold_frames: int = 12,
        calibrate_frames: int = 16,
        hangover_frames: int = 14,
        room_ratio: float = 2.2,
        playback_min: float = 0.02,
    ) -> None:
        self.ratio = ratio
        self.min_mic = min_mic
        self.hold_frames = max(1, hold_frames)
        self.calibrate_frames = max(4, calibrate_frames)
        self.hangover_frames = max(0, hangover_frames)
        self.room_ratio = room_ratio
        self.playback_min = playback_min
        self.coupling = 0.0
        self.calibrated = False
        self.room = 0.0
        self.run = 0
        self._coup: List[float] = []
        self._hang_left = 0
        self._last_thresh = min_mic

    def push(self, mic_rms: float, vad_speech: bool, playback_rms: float) -> bool:
        playing = playback_rms >= self.playback_min
        if playing:
            self._hang_left = self.hangover_frames
            if not self.calibrated:
                if playback_rms > 0:
                    self._coup.append(mic_rms / playback_rms)
                if len(self._coup) >= self.calibrate_frames:
                    self.coupling = float(np.percentile(self._coup, 75))
                    self.calibrated = True
                self.run = 0
                return False
            expected = playback_rms * self.coupling
            # Frames that look like bleed update the estimate. A real
            # interruption sits above this and is not folded back in.
            if expected > 0 and mic_rms < expected * 1.25:
                self.coupling = self.coupling * 0.96 + (mic_rms / playback_rms) * 0.04
                expected = playback_rms * self.coupling
            thresh = max(self.min_mic, expected * self.ratio, self.room * self.room_ratio)
            self._last_thresh = thresh
            return self._accumulate(mic_rms, vad_speech, thresh)

        # Playback just stopped. The speakers are still ringing; don't treat
        # that tail as the user.
        if self._hang_left > 0:
            self._hang_left -= 1
            self.run = max(0, self.run - 1)
            return False

        # Track the quiet floor only, and only from frames that are actually
        # quiet. A loud speaker tail must not become the floor, and it must
        # not count as the user either — if we've never heard the room, stay
        # disarmed until a quiet frame shows up.
        if mic_rms <= self.min_mic:
            if self.room <= 0:
                self.room = mic_rms
            elif mic_rms < self.room:
                self.room = self.room * 0.5 + mic_rms * 0.5
            else:
                self.room = self.room * 0.95 + mic_rms * 0.05
        if self.room <= 0:
            self.run = max(0, self.run - 1)
            self._last_thresh = self.min_mic
            return False
        thresh = max(self.min_mic, self.room * self.room_ratio)
        self._last_thresh = thresh
        return self._accumulate(mic_rms, vad_speech, thresh)

    def _accumulate(self, mic_rms: float, vad_speech: bool, thresh: float) -> bool:
        speechish = vad_speech or mic_rms >= thresh * 1.4
        if speechish and mic_rms >= thresh:
            self.run += 1
        else:
            self.run = max(0, self.run - 1)
        return self.run >= self.hold_frames


def monitor_barge_in(
    stop_event: threading.Event,
    on_barge_in: Callable[[], None],
    *,
    state_label: str = "",
    ux: Optional[dict] = None,
) -> bool:
    """Block until ``stop_event`` or the user barges in.

    On a hit, calls ``on_barge_in`` (stop TTS), then keeps the mic open until
    the user pauses and stores that audio on ``ux["barge_utterance"]``.
    Returns True if they barged in.
    """
    if sd is None or webrtcvad is None:
        return False

    from audio.playback import playback_meter
    from config import (
        BARGE_CALIBRATE_SEC,
        BARGE_HANGOVER_SEC,
        BARGE_HOLD_FRAMES,
        BARGE_RMS_THRESHOLD,
        BARGE_SPIKE_RATIO,
        FRAME_MS,
        FRAME_SAMPLES,
        SAMPLE_RATE,
    )

    frame_s = FRAME_MS / 1000.0
    tracker = BargeTracker(
        ratio=BARGE_SPIKE_RATIO,
        min_mic=float(BARGE_RMS_THRESHOLD),
        hold_frames=BARGE_HOLD_FRAMES,
        calibrate_frames=max(4, int(round(BARGE_CALIBRATE_SEC / frame_s))),
        hangover_frames=max(0, int(round(BARGE_HANGOVER_SEC / frame_s))),
    )
    vad = webrtcvad.Vad(2)
    # Keep a little audio from before the hit so the first word isn't clipped.
    preroll_n = max(8, int(round(0.9 / frame_s)))
    preroll: List[np.ndarray] = []
    eot_frames = max(10, int(round(0.5 / frame_s)))
    max_utter_frames = int(round(12.0 / frame_s))
    seen_playback = False

    def _read(stream) -> Optional[np.ndarray]:
        frames, _overflowed = stream.read(FRAME_SAMPLES)
        frame = np.ascontiguousarray(frames[:, 0])
        if frame.shape[0] != FRAME_SAMPLES:
            return None
        return frame

    def _is_speech(frame: np.ndarray) -> bool:
        try:
            return bool(vad.is_speech(frame.tobytes(), SAMPLE_RATE))
        except Exception:
            return False

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=FRAME_SAMPLES,
        latency="low",
    ) as stream:
        while not stop_event.is_set():
            frame = _read(stream)
            if frame is None:
                continue
            preroll.append(frame.copy())
            if len(preroll) > preroll_n:
                del preroll[0]
            # No reference yet (still thinking, or Azure hasn't started).
            # Deciding now would treat her own voice, once it starts, as
            # the user. Arm once we've actually heard playback.
            play_rms = playback_meter.recent()
            if playback_meter.active and play_rms >= 0.02:
                seen_playback = True
            if not seen_playback:
                continue
            rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
            if not tracker.push(rms, _is_speech(frame), play_rms):
                continue

            label = f" ({state_label})" if state_label else ""
            print(
                f"\n⚡ BARGE-IN{label} mic={rms:.0f} thresh={tracker._last_thresh:.0f}"
            )
            try:
                on_barge_in()
            except Exception as e:
                print(f"[BARGE] on_barge_in failed: {e}")

            utter = list(preroll)
            silence_run = 0
            while len(utter) < max_utter_frames:
                frame = _read(stream)
                if frame is None:
                    continue
                utter.append(frame.copy())
                if _is_speech(frame):
                    silence_run = 0
                else:
                    silence_run += 1
                if silence_run >= eot_frames and len(utter) > preroll_n:
                    break

            if ux is not None:
                ux["interrupted"] = True
                ux["barge_utterance"] = utter
            return True
    return False
