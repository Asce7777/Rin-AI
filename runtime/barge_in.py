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
import time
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
        coupling: Optional[float] = None,
        room: float = 0.0,
    ) -> None:
        self.ratio = ratio
        self.min_mic = min_mic
        self.hold_frames = max(1, hold_frames)
        self.calibrate_frames = max(4, calibrate_frames)
        self.hangover_frames = max(0, hangover_frames)
        self.room_ratio = room_ratio
        self.playback_min = playback_min
        self.calibrated = coupling is not None and np.isfinite(coupling) and coupling >= 0
        self.coupling = float(coupling) if self.calibrated else 0.0
        self.room = float(room) if np.isfinite(room) and 0 < room <= min_mic else 0.0
        self.run = 0
        self._coup: List[float] = []
        self._hang_left = 0
        self._last_thresh = min_mic
        self._initial_room = self.room
        self._room_shift_frames = 0

    def observe_room(self, mic_rms: float, vad_speech: bool, *, before_playback: bool = False) -> None:
        """Learn silence before playback, without teaching quiet speech as noise."""
        if vad_speech or not np.isfinite(mic_rms) or not 0 <= mic_rms <= self.min_mic:
            self._room_shift_frames = 0
            return
        if before_playback and self.calibrated and self._initial_room > 0:
            # A sustained increase in *non-speech* room noise can signal a gain
            # or routing change even when Windows keeps the same device ID.
            shifted = mic_rms >= max(self._initial_room * 3, self.min_mic * 0.5)
            self._room_shift_frames = self._room_shift_frames + 1 if shifted else 0
            if self._room_shift_frames >= 4:
                self.calibrated = False
                self.coupling = 0.0
                self._coup.clear()
                self.run = 0
                self.room = mic_rms
        # A digital-silence input is still a valid quiet-room observation.
        mic_rms = max(1.0, mic_rms)
        if self.room <= 0:
            self.room = mic_rms
        elif mic_rms < self.room:
            self.room = self.room * 0.5 + mic_rms * 0.5
        else:
            self.room = self.room * 0.95 + mic_rms * 0.05

    def _mic_floor(self, vad_speech: bool) -> float:
        # Quiet speech can sit below the fixed floor, especially with a headset.
        # Require both VAD and a measured quiet room; do not lower the threshold
        # for non-speech noise or the separate speaker-bleed comparison.
        if vad_speech and self.room > 0:
            return max(self.min_mic * 0.5, self.room * self.room_ratio)
        return self.min_mic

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
            thresh = max(self._mic_floor(vad_speech), expected * self.ratio, self.room * self.room_ratio)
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
        self.observe_room(mic_rms, vad_speech)
        if self.room <= 0:
            self.run = max(0, self.run - 1)
            self._last_thresh = self.min_mic
            return False
        thresh = max(self._mic_floor(vad_speech), self.room * self.room_ratio)
        self._last_thresh = thresh
        return self._accumulate(mic_rms, vad_speech, thresh)

    def _accumulate(self, mic_rms: float, vad_speech: bool, thresh: float) -> bool:
        # Loud fan/rotor noise is not evidence of speech. Energy alone used
        # to cancel the reply even when VAD explicitly rejected the sound.
        if vad_speech and mic_rms >= thresh:
            self.run += 1
        else:
            self.run = max(0, self.run - 1)
        return self.run >= self.hold_frames


def _audio_device_key() -> Optional[tuple]:
    """Resolve actual routed devices without opening a capture/playback stream."""
    from audio.devices import configured_input_device, configured_output_device
    try:
        # default.device may contain -1, which means the current OS default.
        # query_devices resolves that to the actual index for each direction.
        device = configured_input_device()
        input_info = sd.query_devices(kind="input") if device is None else sd.query_devices(device, kind="input")
        output_device = configured_output_device()
        output_info = sd.query_devices(kind="output") if output_device is None else sd.query_devices(output_device, kind="output")
        return tuple(
            (info["index"], info["hostapi"], info["name"])
            for info in (input_info, output_info)
        )
    except Exception:
        # Unknown routing is a reason to calibrate, never to trust old bleed.
        return None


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
    from audio.devices import configured_input_device
    from audio.microphone import create_microphone_processor
    from runtime.lifecycle import stop_event as runtime_stop_event
    mic_processor = create_microphone_processor(ux)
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
    device_key = _audio_device_key()
    # Consecutive replies use the same speakers and microphone. Reuse their
    # recent coupling rather than making every reply deaf during calibration.
    # Only calibration survives: each reply starts with a fresh hold counter.
    # Analog jack switching or OS rerouting behind one endpoint can retain the
    # same identity; those cannot be inferred reliably from speech loudness.
    calibration = ux.get("_barge_calibration", {}) if ux is not None else {}
    if (
        device_key is None
        or not isinstance(calibration, dict)
        or calibration.get("devices") != device_key
        or not 0 <= time.monotonic() - calibration.get("at", 0) <= 120
    ):
        calibration = {}
        if ux is not None:
            ux.pop("_barge_calibration", None)
    tracker = BargeTracker(
        ratio=BARGE_SPIKE_RATIO,
        min_mic=float(BARGE_RMS_THRESHOLD),
        hold_frames=BARGE_HOLD_FRAMES,
        calibrate_frames=max(4, int(round(BARGE_CALIBRATE_SEC / frame_s))),
        hangover_frames=max(0, int(round(BARGE_HANGOVER_SEC / frame_s))),
        coupling=calibration.get("coupling"),
        room=calibration.get("room", 0.0),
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
        return mic_processor.process(frame)

    def _is_speech(frame: np.ndarray) -> bool:
        try:
            return bool(vad.is_speech(frame.tobytes(), SAMPLE_RATE))
        except Exception:
            return False

    with sd.InputStream(
        device=configured_input_device(),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=FRAME_SAMPLES,
        latency="low",
    ) as stream:
        while not stop_event.is_set():
            shutdown = runtime_stop_event()
            if shutdown is not None and shutdown.is_set():
                return False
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
            rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
            vad_speech = _is_speech(frame)
            if playback_meter.active and play_rms >= 0.02:
                seen_playback = True
            if not seen_playback:
                if not playback_meter.active:
                    tracker.observe_room(rms, vad_speech, before_playback=True)
                    if not tracker.calibrated and ux is not None:
                        ux.pop("_barge_calibration", None)
                continue
            fired = tracker.push(rms, vad_speech, play_rms)
            if tracker.calibrated and ux is not None and device_key is not None:
                ux["_barge_calibration"] = {
                    "coupling": tracker.coupling, "room": tracker.room,
                    "at": time.monotonic(), "devices": device_key,
                }
            if not fired:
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
                if shutdown is not None and shutdown.is_set():
                    return False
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
