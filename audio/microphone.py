"""Causal, bounded-memory microphone cleanup for 16 kHz mono PCM.

Uses a stateful rumble filter and overlap-add spectral noise reduction.
Only non-speech updates the noise estimate; a speech hangover protects
consonants. This is a lightweight noise suppressor, not echo cancellation.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


class MicrophoneProcessor:
    SAMPLE_RATE = 16000
    FFT_SIZE = 512
    HOP = 160
    LATENCY_SAMPLES = FFT_SIZE

    def __init__(self, profile: str = "standard", *, speech_detector: Optional[Callable] = None):
        if profile not in {"off", "standard", "outdoor"}:
            raise ValueError("Unknown microphone profile")
        self.profile = profile
        self._noise_power = None
        self._speech_hold = 0
        self._detector = speech_detector
        if profile != "off":
            from scipy.signal import butter
            if self._detector is None:
                import webrtcvad
                vad = webrtcvad.Vad(2)
                self._detector = lambda frame: vad.is_speech(frame.tobytes(), self.SAMPLE_RATE)
            self._sos = butter(2, 120 if profile == "outdoor" else 80,
                               btype="highpass", fs=self.SAMPLE_RATE, output="sos")
            self._zi = np.zeros((len(self._sos), 2))
        self._floor = 10 ** (-(12 if profile == "outdoor" else 6) / 20)
        self._window = np.sqrt(np.hanning(self.FFT_SIZE))
        self._pending = np.empty(0)
        self._ready = np.zeros(self.LATENCY_SAMPLES)
        self._overlap = np.zeros(self.FFT_SIZE)
        self._weights = np.zeros(self.FFT_SIZE)
        self._gain = np.ones(self.FFT_SIZE // 2 + 1)

    def _reduce_noise(self, frame: np.ndarray) -> np.ndarray:
        # WebRTC accepts 10/20/30 ms, so inspect 480 samples of this 512-point window.
        vad_frame = np.clip(frame[-480:], -32768, 32767).astype(np.int16)
        speech = bool(self._detector(vad_frame))
        self._speech_hold = 20 if speech else max(0, self._speech_hold - 1)
        spectrum = np.fft.rfft(frame * self._window)
        power = np.abs(spectrum) ** 2
        if not self._speech_hold:
            if self._noise_power is None:
                self._noise_power = power.copy()
            else:
                self._noise_power = 0.98 * self._noise_power + 0.02 * power
        if self._noise_power is not None:
            desired = np.sqrt(np.maximum(1 - self._noise_power / np.maximum(power, 1e-12), self._floor ** 2))
            # Smooth frequency and time to limit musical noise and block-edge clicks.
            desired = np.convolve(np.pad(desired, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
            self._gain = 0.65 * self._gain + 0.35 * desired
        return np.fft.irfft(spectrum * self._gain, n=self.FFT_SIZE) * self._window

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Return exactly as many int16 samples, with 32 ms fixed DSP latency."""
        pcm = np.asarray(samples, dtype=np.int16).reshape(-1)
        if self.profile == "off" or not pcm.size:
            return pcm.copy()
        from scipy.signal import sosfilt
        filtered, self._zi = sosfilt(self._sos, pcm.astype(np.float64), zi=self._zi)
        self._pending = np.concatenate((self._pending, filtered))
        ready = []
        while len(self._pending) >= self.FFT_SIZE:
            self._overlap += self._reduce_noise(self._pending[:self.FFT_SIZE])
            self._weights += self._window ** 2
            ready.append(self._overlap[:self.HOP] / np.maximum(self._weights[:self.HOP], 1e-8))
            self._overlap[:-self.HOP] = self._overlap[self.HOP:]
            self._weights[:-self.HOP] = self._weights[self.HOP:]
            self._overlap[-self.HOP:] = 0
            self._weights[-self.HOP:] = 0
            self._pending = self._pending[self.HOP:]
        if ready:
            self._ready = np.concatenate((self._ready, *ready))
        output = self._ready[:pcm.size]
        self._ready = self._ready[pcm.size:]
        return np.clip(np.rint(output), -32768, 32767).astype(np.int16)


def create_microphone_processor(ux: Optional[dict] = None) -> MicrophoneProcessor:
    """New stream state, retaining only a recent noise spectrum between turns."""
    import time
    from config import MIC_AUDIO_PROFILE
    processor = MicrophoneProcessor(MIC_AUDIO_PROFILE)
    if ux is not None:
        previous = ux.get("_mic_processor")
        if (isinstance(previous, MicrophoneProcessor) and previous.profile == processor.profile
                and 0 <= time.monotonic() - ux.get("_mic_processor_at", 0) < 120
                and previous._noise_power is not None):
            processor._noise_power = previous._noise_power.copy()
        ux["_mic_processor"] = processor
        ux["_mic_processor_at"] = time.monotonic()
    return processor
