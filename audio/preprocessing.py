# audio/preprocessing.py
"""
Audio preprocessing pipeline for STT.

Provides resampling, mono conversion, noise gate, high-pass filtering,
and normalization — all operating on int16 numpy arrays.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Primitive operations (stateless, work on int16 PCM)
# ---------------------------------------------------------------------------

def to_mono(samples: np.ndarray, *, is_interleaved_stereo: bool = True) -> np.ndarray:
    """Convert stereo int16 to mono by averaging channels.

    Args:
        samples: Audio data (1-D interleaved ``[L0 R0 L1 R1 …]`` or 2-D ``(N, 2)``).
        is_interleaved_stereo: When *True* (default) **and** the array is 1-D
            with an even number of elements, treat it as interleaved stereo and
            de-interleave.  Set to *False* if the data is already mono to avoid
            accidentally halving the samples.
    """
    if samples.size == 0:
        return samples
    # Explicit 2-D array with a channel axis → always average.
    if samples.ndim == 2:
        return samples.mean(axis=1).astype(np.int16)
    # 1-D: only de-interleave if the caller says it is stereo.
    if is_interleaved_stereo and samples.ndim == 1 and samples.size % 2 == 0:
        try:
            stereo = samples.reshape(-1, 2)
            return stereo.mean(axis=1).astype(np.int16)
        except Exception:
            return samples
    return samples


def resample(samples: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    """Resample int16 audio. Uses librosa for quality, falls back to linear interpolation."""
    if in_rate == out_rate:
        return samples
    try:
        import librosa
        mono_f = samples.astype(np.float32) / 32768.0
        if mono_f.ndim == 2:
            mono_f = mono_f.mean(axis=1)
        resampled = librosa.resample(
            mono_f.astype(np.float64),
            orig_sr=in_rate,
            target_sr=out_rate,
            res_type="kaiser_best",
        )
        return (np.clip(resampled, -1.0, 1.0) * 32767.0).astype(np.int16)
    except Exception:
        if in_rate > out_rate:
            ratio = int(in_rate / out_rate)
            return samples[::ratio] if ratio > 1 else samples
        n_in = samples.size
        if n_in < 2:
            return samples
        n_out = int(round(n_in * out_rate / in_rate))
        indices = np.linspace(0, n_in - 1, n_out)
        return np.interp(indices, np.arange(n_in), samples.astype(np.float32)).astype(np.int16)


def compute_rms(samples: np.ndarray) -> float:
    """Compute RMS energy of int16 audio."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))


def noise_gate(
    samples: np.ndarray,
    *,
    threshold_rms: float = 30.0,
    attack_ms: float = 2.0,
    release_ms: float = 10.0,
    sample_rate: int = 16000,
) -> np.ndarray:
    """
    Simple noise gate: zero out regions where RMS is below threshold.
    Uses a frame-based approach with configurable attack/release.
    """
    if samples.size == 0:
        return samples

    frame_size = max(1, int(sample_rate * 0.01))  # 10ms frames
    attack_frames = max(1, int(attack_ms / 10.0))
    release_frames = max(1, int(release_ms / 10.0))

    result = samples.copy().astype(np.float32)
    n_frames = len(result) // frame_size
    gate_open = False
    close_countdown = 0

    for i in range(n_frames):
        start = i * frame_size
        end = start + frame_size
        frame = result[start:end]
        rms = float(np.sqrt(np.mean(frame ** 2)))

        if rms >= threshold_rms:
            gate_open = True
            close_countdown = release_frames
        elif gate_open:
            close_countdown -= 1
            if close_countdown <= 0:
                gate_open = False

        if not gate_open:
            result[start:end] *= 0.01  # Soft gate (not hard zero to avoid clicks)

    return result.astype(np.int16)


def high_pass_filter(
    samples: np.ndarray,
    *,
    cutoff_hz: float = 80.0,
    sample_rate: int = 16000,
) -> np.ndarray:
    """
    First-order high-pass filter to remove DC offset and low rumble.
    Uses scipy.signal.lfilter when available for vectorized performance,
    falling back to a NumPy cumulative-sum approach.
    """
    if samples.size == 0 or cutoff_hz <= 0:
        return samples

    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sample_rate
    alpha = rc / (rc + dt)

    # y[n] = alpha * (y[n-1] + x[n] - x[n-1])  ⟹  transfer function H(z) = alpha * (1 - z^-1) / (1 - alpha * z^-1)
    b = np.array([alpha, -alpha])
    a = np.array([1.0, -alpha])

    try:
        from scipy.signal import lfilter
        y = lfilter(b, a, samples.astype(np.float64))
    except ImportError:
        x = samples.astype(np.float64)
        diff = np.empty_like(x)
        diff[0] = x[0]
        diff[1:] = x[1:] - x[:-1]
        scaled = alpha * diff
        y = np.empty_like(x)
        y[0] = scaled[0]
        for i in range(1, len(x)):
            y[i] = scaled[i] + alpha * y[i - 1]

    return np.clip(y, -32768, 32767).astype(np.int16)


def normalize_audio(
    samples: np.ndarray,
    *,
    target_rms: float = 2000.0,
    max_gain: float = 8.0,
    min_gain: float = 0.2,
) -> np.ndarray:
    """Normalize audio to a target RMS level. Prevents clipping."""
    if samples.size == 0:
        return samples
    rms = compute_rms(samples)
    if rms < 1.0:
        return samples
    gain = target_rms / rms
    gain = max(min_gain, min(max_gain, gain))
    result = samples.astype(np.float32) * gain
    return np.clip(result, -32768, 32767).astype(np.int16)


# ---------------------------------------------------------------------------
# Composite pipeline
# ---------------------------------------------------------------------------

@dataclass
class AudioPreprocessor:
    """
    Configurable audio preprocessing pipeline for STT.

    Applies (in order):
      1. Mono conversion
      2. Resampling
      3. High-pass filter (remove DC offset / rumble)
      4. Noise gate
      5. Normalization
    """
    target_sample_rate: int = 16000
    enable_high_pass: bool = True
    high_pass_cutoff_hz: float = 80.0
    enable_noise_gate: bool = True
    noise_gate_threshold_rms: float = 30.0
    enable_normalize: bool = True
    normalize_target_rms: float = 2000.0
    normalize_max_gain: float = 8.0

    def process(
        self,
        samples: np.ndarray,
        *,
        input_sample_rate: int = 48000,
        is_stereo: bool = True,
    ) -> np.ndarray:
        """Run the full preprocessing pipeline. Returns int16 mono at target_sample_rate.

        Args:
            samples: Raw PCM int16 audio.
            input_sample_rate: Sample rate of *samples*.
            is_stereo: If True, treats 1-D input as interleaved stereo (L0 R0 L1 R1 …).
        """
        audio = to_mono(samples, is_interleaved_stereo=is_stereo)
        audio = resample(audio, input_sample_rate, self.target_sample_rate)

        if self.enable_high_pass:
            audio = high_pass_filter(
                audio,
                cutoff_hz=self.high_pass_cutoff_hz,
                sample_rate=self.target_sample_rate,
            )
        if self.enable_noise_gate:
            audio = noise_gate(
                audio,
                threshold_rms=self.noise_gate_threshold_rms,
                sample_rate=self.target_sample_rate,
            )
        if self.enable_normalize:
            audio = normalize_audio(
                audio,
                target_rms=self.normalize_target_rms,
                max_gain=self.normalize_max_gain,
            )
        return audio


def preprocess_for_stt(
    samples: np.ndarray,
    *,
    input_sample_rate: int = 48000,
    target_sample_rate: int = 16000,
    is_stereo: bool = True,
    enable_high_pass: bool = True,
    enable_noise_gate: bool = True,
    enable_normalize: bool = True,
) -> np.ndarray:
    """Convenience function: run the default preprocessing pipeline."""
    proc = AudioPreprocessor(
        target_sample_rate=target_sample_rate,
        enable_high_pass=enable_high_pass,
        enable_noise_gate=enable_noise_gate,
        enable_normalize=enable_normalize,
    )
    return proc.process(samples, input_sample_rate=input_sample_rate, is_stereo=is_stereo)
