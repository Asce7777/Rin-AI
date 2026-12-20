"""Trim the silence Azure pads around every synthesized clip.

Played back to back, that padding (~0.15 s before, 0.35-1.2 s after) was most
of the dead air between Rin's sentences.
"""
from __future__ import annotations

import numpy as np

# ~-50 dBFS frame RMS. Azure's padding measures below 0.002; speech is far louder.
SILENCE_RMS = 0.003
# Kept before the first loud frame so soft onsets (the "h" in "hmm") survive.
LEAD_KEEP_S = 0.04


def sentence_pause_s() -> float:
    from config import TTS_SENTENCE_PAUSE_MS
    return max(0.0, TTS_SENTENCE_PAUSE_MS / 1000.0)


def trim_silence(samples: np.ndarray, sample_rate: int, *, pause_s: float) -> np.ndarray:
    """Cut leading/trailing padding so consecutive clips are ``pause_s`` apart.

    Safe to run on an already-trimmed clip. Clips with no audible frame are
    returned as-is.
    """
    start, end = silence_bounds(samples, sample_rate, pause_s=pause_s)
    if start == 0 and end == len(samples):
        return samples
    return samples[start:end]


def silence_bounds(samples: np.ndarray, sample_rate: int, *, pause_s: float) -> tuple[int, int]:
    """The exact trim offsets, also used to align Azure visemes with playback."""
    frame = max(1, sample_rate // 100)
    n = len(samples) // frame
    if n == 0:
        return 0, len(samples)
    mono = samples if samples.ndim == 1 else samples.mean(axis=1)
    rms = np.sqrt(np.mean(np.square(mono[: n * frame].reshape(n, frame)), axis=1))
    loud = np.flatnonzero(rms > SILENCE_RMS)
    if loud.size == 0:
        return 0, len(samples)
    tail_keep_s = max(0.0, pause_s - LEAD_KEEP_S)
    start = max(0, int(loud[0]) * frame - int(sample_rate * LEAD_KEEP_S))
    end = min(len(samples), (int(loud[-1]) + 1) * frame + int(sample_rate * tail_keep_s))
    return start, end
