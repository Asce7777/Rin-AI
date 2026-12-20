"""Microphone level diagnostics; retains scalar statistics, never recordings."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class LevelStatistics:
    levels: list[float] = field(default_factory=list)
    voiced_levels: list[float] = field(default_factory=list)
    samples: int = 0
    clipped: int = 0
    peak: int = 0
    overflows: int = 0

    def add(self, pcm, *, voiced=False, overflow=False):
        values = np.asarray(pcm, dtype=np.int16).reshape(-1).astype(np.float64)
        if not values.size:
            return
        level = float(np.sqrt(np.mean(values ** 2)))
        self.levels.append(level)
        if voiced:
            self.voiced_levels.append(level)
        magnitude = np.abs(values)
        self.samples += len(values)
        self.clipped += int(np.count_nonzero(magnitude >= 32760))
        self.peak = max(self.peak, int(magnitude.max()))
        self.overflows += int(bool(overflow))

    def summary(self):
        def percentile(values, q):
            return round(float(np.percentile(values, q)), 2) if values else 0.0

        return {
            "frames": len(self.levels),
            "rms_p20": percentile(self.levels, 20),
            "rms_p50": percentile(self.levels, 50),
            "rms_p90": percentile(self.levels, 90),
            "voiced_rms_p20": percentile(self.voiced_levels, 20),
            "voiced_rms_p50": percentile(self.voiced_levels, 50),
            "voiced_frames": len(self.voiced_levels),
            "peak": self.peak,
            "clipped_percent": round(100 * self.clipped / max(1, self.samples), 4),
            "overflows": self.overflows,
        }


def calibration_advice(quiet: dict, speech: dict, *, raw_speech: dict | None = None):
    """Suggest fixed-gain VAD levels only when speech clears measured noise."""
    advice = []
    raw_speech = raw_speech or speech
    if quiet["overflows"] or speech["overflows"]:
        advice.append("Audio overflows occurred. Close competing audio apps and try another host API before tuning VAD.")
    if raw_speech["clipped_percent"] > 0.1 or speech["clipped_percent"] > 0.1:
        advice.append("Clipping detected. Lower the microphone's hardware/Windows level or RIN_INPUT_GAIN.")
    if raw_speech["peak"] == 0:
        advice.append("The input is digital silence. Check mute, Windows microphone permission, and the selected device.")
    elif speech["voiced_frames"] < 3:
        advice.append("Too little speech was detected. Check the selected microphone, move it closer, and repeat while speaking normally.")
    quiet_level = max(1.0, quiet["rms_p90"])
    voice_level = speech["voiced_rms_p50"]
    separation = 20 * math.log10(max(1.0, voice_level) / quiet_level)
    start = max(10, math.ceil(quiet_level * 1.8))
    end = max(8, math.ceil(quiet_level * 1.2))
    usable = (speech["voiced_frames"] >= 3 and separation >= 6
              and start < speech["voiced_rms_p20"] * 0.75
              and not quiet["overflows"] and not speech["overflows"]
              and raw_speech["clipped_percent"] <= 0.1 and speech["clipped_percent"] <= 0.1)
    if speech["voiced_frames"] >= 3 and not usable and not advice:
        advice.append("Speech is too close to the noise floor for reliable threshold tuning. Move the mic closer or reduce room noise first.")
    if quiet["voiced_frames"] > quiet["frames"] * 0.25:
        advice.append("VAD detected speech during the quiet sample. Stop nearby speech/playback and repeat calibration.")
        usable = False
    if usable:
        advice.append("Suggested starting values use processed, fixed-gain audio, as Rin's VAD does. Test short answers and soft speech before keeping them.")
    return {
        "speech_noise_level_difference_db": round(separation, 1),
        "suggested_env": {"RIN_VAD_START_RMS": start, "RIN_VAD_END_RMS": end} if usable else {},
        "advice": advice,
    }
