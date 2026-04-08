import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel


@dataclass
class STTResult:
    text: str
    latency_s: float


class FasterWhisperSTT:
    """
    Drop-in turn-based STT backend.

    Interface matches your current pattern:
      - start()
      - begin_turn()
      - append_frame_16k(np.int16 mono)
      - commit_and_wait_final() -> str
      - close()

    Notes:
      - We store the raw 16k frames and transcribe at commit.
      - This is "turn-based", not true streaming. Works great with your VAD.
    """

    def __init__(
        self,
        model_size: str = "small",
        language: str = "en",
        device: str = "cuda",          # "cuda" or "cpu"
        compute_type: str = "float16", # "float16" (GPU), "int8" (CPU), etc.
        beam_size: int = 1,
        vad_filter: bool = False,      # keep False since YOU already do VAD
        condition_on_previous_text: bool = False,
        temperature: float = 0.0,
    ):
        self.model_size = model_size
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.condition_on_previous_text = condition_on_previous_text
        self.temperature = temperature

        self._model: Optional[WhisperModel] = None
        self._frames: List[np.ndarray] = []

    def start(self) -> None:
        # Loading the model is the expensive part; do it once.
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

    def begin_turn(self) -> None:
        self._frames = []

    def append_frame_16k(self, frame_16k_int16: np.ndarray) -> None:
        if frame_16k_int16 is None or frame_16k_int16.size == 0:
            return
        if frame_16k_int16.dtype != np.int16:
            frame_16k_int16 = frame_16k_int16.astype(np.int16)
        # store a copy to avoid surprises if caller reuses the buffer
        self._frames.append(frame_16k_int16.copy())

    def commit_and_wait_final(self) -> str:
        if self._model is None:
            raise RuntimeError("FasterWhisperSTT.start() was not called.")

        if not self._frames:
            return ""

        audio_i16 = np.concatenate(self._frames, axis=0)
        # faster-whisper expects float32 in [-1, 1]
        audio_f32 = (audio_i16.astype(np.float32) / 32768.0).clip(-1.0, 1.0)

        t0 = time.perf_counter()
        segments, info = self._model.transcribe(
            audio_f32,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            condition_on_previous_text=self.condition_on_previous_text,
            temperature=self.temperature,
        )
        text = "".join(seg.text for seg in segments).strip()
        _ = time.perf_counter() - t0

        return text

    def close(self) -> None:
        # No persistent socket/resources; let GC handle model
        self._model = None
        self._frames = []
