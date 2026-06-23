# local_stt_faster_whisper.py
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from faster_whisper import WhisperModel

from stt.filters import TranscriptFilter, FilterVerdict
from config import (
    STT_FILTER_ENERGY_THRESHOLD,
    STT_FILTER_NO_SPEECH_THRESHOLD,
    STT_FILTER_LOGPROB_THRESHOLD,
    STT_FILTER_MIN_SIGNALS,
)


@dataclass
class TranscriptionResult:
    """Rich result from STT with confidence metadata for downstream filtering."""
    text: str
    segments: List[Dict] = field(default_factory=list)
    avg_logprob: Optional[float] = None
    no_speech_prob: Optional[float] = None
    audio_duration_s: float = 0.0
    audio_rms: float = 0.0
    transcribe_time_s: float = 0.0
    was_filtered: bool = False
    filter_reason: str = ""


class FasterWhisperSTT:
    """
    Turn-based STT backend (local faster-whisper).
    - start(): loads the model (expensive) once
    - begin_turn(): clears buffered audio
    - append_frame_16k(): collects frames
    - commit_and_wait_final(): transcribes buffered audio (returns text)
    - commit_and_wait_final_rich(): transcribes and returns TranscriptionResult
    - close(): releases references
    """

    def __init__(
        self,
        model_size: str = "small",
        language: str = "en",
        device: str = "cuda",
        compute_type: str = "float16",
        beam_size: int = 1,
        vad_filter: bool = False,
        condition_on_previous_text: bool = False,
        temperature: float = 0.0,
        sample_rate: int = 16000,
        fallback_to_cpu: bool = True,
        fallback_compute_type: str = "int8",
        fallback_min_seconds: float = 1.0,
        enable_hallucination_filter: bool = True,
    ):
        self.model_size = model_size
        self.language = language
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.condition_on_previous_text = condition_on_previous_text
        self.temperature = temperature
        self.sample_rate = sample_rate
        self.fallback_to_cpu = fallback_to_cpu
        self.fallback_compute_type = fallback_compute_type
        self.fallback_min_seconds = fallback_min_seconds
        self.enable_hallucination_filter = enable_hallucination_filter

        self._model: Optional[WhisperModel] = None
        self._fallback_model: Optional[WhisperModel] = None
        self._frames: List[np.ndarray] = []
        self._filter: TranscriptFilter = TranscriptFilter(
            energy_threshold=STT_FILTER_ENERGY_THRESHOLD,
            no_speech_prob_threshold=STT_FILTER_NO_SPEECH_THRESHOLD,
            avg_logprob_threshold=STT_FILTER_LOGPROB_THRESHOLD,
            min_signals_to_reject=STT_FILTER_MIN_SIGNALS,
        )

        self.last_transcribe_s: Optional[float] = None

    def start(self) -> None:
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )
        print(
            f"[STT] faster-whisper init model={self.model_size} "
            f"device={self.device} compute={self.compute_type}"
        )
        try:
            import torch
            cuda_ok = torch.cuda.is_available()
            cuda_name = torch.cuda.get_device_name(0) if cuda_ok else "n/a"
            print(f"[STT] torch cuda_available={cuda_ok} cuda_device={cuda_name}")
        except Exception as e:
            print(f"[STT] torch cuda check failed: {e}")

    def begin_turn(self) -> None:
        self._frames = []

    def append_frame_16k(self, frame_16k_int16: np.ndarray) -> None:
        if frame_16k_int16 is None or frame_16k_int16.size == 0:
            return
        if frame_16k_int16.dtype != np.int16:
            frame_16k_int16 = frame_16k_int16.astype(np.int16)
        self._frames.append(frame_16k_int16.copy())

    def _transcribe_audio(
        self,
        audio_f32: np.ndarray,
        model: WhisperModel,
        *,
        initial_prompt: Optional[str] = None,
    ) -> tuple[str, list[dict]]:
        """Run transcription and return (text, segment_info_list)."""
        segments_iter, _info = model.transcribe(
            audio_f32,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=self.vad_filter,
            condition_on_previous_text=self.condition_on_previous_text,
            temperature=self.temperature,
            initial_prompt=(
                initial_prompt.strip()[:200]
                if (initial_prompt and initial_prompt.strip())
                else None
            ),
        )
        seg_list = []
        text_parts = []
        for seg in segments_iter:
            text_parts.append(seg.text)
            seg_list.append({
                "text": seg.text,
                "start": seg.start,
                "end": seg.end,
                "avg_logprob": getattr(seg, "avg_logprob", None),
                "no_speech_prob": getattr(seg, "no_speech_prob", None),
            })
        text = "".join(text_parts).strip()
        return text, seg_list

    def commit_and_wait_final_rich(
        self,
        *,
        initial_prompt: Optional[str] = None,
    ) -> TranscriptionResult:
        """Transcribe buffered audio and return rich result with confidence metadata."""
        if self._model is None:
            raise RuntimeError("FasterWhisperSTT.start() was not called.")
        if not self._frames:
            return TranscriptionResult(text="")

        audio_i16 = np.concatenate(self._frames, axis=0)
        audio_f32 = (audio_i16.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
        audio_duration_s = float(audio_i16.size) / float(self.sample_rate)
        audio_rms = float(np.sqrt(np.mean(audio_i16.astype(np.float32) ** 2)))

        t0 = time.perf_counter()
        text, seg_info = self._transcribe_audio(
            audio_f32, self._model, initial_prompt=initial_prompt,
        )
        transcribe_time = time.perf_counter() - t0
        self.last_transcribe_s = transcribe_time

        # CPU fallback
        if (
            not text
            and self.fallback_to_cpu
            and self.device != "cpu"
            and audio_duration_s >= self.fallback_min_seconds
        ):
            try:
                if self._fallback_model is None:
                    print("[STT] empty result on GPU; retrying on CPU...")
                    self._fallback_model = WhisperModel(
                        self.model_size,
                        device="cpu",
                        compute_type=self.fallback_compute_type,
                    )
                text, seg_info = self._transcribe_audio(
                    audio_f32, self._fallback_model, initial_prompt=initial_prompt,
                )
            except Exception as e:
                print(f"[STT] CPU fallback failed: {e}")

        # Extract aggregate confidence from segments
        avg_logprob = None
        no_speech_prob = None
        if seg_info:
            logprobs = [s["avg_logprob"] for s in seg_info if s.get("avg_logprob") is not None]
            nsp = [s["no_speech_prob"] for s in seg_info if s.get("no_speech_prob") is not None]
            if logprobs:
                avg_logprob = sum(logprobs) / len(logprobs)
            if nsp:
                no_speech_prob = max(nsp)  # Worst-case no_speech

        result = TranscriptionResult(
            text=text,
            segments=seg_info,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            audio_duration_s=audio_duration_s,
            audio_rms=audio_rms,
            transcribe_time_s=transcribe_time,
        )

        # Apply hallucination filter
        if self.enable_hallucination_filter and text:
            verdict = self._filter.check(
                text,
                audio_rms=audio_rms,
                audio_duration_s=audio_duration_s,
                no_speech_prob=no_speech_prob,
                avg_logprob=avg_logprob,
            )
            if verdict.is_hallucination:
                print(
                    f"[STT_FILTER] rejected: '{text}' reason={verdict.reason} "
                    f"rms={audio_rms:.0f} nsp={no_speech_prob} logp={avg_logprob}"
                )
                result.text = ""
                result.was_filtered = True
                result.filter_reason = verdict.reason

        return result

    def commit_and_wait_final(self, *, initial_prompt: Optional[str] = None) -> str:
        """Backwards-compatible: transcribe and return just the text string."""
        result = self.commit_and_wait_final_rich(initial_prompt=initial_prompt)
        return result.text

    def close(self) -> None:
        self._model = None
        self._fallback_model = None
        self._frames = []
        self.last_transcribe_s = None
