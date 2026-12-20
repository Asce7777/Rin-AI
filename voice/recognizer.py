from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import os
import threading
from math import gcd

import numpy as np

from voice.ops import normalize_embedding

# NOTE: Heavy ML deps (torch, torchaudio, speechbrain, resemblyzer) are
# imported lazily — see audit BUG-3. Eagerly importing them at module
# load time costs ~1-3s of startup and pulls ~hundreds of MB into RAM
# even when VOICE_ID_ENABLED=0. Callers that disable voice ID should
# never trigger these imports now.

_TORCH_IMPORT_ERROR: Optional[str] = None
_SPEECHBRAIN_IMPORT_ERROR: Optional[str] = None
_RESEMBLYZER_IMPORT_ERROR: Optional[str] = None

torch: Any = None
EncoderClassifier: Any = None
VoiceEncoder: Any = None
preprocess_wav: Any = None

_loaded_torch = False
_loaded_speechbrain = False
_loaded_resemblyzer = False
_LOAD_LOCK = threading.RLock()


def _ensure_torch_loaded() -> None:
    global torch, _TORCH_IMPORT_ERROR, _loaded_torch
    with _LOAD_LOCK:
        if _loaded_torch:
            return
        try:
            import torch as _torch  # type: ignore
            torch = _torch
        except Exception as e:
            _TORCH_IMPORT_ERROR = str(e)
            torch = None
        _loaded_torch = True


def _ensure_speechbrain_loaded() -> None:
    global EncoderClassifier, _SPEECHBRAIN_IMPORT_ERROR, _loaded_speechbrain
    if _loaded_speechbrain:
        return
    _loaded_speechbrain = True
    try:
        import huggingface_hub as _hf
        if not getattr(_hf.hf_hub_download, "__name__", "").startswith("_hf_hub_download_wrapped"):
            _orig_hf_hub_download = _hf.hf_hub_download

            def _hf_hub_download_wrapped(*args, use_auth_token=None, **kwargs):
                if "token" not in kwargs:
                    token = (
                        os.environ.get("HF_TOKEN")
                        or os.environ.get("HUGGINGFACE_TOKEN")
                    )
                    if token:
                        kwargs["token"] = token
                return _orig_hf_hub_download(*args, **kwargs)

            _hf_hub_download_wrapped.__name__ = "_hf_hub_download_wrapped"
            _hf.hf_hub_download = _hf_hub_download_wrapped  # type: ignore[assignment]
        import torchaudio  # type: ignore
        if not hasattr(torchaudio, "list_audio_backends"):
            list_fn = None
            if hasattr(torchaudio, "backend"):
                list_fn = getattr(torchaudio.backend, "list_audio_backends", None)
            if callable(list_fn):
                torchaudio.list_audio_backends = list_fn  # type: ignore[attr-defined]
            else:
                torchaudio.list_audio_backends = lambda: []  # type: ignore[attr-defined]
        from speechbrain.inference import EncoderClassifier as _EC  # type: ignore
        EncoderClassifier = _EC
    except Exception as e:
        _SPEECHBRAIN_IMPORT_ERROR = str(e)
        EncoderClassifier = None


def _ensure_resemblyzer_loaded() -> None:
    global VoiceEncoder, preprocess_wav, _RESEMBLYZER_IMPORT_ERROR, _loaded_resemblyzer
    if _loaded_resemblyzer:
        return
    _loaded_resemblyzer = True
    try:
        from resemblyzer import VoiceEncoder as _VE, preprocess_wav as _pw  # type: ignore
        VoiceEncoder = _VE
        preprocess_wav = _pw
    except Exception as e:
        _RESEMBLYZER_IMPORT_ERROR = str(e)
        VoiceEncoder = None
        preprocess_wav = None


@dataclass
class VoiceRecognizer:
    min_seconds: float = 1.0
    sample_rate: int = 16000
    backend: str = "ecapa"  # ecapa | resemblyzer
    model_name: str = "speechbrain/spkrec-ecapa-voxceleb"
    device: str = "auto"  # auto | cpu | cuda
    max_seconds: float = 30.0

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.min_seconds <= 0 or self.max_seconds < self.min_seconds:
            raise ValueError("invalid_voice_audio_limits")
        self._inference_lock = threading.Lock()
        self._status = threading.local()
        self._encoder = None
        self._backend = self.backend.lower().strip()
        self._load_error = None
        if self._backend == "ecapa":
            try:
                _ensure_torch_loaded()
                with _LOAD_LOCK:
                    _ensure_speechbrain_loaded()
                if EncoderClassifier is None or torch is None:
                    detail = _SPEECHBRAIN_IMPORT_ERROR or _TORCH_IMPORT_ERROR or "unknown"
                    raise RuntimeError(f"ecapa_deps_missing:{detail}")
                device = self.device
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                self._encoder = EncoderClassifier.from_hparams(
                    source=self.model_name,
                    run_opts={"device": device},
                )
                self._device = device
                print(f"[VOICE_ID] backend=ecapa device={self._device} cuda_available={torch.cuda.is_available()}")
                return
            except Exception as e:
                msg = str(e).strip().replace("\n", " ")
                if msg:
                    msg = msg[:120]
                detail = f":{msg}" if msg else ""
                self._load_error = f"ecapa_load_failed:{type(e).__name__}{detail}"
                self._encoder = None
        with _LOAD_LOCK:
            _ensure_resemblyzer_loaded()
        if VoiceEncoder is None:
            self._encoder = None
            if self._load_error is None:
                self._load_error = "resemblyzer_deps_missing"
        else:
            try:
                requested_device = None if self.device == "auto" else self.device
                self._encoder = VoiceEncoder(device=requested_device)
                self._device = str(getattr(self._encoder, "device", requested_device or "cpu"))
            except Exception as e:
                self._encoder = None
                self._load_error = f"resemblyzer_load_failed:{type(e).__name__}"
        self._backend = "resemblyzer"
        print(f"[VOICE_ID] backend=resemblyzer device={getattr(self, '_device', 'unavailable')}")

    def backend_name(self) -> str:
        return getattr(self, "_backend", "unknown")

    def load_error(self) -> Optional[str]:
        return getattr(self, "_load_error", None)

    def is_ready(self) -> bool:
        if self._backend == "ecapa":
            return self._encoder is not None and torch is not None
        return self._encoder is not None and preprocess_wav is not None

    def last_embedding_error(self) -> Optional[str]:
        """Reason this thread's last sample was rejected, without its audio."""
        return getattr(self._status, "error", None)

    def last_audio_quality(self) -> dict[str, float]:
        """Scalar diagnostics for this thread's last sample; never audio data."""
        return dict(getattr(self._status, "quality", {}))

    def _reject(self, reason: str) -> None:
        self._status.error = reason
        return None

    def _prepare_audio(self, samples: np.ndarray) -> Optional[np.ndarray]:
        if not isinstance(samples, np.ndarray) or samples.ndim != 1 or samples.size == 0:
            return self._reject("audio_not_mono")
        self._status.quality = {"duration_seconds": samples.size / self.sample_rate}
        if samples.size / self.sample_rate < self.min_seconds:
            return self._reject("audio_too_short")
        samples = samples[-int(self.max_seconds * self.sample_rate):]
        if samples.dtype == np.int16:
            wav = samples.astype(np.float32) / 32768.0
        elif np.issubdtype(samples.dtype, np.floating):
            wav = samples.astype(np.float32)
        else:
            return self._reject("audio_invalid_dtype")
        if not np.all(np.isfinite(wav)) or np.any(np.abs(wav) > 1.0):
            return self._reject("audio_invalid_values")
        clipped_fraction = float(np.mean(np.abs(wav) >= 0.999))
        self._status.quality["clipped_fraction"] = clipped_fraction
        if clipped_fraction > 0.05:
            return self._reject("audio_clipped")
        wav = wav - float(np.mean(wav))
        rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
        self._status.quality["input_rms"] = rms
        if rms < 2.0 / 32768.0:
            return self._reject("audio_too_quiet")
        target_rate = 16000
        if self.sample_rate != target_rate:
            from scipy.signal import resample_poly
            factor = gcd(int(self.sample_rate), target_rate)
            wav = resample_poly(wav, target_rate // factor, int(self.sample_rate) // factor).astype(np.float32)
        wav = np.clip(wav, -1.0, 1.0)
        # Duration alone cannot distinguish two seconds of speech from a
        # short click padded by silence. Require voiced frames, then retain
        # boundary context around each region of this sample's speech.
        try:
            import webrtcvad
            vad = webrtcvad.Vad(2)
            frame_size = 320  # 20 ms at 16 kHz
            # Normalize a separate VAD view. Using whole-clip RMS for the
            # encoder made identical speech louder when padded by silence.
            peak = float(np.max(np.abs(wav)))
            vad_gain = min(100.0, 0.05 / rms, 0.95 / peak)
            pcm = (wav * vad_gain * 32767.0).astype(np.int16)
            voiced = [
                start for start in range(0, pcm.size - frame_size + 1, frame_size)
                if vad.is_speech(pcm[start:start + frame_size].tobytes(), target_rate)
            ]
        except Exception:
            return self._reject("audio_vad_unavailable")
        min_speech_seconds = min(1.0, self.min_seconds * 0.5)
        voiced_seconds = len(voiced) * 0.02
        self._status.quality["voiced_seconds"] = voiced_seconds
        self._status.quality["required_voiced_seconds"] = min_speech_seconds
        if voiced_seconds < min_speech_seconds:
            return self._reject("insufficient_speech")
        pad = 1600  # 100 ms
        speech = np.concatenate([wav[start:start + frame_size] for start in voiced])
        speech_mean = float(np.mean(speech, dtype=np.float64))
        speech_rms = float(np.sqrt(np.mean((speech.astype(np.float64) - speech_mean) ** 2)))
        if speech_rms < 2.0 / 32768.0:
            return self._reject("audio_too_quiet")
        regions: list[tuple[int, int]] = []
        for start in voiced:
            left, right = max(0, start - pad), min(wav.size, start + frame_size + pad)
            if regions and left <= regions[-1][1]:
                regions[-1] = (regions[-1][0], right)
            else:
                regions.append((left, right))
        # ECAPA pools over every supplied frame. Long unvoiced gaps between
        # words otherwise dominate its features even after trimming the ends.
        # Keep short gaps and quiet consonants in the padded/merged regions;
        # never accumulate audio from another turn or speaker.
        prepared = np.concatenate([wav[left:right] for left, right in regions]) - speech_mean
        peak = float(np.max(np.abs(prepared)))
        # Keep the original gain and peak limits. Silence no longer controls
        # normalization, while quiet microphones and clipping stay bounded.
        gain = min(100.0, 0.05 / speech_rms, 0.95 / peak)
        self._status.quality.update({
            "voiced_rms": speech_rms,
            "gain": gain,
            "retained_seconds": prepared.size / target_rate,
            "removed_silence_seconds": (wav.size - prepared.size) / target_rate,
            "speech_regions": float(len(regions)),
        })
        return np.ascontiguousarray(prepared * gain, dtype=np.float32)

    def embed(self, samples_int16: np.ndarray) -> Optional[np.ndarray]:
        self._status.error = None
        self._status.quality = {}
        if not self.is_ready():
            return self._reject("encoder_unavailable")
        try:
            wav = self._prepare_audio(samples_int16)
            if wav is None:
                return None
            with self._inference_lock:
                if self._backend == "ecapa":
                    with torch.inference_mode():
                        wav_t = torch.from_numpy(wav).unsqueeze(0)
                        if getattr(self, "_device", "cpu") != "cpu":
                            wav_t = wav_t.to(self._device)
                        emb = self._encoder.encode_batch(wav_t)
                        emb = emb.squeeze().detach().cpu().numpy()
                else:
                    proc = preprocess_wav(wav, source_sr=16000)
                    if proc.size < int(min(1.0, self.min_seconds * 0.5) * 16000) or not np.all(np.isfinite(proc)):
                        return self._reject("insufficient_speech")
                    emb = self._encoder.embed_utterance(proc)
            result = normalize_embedding(np.asarray(emb, dtype=np.float32))
            return result if result is not None else self._reject("embedding_invalid")
        except Exception:
            return self._reject("embedding_failed")
