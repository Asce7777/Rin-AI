from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import os

import numpy as np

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


def _ensure_torch_loaded() -> None:
    global torch, _TORCH_IMPORT_ERROR, _loaded_torch
    if _loaded_torch:
        return
    _loaded_torch = True
    try:
        import torch as _torch  # type: ignore
        torch = _torch
    except Exception as e:
        _TORCH_IMPORT_ERROR = str(e)
        torch = None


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

    def __post_init__(self) -> None:
        self._encoder = None
        self._backend = self.backend.lower().strip()
        self._load_error = None
        if self._backend == "ecapa":
            try:
                _ensure_torch_loaded()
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
        _ensure_resemblyzer_loaded()
        if VoiceEncoder is None:
            self._encoder = None
            if self._load_error is None:
                self._load_error = "resemblyzer_deps_missing"
        else:
            self._encoder = VoiceEncoder()
        self._backend = "resemblyzer"
        print("[VOICE_ID] backend=resemblyzer device=cpu")

    def backend_name(self) -> str:
        return getattr(self, "_backend", "unknown")

    def load_error(self) -> Optional[str]:
        return getattr(self, "_load_error", None)

    def is_ready(self) -> bool:
        if self._backend == "ecapa":
            return self._encoder is not None and torch is not None
        return self._encoder is not None and preprocess_wav is not None

    def embed(self, samples_int16: np.ndarray) -> Optional[np.ndarray]:
        if not self.is_ready():
            return None
        if samples_int16 is None or samples_int16.size == 0:
            return None
        total_s = float(samples_int16.size) / float(self.sample_rate)
        if total_s < self.min_seconds:
            return None
        wav = samples_int16.astype(np.float32) / 32768.0
        wav = np.clip(wav, -1.0, 1.0)
        try:
            if self._backend == "ecapa":
                if torch is None:
                    return None
                wav_t = torch.from_numpy(wav).unsqueeze(0)
                if getattr(self, "_device", "cpu") != "cpu":
                    wav_t = wav_t.to(self._device)
                emb = self._encoder.encode_batch(wav_t)
                emb = emb.squeeze().detach().cpu().numpy()
                return np.array(emb, dtype=np.float32)
            proc = preprocess_wav(wav, source_sr=self.sample_rate)
            emb = self._encoder.embed_utterance(proc)
            return np.array(emb, dtype=np.float32)
        except Exception:
            return None
