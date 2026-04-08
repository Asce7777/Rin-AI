# voice/rvc_postprocess.py
"""RVC (Retrieval-based Voice Conversion) post-processing pipeline.

Architecture:
    Azure TTS (stock voice) -> WAV bytes -> RVC model -> custom voice WAV

This module provides the foundation layer for converting Rin's TTS output
from a stock Azure voice to a custom-trained voice using RVC.  The actual
voice training requires collecting samples and running the RVC training
pipeline separately.

When RVC_ENABLED is False, this module is a no-op passthrough, so the
normal Azure TTS pipeline continues to work standalone.

Dependencies (optional, gated behind RVC_ENABLED):
    pip install fairseq faiss-cpu praat-parselmouth pyworld

Usage::

    from voice.rvc_postprocess import rvc_convert, is_rvc_available

    if is_rvc_available():
        converted_wav = rvc_convert("output.wav")
    else:
        converted_wav = "output.wav"  # passthrough
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

try:
    from config import (
        RVC_ENABLED,
        RVC_MODEL_PATH,
        RVC_INDEX_PATH,
        RVC_F0_METHOD,
        RVC_DEVICE,
        RVC_F0_UP_KEY,
        RVC_FILTER_RADIUS,
        RVC_RESAMPLE_SR,
        RVC_RMS_MIX_RATE,
        RVC_PROTECT,
    )
except ImportError:
    RVC_ENABLED = False
    RVC_MODEL_PATH = ""
    RVC_INDEX_PATH = ""
    RVC_F0_METHOD = "rmvpe"
    RVC_DEVICE = "cpu"
    RVC_F0_UP_KEY = 0
    RVC_FILTER_RADIUS = 3
    RVC_RESAMPLE_SR = 0
    RVC_RMS_MIX_RATE = 0.25
    RVC_PROTECT = 0.33


# ---------------------------------------------------------------------------
# Lazy-loaded model state
# ---------------------------------------------------------------------------

_model = None
_index = None
_loaded = False


def is_rvc_available() -> bool:
    """Check if RVC is enabled and dependencies are installed."""
    if not RVC_ENABLED:
        return False
    if not RVC_MODEL_PATH or not Path(RVC_MODEL_PATH).exists():
        return False
    try:
        import torch  # noqa: F401
        import numpy  # noqa: F401
        return True
    except ImportError:
        return False


def _ensure_loaded() -> bool:
    """Lazy-load the RVC model and index on first use."""
    global _model, _index, _loaded
    if _loaded:
        return _model is not None
    _loaded = True

    if not is_rvc_available():
        return False

    try:
        import torch
        import numpy as np

        model_path = Path(RVC_MODEL_PATH)
        if not model_path.exists():
            print(f"[RVC] Model not found: {model_path}")
            return False

        # Load the RVC model checkpoint
        device = torch.device(RVC_DEVICE if torch.cuda.is_available() or RVC_DEVICE == "cpu" else "cpu")
        ckpt = torch.load(str(model_path), map_location=device)
        _model = ckpt
        print(f"[RVC] Model loaded from {model_path} on {device}")

        # Optionally load the FAISS index for better quality
        if RVC_INDEX_PATH and Path(RVC_INDEX_PATH).exists():
            try:
                import faiss
                _index = faiss.read_index(str(RVC_INDEX_PATH))
                print(f"[RVC] Index loaded from {RVC_INDEX_PATH}")
            except Exception as e:
                print(f"[RVC] Index load failed (quality may be reduced): {e}")

        return True
    except Exception as e:
        print(f"[RVC] Model load failed: {e}")
        _model = None
        return False


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def rvc_convert(
    input_wav_path: str,
    output_wav_path: Optional[str] = None,
    *,
    f0_up_key: Optional[int] = None,
    f0_method: Optional[str] = None,
) -> str:
    """Convert a WAV file through the RVC voice model.

    Args:
        input_wav_path: Path to the input WAV file (from Azure TTS).
        output_wav_path: Where to write the converted WAV.
                        If None, overwrites the input file.
        f0_up_key: Pitch shift in semitones (overrides config).
        f0_method: F0 extraction method (overrides config).

    Returns:
        Path to the converted WAV file, or the original path if
        conversion fails or is disabled.
    """
    if not RVC_ENABLED:
        return input_wav_path

    if not _ensure_loaded():
        return input_wav_path

    if output_wav_path is None:
        stem = Path(input_wav_path).stem
        output_wav_path = str(Path(input_wav_path).parent / f"{stem}_rvc.wav")

    f0_key = f0_up_key if f0_up_key is not None else RVC_F0_UP_KEY
    method = f0_method or RVC_F0_METHOD

    try:
        import numpy as np
        import soundfile as sf

        # Read input audio
        audio, sr = sf.read(input_wav_path)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # Resample to model's expected sample rate if needed
        target_sr = RVC_RESAMPLE_SR if RVC_RESAMPLE_SR > 0 else sr
        if sr != target_sr:
            try:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
                sr = target_sr
            except ImportError:
                pass

        # F0 extraction
        f0 = _extract_f0(audio, sr, method=method)
        if f0 is not None and f0_key != 0:
            f0 = f0 * (2 ** (f0_key / 12.0))

        # Voice conversion inference
        converted = _infer(audio, sr, f0=f0)
        if converted is None:
            return input_wav_path

        # Write output
        sf.write(output_wav_path, converted, sr)
        return output_wav_path

    except Exception as e:
        print(f"[RVC] Conversion failed: {e}")
        return input_wav_path


def _extract_f0(audio, sr: int, *, method: str = "rmvpe"):
    """Extract fundamental frequency using the configured method.

    Supports: rmvpe, crepe, harvest, pm (praat-parselmouth).
    """
    try:
        import numpy as np

        if method == "pm":
            import parselmouth
            snd = parselmouth.Sound(audio, sampling_frequency=sr)
            pitch = snd.to_pitch_ac(
                time_step=0.01,
                voicing_threshold=0.6,
                pitch_floor=75,
                pitch_ceiling=800,
            )
            f0 = pitch.selected_array["frequency"]
            f0[f0 == 0] = np.nan
            return f0

        if method == "harvest":
            import pyworld
            f0, _ = pyworld.harvest(
                audio.astype(np.float64),
                sr,
                f0_floor=50,
                f0_ceil=1100,
                frame_period=10.0,
            )
            return f0

        # Default: simple FFT-based pitch (placeholder for rmvpe/crepe)
        # In a real deployment, use the rmvpe model weights
        return None

    except Exception as e:
        print(f"[RVC] F0 extraction ({method}) failed: {e}")
        return None


def _infer(audio, sr: int, f0=None):
    """Run RVC inference on audio.

    This is the placeholder inference function.  In a complete RVC
    deployment, this loads the model weights and runs the voice
    conversion neural network.  For now, it returns None (passthrough)
    since the actual inference requires the trained model architecture
    from the RVC project.

    When you have an RVC model trained on your target voice:
    1. Place the .pth model file at RVC_MODEL_PATH
    2. Place the .index file at RVC_INDEX_PATH
    3. This function will use them for conversion
    """
    # Placeholder: actual RVC inference would go here
    # The real implementation depends on the specific RVC version
    # (e.g., RVC v2 uses a SynthesizerTrnMs256NSFsid model)
    if _model is None:
        return None

    try:
        import torch
        import numpy as np

        # Basic structure for RVC v2 inference:
        # 1. Extract features (hubert/contentvec)
        # 2. Optionally search FAISS index
        # 3. Run through synthesizer with f0
        # 4. Post-process with RMS mixing

        # This will be filled in once you have a trained RVC model
        # For now, log that the pipeline is ready
        print("[RVC] Model loaded but inference not yet configured. "
              "Train a voice model and update _infer() to use it.")
        return None

    except Exception as e:
        print(f"[RVC] Inference failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Helper: list available F0 methods
# ---------------------------------------------------------------------------

def available_f0_methods():
    """Return a list of F0 extraction methods available on this system."""
    methods = []
    try:
        import parselmouth  # noqa: F401
        methods.append("pm")
    except ImportError:
        pass
    try:
        import pyworld  # noqa: F401
        methods.append("harvest")
    except ImportError:
        pass
    # rmvpe and crepe require their own model weights
    methods.extend(["rmvpe", "crepe"])
    return methods
