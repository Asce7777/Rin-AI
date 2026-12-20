# audio/azure_tts.py
"""Shared Azure TTS file synthesis.

Single owner of the "text -> SSML -> Azure -> WAV file" logic used by both
the CLI backend (``tts_backend.TTS.synthesize_to_file``) and the Discord
voice router (``DiscordVoiceRouter._synthesize_to_wav``). Before this
module existed each side carried its own copy and the two voices could
drift apart (audit Tier-2 #9).
"""
from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.conversation_manager import EmotionalTone


# Idle synthesizers per SpeechConfig. A synthesizer keeps its websocket open,
# so reusing one skips the TLS + auth handshake that a fresh per-sentence
# synthesizer paid (~0.15-0.25 s each). Concurrent callers each take their own.
_POOL_LOCK = threading.Lock()
_IDLE_SYNTHS: Dict[Any, List[Any]] = {}


def _acquire_synthesizer(speech_config) -> Any:
    with _POOL_LOCK:
        idle = _IDLE_SYNTHS.get(speech_config)
        if idle:
            return idle.pop()
    import azure.cognitiveservices.speech as speechsdk
    return speechsdk.SpeechSynthesizer(speech_config=speech_config, audio_config=None)


def _release_synthesizer(speech_config, synth: Any) -> None:
    with _POOL_LOCK:
        _IDLE_SYNTHS.setdefault(speech_config, []).append(synth)


def prewarm_synthesizer(speech_config) -> None:
    """Open a pooled synthesizer's connection so the first reply doesn't pay for it."""
    import azure.cognitiveservices.speech as speechsdk

    synth = _acquire_synthesizer(speech_config)
    try:
        speechsdk.Connection.from_speech_synthesizer(synth).open(True)
    except Exception as e:
        print(f"[TTS] connection prewarm skipped: {e}")
    _release_synthesizer(speech_config, synth)


def _write_trimmed_wav(audio_data: bytes, out_path: Path) -> float:
    """Write Azure's RIFF bytes to ``out_path`` minus the padded silence."""
    try:
        import soundfile as sf
        from audio.trim import sentence_pause_s, silence_bounds

        samples, rate = sf.read(io.BytesIO(audio_data), dtype="float32")
        start, end = silence_bounds(samples, rate, pause_s=sentence_pause_s())
        sf.write(str(out_path), samples[start:end], rate, subtype="PCM_16")
        return start / rate
    except Exception as e:
        print(f"[TTS] silence trim skipped: {e}")
        out_path.write_bytes(audio_data)
        return 0.0


def resolve_tone(tone: Optional[Union[str, "EmotionalTone"]]) -> Optional["EmotionalTone"]:
    """Accept an EmotionalTone, its name as a string, or None."""
    if tone is None:
        return None
    try:
        from runtime.conversation_manager import EmotionalTone
        if isinstance(tone, EmotionalTone):
            return tone
        return EmotionalTone[str(tone)]
    except Exception:
        return None


def synthesize_to_wav_file(
    speech_config,
    text: str,
    out_dir: Path,
    *,
    voice: str,
    tone: Optional[Union[str, "EmotionalTone"]] = None,
    mood_energy: float = 0.5,
    mood_valence: float = 0.0,
) -> Optional[str]:
    """Synthesize ``text`` to a WAV file in ``out_dir`` and return its path.

    When a tone is provided the text is wrapped in mood-aware SSML
    (``audio.ssml.wrap_ssml_enhanced``); otherwise plain text synthesis is
    used. Returns None on failure (with the Azure cancellation reason
    logged so key/region/network problems aren't silent).
    """
    import azure.cognitiveservices.speech as speechsdk
    from runtime.speech_effects import clean_for_speech

    text = clean_for_speech((text or "").strip())
    if not text:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"tts_{int(time.time() * 1000)}_{threading.current_thread().ident}.wav"
    out_path = out_dir / filename

    synth = _acquire_synthesizer(speech_config)

    events = []
    signal = getattr(synth, "viseme_received", None)
    attached, healthy = False, False

    def on_viseme(event):
        if len(events) < 4096:
            events.append((float(event.audio_offset) / 10_000_000, int(event.viseme_id)))

    try:
        if signal is not None:
            try:
                signal.connect(on_viseme)
                attached = True
            except Exception as exc:
                print(f"[TTS] Viseme events unavailable; using the playback envelope: {exc}")
        resolved = resolve_tone(tone)
        result = None
        if resolved is not None:
            try:
                from audio.ssml import wrap_ssml_enhanced
                ssml = wrap_ssml_enhanced(text, resolved, voice, mood_energy=mood_energy,
                                          mood_valence=mood_valence, add_jitter=False)
                result = synth.speak_ssml_async(ssml).get()
            except Exception as e:
                print(f"[TTS] SSML synthesis failed, retrying as plain text: {e}")
        if result is None or result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
            if result is not None:
                print(f"[TTS] SSML result={result.reason}; retrying plain text (prosody may differ)")
            events.clear()  # discarded attempt has a different audio timeline
            result = synth.speak_text_async(text).get()
        if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
            cancel = getattr(result, "cancellation_details", None)
            print(f"[TTS] synthesis failed: {result.reason} | {getattr(cancel, 'error_details', '')}")
            return None
        removed_lead = _write_trimmed_wav(result.audio_data, out_path)
        from audio.visemes import remember
        remember(str(out_path), events, removed_lead)
        healthy = True
        return str(out_path)
    finally:
        if attached:
            try:
                signal.disconnect(on_viseme)
            except Exception:
                healthy = False
        # Disconnect callbacks BEFORE making the synthesizer available to
        # another thread; otherwise one chunk can capture the next's events.
        if healthy:
            _release_synthesizer(speech_config, synth)
