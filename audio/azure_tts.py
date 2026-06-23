# audio/azure_tts.py
"""Shared Azure TTS file synthesis.

Single owner of the "text -> SSML -> Azure -> WAV file" logic used by both
the CLI backend (``tts_backend.TTS.synthesize_to_file``) and the Discord
voice router (``DiscordVoiceRouter._synthesize_to_wav``). Before this
module existed each side carried its own copy and the two voices could
drift apart (audit Tier-2 #9).
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.conversation_manager import EmotionalTone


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

    text = (text or "").strip()
    if not text:
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"tts_{int(time.time() * 1000)}_{threading.current_thread().ident}.wav"
    out_path = out_dir / filename

    audio_config = speechsdk.audio.AudioOutputConfig(filename=str(out_path))
    synth = speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=audio_config,
    )

    resolved = resolve_tone(tone)
    result = None
    if resolved is not None:
        try:
            from audio.ssml import wrap_ssml_enhanced
            ssml = wrap_ssml_enhanced(
                text,
                resolved,
                voice,
                mood_energy=mood_energy,
                mood_valence=mood_valence,
            )
            result = synth.speak_ssml_async(ssml).get()
        except Exception as e:
            print(f"[TTS] SSML synthesis failed, retrying as plain text: {e}")
            result = None
    if result is None or result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
        # Plain-text path (no tone, or the SSML attempt failed/canceled).
        result = synth.speak_text_async(text).get()

    if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
        if result.reason == speechsdk.ResultReason.Canceled:
            try:
                cancel = speechsdk.SpeechSynthesisCancellationDetails.from_result(result)
                print(f"[TTS] synthesis canceled: {cancel.reason} | {cancel.error_details}")
            except Exception:
                print("[TTS] synthesis canceled (no details)")
        else:
            print(f"[TTS] synthesis failed: {result.reason}")
        return None
    return str(out_path)
