# tts_backend.py
import os
import time
import threading
from pathlib import Path
from typing import Optional

import azure.cognitiveservices.speech as speechsdk

from config import AZURE_VOICE

_TTS_WAV_DIR = Path("cli_tts")


class TTS:
    """
    Azure Speech TTS backend.
    - speak(text, stop_event=...) supports barge-in (direct playback)
    - synthesize_to_file(text, tone_name) -> wav_path (for streaming pipeline)
    - stop() best-effort stops current speech
    """

    def __init__(
        self,
        voice: str = AZURE_VOICE,
        region: Optional[str] = None,
        key: Optional[str] = None,
    ):
        self.voice = voice

        self.key = key or os.environ.get("AZURE_SPEECH_KEY")
        self.region = region or os.environ.get("AZURE_SPEECH_REGION")

        if not self.key:
            raise RuntimeError("AZURE_SPEECH_KEY is not set (check your .env).")
        if not self.region:
            raise RuntimeError("AZURE_SPEECH_REGION is not set (check your .env).")

        self._lock = threading.Lock()
        self._synth: Optional[speechsdk.SpeechSynthesizer] = None

        self._speech_config = speechsdk.SpeechConfig(subscription=self.key, region=self.region)
        self._speech_config.speech_synthesis_voice_name = self.voice

        self._mood_energy: float = 0.5
        self._mood_valence: float = 0.0

    def update_mood(self, energy: float, valence: float) -> None:
        """Update the mood state used for SSML prosody modulation."""
        self._mood_energy = energy
        self._mood_valence = valence

    def synthesize_to_file(self, text: str, tone_name: Optional[str] = None) -> Optional[str]:
        """Synthesize text to a WAV file and return the path.

        Used by the streaming pipeline: the LLM generates sentences one at a
        time, each is synthesized to a file, and a playback worker plays them
        back-to-back so audio starts before the full response is ready.
        """
        text = (text or "").strip()
        if not text:
            return None
        try:
            _TTS_WAV_DIR.mkdir(parents=True, exist_ok=True)
            filename = f"tts_{int(time.time() * 1000)}_{threading.current_thread().ident}.wav"
            out_path = _TTS_WAV_DIR / filename
            audio_config = speechsdk.audio.AudioOutputConfig(filename=str(out_path))
            synth = speechsdk.SpeechSynthesizer(
                speech_config=self._speech_config,
                audio_config=audio_config,
            )
            if tone_name:
                try:
                    from audio.ssml import wrap_ssml_enhanced
                    from runtime.conversation_manager import EmotionalTone
                    tone = getattr(EmotionalTone, tone_name, None)
                    if tone is not None:
                        ssml = wrap_ssml_enhanced(
                            text, tone, self.voice,
                            mood_energy=getattr(self, '_mood_energy', 0.5),
                            mood_valence=getattr(self, '_mood_valence', 0.0),
                        )
                        result = synth.speak_ssml_async(ssml).get()
                    else:
                        result = synth.speak_text_async(text).get()
                except Exception:
                    result = synth.speak_text_async(text).get()
            else:
                result = synth.speak_text_async(text).get()
            if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
                return None
            return str(out_path)
        except Exception as e:
            print(f"[TTS] synthesize_to_file error: {e}")
            return None

    def speak(self, text: str, stop_event: Optional[threading.Event] = None) -> None:
        text = (text or "").strip()
        if not text:
            return

        # Fresh synthesizer per call so stop() is reliable.
        with self._lock:
            audio_config = speechsdk.audio.AudioOutputConfig(use_default_speaker=True)
            self._synth = speechsdk.SpeechSynthesizer(
                speech_config=self._speech_config,
                audio_config=audio_config,
            )
            synth = self._synth

        done = threading.Event()
        out: dict = {}

        def _run():
            try:
                result = synth.speak_text_async(text).get()
                out["result"] = result
            except Exception as e:
                out["error"] = e
            finally:
                done.set()

        th = threading.Thread(target=_run, daemon=True)
        th.start()

        # Poll stop_event while speaking
        while not done.is_set():
            if stop_event is not None and stop_event.is_set():
                self.stop()
                done.wait(timeout=1.0)
                return
            time.sleep(0.02)

        if "error" in out:
            raise RuntimeError(f"Azure TTS error: {out['error']}")

        result = out.get("result")
        if result is None:
            return

        if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
            if result.reason == speechsdk.ResultReason.Canceled:
                cancel = speechsdk.SpeechSynthesisCancellationDetails.from_result(result)
                raise RuntimeError(f"Azure TTS canceled: {cancel.reason} | {cancel.error_details}")
            raise RuntimeError(f"Azure TTS failed: {result.reason}")

    def stop(self) -> None:
        with self._lock:
            synth = self._synth
            self._synth = None

        if synth is None:
            return

        try:
            synth.stop_speaking_async().get()
        except Exception:
            pass