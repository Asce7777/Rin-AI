# tts_backend.py
import os
import time
import threading
from pathlib import Path
from typing import Optional

import azure.cognitiveservices.speech as speechsdk

from config import AZURE_VOICE

# Per-PID subdir so two CLI instances launched from the same workspace don't
# trample each other's wav files (and don't accidentally delete each other's
# in-flight audio at startup) — see audit LAT-12. The cleanup logic in
# main.py now only sweeps this process's directory.
_TTS_WAV_DIR = Path("cli_tts") / f"pid_{os.getpid()}"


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

        # Open the streaming pipeline's Azure connection now (TLS + auth is
        # ~0.3-0.8 s) so the first sentence of the first reply doesn't wait on it.
        from audio.azure_tts import prewarm_synthesizer
        threading.Thread(
            target=prewarm_synthesizer, args=(self._speech_config,), daemon=True, name="tts-prewarm",
        ).start()

    def ensure_reaction_clips(self) -> int:
        """Generate any missing cached reaction clips (Discord does this on join)."""
        try:
            from audio.reactions import generate_all_reactions
            return generate_all_reactions(self._speech_config, self.voice)
        except Exception as e:
            print(f"[REACTIONS] generation error: {e}")
            return 0

    def update_mood(self, energy: float, valence: float) -> None:
        """Update the mood state used for SSML prosody modulation."""
        self._mood_energy = energy
        self._mood_valence = valence

    def synthesize_to_file(self, text: str, tone_name: Optional[str] = None) -> Optional[str]:
        """Synthesize text to a WAV file and return the path.

        Used by the streaming pipeline: the LLM generates sentences one at a
        time, each is synthesized to a file, and a playback worker plays them
        back-to-back so audio starts before the full response is ready.

        Delegates to the shared ``audio.azure_tts`` helper (same synthesis
        path as Discord) so the two surfaces can't drift apart. Safe to call
        from several threads: each call takes its own pooled synthesizer.
        """
        try:
            from audio.azure_tts import synthesize_to_wav_file
            return synthesize_to_wav_file(
                self._speech_config,
                text,
                _TTS_WAV_DIR,
                voice=self.voice,
                tone=tone_name,
                mood_energy=self._mood_energy,
                mood_valence=self._mood_valence,
            )
        except Exception as e:
            print(f"[TTS] synthesize_to_file error: {e}")
            return None

    def speak(self, text: str, stop_event: Optional[threading.Event] = None) -> None:
        from runtime.speech_effects import clean_for_speech

        text = clean_for_speech((text or "").strip())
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