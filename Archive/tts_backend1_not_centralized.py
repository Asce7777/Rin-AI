import os
import time
import threading
from typing import Optional

from dotenv import load_dotenv
import azure.cognitiveservices.speech as speechsdk

load_dotenv()


class TTS:
    """
    Azure Speech TTS backend (Ava).
    - Plays audio directly via Azure SDK to default speakers.
    - Supports barge-in via stop_event + stop().
    """

    def __init__(
        self,
        voice: str = "en-US-AvaNeural",   # e.g. "en-US-AvaNeural"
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

    def speak(self, text: str, stop_event: Optional[threading.Event] = None) -> None:
        text = (text or "").strip()
        if not text:
            return

        # Create a fresh synthesizer per call so stop() is reliable.
        with self._lock:
            audio_config = speechsdk.audio.AudioOutputConfig(use_default_speaker=True)
            self._synth = speechsdk.SpeechSynthesizer(
                speech_config=self._speech_config,
                audio_config=audio_config,
            )
            synth = self._synth

        # Run .get() in a thread (no task.done() needed)
        done = threading.Event()
        out: dict = {}

        def _run():
            try:
                result = synth.speak_text_async(text).get()  # blocks until finished/canceled
                out["result"] = result
            except Exception as e:
                out["error"] = e
            finally:
                done.set()

        th = threading.Thread(target=_run, daemon=True)
        th.start()

        # Poll stop_event while TTS is speaking
        while not done.is_set():
            if stop_event is not None and stop_event.is_set():
                self.stop()
                # Give the worker a moment to unwind after stop()
                done.wait(timeout=1.0)
                return
            time.sleep(0.02)

        # Worker finished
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
        # Best-effort stop (used for barge-in)
        with self._lock:
            synth = self._synth
            self._synth = None

        if synth is None:
            return

        try:
            # .get() makes sure stop is actually sent before we return
            synth.stop_speaking_async().get()
        except Exception:
            pass
