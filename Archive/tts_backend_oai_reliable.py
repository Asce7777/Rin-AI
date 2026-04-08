import io
import os
import wave
import numpy as np
import sounddevice as sd
from openai import OpenAI


class TTS:
    """
    Simple OpenAI TTS backend that returns WAV and plays via sounddevice.
    """

    def __init__(self, voice: str = "alloy", model: str = "gpt-4o-mini-tts"):
        self.voice = voice
        self.model = model
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    def speak(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return

        # Use response_format (NOT "format")
        audio = self.client.audio.speech.create(
            model=self.model,
            voice=self.voice,
            input=text,
            response_format="wav",
        )

        wav_bytes = audio.read()  # bytes of a WAV file

        # Decode WAV bytes (std lib)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()
            pcm = wf.readframes(nframes)

        if sampwidth != 2:
            raise RuntimeError(f"Expected 16-bit PCM WAV (sampwidth=2), got {sampwidth}")

        samples = np.frombuffer(pcm, dtype=np.int16)

        if channels == 2:
            samples = samples.reshape(-1, 2)
        else:
            samples = samples.reshape(-1, 1)

        # Play
        sd.play(samples, samplerate=framerate)
        sd.wait()
