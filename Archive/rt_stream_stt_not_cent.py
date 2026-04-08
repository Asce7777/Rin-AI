import base64
import json
import os
import queue
import threading
import time
from typing import Optional

import numpy as np
import websocket
from dotenv import load_dotenv

load_dotenv()

REALTIME_URL = "wss://api.openai.com/v1/realtime?intent=transcription"


def _resample_16k_to_24k_pcm16(audio_16k_int16: np.ndarray) -> np.ndarray:
    """Linear interpolation resample 16k -> 24k. Mono int16 in/out."""
    if audio_16k_int16.dtype != np.int16:
        audio_16k_int16 = audio_16k_int16.astype(np.int16)

    x = audio_16k_int16.astype(np.float32)
    n_in = x.shape[0]
    if n_in < 2:
        return np.zeros((0,), dtype=np.int16)

    n_out = int(round(n_in * 24000 / 16000))
    t_in = np.linspace(0.0, 1.0, n_in, endpoint=False)
    t_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
    y = np.interp(t_out, t_in, x)

    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


class RealtimeSTTStreamer:
    """
    Keeps one Realtime WS session open.
    - Call start() once
    - During a turn: append_frame_16k(frame_int16) repeatedly
    - On turn end: commit_and_wait_final()
    """

    def __init__(self, language: str = "en", model: str = "gpt-4o-mini-transcribe", timeout_s: float = 20.0):
        self.language = language
        self.model = model
        self.timeout_s = timeout_s

        self._api_key = os.environ.get("OPENAI_API_KEY")
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is not set (use .env or environment variable).")

        self._ws: Optional[websocket.WebSocketApp] = None
        self._ws_thread: Optional[threading.Thread] = None

        self._send_q: "queue.Queue[str]" = queue.Queue()
        self._opened = threading.Event()
        self._done = threading.Event()

        self._err: Optional[Exception] = None
        self._partial = ""
        self._final: Optional[str] = None

        self._in_turn = False

    def start(self) -> None:
        headers = [f"Authorization: Bearer {self._api_key}"]

        def on_open(ws):
            # Configure transcription session (manual turn control)
            ws.send(json.dumps({
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 24000},
                            "transcription": {"model": self.model, "language": self.language},
                            "turn_detection": None,
                        }
                    },
                }
            }))
            self._opened.set()

            # start a sender loop in a small thread
            def sender():
                try:
                    while True:
                        msg = self._send_q.get()
                        if msg is None:
                            return
                        ws.send(msg)
                except Exception as e:
                    self._err = e
                    self._done.set()

            threading.Thread(target=sender, daemon=True).start()

        def on_message(ws, message):
            try:
                data = json.loads(message)
                t = data.get("type")

                if t == "conversation.item.input_audio_transcription.delta":
                    delta = data.get("delta", "") or ""
                    if delta:
                        self._partial += delta
                        # Live captions:
                        print(delta, end="", flush=True)

                elif t == "conversation.item.input_audio_transcription.completed":
                    self._final = data.get("transcript", "") or self._partial
                    print()  # newline after streaming
                    self._done.set()

                elif t == "error":
                    msg = (data.get("error", {}) or {}).get("message", "Realtime error")
                    self._err = RuntimeError(msg)
                    print()
                    self._done.set()

            except Exception as e:
                self._err = e
                print()
                self._done.set()

        def on_error(ws, e):
            self._err = e
            self._done.set()

        def on_close(ws, status_code, msg):
            # If server closes unexpectedly, unblock waits
            if not self._done.is_set():
                self._done.set()

        self._ws = websocket.WebSocketApp(
            REALTIME_URL,
            header=headers,
            on_open=on_open,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )

        self._ws_thread = threading.Thread(
            target=self._ws.run_forever,
            kwargs={"ping_interval": 20, "ping_timeout": 10},
            daemon=True,
        )
        self._ws_thread.start()

        if not self._opened.wait(5.0):
            raise TimeoutError("Realtime WS did not open within 5 seconds.")

    def begin_turn(self) -> None:
        # Reset buffers for a new turn
        self._partial = ""
        self._final = None
        self._err = None
        self._done.clear()
        self._in_turn = True
        # self._send_q.put(json.dumps({"type": "input_audio_buffer.clear"})) # start fresh and removes previous recordings


    def append_frame_16k(self, frame_16k_int16: np.ndarray) -> None:
        if not self._in_turn:
            return

        frame_24k = _resample_16k_to_24k_pcm16(frame_16k_int16)
        if frame_24k.size == 0:
            return

        audio_b64 = base64.b64encode(frame_24k.tobytes()).decode("ascii")
        self._send_q.put(json.dumps({"type": "input_audio_buffer.append", "audio": audio_b64}))

    def commit_and_wait_final(self) -> str:
        if not self._in_turn:
            return ""

        self._send_q.put(json.dumps({"type": "input_audio_buffer.commit"}))
        self._in_turn = False

        if not self._done.wait(self.timeout_s):
            raise TimeoutError(f"Timed out waiting for transcription after {self.timeout_s} seconds.")

        if self._err:
            raise RuntimeError(f"Realtime STT failed: {self._err}")

        return self._final or self._partial or ""

    def close(self) -> None:
        try:
            # stop sender loop
            self._send_q.put(None)
        except Exception:
            pass
        try:
            if self._ws:
                self._ws.close()
        except Exception:
            pass