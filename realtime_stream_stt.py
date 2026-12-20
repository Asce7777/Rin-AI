# realtime_stream_stt.py
import base64
import json
import os
import queue
import threading
from typing import Optional

import numpy as np
import websocket

from config import OPENAI_REALTIME_INPUT_RATE

REALTIME_URL = "wss://api.openai.com/v1/realtime?intent=transcription"

# Gate per-token transcript stdout behind an env knob — see audit §5.
# In production this floods the console with overlapping text from many
# parallel sessions; opt-in via RIN_REALTIME_STT_DEBUG=1 to see deltas.
_REALTIME_STT_DEBUG = (os.environ.get("RIN_REALTIME_STT_DEBUG", "0").strip().lower()
                       in {"1", "true", "yes"})


def _resample_16k_to_24k_pcm16(audio_16k_int16: np.ndarray) -> np.ndarray:
    """Linear interpolation resample 16k -> 24k. Mono int16 in/out."""
    if audio_16k_int16.dtype != np.int16:
        audio_16k_int16 = audio_16k_int16.astype(np.int16)

    x = audio_16k_int16.astype(np.float32)
    n_in = x.shape[0]
    if n_in < 2:
        return np.zeros((0,), dtype=np.int16)

    n_out = int(round(n_in * OPENAI_REALTIME_INPUT_RATE / 16000))
    t_in = np.linspace(0.0, 1.0, n_in, endpoint=False)
    t_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
    y = np.interp(t_out, t_in, x)

    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


class RealtimeSTTStreamer:
    """
    Keeps one Realtime WS session open.
    - start() once
    - begin_turn() then append_frame_16k(...) repeatedly
    - commit_and_wait_final() at turn end
    """

    def __init__(self, language: str, model: str, timeout_s: float = 20.0):
        self.language = language
        self.model = model
        self.timeout_s = timeout_s

        self._api_key = os.environ.get("OPENAI_API_KEY")
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is not set (use .env or environment variable).")

        self._ws: Optional[websocket.WebSocketApp] = None
        self._ws_thread: Optional[threading.Thread] = None
        self._sender_thread: Optional[threading.Thread] = None

        self._send_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._opened = threading.Event()
        self._done = threading.Event()

        self._err: Optional[Exception] = None
        self._partial = ""
        self._final: Optional[str] = None
        self._in_turn = False
        self._accept_transcript = False
        self._pending_item_id = None

    def start(self) -> None:
        if self._is_connected:
            return
        if self._ws is not None:
            self.close()
        self._opened.clear()
        self._done.clear()
        self._err = None
        self._send_q = queue.Queue()
        headers = [
            f"Authorization: Bearer {self._api_key}",
        ]

        # Bind queue to the sender thread *locally*, not via self._send_q,
        # so a future reconnect that swaps self._send_q can still cleanly
        # signal this specific sender to exit (audit BUG-9).
        send_q = self._send_q

        def on_open(ws):
            if ws is not self._ws:
                return
            ws.send(json.dumps({
                "type": "session.update",
                "session": {
                    "type": "transcription",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": OPENAI_REALTIME_INPUT_RATE},
                            "transcription": {"model": self.model, "language": self.language},
                            "turn_detection": None,  # manual commit
                        }
                    },
                }
            }))
            self._opened.set()

            def sender():
                try:
                    while True:
                        msg = send_q.get()
                        if msg is None or ws is not self._ws:
                            return
                        ws.send(msg)
                except Exception as e:
                    if ws is self._ws:
                        self._err = e
                        self._opened.clear()
                        self._done.set()

            self._sender_thread = threading.Thread(target=sender, daemon=True, name="realtime-stt-send")
            self._sender_thread.start()

        def on_message(ws, message):
            # Drop messages from a previous (now-stale) session. Without this
            # check, an old WS dying mid-reconnect would set self._done /
            # self._err on the freshly-started turn — see audit BUG-9.
            if ws is not self._ws:
                return
            try:
                data = json.loads(message)
                t = data.get("type")

                if t == "input_audio_buffer.committed":
                    if self._accept_transcript:
                        self._pending_item_id = data.get("item_id")
                    return
                if t and t.startswith("conversation.item.input_audio_transcription."):
                    if not self._accept_transcript:
                        return
                    if self._pending_item_id and data.get("item_id") != self._pending_item_id:
                        return

                if t == "conversation.item.input_audio_transcription.delta":
                    delta = data.get("delta", "") or ""
                    if delta:
                        self._partial += delta
                        if _REALTIME_STT_DEBUG:
                            print(delta, end="", flush=True)

                elif t == "conversation.item.input_audio_transcription.completed":
                    # Empty completed transcripts are authoritative. A partial
                    # is not a final command and must never drive actions.
                    self._final = data.get("transcript", "") or ""
                    self._accept_transcript = False
                    if _REALTIME_STT_DEBUG:
                        print()
                    self._done.set()

                elif t in {"error", "conversation.item.input_audio_transcription.failed"}:
                    msg = (data.get("error", {}) or {}).get("message", "Realtime error")
                    self._err = RuntimeError(msg)
                    self._opened.clear()
                    self._accept_transcript = False
                    if _REALTIME_STT_DEBUG:
                        print()
                    self._done.set()

            except Exception as e:
                self._err = e
                self._opened.clear()
                if _REALTIME_STT_DEBUG:
                    print()
                self._done.set()

        def on_error(ws, e):
            if ws is not self._ws:
                return
            self._err = e if isinstance(e, Exception) else RuntimeError(str(e))
            self._opened.clear()
            self._done.set()

        def on_close(ws, _status_code, _msg):
            if ws is not self._ws:
                return
            self._opened.clear()
            self._accept_transcript = False
            if not self._done.is_set():
                self._err = ConnectionError("Realtime WebSocket closed before a final transcript.")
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
            error = self._err
            self.close()
            if error is not None:
                raise RuntimeError(f"Realtime WS could not open: {error}") from error
            raise TimeoutError("Realtime WS did not open within 5 seconds.")

    @property
    def _is_connected(self) -> bool:
        return self._ws is not None and self._opened.is_set()

    def _ensure_connected(self) -> None:
        """Reconnect only between turns; start retires the old socket first."""
        if self._is_connected:
            return
        print("[REALTIME_STT] Connecting a transcription session...")
        self.start()

    def begin_turn(self) -> None:
        if self._in_turn:
            # A capture can be cancelled before commit. Its buffered server
            # audio belongs to that abandoned turn, never to this next one.
            self.close()
        self._ensure_connected()
        self._partial = ""
        self._final = None
        self._err = None
        self._done.clear()
        self._in_turn = True
        self._accept_transcript = True
        self._pending_item_id = None

    def append_frame_16k(self, frame_16k_int16: np.ndarray) -> None:
        if not self._in_turn:
            return
        if not self._is_connected:
            raise ConnectionError(f"Realtime microphone stream disconnected: {self._err or 'connection closed'}")

        frame_24k = _resample_16k_to_24k_pcm16(frame_16k_int16)
        if frame_24k.size == 0:
            return

        audio_b64 = base64.b64encode(frame_24k.tobytes()).decode("ascii")
        self._send_q.put(json.dumps({"type": "input_audio_buffer.append", "audio": audio_b64}))

    def commit_and_wait_final(self) -> str:
        if not self._in_turn:
            return ""
        if not self._is_connected:
            self._in_turn = False
            raise ConnectionError(f"Realtime STT disconnected: {self._err or 'connection closed'}")

        self._send_q.put(json.dumps({"type": "input_audio_buffer.commit"}))
        self._in_turn = False

        if not self._done.wait(self.timeout_s):
            # Retire this session so a delayed result cannot complete the next
            # turn, and queued audio is never replayed after reconnection.
            self.close()
            raise TimeoutError(f"Timed out waiting for transcription after {self.timeout_s} seconds.")

        if self._err:
            raise RuntimeError(f"Realtime STT failed: {self._err}")

        if self._final is None:
            raise RuntimeError("Realtime STT ended without a final transcript.")
        return self._final

    def close(self) -> None:
        old_ws, old_thread, old_sender = self._ws, self._ws_thread, self._sender_thread
        self._ws = None
        self._ws_thread = None
        self._sender_thread = None
        self._opened.clear()
        self._in_turn = False
        self._accept_transcript = False
        if not self._done.is_set():
            self._err = ConnectionError("Realtime STT session closed before a final transcript.")
            self._done.set()
        try:
            self._send_q.put(None)
        except Exception:
            pass
        try:
            if old_ws:
                old_ws.close()
        except Exception:
            pass
        for thread in (old_thread, old_sender):
            if thread is not None and thread is not threading.current_thread() and thread.is_alive():
                thread.join(timeout=0.2)
