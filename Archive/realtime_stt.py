import base64
import json
import os
import threading
import time
from typing import Optional
import numpy as np
import websocket
from dotenv import load_dotenv
load_dotenv()

REALTIME_URL = "wss://api.openai.com/v1/realtime?intent=transcription"


def _resample_16k_to_24k_pcm16(audio_16k_int16: np.ndarray) -> np.ndarray:
    """
    Lightweight resample 16k -> 24k using linear interpolation (PoC quality).
    Input/Output: mono int16.
    """
    if audio_16k_int16.dtype != np.int16:
        audio_16k_int16 = audio_16k_int16.astype(np.int16)

    x = audio_16k_int16.astype(np.float32)
    n_in = x.shape[0]
    n_out = int(round(n_in * 24000 / 16000))
    if n_in < 2:
        return np.zeros((0,), dtype=np.int16)

    t_in = np.linspace(0.0, 1.0, n_in, endpoint=False)
    t_out = np.linspace(0.0, 1.0, n_out, endpoint=False)
    y = np.interp(t_out, t_in, x)

    y = np.clip(np.round(y), -32768, 32767).astype(np.int16)
    return y


def realtime_transcribe_one_turn(
    audio_16k_int16: np.ndarray,
    language: str = "en",
    model: str = "gpt-4o-mini-transcribe",
    timeout_s: float = 20.0,
) -> str:
    """
    Sends a single captured turn (16k PCM16) to a Realtime transcription session.
    Returns the final transcript string.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set in your environment.")

    # Convert to 24k PCM16 as required by Realtime transcription sessions for audio/pcm.
    audio_24k = _resample_16k_to_24k_pcm16(audio_16k_int16)
    audio_bytes = audio_24k.tobytes()
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")

    transcript_final: Optional[str] = None
    transcript_partial = ""
    done = threading.Event()
    err: Optional[Exception] = None

    headers = [f"Authorization: Bearer {api_key}"]

    def on_open(ws):
        # Create a transcription session config.
        ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "type": "transcription",
                "audio": {
                    "input": {
                        "format": {"type": "audio/pcm", "rate": 24000},
                        "transcription": {"model": model, "language": language},
                        # We are doing local VAD/turn capture, so turn_detection can be null.
                        "turn_detection": None,
                    }
                },
            }
        }))

        # Send the whole turn as one append (fine for PoC).
        ws.send(json.dumps({"type": "input_audio_buffer.append", "audio": audio_b64}))
        # Commit to trigger transcription.
        ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

    def on_message(ws, message):
        nonlocal transcript_final, transcript_partial, err
        try:
            data = json.loads(message)
            t = data.get("type")
            
            # You may see deltas; we’ll just wait for completed for Phase 1.
            if t == "conversation.item.input_audio_transcription.delta":
                delta = data.get("delta", "") or ""
                if delta:
                    transcript_partial += delta
                    print(delta, end="", flush=True)

            # You may see deltas; we’ll just wait for completed for Phase 1.
            elif t == "conversation.item.input_audio_transcription.completed":
                transcript_final = data.get("transcript", "") or transcript_partial
                print()
                done.set()

            # You may see deltas; we’ll just wait for completed for Phase 1.
            elif t == "error":
                msg = (data.get("error", {}) or {}).get("message", "Realtime error")
                err = RuntimeError(msg)
                print()
                done.set()

        except Exception as e:
            err = e
            print()
            done.set()

    def on_error(ws, e):
        nonlocal err
        err = e
        done.set()

    def on_close(ws, status_code, msg):
        # If the server closes early, we’ll rely on done/timeout logic.
        pass

    ws = websocket.WebSocketApp(
        REALTIME_URL,
        header=headers,
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
        on_close=on_close,
    )

    # Run WS in a thread so we can enforce a timeout cleanly.
    th = threading.Thread(target=ws.run_forever, kwargs={"ping_interval": 20, "ping_timeout": 10}, daemon=True)
    th.start()

    if not done.wait(timeout_s):
        ws.close()
        raise TimeoutError(f"Timed out waiting for transcription after {timeout_s} seconds.")

    ws.close()

    if err:
        raise RuntimeError(f"Realtime STT failed: {err}")

    return transcript_final or ""
