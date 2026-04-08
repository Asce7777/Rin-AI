import time
import re
import string
import threading
import json
import inspect
from dataclasses import dataclass
from typing import Literal, Dict, Any, Optional, Protocol
from enum import Enum, auto
import os

import numpy as np
import sounddevice as sd
import webrtcvad

from local_stt_faster_whisper import FasterWhisperSTT
from realtime_stream_stt import RealtimeSTTStreamer
from tts_backend import TTS

from dotenv import load_dotenv
load_dotenv()

# ---------------- Config (tweak here) ----------------

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)

VAD_MODE = 1

START_SPEECH_FRAMES = 5
START_RMS_THRESHOLD = 120

# Treat very low energy as silence even if VAD says "speech"
END_RMS_SILENCE = 80

END_SILENCE_FRAMES = 27         # ~810ms
MIN_TURN_FRAMES = 10            # ~300ms
MAX_TURN_SECONDS = 15

POST_WAKE_IGNORE_MS = 350

# Print RMS rate
RMS_PRINT_HZ = 10.0

# ---------------- Privacy / STT mode ----------------
# Default: local (no outbound audio for STT)
DEFAULT_STT_MODE = os.environ.get("RIN_STT_MODE", "local").strip().lower()
# If True, automatically fall back to cloud STT if local crashes.
ALLOW_CLOUD_FALLBACK = os.environ.get("RIN_ALLOW_CLOUD_FALLBACK", "0").strip() in {"1", "true", "yes"}

# ---------------- UX + barge-in ----------------

class UXState(Enum):
    IDLE = auto()
    LISTENING = auto()
    PROCESSING = auto()
    SPEAKING = auto()

# Barge-in when RMS is high enough for long enough
BARGE_RMS_THRESHOLD = 160        # > START_RMS_THRESHOLD usually
BARGE_HOLD_SEC = 0.35
BARGE_HOLD_FRAMES = max(1, int(round(BARGE_HOLD_SEC / (FRAME_MS / 1000.0))))

# During PROCESSING, if barge-in happens, we restart the STT WS to avoid “late completed” race issues.
class BargeInRestartSTT(Exception):
    pass


def _rms_int(frame_int16: np.ndarray) -> int:
    return int(np.sqrt(np.mean(frame_int16.astype(np.float32) ** 2)))


def _set_state(state_holder: Dict[str, Any], new_state: UXState) -> None:
    if state_holder.get("state") != new_state:
        state_holder["state"] = new_state
        if new_state == UXState.LISTENING:
            print("\n🎤 LISTENING... speak, then pause to end (~0.8s).")
        elif new_state == UXState.PROCESSING:
            print("\n⏳ PROCESSING...")
        elif new_state == UXState.SPEAKING:
            print("\n🔊 SPEAKING...")
        elif new_state == UXState.IDLE:
            print("\n🟡 IDLE")


def _monitor_barge_in_blocking(
    stop_event: threading.Event,
    on_barge_in,
    state_label: str = "",
) -> None:
    """
    Opens a short-lived mic stream and monitors RMS.
    If RMS stays >= threshold for BARGE_HOLD_FRAMES, triggers on_barge_in() and returns.

    stop_event: set this to stop monitoring (e.g., when STT completes).
    on_barge_in: callback called when barge-in is detected.
    """
    barge_run = 0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=FRAME_SAMPLES,
        latency="low",
    ) as stream:
        while not stop_event.is_set():
            frames, _overflowed = stream.read(FRAME_SAMPLES)
            frame = frames[:, 0]
            rms = _rms_int(frame)

            if rms >= BARGE_RMS_THRESHOLD:
                barge_run += 1
            else:
                barge_run = 0

            if barge_run >= BARGE_HOLD_FRAMES:
                print(f"\n⚡ BARGE-IN DETECTED{(' (' + state_label + ')') if state_label else ''}")
                try:
                    on_barge_in()
                finally:
                    return


# ---------------- STT backend interface ----------------

class STTBackend(Protocol):
    def start(self) -> None: ...
    def begin_turn(self) -> None: ...
    def append_frame_16k(self, frame_16k_int16: np.ndarray) -> None: ...
    def commit_and_wait_final(self) -> str: ...
    def close(self) -> None: ...


def _has_openai_key() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def make_local_stt() -> STTBackend:
    # If you want to hard-pin CUDA 12.9 for this project, uncomment:
    # os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin")

    stt = FasterWhisperSTT(
        model_size="small",
        language="en",
        device="cuda",              # set "cpu" if you ever want
        compute_type="float16",
        beam_size=1,
        vad_filter=False,           # you already do VAD
        condition_on_previous_text=False,
        temperature=0.0,
    )
    stt.start()
    return stt


def make_cloud_realtime_stt() -> STTBackend:
    if not _has_openai_key():
        raise RuntimeError("OPENAI_API_KEY is not set. Cloud Realtime STT cannot be used.")
    stt = RealtimeSTTStreamer(language="en", model="gpt-4o-mini-transcribe", timeout_s=20.0)
    stt.start()
    return stt


def _stt_mode_label(mode: str) -> str:
    return "LOCAL (Whisper)" if mode == "local" else "CLOUD (OpenAI Realtime)"


# ---------------- Intent / routing ----------------

Route = Literal["chat", "command", "exit", "unknown"]


@dataclass
class Intent:
    route: Route
    name: str
    slots: Dict[str, Any]
    confidence: float


def normalize_text(t: str) -> str:
    t = (t or "").strip()
    t = re.sub(r"\s+", " ", t)
    return t


def canon(t: str) -> str:
    s = normalize_text(t).lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s).strip()
    return s


def classify_intent(t: str) -> Intent:
    raw = normalize_text(t)
    s = canon(raw)

    # robust exit
    if re.search(r"\b(exit|quit|stop|goodbye)\b", s):
        return Intent(route="exit", name="exit", slots={}, confidence=0.95)

    # switch STT modes (voice commands)
    if re.search(r"\b(use|switch to)\s+(local)\s+(stt|speech|whisper)\b", s) or s in {"use local", "local stt", "use whisper"}:
        return Intent(route="command", name="stt_mode", slots={"mode": "local"}, confidence=0.95)

    if re.search(r"\b(use|switch to)\s+(cloud|realtime|openai)\s+(stt|speech)\b", s) or s in {"use cloud", "cloud stt", "use realtime", "realtime stt"}:
        return Intent(route="command", name="stt_mode", slots={"mode": "cloud"}, confidence=0.95)

    # time
    if re.search(r"\bwhat\s+time\s+is\s+it\b", s) or s in {"time", "current time"}:
        return Intent(route="command", name="time", slots={}, confidence=0.85)

    # day of week
    if re.search(r"\bwhat\s+day\s+(of\s+the\s+week\s+)?is\s+it\b", s) or s in {"day", "day of week"}:
        return Intent(route="command", name="day_of_week", slots={}, confidence=0.85)

    # timer: "set a timer for 10 seconds/minutes"
    m = re.search(r"\bset\s+(a\s+)?timer\s+for\s+(\d+)\s*(seconds|second|minutes|minute)\b", s)
    if m:
        qty = int(m.group(2))
        unit = m.group(3)
        seconds = qty * (60 if "min" in unit else 1)
        return Intent(route="command", name="timer", slots={"seconds": seconds}, confidence=0.90)

    if s:
        return Intent(route="chat", name="chat", slots={}, confidence=0.60)

    return Intent(route="unknown", name="empty", slots={}, confidence=0.0)


# ---------------- Timer manager ----------------

_timer_lock = threading.Lock()
_active_timer: Optional[threading.Timer] = None


def _timer_fired():
    print("\n⏰ TIMER DONE!\n")


def set_timer(seconds: int) -> str:
    global _active_timer
    seconds = max(1, int(seconds))

    with _timer_lock:
        if _active_timer is not None:
            _active_timer.cancel()
            _active_timer = None

        t = threading.Timer(seconds, _timer_fired)
        t.daemon = True
        _active_timer = t
        t.start()

    return f"Timer set for {seconds} seconds."


def handle_intent(intent: Intent, raw_text: str) -> str:
    if intent.route == "exit":
        return "Okay — exiting."

    if intent.route == "command":
        if intent.name == "time":
            return time.strftime("It’s %I:%M %p.")
        if intent.name == "day_of_week":
            return time.strftime("Today is %A.")
        if intent.name == "timer":
            return set_timer(intent.slots.get("seconds", 1))
        if intent.name == "stt_mode":
            mode = intent.slots.get("mode", "local")
            return f"Okay. Switching STT to {('local Whisper' if mode=='local' else 'cloud realtime')}."
        return f"Command '{intent.name}' not implemented yet."

    return f"Got it. You said: '{raw_text}'."


# ---------------- One-turn capture ----------------

def capture_one_turn(stt: STTBackend, ux: Dict[str, Any]) -> str:
    ignore_until = time.time() + (POST_WAKE_IGNORE_MS / 1000.0)
    vad = webrtcvad.Vad(VAD_MODE)

    in_speech = False
    speech_run = 0
    silence_run = 0

    turn_start_time = None
    total_turn_frames = 0
    any_audio_sent = False

    _set_state(ux, UXState.LISTENING)
    ux["turn_end_perf"] = None  # Latency tracking

    last_rms_print_t = 0.0
    rms_print_period = 1.0 / max(1.0, RMS_PRINT_HZ)

    def process_frame(frame_int16: np.ndarray):
        nonlocal in_speech, speech_run, silence_run
        nonlocal turn_start_time, total_turn_frames, any_audio_sent, last_rms_print_t

        rms = _rms_int(frame_int16)

        now = time.time()
        if now - last_rms_print_t >= rms_print_period:
            print(f"RMS={rms:<5d}  in_speech={in_speech}  silence_run={silence_run:<3d}", end="\r", flush=True)
            last_rms_print_t = now

        vad_says_speech = vad.is_speech(frame_int16.tobytes(), SAMPLE_RATE)
        start_is_speech = vad_says_speech and (rms >= START_RMS_THRESHOLD)

        if not in_speech:
            speech_run = (speech_run + 1) if start_is_speech else 0
            if speech_run >= START_SPEECH_FRAMES:
                in_speech = True
                turn_start_time = time.time()
                silence_run = 0
                total_turn_frames = 0
                any_audio_sent = False
                print("\n--- TURN START ---")
                stt.begin_turn()
            return

        stt.append_frame_16k(frame_int16)
        any_audio_sent = True
        total_turn_frames += 1

        end_effective_speech = vad_says_speech and (rms >= END_RMS_SILENCE)
        silence_run = 0 if end_effective_speech else (silence_run + 1)

        if total_turn_frames >= MIN_TURN_FRAMES and silence_run >= END_SILENCE_FRAMES:
            ux["turn_end_perf"] = time.perf_counter()
            print("\n--- TURN END (silence) ---")
            raise sd.CallbackStop()

        if turn_start_time and (time.time() - turn_start_time) > MAX_TURN_SECONDS:
            ux["turn_end_perf"] = time.perf_counter()
            print("\n--- TURN END (max duration) ---")
            raise sd.CallbackStop()

    def callback(indata, frames, time_info, status):
        nonlocal ignore_until

        if time.time() < ignore_until:
            return

        if status:
            print("\nAudio status:", status)

        audio = indata[:, 0]
        if indata.dtype != np.int16:
            audio = (audio * 32767.0).astype(np.int16)

        if len(audio) != FRAME_SAMPLES:
            for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
                process_frame(audio[i: i + FRAME_SAMPLES])
            return

        process_frame(audio)

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=FRAME_SAMPLES,
        latency="low",
        callback=callback,
    ) as stream:
        while stream.active:
            time.sleep(0.05)

    if not any_audio_sent:
        print("\nNo speech detected / no audio sent. Try again and speak a bit louder.")
        return ""

    _set_state(ux, UXState.PROCESSING)
    # print("\n(STT live captions above)") # will print live captions later

    done_waiting = threading.Event()
    stt_result: Dict[str, Any] = {}

    def stt_runner():
        try:
            t0 = time.perf_counter()
            stt_result["text"] = stt.commit_and_wait_final() or ""
            stt_result["commit_to_final_s"] = time.perf_counter() - t0
        except Exception as e:
            stt_result["error"] = e
        finally:
            done_waiting.set()

    th = threading.Thread(target=stt_runner, daemon=True)
    th.start()

    def on_barge_in_processing():
        # For Realtime WS, late "completed" can race; safest is restart the session.
        # For local whisper, this is generally safe too (we treat it uniformly).
        done_waiting.set()
        raise BargeInRestartSTT()

    try:
        monitor_stop = threading.Event()

        def stop_monitor_when_done():
            done_waiting.wait()
            monitor_stop.set()

        threading.Thread(target=stop_monitor_when_done, daemon=True).start()

        _monitor_barge_in_blocking(
            stop_event=monitor_stop,
            on_barge_in=on_barge_in_processing,
            state_label="processing",
        )
    except BargeInRestartSTT:
        raise

    if "error" in stt_result:
        raise stt_result["error"]

    final_text = normalize_text(stt_result.get("text", ""))
    print(f"\nFINAL: {final_text}")

    ct = stt_result.get("commit_to_final_s")
    if ct is not None:
        print(f"[LATENCY] commit→final: {ct:.3f}s")

    if ux.get("turn_end_perf") is not None:
        print(f"[LATENCY] end-of-speech→final: {time.perf_counter() - ux['turn_end_perf']:.3f}s")

    return final_text


# ---------------- TTS speak with barge-in ----------------

def speak_with_barge_in(tts: TTS, text: str, ux: Dict[str, Any]) -> None:
    _set_state(ux, UXState.SPEAKING)

    stop_evt = threading.Event()

    def speak_call():
        try:
            sig = inspect.signature(tts.speak)
            if "stop_event" in sig.parameters:
                tts.speak(text, stop_event=stop_evt)
            else:
                tts.speak(text)
        except Exception as e:
            print(f"\n[TTS ERROR] {e}")

    tts_thread = threading.Thread(target=speak_call, daemon=True)
    tts_thread.start()

    def on_barge_in_speaking():
        print("\n⚡ BARGE-IN — stopping TTS")
        stop_evt.set()
        if hasattr(tts, "stop"):
            try:
                tts.stop()
            except Exception:
                pass

    monitor_stop = threading.Event()

    def stop_monitor_when_tts_done():
        tts_thread.join()
        monitor_stop.set()

    threading.Thread(target=stop_monitor_when_tts_done, daemon=True).start()

    _monitor_barge_in_blocking(
        stop_event=monitor_stop,
        on_barge_in=on_barge_in_speaking,
        state_label="speaking",
    )


# ---------------- Main loop ----------------

def main():
    print("Rin PoC — RMS calibrated VAD + STT + TTS (looping)")
    input("Press ENTER to start...")

    ux = {"state": UXState.IDLE}

    # start in local by default
    stt_mode = "cloud" if DEFAULT_STT_MODE in {"cloud", "realtime", "openai"} else "local"

    def make_stt(mode: str) -> STTBackend:
        if mode == "local":
            return make_local_stt()
        return make_cloud_realtime_stt()

    def safe_switch_stt(current: Optional[STTBackend], new_mode: str) -> STTBackend:
        if current is not None:
            try:
                current.close()
            except Exception:
                pass
        s = make_stt(new_mode)
        print(f"\n[STT] Active backend: {_stt_mode_label(new_mode)}")
        return s

    stt: Optional[STTBackend] = None
    stt = safe_switch_stt(stt, stt_mode)

    # TTS backend (Azure)
    tts = TTS()

    try:
        while True:
            try:
                text = capture_one_turn(stt, ux)
            except BargeInRestartSTT:
                print("\n(Reinitializing STT after barge-in...)")
                stt = safe_switch_stt(stt, stt_mode)
                continue
            except Exception as e:
                print(f"\n[STT ERROR] {e}")
                if stt_mode == "local" and ALLOW_CLOUD_FALLBACK:
                    print("\n[STT] Falling back to cloud realtime STT...")
                    try:
                        stt_mode = "cloud"
                        stt = safe_switch_stt(stt, stt_mode)
                        continue
                    except Exception as e2:
                        print(f"\n[STT FALLBACK ERROR] {e2}")
                # otherwise just continue
                continue

            if not text:
                continue

            intent = classify_intent(text)

            # Handle STT mode switch command
            if intent.route == "command" and intent.name == "stt_mode":
                desired = intent.slots.get("mode", "local")
                desired_mode = "local" if desired == "local" else "cloud"
                if desired_mode == stt_mode:
                    response = f"Already using {_stt_mode_label(stt_mode)}."
                else:
                    # Try switch
                    try:
                        stt_mode = desired_mode
                        stt = safe_switch_stt(stt, stt_mode)
                        response = f"Switched STT to {_stt_mode_label(stt_mode)}."
                    except Exception as e:
                        # revert
                        print(f"\n[STT SWITCH ERROR] {e}")
                        stt_mode = "local"
                        stt = safe_switch_stt(stt, stt_mode)
                        response = "I couldn't switch to cloud STT. Staying on local Whisper."
                print(f"\nRIN: {response}")
                speak_with_barge_in(tts, response, ux)
                _set_state(ux, UXState.IDLE)
                continue

            response = handle_intent(intent, text)

            print(f"\n[INTENT] route={intent.route} name={intent.name} conf={intent.confidence:.2f} slots={intent.slots}")
            print(f"\nRIN: {response}")

            speak_with_barge_in(tts, response, ux)

            if intent.route == "exit":
                break

            _set_state(ux, UXState.IDLE)

    finally:
        try:
            if stt is not None:
                stt.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
