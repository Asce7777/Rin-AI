# main.py
import time
import re
import string
import threading
import inspect
import subprocess
import urllib.request
import urllib.error
import json
from dataclasses import dataclass
from typing import Literal, Dict, Any, Optional, Protocol
from enum import Enum, auto
import os

import numpy as np
import sounddevice as sd
import webrtcvad

from openwakeword.model import Model as OWWModel

from dotenv import load_dotenv
load_dotenv()  # ✅ only place we load .env

from config import (
    SAMPLE_RATE, FRAME_MS, FRAME_SAMPLES,
    VAD_MODE,
    START_SPEECH_FRAMES, START_RMS_THRESHOLD,
    END_RMS_SILENCE, END_SILENCE_FRAMES, MIN_TURN_FRAMES, MAX_TURN_SECONDS,
    POST_WAKE_IGNORE_MS,
    RMS_PRINT_HZ,
    WAKEWORD_CHUNK_SAMPLES, WAKEWORD_THRESHOLD, WAKEWORD_HOLD_CHUNKS, WAKEWORD_COOLDOWN_SEC,
    WAKEWORD_MODEL_PATH, WAKEWORD_INFERENCE, START_MODE,
    WAKEWORD_FLUSH_CHUNKS,
    DEFAULT_STT_MODE, ALLOW_CLOUD_FALLBACK,
    LOCAL_WHISPER_MODEL_SIZE, LOCAL_WHISPER_LANGUAGE, LOCAL_WHISPER_DEVICE, LOCAL_WHISPER_COMPUTE_TYPE,
    LOCAL_WHISPER_BEAM_SIZE, LOCAL_WHISPER_VAD_FILTER, LOCAL_WHISPER_CONDITION_ON_PREV, LOCAL_WHISPER_TEMPERATURE,
    OPENAI_REALTIME_STT_MODEL, OPENAI_REALTIME_TIMEOUT_S,
    BARGE_RMS_THRESHOLD, BARGE_HOLD_FRAMES,
    # Hybrid brain knobs
    OPENAI_CHAT_MODEL, OPENAI_STORE,
    ROUTER_LOCAL_MAX_CHARS, ROUTER_FORCE_OPENAI_WORDS,
)

from local_stt_faster_whisper import FasterWhisperSTT
from realtime_stream_stt import RealtimeSTTStreamer
from tts_backend import TTS

# Optional OpenAI SDK
try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore


# =========================
# Ollama (LOCAL brain) helpers
# =========================
OLLAMA_HOST = os.environ.get("RIN_OLLAMA_HOST", "http://localhost:11434").strip()
LOCAL_MODEL_NAME = os.environ.get("RIN_LOCAL_LLM", "qwen2.5:14b").strip()
OLLAMA_AUTO_PULL = os.environ.get("RIN_OLLAMA_AUTO_PULL", "0").strip().lower() in {"1", "true", "yes"}


def _ollama_healthcheck(timeout_s: float = 1.0) -> bool:
    try:
        url = OLLAMA_HOST.rstrip("/") + "/api/tags"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status == 200
    except Exception:
        return False


def ensure_ollama_running() -> None:
    if _ollama_healthcheck():
        return

    print("\n[OLLAMA] Not running — starting Ollama server...")
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0),
        )
    except FileNotFoundError:
        raise RuntimeError(
            "Could not find 'ollama' on PATH. Install Ollama and ensure `ollama` works in a terminal."
        )

    t0 = time.time()
    while time.time() - t0 < 8.0:
        if _ollama_healthcheck(timeout_s=1.0):
            print("[OLLAMA] Server is up.")
            return
        time.sleep(0.25)

    raise RuntimeError("[OLLAMA] Started server but it did not become ready.")


def ensure_ollama_model_pulled(model: str) -> None:
    if not OLLAMA_AUTO_PULL:
        return
    try:
        out = subprocess.check_output(["ollama", "list"], text=True, stderr=subprocess.DEVNULL)
        if model.lower() in out.lower():
            return
    except Exception:
        pass

    print(f"\n[OLLAMA] Model '{model}' not found — pulling (can take a while)...")
    subprocess.check_call(["ollama", "pull", model])
    print("[OLLAMA] Pull complete.")


def call_ollama_chat(user_text: str, system_prompt: str) -> str:
    """
    Calls Ollama /api/chat. No extra deps.
    """
    url = OLLAMA_HOST.rstrip("/") + "/api/chat"
    payload = {
        "model": LOCAL_MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            j = json.loads(raw)
            # expected: {"message":{"role":"assistant","content":"..."}}
            msg = (j.get("message") or {}).get("content") or ""
            return str(msg).strip()
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        raise RuntimeError(f"Ollama HTTP {e.code}: {body or e.reason}") from e


# =========================
# UX + barge-in
# =========================
class UXState(Enum):
    IDLE = auto()
    LISTENING = auto()
    PROCESSING = auto()
    SPEAKING = auto()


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


# =========================
# Wakeword helper
# =========================
def make_wakeword_model() -> OWWModel:
    if WAKEWORD_MODEL_PATH:
        return OWWModel(
            wakeword_models=[WAKEWORD_MODEL_PATH],
            inference_framework=WAKEWORD_INFERENCE,
        )
    return OWWModel(inference_framework=WAKEWORD_INFERENCE)


def wait_for_wakeword(oww: OWWModel, ux: Dict[str, Any]) -> str:
    _set_state(ux, UXState.IDLE)

    if hasattr(oww, "reset") and callable(getattr(oww, "reset")):
        try:
            oww.reset()
        except Exception:
            pass

    print("\n👂 Waiting for wake word...")

    hit_run: Dict[str, int] = {k: 0 for k in oww.models.keys()}
    last_fire = 0.0

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=WAKEWORD_CHUNK_SAMPLES,
        latency="low",
    ) as stream:

        # ✅ Critical fix: ignore first N chunks after opening stream
        for _ in range(max(0, int(WAKEWORD_FLUSH_CHUNKS))):
            stream.read(WAKEWORD_CHUNK_SAMPLES)

        while True:
            frames, _overflowed = stream.read(WAKEWORD_CHUNK_SAMPLES)
            audio = frames[:, 0].astype(np.int16)

            pred = oww.predict(audio)

            now = time.time()
            for name, score in pred.items():
                if score >= WAKEWORD_THRESHOLD:
                    hit_run[name] = hit_run.get(name, 0) + 1
                else:
                    hit_run[name] = 0

                if hit_run[name] >= WAKEWORD_HOLD_CHUNKS:
                    if (now - last_fire) < WAKEWORD_COOLDOWN_SEC:
                        hit_run[name] = 0
                        continue

                    last_fire = now
                    print(f"\n✨ WAKEWORD DETECTED: {name} (score={score:.3f})")
                    return name


# =========================
# STT backend interface
# =========================
class STTBackend(Protocol):
    def start(self) -> None: ...
    def begin_turn(self) -> None: ...
    def append_frame_16k(self, frame_16k_int16: np.ndarray) -> None: ...
    def commit_and_wait_final(self) -> str: ...
    def close(self) -> None: ...


def _has_openai_key() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))

def _openai_ready() -> bool:
    return (OpenAI is not None) and _has_openai_key()

def make_local_stt() -> STTBackend:
    stt = FasterWhisperSTT(
        model_size=LOCAL_WHISPER_MODEL_SIZE,
        language=LOCAL_WHISPER_LANGUAGE,
        device=LOCAL_WHISPER_DEVICE,
        compute_type=LOCAL_WHISPER_COMPUTE_TYPE,
        beam_size=LOCAL_WHISPER_BEAM_SIZE,
        vad_filter=LOCAL_WHISPER_VAD_FILTER,
        condition_on_previous_text=LOCAL_WHISPER_CONDITION_ON_PREV,
        temperature=LOCAL_WHISPER_TEMPERATURE,
    )
    stt.start()
    return stt


def make_cloud_realtime_stt() -> STTBackend:
    if not _has_openai_key():
        raise RuntimeError("OPENAI_API_KEY is not set. Cloud Realtime STT cannot be used.")
    stt = RealtimeSTTStreamer(
        language="en",
        model=OPENAI_REALTIME_STT_MODEL,
        timeout_s=OPENAI_REALTIME_TIMEOUT_S,
    )
    stt.start()
    return stt


def _stt_mode_label(mode: str) -> str:
    return "LOCAL (Whisper)" if mode == "local" else "CLOUD (OpenAI Realtime)"


# =========================
# Hybrid brain router + OpenAI chat
# =========================
def should_route_to_openai(user_text: str) -> bool:
    s = (user_text or "").strip().lower()
    if len(s) > ROUTER_LOCAL_MAX_CHARS:
        return True
    for w in ROUTER_FORCE_OPENAI_WORDS:
        if w and w in s:
            return True
    return False


def call_openai_chat(text: str, system_prompt: str) -> str:
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    if not _has_openai_key():
        raise RuntimeError("OPENAI_API_KEY is not set. Cannot call OpenAI chat.")

    client = OpenAI()
    resp = client.responses.create(
        model=OPENAI_CHAT_MODEL,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        store=OPENAI_STORE,
    )

    out = []
    for item in getattr(resp, "output", []) or []:
        for c in getattr(item, "content", []) or []:
            if getattr(c, "type", None) == "output_text":
                out.append(getattr(c, "text", "") or "")
    final = "".join(out).strip()
    return final or str(resp)


def rin_system_prompt() -> str:
    # Keep this simple/short — you can tune personality later
    return (
        "You are Rin, a helpful voice assistant.\n"
        "Be concise, friendly, and conversational.\n"
        "If the user asks for time/date/day, answer directly.\n"
        "If the user asks to set a timer, respond with:\n"
        "ACTION:SET_TIMER seconds=<integer>\n"
        "and ALSO include a short confirmation sentence.\n"
        "Otherwise, just answer normally."
    )


# =========================
# Timer manager (kept because it actually does something)
# =========================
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


def maybe_execute_actions(model_text: str) -> str:
    """
    Parses ACTION lines from the brain and executes them.
    Returns cleaned text for speaking.
    """
    lines = (model_text or "").splitlines()
    cleaned = []
    for line in lines:
        m = re.match(r"^\s*ACTION:SET_TIMER\s+seconds\s*=\s*(\d+)\s*$", line.strip(), re.IGNORECASE)
        if m:
            secs = int(m.group(1))
            # Execute
            _ = set_timer(secs)
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


def handle_chat_hybrid(raw_text: str) -> str:
    sys_prompt = rin_system_prompt()

    # If router says OpenAI, try OpenAI first.
    if should_route_to_openai(raw_text):
        if _openai_ready():
            try:
                ans = call_openai_chat(raw_text, sys_prompt)
                return maybe_execute_actions(ans) or "I didn’t catch that — can you repeat?"
            except Exception as e:
                print(f"\n[OPENAI CHAT ERROR] {e}\nFalling back to local (Ollama).")
        else:
            print("\n[ROUTER] Wanted OpenAI, but OpenAI not ready — using local (Ollama).")

    # Otherwise try local first.
    try:
        ans = call_ollama_chat(raw_text, sys_prompt)
        return maybe_execute_actions(ans) or "I didn’t catch that — can you repeat?"
    except Exception as e:
        print(f"\n[LOCAL BRAIN ERROR] {e}")

        # ✅ fallback to cloud (terminal notice only)
        if _openai_ready():
            print("[BRAIN] Local failed → falling back to OpenAI (terminal only).")
            try:
                ans = call_openai_chat(raw_text, sys_prompt)
                return maybe_execute_actions(ans) or "I didn’t catch that — can you repeat?"
            except Exception as e2:
                print(f"[OPENAI FALLBACK ERROR] {e2}")

        return "My brains are having trouble right now. Try again in a moment."


# =========================
# Intent (ONLY hard controls)
# =========================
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

    # Hard exits
    if re.search(r"\b(exit|quit|stop|goodbye)\b", s):
        return Intent(route="exit", name="exit", slots={}, confidence=0.95)

    # Sleep command (your workflow)
    if re.search(r"\b(thank\s+you|thanks)\s+rin\b", s) or s in {"sleep rin", "go idle", "thanks rin"}:
        return Intent(route="command", name="sleep", slots={}, confidence=0.95)

    # STT control only (still needs real code)
    if re.search(r"\b(use|switch to)\s+(local)\s+(stt|speech|whisper)\b", s) or s in {"use local", "local stt", "use whisper"}:
        return Intent(route="command", name="stt_mode", slots={"mode": "local"}, confidence=0.95)

    if re.search(r"\b(use|switch to)\s+(cloud|realtime|openai)\s+(stt|speech)\b", s) or s in {"use cloud", "cloud stt", "use realtime", "realtime stt"}:
        return Intent(route="command", name="stt_mode", slots={"mode": "cloud"}, confidence=0.95)

    if s:
        return Intent(route="chat", name="chat", slots={}, confidence=0.60)

    return Intent(route="unknown", name="empty", slots={}, confidence=0.0)


# =========================
# One-turn capture
# =========================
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
    ux["turn_end_perf"] = None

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


# =========================
# TTS speak with barge-in
# =========================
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


# =========================
# Main loop
# =========================
def main():
    print("Rin PoC — Wakeword + RMS calibrated VAD + STT + TTS (looping)")
    print(f"Start mode: {START_MODE}")

    # ✅ start LOCAL brain automatically
    ensure_ollama_running()
    ensure_ollama_model_pulled(LOCAL_MODEL_NAME)

    ux = {"state": UXState.IDLE}

    stt_mode = "cloud" if DEFAULT_STT_MODE in {"cloud", "realtime", "openai"} else "local"

    def make_stt(mode: str) -> STTBackend:
        return make_local_stt() if mode == "local" else make_cloud_realtime_stt()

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

    tts = TTS()

    oww = make_wakeword_model()
    if WAKEWORD_MODEL_PATH:
        print(f"[WAKEWORD] Using custom model: {WAKEWORD_MODEL_PATH}")
    print(f"[WAKEWORD] Models loaded: {list(oww.models.keys())}")
    print(f"[WAKEWORD] threshold={WAKEWORD_THRESHOLD} hold={WAKEWORD_HOLD_CHUNKS} chunk={WAKEWORD_CHUNK_SAMPLES}")
    print(f"[WAKEWORD] flush_chunks={WAKEWORD_FLUSH_CHUNKS}")
    print(f"[BRAIN] local=ollama:{LOCAL_MODEL_NAME} host={OLLAMA_HOST}")
    if _has_openai_key() and OpenAI is not None:
        print(f"[BRAIN] openai enabled model={OPENAI_CHAT_MODEL}")
    else:
        print("[BRAIN] openai disabled (no key and/or sdk) — local only")

    awake = False

    try:
        while True:
            if not awake:
                if START_MODE == "enter":
                    s = input("\nPress ENTER to wake, or type 'q' then ENTER to quit: ").strip().lower()
                    if s == "q":
                        print("Quitting.")
                        break
                else:
                    wait_for_wakeword(oww, ux)

                awake = True
                print("\n✅ Awake. Say 'thank you rin' to go idle.")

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
                continue

            if not text:
                _set_state(ux, UXState.IDLE)
                continue

            intent = classify_intent(text)

            # hard control commands
            if intent.route == "command" and intent.name == "sleep":
                response = "Okay. Going idle."
                print(f"\nRIN: {response}")
                speak_with_barge_in(tts, response, ux)
                awake = False
                _set_state(ux, UXState.IDLE)
                continue

            if intent.route == "command" and intent.name == "stt_mode":
                desired = intent.slots.get("mode", "local")
                desired_mode = "local" if desired == "local" else "cloud"
                if desired_mode == stt_mode:
                    response = f"Already using {_stt_mode_label(stt_mode)}."
                else:
                    try:
                        stt_mode = desired_mode
                        stt = safe_switch_stt(stt, stt_mode)
                        response = f"Switched STT to {_stt_mode_label(stt_mode)}."
                    except Exception as e:
                        print(f"\n[STT SWITCH ERROR] {e}")
                        stt_mode = "local"
                        stt = safe_switch_stt(stt, stt_mode)
                        response = "I couldn't switch to cloud STT. Staying on local Whisper."

                print(f"\nRIN: {response}")
                speak_with_barge_in(tts, response, ux)
                _set_state(ux, UXState.IDLE)
                continue

            if intent.route == "exit":
                response = "Okay — exiting."
                print(f"\nRIN: {response}")
                speak_with_barge_in(tts, response, ux)
                break

            # ✅ EVERYTHING ELSE goes to the brain
            response = handle_chat_hybrid(text)

            print(f"\n[INTENT] route={intent.route} name={intent.name} conf={intent.confidence:.2f} slots={intent.slots}")
            print(f"\nRIN: {response}")

            speak_with_barge_in(tts, response, ux)
            _set_state(ux, UXState.IDLE)

    finally:
        try:
            if stt is not None:
                stt.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
