# main.py
import os
import atexit
from datetime import datetime
from pathlib import Path

import queue
import time
import re
import threading
import wave
from typing import Dict, Any, Optional, Protocol, Tuple, List
from enum import Enum, auto

import numpy as np
import sounddevice as sd
import webrtcvad
from openwakeword.model import Model as OWWModel

from dotenv import load_dotenv
load_dotenv()

from config import (
    SAMPLE_RATE, FRAME_MS, FRAME_SAMPLES,
    VAD_MODE, AUDIO_INPUT_GAIN,
    START_SPEECH_FRAMES, START_RMS_THRESHOLD,
    END_RMS_SILENCE, END_SILENCE_FRAMES, MIN_TURN_FRAMES, MAX_TURN_SECONDS,
    EOT_SCORE_THRESHOLD, EOT_CONSECUTIVE_FRAMES, EOT_MIN_SILENCE_FRAMES,
    POST_WAKE_IGNORE_MS,
    RMS_PRINT_HZ,
    STT_DEBUG_SAVE_WAV, STT_DEBUG_DIR,
    WAKEWORD_CHUNK_SAMPLES, WAKEWORD_THRESHOLD, WAKEWORD_HOLD_CHUNKS, WAKEWORD_COOLDOWN_SEC,
    WAKEWORD_MODEL_PATH, WAKEWORD_INFERENCE, START_MODE,
    WAKEWORD_FLUSH_CHUNKS,
    DEFAULT_STT_MODE, ALLOW_CLOUD_FALLBACK,
    LOCAL_WHISPER_MODEL_SIZE, LOCAL_WHISPER_LANGUAGE, LOCAL_WHISPER_DEVICE, LOCAL_WHISPER_COMPUTE_TYPE,
    LOCAL_WHISPER_BEAM_SIZE, LOCAL_WHISPER_VAD_FILTER, LOCAL_WHISPER_CONDITION_ON_PREV, LOCAL_WHISPER_TEMPERATURE,
    LOCAL_WHISPER_CPU_FALLBACK, LOCAL_WHISPER_CPU_FALLBACK_COMPUTE, LOCAL_WHISPER_CPU_FALLBACK_MIN_SECONDS,
    OPENAI_REALTIME_STT_MODEL, OPENAI_REALTIME_TIMEOUT_S,
    DEFAULT_CHAT_MODE,
    BARGE_RMS_THRESHOLD, BARGE_HOLD_FRAMES,
    ROUTER_LOCAL_MAX_CHARS, ROUTER_FORCE_OPENAI_WORDS,
    OPENAI_CHAT_MODEL, OPENAI_STORE,
    OLLAMA_HOST, OLLAMA_AUTO_START, OLLAMA_AUTO_PULL, OLLAMA_KEEP_ALIVE, OLLAMA_NUM_CTX, OLLAMA_TEMPERATURE, OLLAMA_REPEAT_PENALTY, LOCAL_MODEL_NAME, LOCAL_VISION_MODEL,
    OLLAMA_WARMUP, OLLAMA_IDLE_UNLOAD_SECONDS,
    BRAIN_FALLBACK_TO_CLOUD, PRINT_ROUTER_DEBUG,
    MEMORY_ENABLED, MEMORY_DB_DIR, MEMORY_BACKEND, MEMORY_SQLITE_PATH,
    DEFAULT_USER_ID,
    MEMORY_READ_ENABLED, MEMORY_WRITE_ENABLED,
    TOOLS_ENABLED, TOOLS_AUDIT_DIR, TOOLS_ALLOW_DELETE,
    TOOLS_RATE_LIMIT_PER_MIN, TOOLS_MIN_VOICE_SCORE,
    VOICE_ID_ENABLED, VOICE_DB_DIR, VOICE_MATCH_THRESHOLD, VOICE_MIN_SECONDS,
    VOICE_ENROLL_MIN_SECONDS, VOICE_ENROLL_PHRASES,
    BARGE_IN_MIN_VOICE_SCORE, VOICE_EMB_HISTORY, VOICE_EMB_UPDATE_MIN_SCORE,
    VOICE_UNKNOWN_CONFIRM_COUNT, VOICE_EMBED_BACKEND, VOICE_EMBED_MODEL, VOICE_EMBED_DEVICE,
    VOICE_DB_CLEAR_ON_START,
    VOICE_MATCH_THRESHOLD_ECAPA, TOOLS_MIN_VOICE_SCORE_ECAPA,
    VOICE_MATCH_THRESHOLD_MAX, VOICE_MATCH_THRESHOLD_MAX_ECAPA,
    VOICE_MATCH_THRESHOLD_GUARD, VOICE_MATCH_THRESHOLD_GUARD_ECAPA,
    VOICE_CALIB_SIGMA,
    LOG_RETENTION_DAYS, LOG_MAX_FILES, MEMORY_VACUUM_ON_START, VOICE_VACUUM_ON_START,
    LOG_ARCHIVE_ENABLED, LOG_ARCHIVE_DIR,
    TOOL_COOLDOWN_HEAVY_SECONDS,
    AGC_ENABLED, AGC_TARGET_RMS, AGC_ADAPT_RATE,
    VAD_ADAPTIVE_ENABLED, VAD_BG_WINDOW, VAD_BG_MULTIPLIER,
    IDENTITY_MAP_PATH,
    CONVERSATION_NUDGE_SILENCE_SEC,
    CONVERSATION_NUDGE_COOLDOWN_SEC,
    BACKCHANNEL_CONFIDENCE_THRESHOLD,
    ENABLE_SPEECH_EFFECTS,
)

from local_stt_faster_whisper import FasterWhisperSTT
from realtime_stream_stt import RealtimeSTTStreamer
from tts_backend import TTS

from memory import MemoryStore, get_memory_store
from nlu.parser import normalize_text, nlu_parse
from contracts import RuntimeState, NLUResult, new_trace_id
from runtime.text_utils import is_affirmation as _is_affirmation, is_negation as _is_negation

from brains.orchestrator import BrainKnobs, build_brain_callers
from runtime.streaming_tts import StreamingSentenceCallback, StreamingTTSConfig
from audio.playback import start_playback_worker, SENTINEL_DONE
from brains.local_brain import OllamaConfig, unload_model
from voice import VoiceRecognizer, VoiceProfileStore, VoiceProfile
from tools import (
    ToolAuditLogger,
    ToolExecutor,
    build_default_registry,
    ToolPermissions,
    default_permissions,
)
from runtime.text_turn import process_text_turn, TurnResult
from runtime.identity import IdentityMap
from runtime import session_log
from runtime.session_log import _cleanup_logs
from runtime.session import add_turn_to_history as session_add_turn_to_history
from runtime.conversation_manager import (
    ConversationContext,
    decide_interjection,
    should_use_backchannel,
    is_rin_question,
)
# Centralized Ollama coordinator (replaces scattered activity globals)
from brains.ollama_coordinator import OllamaCoordinator
_ollama_coord = OllamaCoordinator()
_ollama_warm_lock = threading.Lock()

# Conversation manager: per-user context for Neuro-style turn-taking
_conversation_context_by_user: Dict[str, ConversationContext] = {}


def _touch_ollama_activity() -> None:
    _ollama_coord.touch()
# Ensure Ollama model is unloaded on exit (CLI only)
def _unload_ollama_on_exit() -> None:
    if not _ollama_coord.model_loaded:
        return
    for model_name in (LOCAL_MODEL_NAME, LOCAL_VISION_MODEL):
        cfg = OllamaConfig(
            host=OLLAMA_HOST,
            model=model_name,
            auto_start=False,
            auto_pull=False,
            keep_alive=OLLAMA_KEEP_ALIVE or None,
            num_ctx=OLLAMA_NUM_CTX,
        )
        unload_model(cfg)
    _ollama_coord.mark_unloaded()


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
        sample_rate=SAMPLE_RATE,
        fallback_to_cpu=LOCAL_WHISPER_CPU_FALLBACK,
        fallback_compute_type=LOCAL_WHISPER_CPU_FALLBACK_COMPUTE,
        fallback_min_seconds=LOCAL_WHISPER_CPU_FALLBACK_MIN_SECONDS,
    )
    stt.start()
    return stt


def make_cloud_realtime_stt() -> STTBackend:
    stt = RealtimeSTTStreamer(
        language="en",
        model=OPENAI_REALTIME_STT_MODEL,
        timeout_s=OPENAI_REALTIME_TIMEOUT_S,
    )
    stt.start()
    return stt


def _stt_mode_label(mode: str) -> str:
    return "LOCAL (Whisper)" if mode == "local" else "CLOUD (OpenAI Realtime)"


def _extract_name(text: str) -> str:
    s = normalize_text(text)
    if not s:
        return ""
    s = re.sub(r"^(this is|it's|it is|i am|im|i'm|my name is|name is)\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^(still|just)\s+", "", s, flags=re.IGNORECASE)
    parts = re.split(r"\b(?:but|and|please|thanks|thank you|kindly)\b", s, maxsplit=1, flags=re.IGNORECASE)
    s = parts[0]
    s = re.sub(r"[^a-zA-Z0-9'\- ]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _average_embeddings(embs: List[np.ndarray]) -> Optional[np.ndarray]:
    items = [e for e in embs if isinstance(e, np.ndarray) and e.size > 0]
    if not items:
        return None
    try:
        return np.mean(np.stack(items), axis=0)
    except Exception:
        return items[0]


# =========================
# One-turn capture
# =========================
def capture_one_turn(
    stt: STTBackend,
    ux: Dict[str, Any],
    *,
    allow_barge_in: bool,
    max_idle_sec: float = 0.0,
) -> Tuple[str, np.ndarray]:
    """Capture one voice turn. If max_idle_sec > 0 and no speech starts within that time, returns ("", empty)."""
    ignore_until = time.time() + (POST_WAKE_IGNORE_MS / 1000.0)
    vad = webrtcvad.Vad(VAD_MODE)

    in_speech = False
    speech_run = 0
    silence_run = 0
    eot_consecutive = 0
    turn_start_time = None
    total_turn_frames = 0
    any_audio_sent = False
    listen_start_time = time.time()

    _set_state(ux, UXState.LISTENING)
    ux["turn_end_perf"] = None

    last_rms_print_t = 0.0
    rms_print_period = 1.0 / max(1.0, RMS_PRINT_HZ)

    captured_frames: List[np.ndarray] = []
    agc_gain = 1.0
    bg_rms = float(START_RMS_THRESHOLD)
    bg_rms_samples: List[float] = []

    def process_frame(frame_int16: np.ndarray, *, raw_rms: Optional[float] = None):
        nonlocal in_speech, speech_run, silence_run, eot_consecutive
        nonlocal turn_start_time, total_turn_frames, any_audio_sent, last_rms_print_t, bg_rms, bg_rms_samples

        rms = _rms_int(frame_int16)
        bg_sample = float(raw_rms) if raw_rms is not None else float(rms)

        now = time.time()
        if now - last_rms_print_t >= rms_print_period:
            print(f"RMS={rms:<5d}  in_speech={in_speech}  silence_run={silence_run:<3d}", end="\r", flush=True)
            last_rms_print_t = now

        vad_says_speech = vad.is_speech(frame_int16.tobytes(), SAMPLE_RATE)
        if VAD_ADAPTIVE_ENABLED:
            should_track_bg = False
            if not in_speech:
                should_track_bg = True
            elif rms < bg_rms * 1.2:
                should_track_bg = True
            if should_track_bg:
                bg_rms_samples.append(bg_sample)
                if len(bg_rms_samples) > max(1, VAD_BG_WINDOW):
                    bg_rms_samples.pop(0)
                if len(bg_rms_samples) >= 5:
                    bg_rms = float(np.percentile(bg_rms_samples, 50))
        start_thresh = START_RMS_THRESHOLD
        end_thresh = END_RMS_SILENCE
        if VAD_ADAPTIVE_ENABLED and bg_rms_samples:
            adaptive = bg_rms * float(VAD_BG_MULTIPLIER)
            start_thresh = max(START_RMS_THRESHOLD, adaptive)
            adaptive_end = bg_rms * 1.1
            end_thresh = max(END_RMS_SILENCE, min(adaptive_end, END_RMS_SILENCE * 2.0))
        start_is_speech = vad_says_speech and (rms >= start_thresh)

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
            elif max_idle_sec > 0 and (time.time() - listen_start_time) > max_idle_sec:
                print("\n--- IDLE TIMEOUT (no speech) ---")
                raise sd.CallbackStop()
            return

        stt.append_frame_16k(frame_int16)
        captured_frames.append(frame_int16.copy())
        any_audio_sent = True
        total_turn_frames += 1

        rms_ratio = rms / max(bg_rms, 1.0) if VAD_ADAPTIVE_ENABLED else 1.0
        is_low_energy = rms < end_thresh or (VAD_ADAPTIVE_ENABLED and rms_ratio < 1.2)
        end_effective_speech = vad_says_speech and not is_low_energy
        silence_run = 0 if end_effective_speech else (silence_run + 1)

        # EOT (end-of-turn) probability: end when score high for N consecutive frames
        if total_turn_frames >= MIN_TURN_FRAMES and silence_run >= EOT_MIN_SILENCE_FRAMES:
            eot_score = min(1.0, float(silence_run) / 10.0)
            if eot_score >= EOT_SCORE_THRESHOLD:
                eot_consecutive += 1
            else:
                eot_consecutive = 0
        else:
            eot_consecutive = 0

        if (
            (total_turn_frames >= MIN_TURN_FRAMES and eot_consecutive >= EOT_CONSECUTIVE_FRAMES)
            or (total_turn_frames >= MIN_TURN_FRAMES and silence_run >= END_SILENCE_FRAMES)
        ):
            ux["turn_end_perf"] = time.perf_counter()
            print("\n--- TURN END (silence/EOT) ---")
            raise sd.CallbackStop()

        if turn_start_time and (time.time() - turn_start_time) > MAX_TURN_SECONDS:
            ux["turn_end_perf"] = time.perf_counter()
            print("\n--- TURN END (max duration) ---")
            raise sd.CallbackStop()

    def callback(indata, frames, time_info, status):
        nonlocal ignore_until, agc_gain
        if time.time() < ignore_until:
            return
        if status:
            print("\nAudio status:", status)

        audio = indata[:, 0]
        if indata.dtype != np.int16:
            audio = (audio * 32767.0).astype(np.int16)

        raw_rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
        base = AUDIO_INPUT_GAIN
        if AGC_ENABLED:
            if raw_rms > 1.0:
                desired = float(AGC_TARGET_RMS) / raw_rms
                agc_gain = agc_gain + (AGC_ADAPT_RATE * (desired - agc_gain))
                agc_gain = max(0.1, min(10.0, agc_gain))
        gain = base * (agc_gain if AGC_ENABLED else 1.0)
        if gain != 1.0:
            audio = np.clip(audio.astype(np.float32) * gain, -32768, 32767).astype(np.int16)

        if len(audio) != FRAME_SAMPLES:
            for i in range(0, len(audio) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
                chunk = audio[i: i + FRAME_SAMPLES]
                chunk_rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
                process_frame(chunk, raw_rms=chunk_rms)
            return

        process_frame(audio, raw_rms=raw_rms)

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
        print("\nNo speech detected. Try again.")
        return "", np.array([], dtype=np.int16)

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

    if allow_barge_in:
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

    # Always wait for transcription to finish (barge-in or not)
    done_waiting.wait()

    if "error" in stt_result:
        raise stt_result["error"]

    final_text = normalize_text(stt_result.get("text", ""))
    print(f"\nFINAL: {final_text}")
    if not final_text:
        print("[STT] Empty transcript. Consider lowering RIN_VAD_* thresholds or increasing RIN_INPUT_GAIN.")

    ct = stt_result.get("commit_to_final_s")
    if ct is not None:
        print(f"[LATENCY] commit→final: {ct:.3f}s")

    if ux.get("turn_end_perf") is not None:
        print(f"[LATENCY] end-of-speech→final: {time.perf_counter() - ux['turn_end_perf']:.3f}s")

    if captured_frames:
        full_audio = np.concatenate(captured_frames)
    else:
        full_audio = np.array([], dtype=np.int16)

    if full_audio.size > 0:
        rms_mean = float(np.sqrt(np.mean(full_audio.astype(np.float32) ** 2)))
        rms_max = int(np.max(np.abs(full_audio)))
        dur_s = full_audio.size / float(SAMPLE_RATE)
        print(f"[STT] captured_samples={full_audio.size} duration_s={dur_s:.2f} rms_mean={rms_mean:.1f} rms_max={rms_max}")
    else:
        print("[STT] captured_samples=0 (no audio frames)")

    if STT_DEBUG_SAVE_WAV and full_audio.size > 0 and not final_text:
        out_dir = Path(STT_DEBUG_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"stt_empty_{ts}.wav"
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(full_audio.tobytes())
        print(f"[STT] saved debug audio to {out_path}")

    return final_text, full_audio


# =========================
# TTS speak with barge-in
# =========================
def speak_with_barge_in(tts: TTS, text: str, ux: Dict[str, Any], *, allow_barge_in: bool) -> None:
    _set_state(ux, UXState.SPEAKING)
    stop_evt = threading.Event()

    def speak_call():
        try:
            try:
                tts.speak(text, stop_event=stop_evt)
            except TypeError as e:
                msg = str(e)
                if "unexpected keyword argument" in msg and "stop_event" in msg:
                    if PRINT_ROUTER_DEBUG:
                        print("[TTS] stop_event unsupported; retrying without it")
                    tts.speak(text)
                else:
                    raise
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

    if allow_barge_in:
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
    else:
        tts_thread.join()


from runtime.backchannel import backchannel_reply as _backchannel_reply


# =========================
# Main loop
# =========================
def main():
    print("Rin PoC V3 — Final fixes applied")
    print(f"Start mode: {START_MODE}")

    # Clean up stale TTS wav files from previous sessions
    _cli_tts = Path("cli_tts")
    if _cli_tts.is_dir():
        _stale = list(_cli_tts.glob("tts_*.wav"))
        if _stale:
            for f in _stale:
                try:
                    f.unlink()
                except Exception:
                    pass
            print(f"[TTS] cleaned up {len(_stale)} stale wav files from cli_tts/")

    log_path = session_log._init_session_log()
    if log_path:
        print(f"[SESSION LOG] Writing to: {log_path}")

    ux = {"state": UXState.IDLE}

    identity_map = IdentityMap(MEMORY_SQLITE_PATH, legacy_json_path=IDENTITY_MAP_PATH)

    state = RuntimeState(
        user_id=identity_map.resolve(transport="local", local_voice_id=DEFAULT_USER_ID),
        stt_mode=DEFAULT_STT_MODE,
        chat_mode=DEFAULT_CHAT_MODE,
        memory_write_enabled=MEMORY_WRITE_ENABLED,
        memory_read_enabled=MEMORY_READ_ENABLED,
    )

    def _allow_barge_in_for_user(user_id: str) -> bool:
        if (user_id or "").strip().lower() != "nathan":
            return False
        if not VOICE_ID_ENABLED:
            return True
        score = state.recognized_voice_score
        return (score is not None) and (score >= BARGE_IN_MIN_VOICE_SCORE)

    def _voice_threshold(kind: str) -> float:
        is_ecapa = bool(voice_recognizer and voice_recognizer.backend_name() == "ecapa")
        if kind == "match":
            return VOICE_MATCH_THRESHOLD_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD
        if kind == "max":
            return VOICE_MATCH_THRESHOLD_MAX_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD_MAX
        if kind == "guard":
            return VOICE_MATCH_THRESHOLD_GUARD_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD_GUARD
        if kind == "tools":
            return TOOLS_MIN_VOICE_SCORE_ECAPA if is_ecapa else TOOLS_MIN_VOICE_SCORE
        raise ValueError("unknown_threshold_kind")

    def _calibrated_threshold(prof: VoiceProfile, *, kind: str) -> float:
        base = _voice_threshold(kind)
        if prof.calib_mean is None or prof.calib_std is None:
            return base
        if kind == "match":
            thresh = prof.calib_mean - (VOICE_CALIB_SIGMA * prof.calib_std)
            return max(base, float(thresh))
        if kind == "guard":
            thresh = (prof.calib_mean - (VOICE_CALIB_SIGMA * prof.calib_std)) - 0.05
            return max(base, float(thresh))
        if kind == "max":
            thresh = (prof.calib_mean - (VOICE_CALIB_SIGMA * prof.calib_std)) + 0.05
            return max(base, float(thresh))
        return base

    def _allow_tools_for_user(user_id: str) -> bool:
        if (user_id or "").strip().lower() != "nathan":
            return False
        if not VOICE_ID_ENABLED:
            return True
        score = state.recognized_voice_score
        threshold = state.recognized_voice_threshold or _voice_threshold("tools")
        return (score is not None) and (score >= threshold)

    def make_stt(mode: str) -> STTBackend:
        return make_local_stt() if mode == "local" else make_cloud_realtime_stt()

    def safe_switch_stt(current: Optional[STTBackend], new_mode: str) -> STTBackend:
        s = make_stt(new_mode)
        if current is not None:
            try:
                current.close()
            except Exception:
                pass
        print(f"\n[STT] Active backend: {_stt_mode_label(new_mode)}")
        return s

    stt: Optional[STTBackend] = None
    stt = safe_switch_stt(stt, state.stt_mode)

    tts = TTS()

    oww = make_wakeword_model()
    if WAKEWORD_MODEL_PATH:
        print(f"[WAKEWORD] Using custom model: {WAKEWORD_MODEL_PATH}")
    print(f"[WAKEWORD] Models loaded: {list(oww.models.keys())}")
    print(f"[WAKEWORD] threshold={WAKEWORD_THRESHOLD} hold={WAKEWORD_HOLD_CHUNKS} chunk={WAKEWORD_CHUNK_SAMPLES}")
    print(f"[WAKEWORD] flush_chunks={WAKEWORD_FLUSH_CHUNKS}")

    brain_knobs = BrainKnobs(
        force_openai_words=ROUTER_FORCE_OPENAI_WORDS,
        local_max_chars=ROUTER_LOCAL_MAX_CHARS,
        ollama_host=OLLAMA_HOST,
        local_model_name=LOCAL_MODEL_NAME,
        ollama_auto_start=OLLAMA_AUTO_START,
        ollama_auto_pull=OLLAMA_AUTO_PULL,
        ollama_keep_alive=OLLAMA_KEEP_ALIVE or None,
        ollama_num_ctx=OLLAMA_NUM_CTX,
        ollama_temperature=OLLAMA_TEMPERATURE,
        ollama_repeat_penalty=OLLAMA_REPEAT_PENALTY,
        openai_chat_model=OPENAI_CHAT_MODEL,
        openai_store=OPENAI_STORE,
        local_vision_model=LOCAL_VISION_MODEL,
        fallback_to_cloud=BRAIN_FALLBACK_TO_CLOUD,
        print_router_debug=PRINT_ROUTER_DEBUG,
    )

    print(f"[BRAIN] local=ollama:{LOCAL_MODEL_NAME} host={OLLAMA_HOST}")
    print(f"[BRAIN] openai_model={OPENAI_CHAT_MODEL} fallback={BRAIN_FALLBACK_TO_CLOUD}")

    mem_store = get_memory_store(backend=MEMORY_BACKEND, root_dir=MEMORY_DB_DIR, sqlite_path=MEMORY_SQLITE_PATH)
    if PRINT_ROUTER_DEBUG:
        try:
            import inspect
            print(f"[MEMORY] store_source={inspect.getsourcefile(MemoryStore)}")
        except Exception:
            pass
    if MEMORY_ENABLED and state.memory_read_enabled:
        mem_store.load_index(state.user_id)
        if MEMORY_VACUUM_ON_START:
            kept = mem_store.vacuum_all(keep_deleted=False, keep_provisional=True)
            print(f"[MEMORY] vacuumed total_kept={kept}")

    voice_store: Optional[VoiceProfileStore] = None
    voice_recognizer: Optional[VoiceRecognizer] = None
    if VOICE_ID_ENABLED:
        voice_store = VoiceProfileStore(MEMORY_SQLITE_PATH, legacy_dir=VOICE_DB_DIR)
        if VOICE_DB_CLEAR_ON_START:
            voice_store.clear_all()
            print("[VOICE] cleared voice_db on startup (re-enroll required)")
        voice_recognizer = VoiceRecognizer(
            min_seconds=VOICE_MIN_SECONDS,
            backend=VOICE_EMBED_BACKEND,
            model_name=VOICE_EMBED_MODEL,
            device=VOICE_EMBED_DEVICE,
        )
        if voice_recognizer.is_ready():
            print(f"[VOICE] enabled backend={voice_recognizer.backend_name()} db_dir={VOICE_DB_DIR}")
            if VOICE_EMBED_BACKEND == "ecapa" and voice_recognizer.backend_name() != "ecapa":
                err = voice_recognizer.load_error()
                print(f"[VOICE] ecapa_unavailable fallback=resemblyzer reason={err}")
            if VOICE_VACUUM_ON_START:
                kept = voice_store.compact()
                print(f"[VOICE] vacuumed profiles={kept}")
        else:
            err = voice_recognizer.load_error() if voice_recognizer else None
            print(f"[VOICE] disabled (missing dependencies) reason={err}")

    workspace_root = Path(__file__).resolve().parent
    tool_executor: Optional[ToolExecutor] = None
    if TOOLS_ENABLED:
        tool_registry = build_default_registry()
        tool_audit = ToolAuditLogger(log_dir=Path(TOOLS_AUDIT_DIR))
        _cleanup_logs(
            TOOLS_AUDIT_DIR,
            prefix="tool_calls_",
            max_age_days=LOG_RETENTION_DAYS,
            max_files=LOG_MAX_FILES,
            archive_enabled=LOG_ARCHIVE_ENABLED,
            archive_dir=LOG_ARCHIVE_DIR,
        )
        perms = default_permissions(workspace_root)
        if TOOLS_ALLOW_DELETE:
            perms = ToolPermissions(
                allowed_read_roots=perms.allowed_read_roots,
                allowed_write_roots=perms.allowed_write_roots,
                allow_delete=True,
                max_total_arg_bytes=perms.max_total_arg_bytes,
            )
        tool_executor = ToolExecutor(
            registry=tool_registry,
            permissions=perms,
            audit_logger=tool_audit,
            rate_limit_per_minute=TOOLS_RATE_LIMIT_PER_MIN if TOOLS_RATE_LIMIT_PER_MIN > 0 else None,
            cooldowns={
                "generate_image": TOOL_COOLDOWN_HEAVY_SECONDS,
                "analyze_screenshot": TOOL_COOLDOWN_HEAVY_SECONDS,
                "analyze_image": TOOL_COOLDOWN_HEAVY_SECONDS,
            },
        )
        print(f"[TOOLS] enabled audit_dir={TOOLS_AUDIT_DIR}")

    call_local, call_openai, call_local_stream, call_openai_stream, call_local_vision = build_brain_callers(knobs=brain_knobs)

    def _maybe_warm_ollama(*, reason: str = "") -> None:
        if not OLLAMA_WARMUP:
            return
        with _ollama_warm_lock:
            if _ollama_coord.model_loaded and _ollama_coord.idle_seconds < 5.0:
                return
            try:
                with _ollama_coord.chat_session():
                    _ = call_local("ping", "You are a system warmup. Reply with 'ok'.", {})
                msg = f"[OLLAMA] warmup complete ({reason})" if reason else "[OLLAMA] warmup complete"
                print(msg)
            except Exception as e:
                print(f"[OLLAMA] warmup failed: {e}")

    if OLLAMA_IDLE_UNLOAD_SECONDS > 0:
        def _idle_monitor():
            cfg = OllamaConfig(
                host=OLLAMA_HOST,
                model=LOCAL_MODEL_NAME,
                auto_start=OLLAMA_AUTO_START,
                auto_pull=OLLAMA_AUTO_PULL,
                keep_alive=OLLAMA_KEEP_ALIVE or None,
                num_ctx=OLLAMA_NUM_CTX,
            )
            while True:
                time.sleep(10.0)
                if _ollama_coord.model_loaded and _ollama_coord.idle_seconds >= float(OLLAMA_IDLE_UNLOAD_SECONDS):
                    unload_model(cfg)
                    _ollama_coord.mark_unloaded()
        threading.Thread(target=_idle_monitor, daemon=True).start()

    # --- Screen awareness background thread ---
    _screen_ctx = None
    _screen_stop = threading.Event()
    try:
        from config import (
            SCREEN_AWARENESS_ENABLED, SCREEN_CAPTURE_INTERVAL_SEC,
            SCREEN_VISION_MODEL, SCREEN_CHANGE_THRESHOLD,
            SCREEN_VISION_BACKEND, SCREEN_GAME_MODE,
            SCREEN_GAME_CAPTURE_SEC, SCREEN_GAME_VISION_BACKEND,
            SCREEN_VISION_MODEL_CLOUD,
        )
        _cli_game_mode = SCREEN_GAME_MODE

        if SCREEN_AWARENESS_ENABLED:
            from runtime.screen_awareness import ScreenContext, screen_awareness_loop
            from tools.builtins import set_screen_context
            _screen_ctx = ScreenContext()
            set_screen_context(_screen_ctx)

            def _is_rin_speaking() -> bool:
                return ux.get("state") == UXState.SPEAKING

            def _screen_thread():
                screen_awareness_loop(
                    context=_screen_ctx,
                    capture_interval_sec=SCREEN_CAPTURE_INTERVAL_SEC,
                    change_threshold=SCREEN_CHANGE_THRESHOLD,
                    vision_model=SCREEN_VISION_MODEL,
                    vision_backend=SCREEN_VISION_BACKEND,
                    ollama_host=OLLAMA_HOST,
                    is_speaking_fn=_is_rin_speaking,
                    is_awake_fn=lambda: awake,
                    ollama_coordinator=_ollama_coord,
                    stop_event=_screen_stop,
                    game_mode_fn=lambda: _cli_game_mode,
                    game_capture_sec=SCREEN_GAME_CAPTURE_SEC,
                    game_vision_backend=SCREEN_GAME_VISION_BACKEND,
                    vision_model_cloud=SCREEN_VISION_MODEL_CLOUD,
                )

            threading.Thread(target=_screen_thread, daemon=True).start()
            print(f"[SCREEN] Screen awareness started (model={SCREEN_VISION_MODEL}, backend={SCREEN_VISION_BACKEND}).")
    except Exception as _screen_err:
        print(f"[SCREEN] Screen awareness not available: {_screen_err}")

    awake = False

    try:
        while True:
            if not awake:
                if START_MODE == "enter":
                    s = input("\nPress ENTER to wake, or 'q' to quit: ").strip().lower()
                    if s == "q":
                        print("Quitting.")
                        break
                else:
                    wait_for_wakeword(oww, ux)

                awake = True
                _maybe_warm_ollama(reason="awake")
                print("\n✅ Awake.")

            try:
                ctx_pre = _conversation_context_by_user.get(state.user_id)
                idle_timeout = CONVERSATION_NUDGE_SILENCE_SEC if (ctx_pre and ctx_pre.pending_question) else 0.0
                _ollama_coord.user_turn_start()
                text, turn_audio = capture_one_turn(
                    stt,
                    ux,
                    allow_barge_in=_allow_barge_in_for_user(state.user_id),
                    max_idle_sec=idle_timeout,
                )
            except BargeInRestartSTT:
                _ollama_coord.user_turn_end()
                print("\n(Reinitializing STT after barge-in...)")
                stt = safe_switch_stt(stt, state.stt_mode)
                continue
            except Exception as e:
                _ollama_coord.user_turn_end()
                print(f"\n[STT ERROR] {e}")
                if state.stt_mode == "local" and ALLOW_CLOUD_FALLBACK:
                    print("\n[STT] Falling back to cloud...")
                    try:
                        state.stt_mode = "cloud"
                        stt = safe_switch_stt(stt, state.stt_mode)
                        continue
                    except Exception as e2:
                        print(f"\n[STT FALLBACK ERROR] {e2}")
                continue

            if not text:
                _ollama_coord.user_turn_end()
                ctx_listen = _conversation_context_by_user.setdefault(state.user_id, ConversationContext())
                interj_type, nudge_line = decide_interjection(
                    ctx_listen,
                    nudge_silence_sec=CONVERSATION_NUDGE_SILENCE_SEC,
                    cooldown_sec=CONVERSATION_NUDGE_COOLDOWN_SEC,
                )
                if interj_type in ("nudge", "continue_topic") and nudge_line.strip():
                    print(f"\nRIN (nudge): {nudge_line.strip()}")
                    speak_with_barge_in(tts, nudge_line.strip(), ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                    ctx_listen.set_rin_spoke(nudge_line.strip(), is_question=False)
                    ctx_listen.mark_silence_initiated()
                _set_state(ux, UXState.IDLE)
                continue

            # Voice recognition / enrollment
            # Voice enrollment doesn't use Ollama, so release the coordinator
            # to let screen awareness run during the enrollment dialogue.
            if VOICE_ID_ENABLED and voice_store and voice_recognizer and voice_recognizer.is_ready():
                if state.pending_voice_enroll:
                    _ollama_coord.user_turn_end()
                    pending = state.pending_voice_enroll
                    stage = pending.get("stage", "ask_name")
                    embeddings = list(pending.get("embeddings", []))
                    def _accept_match(prof: VoiceProfile, score_max: float, score_avg: float) -> bool:
                        t_avg = _calibrated_threshold(prof, kind="match")
                        t_max = _calibrated_threshold(prof, kind="max")
                        t_guard = _calibrated_threshold(prof, kind="guard")
                        return (score_avg >= t_avg) or (score_max >= t_max and score_avg >= t_guard)

                    def _audio_seconds() -> float:
                        if isinstance(turn_audio, np.ndarray) and turn_audio.size > 0:
                            return float(turn_audio.size) / float(SAMPLE_RATE)
                        return 0.0

                    if stage == "ask_name":
                        raw_name = _extract_name(text)
                        if not raw_name:
                            reply = "I didn't catch the name. Please say your name again."
                            print("\n[VOICE] enroll_retry")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue

                        if _audio_seconds() >= VOICE_MIN_SECONDS:
                            emb2 = voice_recognizer.embed(turn_audio)
                            if emb2 is not None:
                                embeddings.append(emb2)

                        existing = voice_store.find_by_name(raw_name)
                        if existing:
                            pending["pending_name"] = raw_name
                            pending["embeddings"] = embeddings
                            pending["stage"] = "verify_existing"
                            pending["existing_id"] = existing.user_id
                            state.pending_voice_enroll = pending
                            reply = f"I already have a voice profile for {existing.name}. Please say a short phrase so I can verify it's you."
                            print("\n[VOICE] verify_existing")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue

                        pending["pending_name"] = raw_name
                        pending["embeddings"] = embeddings
                        pending["stage"] = "confirm_new"
                        state.pending_voice_enroll = pending
                        reply = f"I heard '{raw_name}'. Should I create a new voice profile?"
                        print("\n[VOICE] enroll_confirm")
                        print(f"\nRIN (LOCAL): {reply}")
                        speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                        _set_state(ux, UXState.IDLE)
                        continue

                    if stage == "confirm_new":
                        if _is_negation(text):
                            state.pending_voice_enroll = None
                            state.unknown_voice_count = 0
                            reply = "Okay, I won't create a new profile."
                            print("\n[VOICE] enroll_cancelled")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue
                        if _is_affirmation(text):
                            pending["stage"] = "capture_phrase"
                            pending["remaining"] = max(1, int(VOICE_ENROLL_PHRASES))
                            state.pending_voice_enroll = pending
                            reply = "Great. Please say a short phrase so I can learn your voice."
                            print("\n[VOICE] enroll_phrase")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue
                        reply = "Please say yes or no."
                        print("\n[VOICE] enroll_confirm_retry")
                        print(f"\nRIN (LOCAL): {reply}")
                        speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                        _set_state(ux, UXState.IDLE)
                        continue

                    if stage == "capture_phrase":
                        if _audio_seconds() < VOICE_ENROLL_MIN_SECONDS:
                            reply = "Please speak a little longer so I can capture your voice."
                            print("\n[VOICE] enroll_phrase_retry")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue
                        emb2 = voice_recognizer.embed(turn_audio)
                        if emb2 is not None:
                            embeddings.append(emb2)
                        remaining = int(pending.get("remaining", 1))
                        remaining = max(0, remaining - 1)
                        pending["remaining"] = remaining
                        pending["embeddings"] = embeddings
                        if remaining > 0:
                            state.pending_voice_enroll = pending
                            reply = f"Thanks. Please say another phrase ({remaining} more)."
                            print("\n[VOICE] enroll_phrase")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue

                        emb_avg = _average_embeddings(embeddings)
                        if emb_avg is None:
                            reply = "I couldn't capture a clear voiceprint. Please try again."
                            print("\n[VOICE] enroll_failed")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue

                        raw_name = pending.get("pending_name", "")
                        prof = voice_store.add_profile(raw_name, emb_avg)
                        state.user_id = prof.user_id
                        state.recognized_voice_id = prof.user_id
                        state.recognized_voice_score = 1.0
                        state.unknown_voice_count = 0
                        state.pending_voice_enroll = None
                        mem_store.load_index(state.user_id)
                        reply = f"Nice to meet you, {prof.name}. I'll remember your voice."
                        print(f"\n[VOICE] enrolled user_id={prof.user_id}")
                        print(f"\nRIN (LOCAL): {reply}")
                        speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                        _set_state(ux, UXState.IDLE)
                        continue

                    if stage == "verify_existing":
                        if _audio_seconds() < VOICE_ENROLL_MIN_SECONDS:
                            reply = "Please speak a little longer so I can verify your voice."
                            print("\n[VOICE] verify_existing_retry")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue
                        emb2 = voice_recognizer.embed(turn_audio)
                        if emb2 is not None:
                            embeddings.append(emb2)
                        emb_avg = _average_embeddings(embeddings)
                        existing_id = pending.get("existing_id")
                        if emb_avg is None or not existing_id:
                            reply = "I couldn't verify that voice. Please try again."
                            print("\n[VOICE] verify_existing_failed")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue
                        match = voice_store.match(emb_avg)
                        if match:
                            prof, score_max, score_avg = match
                            if prof.user_id == existing_id and _accept_match(prof, score_max, score_avg):
                                voice_store.merge_embedding(prof.user_id, emb_avg, max_history=VOICE_EMB_HISTORY)
                                state.user_id = prof.user_id
                                state.recognized_voice_id = prof.user_id
                                state.recognized_voice_score = float(score_avg)
                                state.recognized_voice_threshold = _calibrated_threshold(prof, kind="match")
                                state.unknown_voice_count = 0
                                state.pending_voice_enroll = None
                                mem_store.load_index(state.user_id)
                                reply = f"Welcome back, {prof.name}."
                                print(f"\n[VOICE] verified_existing user_id={prof.user_id} avg={score_avg:.3f} max={score_max:.3f}")
                                print(f"\nRIN (LOCAL): {reply}")
                                speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                                _set_state(ux, UXState.IDLE)
                                continue
                        state.pending_voice_enroll = None
                        state.unknown_voice_count = 0
                        reply = "I have a profile for that name, but the voice didn't match. I can't grant access."
                        print("\n[VOICE] verify_existing_mismatch")
                        print(f"\nRIN (LOCAL): {reply}")
                        speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                        _set_state(ux, UXState.IDLE)
                        continue

                if isinstance(turn_audio, np.ndarray) and turn_audio.size > 0:
                    audio_seconds = float(turn_audio.size) / float(SAMPLE_RATE)
                    if audio_seconds < VOICE_MIN_SECONDS:
                        state.recognized_voice_score = None
                        # Not enough audio to update voice match; keep current user_id.
                        pass
                    else:
                        emb = voice_recognizer.embed(turn_audio)
                        if emb is not None:
                            match = voice_store.match(emb)
                            if match:
                                prof, score_max, score_avg = match
                                t_avg = _calibrated_threshold(prof, kind="match")
                                t_max = _calibrated_threshold(prof, kind="max")
                                t_guard = _calibrated_threshold(prof, kind="guard")
                            else:
                                prof, score_max, score_avg, t_avg, t_max, t_guard = None, None, None, None, None, None
                            accept = False
                            if prof and score_avg is not None and score_max is not None:
                                accept = (score_avg >= t_avg) or (score_max >= t_max and score_avg >= t_guard)
                            if accept:
                                state.user_id = identity_map.resolve(
                                    transport="local",
                                    local_voice_id=prof.user_id,
                                )
                                state.recognized_voice_id = prof.user_id
                                state.recognized_voice_score = float(score_avg)
                                state.recognized_voice_threshold = float(t_avg)
                                state.unknown_voice_count = 0
                                voice_store.update_last_seen(prof.user_id)
                                if score_max is not None and score_max >= VOICE_EMB_UPDATE_MIN_SCORE:
                                    voice_store.merge_embedding(prof.user_id, emb, max_history=VOICE_EMB_HISTORY)
                                mem_store.load_index(state.user_id)
                                print(f"[VOICE] matched user_id={prof.user_id} avg={score_avg:.3f} max={score_max:.3f} thr_avg={t_avg:.3f}")
                            else:
                                state.recognized_voice_score = None
                                state.recognized_voice_threshold = None
                                is_tool_confirm = state.pending_tool_call and (
                                    _is_affirmation(text) or _is_negation(text)
                                )
                                if not is_tool_confirm:
                                    state.unknown_voice_count += 1
                                    if state.unknown_voice_count >= VOICE_UNKNOWN_CONFIRM_COUNT:
                                        state.pending_voice_enroll = {
                                            "embeddings": [emb],
                                            "prompted_at": time.time(),
                                            "stage": "ask_name",
                                        }
                                        reply = "I don't recognize this voice. What's your name?"
                                        print("\n[VOICE] unknown_voice")
                                        print(f"\nRIN (LOCAL): {reply}")
                                        _ollama_coord.user_turn_end()
                                        speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                                        _set_state(ux, UXState.IDLE)
                                        continue
                                    print("\n[VOICE] unknown_voice_soft")

            ctx = _conversation_context_by_user.setdefault(state.user_id, ConversationContext())
            ctx.set_user_spoke(text)

            # Inject screen context into runtime state
            if _screen_ctx is not None and not _screen_ctx.is_stale(max_age_sec=60):
                state.screen_context = _screen_ctx.to_context_string()
            else:
                state.screen_context = None

            trace_id = new_trace_id()
            nlu = nlu_parse(text, trace_id=trace_id)

            _use_streaming = True
            _stream_cancel = threading.Event()
            _audio_q: queue.Queue = queue.Queue()
            # Detect emotional tone for this utterance
            from runtime.conversation_manager import detect_emotional_tone
            _detected_tone = detect_emotional_tone(text)

            _stream_callback = StreamingSentenceCallback(
                synthesize_fn=tts.synthesize_to_file,
                audio_queue=_audio_q,
                config=StreamingTTSConfig(
                    enable_speech_effects=ENABLE_SPEECH_EFFECTS,
                    enable_reactions=True,
                    tone_name=_detected_tone.name,
                ),
                cancel_flag=_stream_cancel.is_set,
            )

            # Start playback worker NOW — it blocks on the queue until
            # the on_sentence callback puts WAV files.  This means audio
            # starts playing as soon as the first sentence is synthesized,
            # while the LLM is still generating the rest.
            _playback_thread = start_playback_worker(
                _audio_q, _stream_cancel, cleanup=True,
            )

            if nlu.actions:
                turn_result = process_text_turn(
                    text=text,
                    state=state,
                    mem_store=mem_store,
                    tool_executor=tool_executor,
                    voice_store=voice_store,
                    voice_recognizer=voice_recognizer,
                    brain_knobs=brain_knobs,
                    call_local=call_local,
                    call_openai=call_openai,
                    call_local_stream=call_local_stream,
                    call_openai_stream=call_openai_stream,
                    stt=stt,
                    tts=tts,
                    allow_tools_for_user=_allow_tools_for_user,
                    set_stt_callback=safe_switch_stt,
                    allow_voice_enroll=True,
                    nlu_parse_fn=nlu_parse,
                    on_sentence=_stream_callback,
                )
            elif should_use_backchannel(nlu.confidence, threshold=BACKCHANNEL_CONFIDENCE_THRESHOLD):
                _use_streaming = False
                reply_bc = _backchannel_reply(text, call_local, call_openai)
                session_add_turn_to_history(state.user_id, text, reply_bc)
                turn_result = TurnResult(reply=reply_bc)
                if PRINT_ROUTER_DEBUG:
                    print("[CONV] backchannel reply (low intent confidence)")
            else:
                turn_result = process_text_turn(
                    text=text,
                    state=state,
                    mem_store=mem_store,
                    tool_executor=tool_executor,
                    voice_store=voice_store,
                    voice_recognizer=voice_recognizer,
                    brain_knobs=brain_knobs,
                    call_local=call_local,
                    call_openai=call_openai,
                    call_local_stream=call_local_stream,
                    call_openai_stream=call_openai_stream,
                    stt=stt,
                    tts=tts,
                    allow_tools_for_user=_allow_tools_for_user,
                    set_stt_callback=safe_switch_stt,
                    allow_voice_enroll=True,
                    nlu_parse_fn=nlu_parse,
                    on_sentence=_stream_callback,
                )

            _touch_ollama_activity()
            # NOTE: user_turn_end() is deferred until AFTER audio playback
            # so screen awareness can't sneak in a vision request while
            # Rin is still speaking.

            reply = turn_result.reply

            if _use_streaming and _stream_callback.sentence_count > 0:
                # Wait for the synthesis worker to finish converting all
                # queued sentences to WAV, then signal playback to drain.
                _stream_callback.finish()
                _audio_q.put(SENTINEL_DONE)
                _set_state(ux, UXState.SPEAKING)
                if PRINT_ROUTER_DEBUG:
                    print(f"[STREAM] streamed {_stream_callback.sentence_count} sentence(s)")

                if _allow_barge_in_for_user(state.user_id):
                    _monitor_stop = threading.Event()

                    def _stop_when_playback_done():
                        _playback_thread.join()
                        _monitor_stop.set()

                    threading.Thread(target=_stop_when_playback_done, daemon=True).start()
                    _monitor_barge_in_blocking(
                        stop_event=_monitor_stop,
                        on_barge_in=lambda: _stream_cancel.set(),
                        state_label="speaking",
                    )
                else:
                    _playback_thread.join()
            else:
                # No sentences were streamed (backchannel, early return, error)
                # — shut down the idle playback worker and use the old path.
                _stream_callback.finish()
                _audio_q.put(SENTINEL_DONE)
                _playback_thread.join()
                if PRINT_ROUTER_DEBUG:
                    print("[STREAM] fallback to speak_with_barge_in")
                speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))

            # Now that audio playback is complete, release the coordinator
            _ollama_coord.user_turn_end()

            ctx.set_rin_spoke(reply, is_question=is_rin_question(reply))
            ctx.set_rin_finished_speaking()
            _set_state(ux, UXState.IDLE)

            if turn_result.should_sleep:
                awake = False
                continue

            if turn_result.should_exit:
                break

    finally:
        try:
            if stt is not None:
                stt.close()
        except Exception:
            pass
        try:
            session_log.flush_session_log()
        except Exception:
            pass


if __name__ == "__main__":
    atexit.register(_unload_ollama_on_exit)
    main()