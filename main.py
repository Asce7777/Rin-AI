# main.py
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import queue
import time
import re
import threading
import wave
from typing import Callable, Dict, Any, Optional, Protocol, Tuple, List
from enum import Enum, auto

import numpy as np
import sounddevice as sd

try:
    import webrtcvad
except ImportError as _e:
    raise ImportError(
        "webrtcvad is required for voice activity detection but is not installed.\n"
        "Install project dependencies with:\n"
        "    pip install -r requirements.txt\n"
        "(On Windows, if webrtcvad fails to build from source, use "
        "`pip install webrtcvad-wheels`.)"
    ) from _e

try:
    from openwakeword.model import Model as OWWModel
except ImportError as _e:
    raise ImportError(
        "openwakeword is required for wake-word detection but is not installed.\n"
        "Install project dependencies with:\n"
        "    pip install -r requirements.txt"
    ) from _e

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    # python-dotenv is optional; if it's missing we just rely on the
    # ambient environment (and PyInstaller-style bundles that have no .env).
    pass

from config import (
    SAMPLE_RATE, FRAME_SAMPLES,
    VAD_MODE, AUDIO_INPUT_GAIN, MIC_AUDIO_PROFILE,
    START_SPEECH_FRAMES, START_RMS_THRESHOLD,
    END_RMS_SILENCE, END_SILENCE_FRAMES, MIN_TURN_FRAMES, MAX_TURN_SECONDS,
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
    STT_HALLUCINATION_FILTER,
    OPENAI_REALTIME_STT_MODEL, OPENAI_REALTIME_TIMEOUT_S,
    DEFAULT_CHAT_MODE,
    OPENAI_CHAT_MODEL,
    OLLAMA_HOST, OLLAMA_AUTO_START, OLLAMA_AUTO_PULL, OLLAMA_KEEP_ALIVE, OLLAMA_NUM_CTX, LOCAL_MODEL_NAME,
    OLLAMA_WARMUP, OLLAMA_WARMUP_ON_START, OLLAMA_IDLE_UNLOAD_SECONDS,
    BRAIN_FALLBACK_TO_CLOUD, PRINT_ROUTER_DEBUG,
    MEMORY_ENABLED, MEMORY_DB_DIR, MEMORY_BACKEND, MEMORY_SQLITE_PATH,
    DEFAULT_USER_ID,
    MEMORY_READ_ENABLED, MEMORY_WRITE_ENABLED,
    TOOLS_AUDIT_DIR, NATIVE_TOOLS_ENABLED,
    VOICE_ID_ENABLED, VOICE_DB_DIR, VOICE_MIN_SECONDS,
    VOICE_ENROLL_MIN_SECONDS, VOICE_ENROLL_PHRASES,
    VOICE_VERIFY_MIN_SECONDS, VOICE_VERIFY_MAX_RETRIES,
    VOICE_MATCH_STICKY_SECONDS,
    VOICE_EMB_HISTORY, VOICE_EMB_UPDATE_MIN_SCORE,
    VOICE_UNKNOWN_CONFIRM_COUNT, VOICE_EMBED_BACKEND, VOICE_EMBED_MODEL, VOICE_EMBED_DEVICE,
    VOICE_DB_CLEAR_ON_START,
    MEMORY_VACUUM_ON_START, VOICE_VACUUM_ON_START,
    AGC_ENABLED, AGC_TARGET_RMS, AGC_ADAPT_RATE,
    VAD_ADAPTIVE_ENABLED, VAD_BG_WINDOW, VAD_BG_MULTIPLIER, VAD_BG_RMS_MAX,
    IDENTITY_MAP_PATH,
    CONVERSATION_NUDGE_SILENCE_SEC,
    CONVERSATION_CONTINUE_SILENCE_SEC,
    BACKCHANNEL_CONFIDENCE_THRESHOLD,
    ENABLE_SPEECH_EFFECTS,
    CHATTINESS, SENTINEL_ENABLED,
)

from local_stt_faster_whisper import FasterWhisperSTT
from realtime_stream_stt import RealtimeSTTStreamer
from tts_backend import TTS

from memory import get_memory_store
from nlu.parser import normalize_text, nlu_parse
from contracts import RuntimeState, new_trace_id
from runtime.text_utils import is_affirmation as _is_affirmation, is_negation as _is_negation

from brains.orchestrator import build_brain_callers, build_chat_callers
from brains.bootstrap import build_brain_knobs_from_config, vision_ollama_config
from runtime.streaming_tts import StreamingSentenceCallback, StreamingTTSConfig
from audio.playback import start_playback_worker, play_wav, SENTINEL_DONE, SENTINEL_CANCEL
from brains.local_brain import OllamaConfig
from voice import VoiceRecognizer, VoiceProfileStore, VoiceProfile
from voice.thresholds import voice_threshold, calibrated_threshold
from tools import ToolExecutor
from tools.bootstrap import build_tool_executor
from runtime.text_turn import process_text_turn, TurnResult
from runtime.identity import IdentityMap, is_protected_user
from runtime.voice_identity import (
    apply_voice_match_to_state,
    can_retain_voice_match,
    change_voice_user,
    clear_voice_match,
    compute_acceptance_thresholds,
    has_recent_voice_match,
    should_accept_voice_match,
)
from runtime import session_log
from runtime.background import get_background_scheduler
from runtime.session import add_turn_to_history as session_add_turn_to_history
from runtime.conversation_manager import (
    ConversationContext,
    decide_interjection,
    generate_continue_topic_line,
    should_use_backchannel,
    is_rin_question,
    listen_timeout_for_interjection,
)
from runtime.barge_in import monitor_barge_in
from runtime.speech_gate import SpeechGate
from runtime.lifecycle import RuntimeLifecycle, check_stop, read_console, wait_future
# Centralized Ollama coordinator (replaces scattered activity globals)
from brains.ollama_coordinator import OllamaCoordinator
_ollama_coord = OllamaCoordinator()
_ollama_warm_lock = threading.Lock()

# Conversation manager: per-user context for Neuro-style turn-taking
_conversation_context_by_user: Dict[str, ConversationContext] = {}


def _touch_ollama_activity() -> None:
    _ollama_coord.touch()


# =========================
# UX + barge-in
# =========================
class UXState(Enum):
    IDLE = auto()
    LISTENING = auto()
    PROCESSING = auto()
    SPEAKING = auto()


def _rms_int(frame_int16: np.ndarray) -> int:
    return int(np.sqrt(np.mean(frame_int16.astype(np.float32) ** 2)))


def _set_state(state_holder: Dict[str, Any], new_state: UXState) -> None:
    import os
    if state_holder.get("state") != new_state:
        state_holder["state"] = new_state
        if os.environ.get("RIN_CONTROL_STOP_FILE"):
            print(f"[CONTROL] phase={new_state.name.lower()}", flush=True)
        avatar = state_holder.get("avatar")
        if avatar is not None:
            avatar.set_phase(new_state.name.lower())
        if new_state == UXState.LISTENING:
            pause_seconds = max(1, END_SILENCE_FRAMES) * FRAME_SAMPLES / float(SAMPLE_RATE)
            print(f"\n🎤 LISTENING... speak, then pause to end (~{pause_seconds:.2f}s).")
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
    ux: Optional[Dict[str, Any]] = None,
) -> bool:
    """Listen for the user talking over Rin. See runtime.barge_in."""
    return monitor_barge_in(
        stop_event,
        on_barge_in,
        state_label=state_label,
        ux=ux,
    )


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


def _pause_unless_stopping(seconds: float) -> None:
    """Wait a moment before retrying something that just failed; returns at once on shutdown."""
    from runtime.lifecycle import stop_event
    shutdown = stop_event()
    if shutdown is not None:
        shutdown.wait(seconds)
    else:
        time.sleep(seconds)


def wait_for_wakeword(oww: OWWModel, ux: Dict[str, Any]) -> str:
    check_stop()
    from runtime.lifecycle import report_capture_ready
    from audio.devices import configured_input_device
    from audio.microphone import create_microphone_processor
    mic_processor = create_microphone_processor(ux)
    _set_state(ux, UXState.IDLE)

    if hasattr(oww, "reset") and callable(getattr(oww, "reset")):
        try:
            oww.reset()
        except Exception:
            pass

    print("\n👂 Waiting for wake word...")

    if os.environ.get("RIN_CONTROL_STOP_FILE"):
        print("[CONTROL] phase=sleeping", flush=True)
    hit_run: Dict[str, int] = {k: 0 for k in oww.models.keys()}
    last_fire = 0.0
    speech_gate = ux.get("speech_gate")
    was_muted = False

    with sd.InputStream(
        device=configured_input_device(),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=WAKEWORD_CHUNK_SAMPLES,
        latency="low",
    ) as stream:
        report_capture_ready()
        for _ in range(max(0, int(WAKEWORD_FLUSH_CHUNKS))):
            check_stop()
            stream.read(WAKEWORD_CHUNK_SAMPLES)

        while True:
            check_stop()
            frames, _overflowed = stream.read(WAKEWORD_CHUNK_SAMPLES)
            if speech_gate is not None and speech_gate.mic_blocked():
                hit_run = {k: 0 for k in hit_run}
                was_muted = True
                continue
            if was_muted:
                if callable(getattr(oww, "reset", None)):
                    oww.reset()
                was_muted = False
            audio = mic_processor.process(frames[:, 0].astype(np.int16))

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
    from config import LOCAL_WHISPER_HOTWORDS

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
        # Wire RIN_STT_HALLUCINATION_FILTER through to CLI Whisper (Discord
        # already passes this; CLI silently dropped it) — see audit LAT-11.
        enable_hallucination_filter=STT_HALLUCINATION_FILTER,
        fallback_to_cpu=LOCAL_WHISPER_CPU_FALLBACK,
        fallback_compute_type=LOCAL_WHISPER_CPU_FALLBACK_COMPUTE,
        fallback_min_seconds=LOCAL_WHISPER_CPU_FALLBACK_MIN_SECONDS,
        hotwords=LOCAL_WHISPER_HOTWORDS,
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


# Audit REF-4: ``_stt_mode_label`` was duplicated in main.py and
# runtime/text_utils.py — delegate to the canonical version.
from runtime.text_utils import stt_mode_label as _stt_mode_label  # noqa: E402


# Audit REF-3 follow-up: ``extract_name`` and the ``capture_phrase``
# step now live in ``runtime.voice_enroll`` so the Discord router and
# the CLI loop share them.
from runtime.voice_enroll import (  # noqa: E402
    extract_name as _extract_name,
    step_capture_phrase as _step_capture_phrase,
)


from voice.ops import average_embeddings as _average_embeddings  # noqa: E402


# =========================
# One-turn capture
# =========================
def capture_one_turn(
    stt: STTBackend,
    ux: Dict[str, Any],
    *,
    max_idle_sec: float = 0.0,
    on_speech_start: Optional[Callable[[], None]] = None,
    announce_idle: bool = True,
    allow_continuation: Optional[bool] = None,
) -> Tuple[str, np.ndarray]:
    """Capture one voice turn. If max_idle_sec > 0 and no speech starts within that time, returns ("", empty).

    ``on_speech_start`` fires once, when the user actually starts talking.
    """
    from collections import deque
    from runtime.lifecycle import check_stop, wait_future, report_capture_ready
    from config import TURN_CONTINUATION_ENABLED, THINKING_PAUSE_SECONDS
    from runtime.turn_transcription import SerialTranscriber, thinking_pause_seconds, join_transcripts
    from audio.microphone import create_microphone_processor
    mic_processor = create_microphone_processor(ux)

    if allow_continuation is None:
        allow_continuation = TURN_CONTINUATION_ENABLED
    capture_stt = SerialTranscriber(stt)
    awaiting_final = False
    continuation_frames = 0
    segment_count = 0
    callback_errors = []

    ignore_until = time.time() + (POST_WAKE_IGNORE_MS / 1000.0)
    vad = webrtcvad.Vad(VAD_MODE)

    in_speech = False
    speech_run = 0
    silence_run = 0
    end_silence_frames = max(1, int(END_SILENCE_FRAMES))
    frame_seconds = FRAME_SAMPLES / float(SAMPLE_RATE)
    turn_start_time = None
    total_turn_frames = 0
    any_audio_sent = False
    listen_start_time = time.time()
    speech_gate = ux.get("speech_gate")

    if speech_gate is not None:
        speech_gate.foreground_transition(lambda: _set_state(ux, UXState.LISTENING))
    else:
        _set_state(ux, UXState.LISTENING)
    ux["turn_end_perf"] = None
    ux["speech_end_perf"] = None

    last_rms_print_t = 0.0
    rms_print_period = 1.0 / max(1.0, RMS_PRINT_HZ)

    # Audit §5: only retain raw frames when something downstream actually
    # consumes them (voice ID embed, or debug WAV dump on empty STT). This
    # used to .copy() every frame regardless, which doubled RAM usage on
    # long turns and was wasted work for the (common) wake-mic-only setup.
    _need_capture = VOICE_ID_ENABLED or STT_DEBUG_SAVE_WAV
    captured_frames: List[np.ndarray] = []
    # Keep the onset-confirmation frames and a little leading context. Waiting
    # for three VAD hits must not cut the first consonant off the transcript.
    pre_roll = deque(maxlen=max(START_SPEECH_FRAMES, int(0.3 * SAMPLE_RATE / FRAME_SAMPLES)))
    agc_gain = 1.0
    bg_rms = float(START_RMS_THRESHOLD)
    bg_rms_samples: List[float] = []

    def process_frame(frame_int16: np.ndarray, detection_frame: Optional[np.ndarray] = None):
        nonlocal in_speech, speech_run, silence_run
        nonlocal turn_start_time, total_turn_frames, any_audio_sent, last_rms_print_t, bg_rms, bg_rms_samples
        nonlocal listen_start_time
        nonlocal awaiting_final, continuation_frames, segment_count

        if speech_gate is not None and speech_gate.mic_blocked():
            speech_run = 0
            pre_roll.clear()
            listen_start_time = time.time()
            return

        # Endpoint decisions use fixed-gain audio. Normalizing each frame to
        # the same RMS makes a fan as loud as speech and extends false turns.
        detection_frame = frame_int16 if detection_frame is None else detection_frame
        rms = _rms_int(detection_frame)
        bg_sample = float(rms)

        now = time.time()
        if now - last_rms_print_t >= rms_print_period:
            print(f"RMS={rms:<5d}  in_speech={in_speech}  silence_run={silence_run:<3d}", end="\r", flush=True)
            last_rms_print_t = now

        vad_says_speech = vad.is_speech(detection_frame.tobytes(), SAMPLE_RATE)
        if VAD_ADAPTIVE_ENABLED:
            should_track_bg = False
            if not in_speech and not vad_says_speech:
                should_track_bg = True
            elif not vad_says_speech and rms < bg_rms * 1.2:
                should_track_bg = True
            # Drop frames that look like loud foreground noise (e.g. TTS
            # speaker bleed) instead of feeding them into the background
            # estimate. Without this guard the median-of-50 climbs every
            # time Rin speaks and never recovers within the same listening
            # window, eventually raising start_thresh past the user's
            # natural voice level.
            if should_track_bg and VAD_BG_RMS_MAX > 0 and bg_sample > VAD_BG_RMS_MAX:
                should_track_bg = False
            if should_track_bg:
                bg_rms_samples.append(bg_sample)
                if len(bg_rms_samples) > max(1, VAD_BG_WINDOW):
                    bg_rms_samples.pop(0)
                if len(bg_rms_samples) >= 5:
                    bg_rms = float(np.percentile(bg_rms_samples, 50))
                    if VAD_BG_RMS_MAX > 0:
                        bg_rms = min(bg_rms, float(VAD_BG_RMS_MAX))
        start_thresh = START_RMS_THRESHOLD
        end_thresh = END_RMS_SILENCE
        if VAD_ADAPTIVE_ENABLED and bg_rms_samples:
            adaptive = bg_rms * float(VAD_BG_MULTIPLIER)
            start_thresh = max(START_RMS_THRESHOLD, adaptive)
            adaptive_end = bg_rms * 1.1
            end_thresh = max(END_RMS_SILENCE, min(adaptive_end, END_RMS_SILENCE * 2.0))
        start_is_speech = vad_says_speech and (rms >= start_thresh)

        if awaiting_final:
            # Keep this very same input stream open while STT finalizes.
            # The serialized backend buffers resumed audio without resetting
            # an in-flight local/cloud transcription or losing the first word.
            continuation_frames += 1
            pre_roll.append(frame_int16.copy())
            speech_run = (speech_run + 1) if start_is_speech else 0
            if speech_run >= START_SPEECH_FRAMES:
                awaiting_final = False
                in_speech = True
                silence_run = 0
                ux["speech_end_perf"] = time.perf_counter()
                print("\n[STT] speech resumed; continuing the same turn")
                _set_state(ux, UXState.LISTENING)
                capture_stt.begin_turn()
                for onset_frame in pre_roll:
                    capture_stt.append_frame_16k(onset_frame)
                    if _need_capture:
                        captured_frames.append(onset_frame)
                total_turn_frames += len(pre_roll)
                pre_roll.clear()
                return
            if capture_stt.finals and all(final.done() for final in capture_stt.finals):
                # A partial onset gets its remaining confirmation frames.
                # Complete thoughts incur no extra grace-period delay.
                if speech_run == 0:
                    latest = capture_stt.finals[-1].result().text
                    required_pause = thinking_pause_seconds(
                        latest, ordinary=end_silence_frames * frame_seconds,
                        extended=THINKING_PAUSE_SECONDS,
                    )
                    if (silence_run + continuation_frames) * frame_seconds >= required_pause:
                        raise sd.CallbackStop()
            if turn_start_time is not None and time.time() - turn_start_time >= MAX_TURN_SECONDS:
                raise sd.CallbackStop()
            return

        if not in_speech:
            pre_roll.append(frame_int16.copy())
            speech_run = (speech_run + 1) if start_is_speech else 0
            if speech_run >= START_SPEECH_FRAMES:
                if speech_gate is not None and not speech_gate.try_user_speech():
                    speech_run = 0
                    pre_roll.clear()
                    return
                in_speech = True
                turn_start_time = time.time()
                silence_run = 0
                ux["speech_end_perf"] = time.perf_counter()
                total_turn_frames = 0
                any_audio_sent = False
                print("\n--- TURN START ---")
                if ux.get("avatar") is not None:
                    ux["avatar"].send("engagement", {"active": True})
                if on_speech_start is not None:
                    try:
                        on_speech_start()
                    except Exception as e:
                        print(f"[TURN] on_speech_start failed: {e}")
                capture_stt.begin_turn()
                for onset_frame in pre_roll:
                    capture_stt.append_frame_16k(onset_frame)
                    if _need_capture:
                        captured_frames.append(onset_frame)
                total_turn_frames = len(pre_roll)
                any_audio_sent = bool(pre_roll)
                pre_roll.clear()
            elif max_idle_sec > 0 and (time.time() - listen_start_time) > max_idle_sec:
                if announce_idle:
                    print("\n--- IDLE TIMEOUT (no speech) ---")
                raise sd.CallbackStop()
            return

        capture_stt.append_frame_16k(frame_int16)
        if _need_capture:
            # The .copy() is required because sounddevice reuses the
            # underlying numpy buffer between callbacks; without it,
            # captured_frames would race with the next read.
            captured_frames.append(frame_int16.copy())
        any_audio_sent = True
        total_turn_frames += 1

        rms_ratio = rms / max(bg_rms, 1.0) if VAD_ADAPTIVE_ENABLED else 1.0
        is_low_energy = rms < end_thresh or (VAD_ADAPTIVE_ENABLED and rms_ratio < 1.2)
        end_effective_speech = vad_says_speech and not is_low_energy
        silence_run = 0 if end_effective_speech else (silence_run + 1)
        if end_effective_speech:
            ux["speech_end_perf"] = time.perf_counter()

        # This is a silence timer, not a semantic end-of-turn model. The old
        # silence_run / 10 "probability" cut off normal 300 ms sentence pauses
        # even when the configured endpoint was 810 ms.
        if total_turn_frames >= MIN_TURN_FRAMES and silence_run >= end_silence_frames:
            ux["turn_end_perf"] = time.perf_counter()
            print(
                "\n--- TURN END (silence) "
                f"start_thresh={start_thresh:.0f} end_thresh={end_thresh:.0f} "
                f"bg_rms={bg_rms:.0f} silence_run={silence_run} "
                f"pause_ms={silence_run * frame_seconds * 1000:.0f} "
                f"endpoint_ms={end_silence_frames * frame_seconds * 1000:.0f} ---"
            )
            capture_stt.commit()
            segment_count += 1
            awaiting_final = True
            speech_run = 0
            continuation_frames = 0
            pre_roll.clear()
            _set_state(ux, UXState.PROCESSING)
            if not allow_continuation:
                raise sd.CallbackStop()
            return

        if turn_start_time and (time.time() - turn_start_time) > MAX_TURN_SECONDS:
            ux["turn_end_perf"] = time.perf_counter()
            print(
                "\n--- TURN END (max duration) "
                f"start_thresh={start_thresh:.0f} end_thresh={end_thresh:.0f} "
                f"bg_rms={bg_rms:.0f} ---"
            )
            capture_stt.commit()
            segment_count += 1
            awaiting_final = True
            raise sd.CallbackStop()

    def process_input(indata, frames, time_info, status):
        nonlocal ignore_until, agc_gain
        nonlocal speech_run, listen_start_time
        if speech_gate is not None and speech_gate.mic_blocked():
            speech_run = 0
            pre_roll.clear()
            listen_start_time = time.time()
            return
        if time.time() < ignore_until:
            return
        if status:
            print("\nAudio status:", status)

        audio = indata[:, 0]
        if indata.dtype != np.int16:
            audio = (audio * 32767.0).astype(np.int16)

        audio = mic_processor.process(audio)

        raw_rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
        base = AUDIO_INPUT_GAIN
        detection_audio = np.clip(audio.astype(np.float32) * base, -32768, 32767).astype(np.int16)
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
                process_frame(chunk, detection_audio[i: i + FRAME_SAMPLES])
            return

        process_frame(audio, detection_audio)

    def callback(indata, frames, time_info, status):
        try:
            process_input(indata, frames, time_info, status)
        except sd.CallbackStop:
            raise
        except BaseException as exc:
            # PortAudio reports callback exceptions on stderr; it does not
            # rethrow them on this thread. Never dispatch a partial command.
            callback_errors.append(exc)
            raise sd.CallbackStop()

    # Audio captured when they talked over her. Feed it before opening the
    # mic so the interrupting sentence is the turn, not something they have
    # to repeat. Trailing silence in that buffer ends the turn on its own.
    ended_early = False
    preloaded = ux.pop("barge_utterance", None)
    capture_error = None
    try:
        if preloaded:
            ignore_until = 0.0  # This is continued speech, not wakeword audio.
            print("\n[BARGE] picking up where you cut in")
            for fr in preloaded:
                try:
                    process_frame(np.asarray(fr, dtype=np.int16))
                except sd.CallbackStop:
                    ended_early = True
                    break

        if not ended_early:
            from audio.devices import configured_input_device
            with sd.InputStream(
                device=configured_input_device(),
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=FRAME_SAMPLES,
                latency="low",
                callback=callback,
            ) as stream:
                report_capture_ready()
                while stream.active:
                    check_stop()
                    time.sleep(0.05)
                if callback_errors:
                    raise callback_errors[0]
    except BaseException as exc:
        capture_error = exc
        raise
    finally:
        # LISTENING means the mic is open, not that someone has the floor.
        # Before returning even an idle timeout, claim PROCESSING atomically
        # so an announcement cannot collide with transcription or a nudge.
        if speech_gate is not None:
            speech_gate.foreground_transition(
                lambda: _set_state(ux, UXState.PROCESSING), end_capture=True,
            )
        if capture_error is not None:
            capture_stt.close(abort=True)

    if not any_audio_sent:
        capture_stt.close()
        if announce_idle:
            print("\nNo speech detected. Try again.")
        return "", np.array([], dtype=np.int16)

    _set_state(ux, UXState.PROCESSING)

    # An unexpected device stop must not turn a partial utterance into an action.
    if not awaiting_final:
        capture_stt.close(abort=True)
        raise RuntimeError("Microphone stopped before the utterance ended; the partial turn was not submitted.")
    try:
        segments = [wait_future(future) for future in capture_stt.finals]
    except BaseException:
        capture_stt.close(abort=True)
        raise
    else:
        capture_stt.close()
    final_text = normalize_text(join_transcripts(segment.text for segment in segments))
    ux["capture_segments"] = segment_count
    if segment_count > 1:
        print(f"[STT] joined {segment_count} transcript segments before responding")
    print(f"\nFINAL: {final_text}")
    if not final_text:
        print("[STT] Empty transcript; check [STT_FILTER] and capture diagnostics before changing microphone settings.")

    transcription_seconds = sum(segment.seconds for segment in segments)
    latency_label = "commit→final" if segment_count == 1 else f"STT commits ({segment_count}) total"
    print(f"[LATENCY] {latency_label}: {transcription_seconds:.3f}s")

    if ux.get("turn_end_perf") is not None:
        print(f"[LATENCY] turn-end→final: {time.perf_counter() - ux['turn_end_perf']:.3f}s")
    if ux.get("speech_end_perf") is not None:
        print(f"[LATENCY] last-voiced-frame→final: {time.perf_counter() - ux['speech_end_perf']:.3f}s")

    if captured_frames:
        full_audio = np.concatenate(captured_frames)
    else:
        full_audio = np.array([], dtype=np.int16)

    if full_audio.size > 0:
        rms_mean = float(np.sqrt(np.mean(full_audio.astype(np.float32) ** 2)))
        rms_max = int(np.max(np.abs(full_audio.astype(np.int32))))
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
    """Speak one line, and stop if the user talks over it.

    Playback goes through the shared clip player so barge-in can compare the
    mic to the actual signal. Azure's direct speaker path had no reference,
    which is why her own voice used to look like an interruption — or, with
    the score gate, why interruption never armed at all.
    """
    check_stop()
    speech_gate = ux.get("speech_gate")
    if speech_gate is not None:
        speech_gate.foreground_transition(lambda: _set_state(ux, UXState.SPEAKING))
    else:
        _set_state(ux, UXState.SPEAKING)
    wav_path = None
    try:
        wav_path = tts.synthesize_to_file(text)
    except Exception as e:
        print(f"\n[TTS ERROR] {e}")
    if not wav_path:
        check_stop()
        try:
            from runtime.lifecycle import stop_event
            tts.speak(text, stop_event=stop_event())
        except Exception as e:
            print(f"\n[TTS ERROR] {e}")
        return

    try:
        check_stop()
    except BaseException:
        try:
            os.remove(wav_path)
        except OSError:
            pass
        raise
    cancel = threading.Event()
    ux["_speech_cancel"] = cancel

    def _play() -> None:
        try:
            play_wav(wav_path, cancel)
        except Exception as e:
            print(f"\n[TTS ERROR] {e}")

    play_thread = threading.Thread(target=_play, daemon=True)
    play_thread.start()

    def on_barge_in_speaking():
        print("\n⚡ BARGE-IN — stopping TTS")
        cancel.set()
        # Flag the interruption so the next turn's prompt can acknowledge
        # being cut off (main loop pops this into state.was_interrupted).
        ux["interrupted"] = True
        if hasattr(tts, "stop"):
            try:
                tts.stop()
            except Exception:
                pass

    try:
        if allow_barge_in:
            monitor_stop = threading.Event()
            ux["_barge_stop"] = monitor_stop

            def stop_monitor_when_tts_done():
                play_thread.join()
                monitor_stop.set()

            threading.Thread(target=stop_monitor_when_tts_done, daemon=True).start()
            _monitor_barge_in_blocking(
                stop_event=monitor_stop,
                on_barge_in=on_barge_in_speaking,
                state_label="speaking",
                ux=ux,
            )
            play_thread.join(timeout=1.5)
        else:
            while play_thread.is_alive():
                check_stop()
                play_thread.join(timeout=0.1)
    finally:
        cancel.set()
        play_thread.join(timeout=1.5)
        if wav_path:
            try:
                os.remove(wav_path)
            except Exception:
                pass


from runtime.backchannel import backchannel_reply as _backchannel_reply
from runtime.audio_cleanup import (
    cleanup_pid_tts_dirs as _cleanup_pid_tts_dirs,
    _pid_is_alive,  # noqa: F401 — re-exported for callers that grew to depend on it
)


# =========================
# Main loop
# =========================
def _stop_active_runtime(ux):
    # Safe from the controller watcher as well as final cleanup. Setting these
    # flags first prevents new speech while slower provider cleanup completes.
    for event in list(ux.get("_shutdown_events", [])):
        event.set()
    for name in ("_stream_cancel", "_speech_cancel", "_barge_stop"):
        event = ux.get(name)
        if event is not None:
            event.set()
    callback = ux.get("_stream_callback")
    if callback is not None:
        try:
            callback.cancel()
        except Exception:
            pass
    audio_queue = ux.get("_audio_q")
    if audio_queue is not None:
        try:
            audio_queue.put_nowait(SENTINEL_CANCEL)
        except queue.Full:
            pass
    tts = ux.get("_tts")
    if tts is not None:
        try:
            tts.stop()
        except Exception:
            pass


def _close_active_stt(ux):
    stt = ux.pop("_stt", None)
    if stt is not None:
        try:
            stt.close()
        except Exception:
            pass


def main():
    ux = {"state": UXState.IDLE, "speech_gate": SpeechGate(), "_shutdown_events": []}
    with RuntimeLifecycle(lambda: _stop_active_runtime(ux)) as lifecycle:
        try:
            check_stop()
            return _run_main(ux)
        finally:
            # This covers initialization errors too, before _run_main's loop
            # finally is reached (for example missing TTS credentials).
            lifecycle.request_stop()
            from avatar.runtime import close as close_avatar
            try:
                close_avatar()
            finally:
                _close_active_stt(ux)
            from runtime.retention import stop_daily_sweep_thread
            stop_daily_sweep_thread(timeout=1)


def _run_main(ux):
    print("Rin PoC V3 — Final fixes applied")
    print(f"Start mode: {START_MODE}")

    # Clean up stale TTS wav files from previous sessions (audit LAT-12 +
    # REF-3). The shared helper sweeps the *current* PID's subdir and any
    # sibling pid_* dirs whose owning process is no longer alive — two CLI
    # instances launched from the same workspace can't trample each other.
    _cleanup_pid_tts_dirs(Path("cli_tts"))

    log_path = session_log._init_session_log()
    if log_path:
        print(f"[SESSION LOG] Writing to: {log_path}")

    # Run the disk retention sweep once at startup, then schedule a daily
    # background sweep so a long-running CLI doesn't accumulate stale
    # screenshots / training conversation snapshots / archived logs.
    try:
        from runtime.retention import start_daily_sweep_thread
        start_daily_sweep_thread()
    except Exception as exc:
        print(f"[RETENTION] startup sweep skipped: {exc}")

    try:
        from avatar import runtime as avatar_runtime
        ux["avatar"] = avatar_runtime.start()
    except Exception as exc:
        print(f"[AVATAR] startup skipped: {exc}")

    identity_map = IdentityMap(MEMORY_SQLITE_PATH, legacy_json_path=IDENTITY_MAP_PATH)

    state = RuntimeState(
        user_id=identity_map.resolve(transport="local", local_voice_id=DEFAULT_USER_ID),
        stt_mode=DEFAULT_STT_MODE,
        chat_mode=DEFAULT_CHAT_MODE,
        memory_write_enabled=MEMORY_WRITE_ENABLED,
        memory_read_enabled=MEMORY_READ_ENABLED,
    )

    def _allow_barge_in_for_user(user_id: str) -> bool:
        # Same "we know it's you" check as tools, including the sticky window
        # after a good match. The old 0.85 score sits above the ECAPA range
        # this mic actually produces (~0.65–0.73), so barge-in never armed.
        return _allow_tools_for_user(user_id)

    def _voice_threshold(kind: str) -> float:
        return voice_threshold(voice_recognizer, kind)

    def _calibrated_threshold(prof: VoiceProfile, *, kind: str) -> float:
        return calibrated_threshold(prof, kind=kind, recognizer=voice_recognizer)

    def _allow_tools_for_user(user_id: str) -> bool:
        if not is_protected_user(user_id):
            return False
        if not VOICE_ID_ENABLED:
            return True
        score = state.recognized_voice_score
        threshold = state.recognized_voice_threshold or _voice_threshold("tools")
        if (score is not None) and (score >= threshold):
            return True
        # Hysteresis: if we accepted this same user within the sticky
        # window, treat them as still verified. Without this a single
        # borderline frame (common at 0.66 against a 0.65 threshold)
        # blocks tools and forces the "I didn't run a web tool" reply
        # right after a confident match.
        try:
            last_at = float(state.last_voice_match_at or 0.0)
            last_uid = state.last_voice_match_user_id
        except AttributeError:
            return False
        if (
            last_uid == user_id
            and last_at > 0.0
            and (time.time() - last_at) <= VOICE_MATCH_STICKY_SECONDS
        ):
            return True
        return False

    def make_stt(mode: str) -> STTBackend:
        return make_local_stt() if mode == "local" else make_cloud_realtime_stt()

    def safe_switch_stt(current: Optional[STTBackend], new_mode: str) -> STTBackend:
        check_stop()
        s = make_stt(new_mode)
        ux["_stt"] = s
        from runtime.lifecycle import report_stt_backend
        report_stt_backend(s, new_mode)
        if current is not None:
            try:
                current.close()
            except Exception:
                pass
        print(f"\n[STT] Active backend: {_stt_mode_label(new_mode)}")
        return s

    stt: Optional[STTBackend] = None
    stt = safe_switch_stt(stt, state.stt_mode)
    check_stop()

    tts = TTS()
    ux["_tts"] = tts
    check_stop()
    threading.Thread(target=tts.ensure_reaction_clips, daemon=True, name="reaction-clips").start()

    oww = make_wakeword_model()
    check_stop()
    if WAKEWORD_MODEL_PATH:
        print(f"[WAKEWORD] Using custom model: {WAKEWORD_MODEL_PATH}")
    print(f"[WAKEWORD] Models loaded: {list(oww.models.keys())}")
    print(f"[WAKEWORD] threshold={WAKEWORD_THRESHOLD} hold={WAKEWORD_HOLD_CHUNKS} chunk={WAKEWORD_CHUNK_SAMPLES}")
    print(f"[WAKEWORD] flush_chunks={WAKEWORD_FLUSH_CHUNKS}")

    brain_knobs = build_brain_knobs_from_config()

    print(f"[BRAIN] local=ollama:{LOCAL_MODEL_NAME} host={OLLAMA_HOST} context={OLLAMA_NUM_CTX or 'model-default'}")
    print(f"[AUDIO] mic_profile={MIC_AUDIO_PROFILE} vad_mode={VAD_MODE} "
          f"endpoint_ms={END_SILENCE_FRAMES * FRAME_SAMPLES / SAMPLE_RATE * 1000:.0f}")
    print(f"[BRAIN] openai_model={OPENAI_CHAT_MODEL} fallback={BRAIN_FALLBACK_TO_CLOUD}")

    mem_store = get_memory_store(backend=MEMORY_BACKEND, root_dir=MEMORY_DB_DIR, sqlite_path=MEMORY_SQLITE_PATH)
    if PRINT_ROUTER_DEBUG:
        print(f"[MEMORY] backend=sqlite path={MEMORY_SQLITE_PATH}")
    if MEMORY_ENABLED and state.memory_read_enabled:
        # NOTE: ``load_index`` was a no-op for SQLite — see audit §4. Removed.
        if MEMORY_VACUUM_ON_START:
            kept = mem_store.vacuum_all(keep_deleted=False, keep_provisional=True)
            print(f"[MEMORY] vacuumed total_kept={kept}")

    # CLI parity with Discord — load Rin's persistent mood. See audit
    # cli_parity_features. Mood drives StreamingTTSConfig energy/valence and
    # injects a mood hint into the LLM prompt via state.mood_hint.
    from runtime.mood import MoodState, load_mood, save_mood as _save_mood_fn
    try:
        if hasattr(mem_store, "_conn"):
            _cli_mood = load_mood(mem_store._conn)  # type: ignore[attr-defined]
        else:
            _cli_mood = MoodState(last_updated=time.time())
    except Exception:
        _cli_mood = MoodState(last_updated=time.time())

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
    tool_executor: Optional[ToolExecutor] = build_tool_executor(workspace_root=workspace_root)
    if tool_executor is not None:
        print(f"[TOOLS] enabled audit_dir={TOOLS_AUDIT_DIR}")

    call_local, call_openai, call_local_stream, call_openai_stream, call_local_vision = build_brain_callers(knobs=brain_knobs)
    chat_callers = build_chat_callers(knobs=brain_knobs) if NATIVE_TOOLS_ENABLED else None
    print(f"[BRAIN] native tool calling={'on' if chat_callers else 'off'}")

    # Audit REF-3: shared warmup factory used by both CLI and Discord.
    from runtime.ollama_warmup import make_ollama_warmup as _make_ollama_warmup
    _warmup_stop = threading.Event()
    ux["_shutdown_events"].append(_warmup_stop)
    _startup_warmup_thread: Optional[threading.Thread] = None
    _maybe_warm_ollama = _make_ollama_warmup(
        coordinator=_ollama_coord,
        warm_lock=_ollama_warm_lock,
        call_local=call_local,
        stop_event=_warmup_stop,
    )

    _ollama_coord.register_process_lifecycle(
        OllamaConfig(
            host=OLLAMA_HOST,
            model=LOCAL_MODEL_NAME,
            auto_start=OLLAMA_AUTO_START,
            auto_pull=OLLAMA_AUTO_PULL,
            keep_alive=OLLAMA_KEEP_ALIVE or None,
            num_ctx=OLLAMA_NUM_CTX,
        ),
        extra_unload_configs=[vision_ollama_config()],
        idle_unload_seconds=int(OLLAMA_IDLE_UNLOAD_SECONDS),
        warmup_lock=_ollama_warm_lock,
    )
    get_background_scheduler().set_coordinator(_ollama_coord)

    # Optional: run the ollama warmup ping during startup so the model is
    # resident in memory by the time the user says the wake word. Done in a
    # background thread so it doesn't block the rest of startup.
    if OLLAMA_WARMUP and OLLAMA_WARMUP_ON_START:
        _startup_warmup_thread = threading.Thread(
            target=_maybe_warm_ollama,
            kwargs={"reason": "startup"},
            daemon=True,
            name="ollama-warmup-startup",
        )
        _startup_warmup_thread.start()

    # --- Screen awareness background thread (audit REF-3 — shared starter) ---
    from config import SCREEN_GAME_MODE
    _cli_game_mode = SCREEN_GAME_MODE
    _screen_stop = threading.Event()
    ux["_shutdown_events"].append(_screen_stop)

    # Initialize ``awake`` before starting the screen thread so the
    # ``is_awake_fn`` closure has a defined cell to read. The main loop
    # later flips this between False / True as the wake-word path fires.
    awake = False

    def _is_rin_speaking() -> bool:
        return ux.get("state") == UXState.SPEAKING

    from runtime.screen_thread import start_screen_awareness_thread as _start_screen
    _screen_ctx, _screen_thread = _start_screen(
        ollama_host=OLLAMA_HOST,
        ollama_coordinator=_ollama_coord,
        stop_event=_screen_stop,
        is_speaking_fn=_is_rin_speaking,
        is_awake_fn=lambda: awake,
        game_mode_fn=lambda: _cli_game_mode,
        label="CLI",
    )

    # --- Agenda loop: persistent reminders, commitment follow-ups, and
    # proactive screen-help offers (runtime/agenda.py). This is what makes
    # "remind me in 20 minutes" survive restarts and actually get spoken.
    from runtime.agenda import agenda_loop as _agenda_loop, get_reminder_store
    _reminder_store = get_reminder_store()
    _agenda_stop = threading.Event()
    ux["_shutdown_events"].append(_agenda_stop)
    _speech_gate = ux["speech_gate"]

    def _foreground_busy() -> bool:
        return ux.get("state") in {UXState.PROCESSING, UXState.SPEAKING}

    def _agenda_speak(text: str) -> bool:
        from runtime.lifecycle import stop_event
        shutdown = stop_event()
        if shutdown is not None and shutdown.is_set():
            return False
        previous_state = UXState.IDLE

        def start():
            nonlocal previous_state
            previous_state = ux.get("state", UXState.IDLE)
            _set_state(ux, UXState.SPEAKING)

        def speak():
            print(f"\nRIN (agenda): {text}")
            tts.speak(text, stop_event=shutdown)

        spoken = _speech_gate.run_background(
            speak,
            foreground_busy=_foreground_busy,
            on_start=start,
            on_finish=lambda: _set_state(ux, previous_state),
        )
        if spoken:
            from runtime import unprompted
            unprompted.note(text)       # so a reply to it makes sense to the model
        return spoken

    # Rin's watch over the machine and the job hunt: a hot GPU, a dying
    # battery, an application that went through (runtime/sentinel.py). The
    # on-request briefing tool reads yesterday's summary from this store.
    from runtime.briefing import set_briefing_sources
    set_briefing_sources(mem_store=mem_store)
    _sentinel = None
    if SENTINEL_ENABLED:
        from runtime.sentinel import Sentinel
        _sentinel = Sentinel(
            root=workspace_root,
            meta_store=_reminder_store,
            personal_fn=lambda: is_protected_user(state.user_id),
        )

    # Her room camera (runtime/room_camera.py; None unless RIN_PERCEPTION_HOME names one): a line
    # about the physical room for every turn, and what is worth saying aloud about it ("Welcome
    # back."), which goes through the same agenda loop as the sentinel's notices.
    from runtime.room_camera import start_room_awareness
    _room = start_room_awareness(_agenda_stop)

    threading.Thread(
        target=_agenda_loop,
        kwargs=dict(
            reminder_store=_reminder_store,
            mem_store=mem_store,
            get_user_id_fn=lambda: state.user_id,
            speak_fn=_agenda_speak,
            is_sleeping_fn=lambda: not awake,
            is_speaking_fn=lambda: _speech_gate.background_busy(_foreground_busy),
            stop_event=_agenda_stop,
            screen_offer_fn=(_screen_ctx.pop_help_offer if _screen_ctx is not None else None),
            sentinel=(_room.notices_with(_sentinel) if _room is not None else _sentinel),
        ),
        daemon=True,
        name="cli-agenda",
    ).start()

    # Presence: Rin speaks up on her own during a lull — picks the thread back
    # up, reacts to what's on screen, shares a thought — instead of waiting
    # silently to be addressed. How readily is the "chattiness" preference
    # (RIN_CHATTINESS: quiet / normal / chatty, set from the app's Voice &
    # audio page). An explicit RIN_CLI_SPONTANEOUS=0/1 still forces it, and
    # ENABLE_SPEECH_EFFECTS=0 remains the "no extra audio" switch.
    _spontaneous_stop = threading.Event()
    ux["_shutdown_events"].append(_spontaneous_stop)
    _cli_group_ctx = None
    from runtime.spontaneous import Pacing as _Pacing, pacing_for as _pacing_for
    _forced_spontaneous = os.environ.get("RIN_CLI_SPONTANEOUS", "").strip().lower()
    _pacing = _pacing_for(CHATTINESS)
    if _forced_spontaneous in {"0", "false", "no"}:
        _pacing = None
    elif _forced_spontaneous in {"1", "true", "yes"} and _pacing is None:
        _pacing = _Pacing()
    _spontaneous_enabled_cli = ENABLE_SPEECH_EFFECTS and _pacing is not None
    if _spontaneous_enabled_cli:
        try:
            from runtime.conversation_manager import GroupConversationContext as _GroupCtx
            from runtime.spontaneous import spontaneous_loop as _spontaneous_loop, screen_source as _screen_source
            _cli_group_ctx = _GroupCtx()
            _cli_group_ctx.add_participant(state.user_id)

            def _cli_speak_fn(text: str, tone) -> bool:
                # Share the reminder gate so idle chatter cannot become STT
                # input or race a real user turn.
                try:
                    if not _agenda_speak(text):
                        return False
                except Exception as e:
                    print(f"[SPONTANEOUS] tts.speak failed: {e}")
                    return False
                try:
                    if _cli_group_ctx is not None:
                        _cli_group_ctx.record_rin_speech()
                except Exception:
                    pass
                return True

            def _cli_is_speaking() -> bool:
                return _speech_gate.background_busy(_foreground_busy)

            def _cli_is_sleeping() -> bool:
                # "Sleeping" = waiting for the wake word. The loop uses this
                # to stay quiet while still generating idle inner thoughts.
                return not awake

            from runtime.moments import get_random_moment as _get_random_moment

            threading.Thread(
                target=_spontaneous_loop,
                kwargs=dict(
                    group_ctx=_cli_group_ctx,
                    mood=_cli_mood,
                    call_local=call_local,
                    speak_fn=_cli_speak_fn,
                    is_sleeping_fn=_cli_is_sleeping,
                    is_speaking_fn=_cli_is_speaking,
                    stop_event=_spontaneous_stop,
                    moment_fn=lambda: _get_random_moment(mem_store, state.user_id),
                    save_thought_fn=_reminder_store.add_thought,
                    pop_thought_fn=_reminder_store.pop_unspoken_thought,
                    screen_fn=(_screen_source(_screen_ctx) if _screen_ctx is not None else None),
                    pacing=_pacing,
                ),
                daemon=True,
                name="cli-spontaneous",
            ).start()
            print(f"[SPONTANEOUS] unprompted remarks on (chattiness={CHATTINESS}, "
                  f"after {_pacing.min_silence_sec:.0f}s of quiet, up to {_pacing.max_remarks_per_lull} per lull).")
        except Exception as _spont_err:
            print(f"[SPONTANEOUS] CLI start failed: {_spont_err}")

    # CLI parity: lightweight foreground-window "activity context" hint.
    # Discord pulls Rich Presence; CLI doesn't have an analogue. We expose
    # an opt-in stub that reads the current foreground window title on
    # Windows (RIN_CLI_ACTIVITY_CONTEXT=1) so the LLM can have a hint about
    # what app the user is in. Default off — privacy-preserving.
    _cli_activity_enabled = (
        os.environ.get("RIN_CLI_ACTIVITY_CONTEXT", "0").strip().lower() in {"1", "true", "yes"}
    )

    def _cli_get_activity_context() -> Optional[str]:
        if not _cli_activity_enabled:
            return None
        if os.name != "nt":
            return None
        try:
            import ctypes
            user32 = ctypes.windll.user32  # type: ignore[attr-defined]
            hwnd = user32.GetForegroundWindow()
            if not hwnd:
                return None
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return None
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = (buf.value or "").strip()
            if not title:
                return None
            return f"User has '{title}' focused."
        except Exception:
            return None

    # ``awake`` is initialized above (before the screen thread starts).

    try:
        while True:
            check_stop()
            if not awake:
                if ux.get("avatar") is not None:
                    ux["avatar"].set_phase("sleeping")
                if START_MODE == "enter":
                    s = read_console("\nPress ENTER to wake, or 'q' to quit: ").strip().lower()
                    if s == "q":
                        print("Quitting.")
                        break
                else:
                    try:
                        wait_for_wakeword(oww, ux)
                    except Exception as wake_error:
                        # A microphone that vanished (unplugged, taken by another app) must not
                        # end the session: say why in the log and listen again shortly.
                        print(f"\n[WAKE ERROR] {type(wake_error).__name__}: {wake_error}")
                        _pause_unless_stopping(3.0)
                        continue

                awake = True
                # In the background: a model that has to load takes up to a minute, and waiting for
                # it here kept the microphone closed, losing whatever was said right after the wake
                # word. The cold-start line further down already covers "not loaded yet".
                threading.Thread(target=_maybe_warm_ollama, kwargs={"reason": "awake"}, daemon=True,
                                 name="ollama-warmup-awake").start()
                print("\n✅ Awake.")

                # First wake of the day: spoken briefing (yesterday's
                # summary, today's reminders, idle thoughts). Best-effort.
                try:
                    from runtime.briefing import build_daily_briefing
                    _briefing = build_daily_briefing(
                        mem_store=mem_store,
                        reminder_store=_reminder_store,
                        user_id=state.user_id,
                    )
                    if _briefing:
                        print(f"\nRIN (briefing): {_briefing}")
                        from runtime import unprompted as _unprompted
                        _unprompted.note(_briefing)
                        speak_with_barge_in(
                            tts, _briefing, ux,
                            allow_barge_in=_allow_barge_in_for_user(state.user_id),
                        )
                        _set_state(ux, UXState.IDLE)
                except Exception as _brief_err:
                    print(f"[BRIEFING] failed: {_brief_err}")

            try:
                ctx_pre = _conversation_context_by_user.get(state.user_id)
                # Wake the mic when a follow-up could be due, including after
                # an exchange that wasn't a question. Otherwise the continue
                # path never runs: capture used to block forever unless she
                # had just asked something.
                idle_timeout = 0.0
                if ctx_pre is not None and not ux.get("barge_utterance"):
                    idle_timeout = listen_timeout_for_interjection(
                        ctx_pre,
                        nudge_silence_sec=CONVERSATION_NUDGE_SILENCE_SEC,
                        continue_silence_sec=CONVERSATION_CONTINUE_SILENCE_SEC,
                        jitter_sec=6.0,
                    )
                # The turn starts when the user starts talking, not when Rin
                # starts listening: she listens nonstop while awake, and
                # marking that as a turn starved screen awareness and the
                # background memory/summary jobs.
                text, turn_audio = capture_one_turn(
                    stt,
                    ux,
                    max_idle_sec=idle_timeout,
                    on_speech_start=_ollama_coord.user_turn_start,
                    announce_idle=idle_timeout <= 0,
                )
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
                # Without a pause, a device that stays gone made this loop spin and flood the log.
                _pause_unless_stopping(1.0)
                continue

            if not text:
                _ollama_coord.user_turn_end()
                ctx_listen = _conversation_context_by_user.setdefault(state.user_id, ConversationContext())
                interj_type, nudge_line = decide_interjection(
                    ctx_listen,
                    nudge_silence_sec=CONVERSATION_NUDGE_SILENCE_SEC,
                    continue_silence_sec=CONVERSATION_CONTINUE_SILENCE_SEC,
                )
                if interj_type in ("nudge", "continue_topic"):
                    # decide_interjection only picks the moment. The line
                    # itself comes from the model, and gets softer on later
                    # attempts in the same lull.
                    nudge_line = generate_continue_topic_line(
                        ctx_listen,
                        call_local,
                        attempt=ctx_listen.silence_followups,
                    )
                else:
                    nudge_line = ""
                if interj_type in ("nudge", "continue_topic") and nudge_line:
                    print(f"\nRIN (nudge): {nudge_line}")
                    from runtime import unprompted as _unprompted
                    _unprompted.note(nudge_line)
                    speak_with_barge_in(tts, nudge_line, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                    ctx_listen.set_rin_spoke(nudge_line, is_question=is_rin_question(nudge_line))
                    ctx_listen.set_rin_finished_speaking()
                    ctx_listen.note_silence_followup()
                elif interj_type in ("nudge", "continue_topic"):
                    # Don't spin the local model every poll if it came back empty.
                    ctx_listen.note_silence_followup()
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
                        # Audit REF-3 follow-up: capture-phrase loop is the
                        # shared step now (Discord uses the same helper).
                        audio_secs = _audio_seconds()
                        emb2 = (
                            voice_recognizer.embed(turn_audio)
                            if audio_secs >= VOICE_ENROLL_MIN_SECONDS
                            else None
                        )
                        # Mirror any text-derived embeddings collected
                        # earlier in the ladder (e.g. the audio captured
                        # while the user said their name in ``ask_name``).
                        if pending.get("embeddings") is not embeddings:
                            pending["embeddings"] = embeddings
                        step = _step_capture_phrase(
                            pending,
                            embedding=emb2,
                            audio_seconds=audio_secs,
                            min_seconds=VOICE_ENROLL_MIN_SECONDS,
                            min_similarity=_voice_threshold("guard"),
                        )
                        if not step.finalized:
                            state.pending_voice_enroll = step.pending
                            print(
                                "\n[VOICE] enroll_phrase_retry"
                                if step.too_short
                                else "\n[VOICE] enroll_phrase"
                            )
                            print(f"\nRIN (LOCAL): {step.reply}")
                            speak_with_barge_in(
                                tts, step.reply, ux,
                                allow_barge_in=_allow_barge_in_for_user(state.user_id),
                            )
                            _set_state(ux, UXState.IDLE)
                            continue
                        # Finalized — persist and announce.
                        if step.avg_embedding is None:
                            print("\n[VOICE] enroll_failed")
                            print(f"\nRIN (LOCAL): {step.reply}")
                            speak_with_barge_in(
                                tts, step.reply, ux,
                                allow_barge_in=_allow_barge_in_for_user(state.user_id),
                            )
                            _set_state(ux, UXState.IDLE)
                            continue
                        raw_name = pending.get("pending_name", "")
                        prof = voice_store.add_profile(
                            raw_name, step.avg_embedding,
                            embeddings=pending.get("embeddings"),
                        )
                        apply_voice_match_to_state(
                            state, prof=prof, score_avg=1.0,
                            t_avg=_calibrated_threshold(prof, kind="match"),
                            score_max=1.0, embedding=None,
                            voice_store=voice_store, identity=identity_map,
                            identity_kwargs={"transport": "local"},
                            update_min_score=VOICE_EMB_UPDATE_MIN_SCORE,
                            history_size=VOICE_EMB_HISTORY,
                        )
                        state.pending_voice_enroll = None
                        reply = f"Nice to meet you, {prof.name}. I'll remember your voice."
                        print(f"\n[VOICE] enrolled user_id={prof.user_id}")
                        print(f"\nRIN (LOCAL): {reply}")
                        speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                        _set_state(ux, UXState.IDLE)
                        continue

                    if stage == "verify_existing":
                        # Honor explicit cancel so the user can escape the
                        # verification dialog instead of getting trapped in
                        # the retry loop. ("nevermind", "cancel", "no", etc.)
                        if _is_negation(text):
                            state.pending_voice_enroll = None
                            state.unknown_voice_count = 0
                            reply = "Okay, I'll drop it. Say 'hey rin' to try again later."
                            print("\n[VOICE] verify_existing_cancelled")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue

                        retries = int(pending.get("retries", 0))
                        # Accumulate audio ACROSS attempts: several short
                        # utterances ("Nathan." + "This is Nathan.") add up to
                        # enough signal instead of each being rejected
                        # individually for being too short (CLI session audit).
                        _chunks = [
                            c for c in pending.get("audio_chunks", [])
                            if isinstance(c, np.ndarray) and c.size > 0
                        ]
                        if isinstance(turn_audio, np.ndarray) and turn_audio.size > 0:
                            _chunks.append(turn_audio)
                        pending["audio_chunks"] = _chunks
                        _total_sec = sum(float(c.size) for c in _chunks) / float(SAMPLE_RATE)
                        _required_verify_sec = max(VOICE_VERIFY_MIN_SECONDS, voice_recognizer.min_seconds)
                        if _total_sec < _required_verify_sec:
                            retries += 1
                            pending["retries"] = retries
                            state.pending_voice_enroll = pending
                            if retries >= VOICE_VERIFY_MAX_RETRIES:
                                state.pending_voice_enroll = None
                                state.unknown_voice_count = 0
                                reply = "I still can't hear you clearly. Let's pause for now — say 'hey rin' to try again."
                                print(f"\n[VOICE] verify_existing_giveup (retries={retries})")
                                print(f"\nRIN (LOCAL): {reply}")
                                speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                                _set_state(ux, UXState.IDLE)
                                continue
                            reply = "Just a tiny bit more — keep talking and I'll get it."
                            print(f"\n[VOICE] verify_existing_retry (retries={retries}, buffered={_total_sec:.2f}s)")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue
                        _verify_audio = np.concatenate(_chunks) if len(_chunks) > 1 else _chunks[0]
                        # Fresh buffer for any subsequent mismatch retry — stale
                        # quiet audio shouldn't dilute the next attempt.
                        pending["audio_chunks"] = []
                        emb2 = voice_recognizer.embed(_verify_audio)
                        if emb2 is not None:
                            embeddings.append(emb2)
                        # A fresh usable sample is required: old name audio
                        # cannot verify a new silent or unrecognizable turn.
                        emb_avg = _average_embeddings(embeddings) if emb2 is not None else None
                        existing_id = pending.get("existing_id")
                        if emb_avg is None or not existing_id:
                            retries += 1
                            pending["retries"] = retries
                            pending["embeddings"] = []
                            if retries >= VOICE_VERIFY_MAX_RETRIES or not existing_id:
                                state.pending_voice_enroll = None
                                state.unknown_voice_count = 0
                                reply = "I still couldn't verify that voice. Say 'hey rin' to try again later."
                            else:
                                state.pending_voice_enroll = pending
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
                                apply_voice_match_to_state(
                                    state, prof=prof, score_avg=float(score_avg),
                                    t_avg=_calibrated_threshold(prof, kind="match"),
                                    score_max=score_max, embedding=emb_avg,
                                    voice_store=voice_store, identity=identity_map,
                                    identity_kwargs={"transport": "local"},
                                    update_min_score=VOICE_EMB_UPDATE_MIN_SCORE,
                                    history_size=VOICE_EMB_HISTORY,
                                )
                                state.pending_voice_enroll = None
                                reply = f"Welcome back, {prof.name}."
                                print(f"\n[VOICE] verified_existing user_id={prof.user_id} avg={score_avg:.3f} max={score_max:.3f}")
                                print(f"\nRIN (LOCAL): {reply}")
                                speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                                _set_state(ux, UXState.IDLE)
                                continue
                        # Mismatch path: instead of locking the user out
                        # forever, allow up to N retries with a clear
                        # explanation. The retry counter is shared with the
                        # too-short branch above so a confused dialog can't
                        # bounce between them indefinitely.
                        retries += 1
                        pending["retries"] = retries
                        # A failed candidate must not contaminate the next retry.
                        pending["embeddings"] = []
                        if retries >= VOICE_VERIFY_MAX_RETRIES:
                            state.pending_voice_enroll = None
                            state.unknown_voice_count = 0
                            score_dbg = f"avg={score_avg:.3f} max={score_max:.3f}" if match else "no match"
                            reply = (
                                "The voice still didn't match. I won't grant access this time — "
                                "say 'hey rin' to start over, or 'enroll my voice' to add a new profile."
                            )
                            print(f"\n[VOICE] verify_existing_mismatch_giveup (retries={retries}, {score_dbg})")
                            print(f"\nRIN (LOCAL): {reply}")
                            speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                            _set_state(ux, UXState.IDLE)
                            continue
                        state.pending_voice_enroll = pending
                        score_dbg = f"avg={score_avg:.3f} max={score_max:.3f}" if match else "no match"
                        reply = "That didn't quite match. Try a longer phrase, or say 'never mind' to stop."
                        print(f"\n[VOICE] verify_existing_mismatch_retry (retries={retries}, {score_dbg})")
                        print(f"\nRIN (LOCAL): {reply}")
                        speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))
                        _set_state(ux, UXState.IDLE)
                        continue

                # Scores belong to this turn. Inconclusive samples may only
                # inherit the bounded verification timestamp, never an old score.
                state.recognized_voice_score = None
                voice_skip_reason = "no_audio"
                audio_seconds = 0.0
                if isinstance(turn_audio, np.ndarray) and turn_audio.size > 0:
                    audio_seconds = float(turn_audio.size) / float(SAMPLE_RATE)
                    if audio_seconds < VOICE_MIN_SECONDS:
                        voice_skip_reason = "audio_too_short"
                    else:
                        emb = voice_recognizer.embed(turn_audio)
                        quality = getattr(voice_recognizer, "last_audio_quality", lambda: {})()
                        if quality:
                            print(
                                f"[VOICE] sample voiced_s={quality.get('voiced_seconds', 0.0):.2f} "
                                f"required_s={quality.get('required_voiced_seconds', 0.0):.2f} "
                                f"retained_s={quality.get('retained_seconds', 0.0):.2f} "
                                f"removed_silence_s={quality.get('removed_silence_seconds', 0.0):.2f} "
                                f"gain={quality.get('gain', 1.0):.2f}"
                            )
                        voice_skip_reason = (
                            voice_recognizer.last_embedding_error() or "no_embedding"
                            if emb is None else None
                        )
                        if emb is not None:
                            match = voice_store.match(emb)
                            if match:
                                prof, score_max, score_avg = match
                                t_avg, t_max, t_guard = compute_acceptance_thresholds(
                                    prof, recognizer=voice_recognizer
                                )
                            else:
                                prof, score_max, score_avg, t_avg, t_max, t_guard = None, None, None, None, None, None
                            accept = bool(prof) and should_accept_voice_match(
                                score_avg=score_avg,
                                score_max=score_max,
                                t_avg=t_avg or 0.0,
                                t_max=t_max or 0.0,
                                t_guard=t_guard or 0.0,
                            )
                            if accept and prof is not None and score_avg is not None and t_avg is not None:
                                apply_voice_match_to_state(
                                    state,
                                    prof=prof,
                                    score_avg=float(score_avg),
                                    t_avg=float(t_avg),
                                    score_max=score_max,
                                    embedding=emb,
                                    voice_store=voice_store,
                                    identity=identity_map,
                                    identity_kwargs={"transport": "local"},
                                    update_min_score=VOICE_EMB_UPDATE_MIN_SCORE,
                                    history_size=VOICE_EMB_HISTORY,
                                )
                                print(f"[VOICE] matched user_id={prof.user_id} avg={score_avg:.3f} max={score_max:.3f} thr_avg={t_avg:.3f} evidence=fresh duration_s={audio_seconds:.2f}")
                            else:
                                _within_sticky = can_retain_voice_match(
                                    state, candidate_id=prof.user_id if prof else None,
                                    score_avg=score_avg, guard_threshold=t_guard or 0.0,
                                    now=time.time(), sticky_seconds=VOICE_MATCH_STICKY_SECONDS,
                                )
                                if _within_sticky:
                                    print(
                                        f"[VOICE] retained user_id={state.user_id} evidence=recent "
                                        f"age_s={time.time() - state.last_voice_match_at:.1f} "
                                        f"candidate={prof.user_id} avg={score_avg:.3f} guard={t_guard:.3f}"
                                    )
                                else:
                                    if prof is not None:
                                        print(
                                            f"[VOICE] rejected candidate={prof.user_id} avg={score_avg:.3f} "
                                            f"max={score_max:.3f} thr_avg={t_avg:.3f} thr_max={t_max:.3f} "
                                            f"guard={t_guard:.3f} evidence=fresh"
                                        )
                                    else:
                                        print("[VOICE] unmatched reason=no_unambiguous_profile evidence=fresh")
                                    clear_voice_match(state)
                                    change_voice_user(state, "user:unknown")
                                is_tool_confirm = state.pending_tool_call and (
                                    _is_affirmation(text) or _is_negation(text)
                                )
                                if not is_tool_confirm and not _within_sticky:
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

                if state.recognized_voice_score is None:
                    recent_voice_match = has_recent_voice_match(
                        state, now=time.time(), sticky_seconds=VOICE_MATCH_STICKY_SECONDS,
                    )
                    if voice_skip_reason:
                        age = max(0.0, time.time() - state.last_voice_match_at) if state.last_voice_match_at else None
                        age_label = f"{age:.1f}" if age is not None else "none"
                        print(
                            f"[VOICE] skipped reason={voice_skip_reason} duration_s={audio_seconds:.2f} "
                            f"min_s={VOICE_MIN_SECONDS:.2f} "
                            f"evidence={'recent' if recent_voice_match else 'unverified'} "
                            f"match_age_s={age_label} sticky_s={VOICE_MATCH_STICKY_SECONDS:.0f}"
                        )
                    if not recent_voice_match:
                        if state.user_id != "user:unknown":
                            print(f"[VOICE] identity_expired user_id={state.user_id}; a longer phrase is needed to verify again")
                        clear_voice_match(state)
                        change_voice_user(state, "user:unknown")

            ctx = _conversation_context_by_user.setdefault(state.user_id, ConversationContext())
            ctx.set_user_spoke(text)
            # Mirror into the optional spontaneous-loop group ctx so its
            # silence_since_anyone() reflects real activity. Best-effort.
            if _cli_group_ctx is not None:
                try:
                    _cli_group_ctx.record_speech(state.user_id, text)
                except Exception:
                    pass
            # Cache the tone on RuntimeState so process_text_turn doesn't re-run
            # the regex detector — see audit LAT-2.
            state.current_tone = ctx.current_tone.name
            # Did the user barge in over Rin's last reply? The flag is set
            # by speak_with_barge_in and consumed exactly once here so the
            # next prompt can acknowledge the cut-off.
            state.was_interrupted = bool(ux.pop("interrupted", False))
            # CLI mood hint for the LLM (parity with Discord). Set before
            # process_text_turn so it ends up in the prompt context block.
            try:
                _hint = _cli_mood.get_mood_instruction()
                state.mood_hint = _hint if _hint else None
            except Exception:
                state.mood_hint = None

            # Inject screen context into runtime state
            if _screen_ctx is not None and not _screen_ctx.is_stale(max_age_sec=60):
                state.screen_context = _screen_ctx.to_context_string()
            else:
                state.screen_context = None
            # ... and what her room camera measures, when there is one
            state.room_context = _room.line() if _room is not None else None

            # CLI activity hint (Discord injects Rich Presence here; CLI
            # uses an opt-in foreground-window title — see RIN_CLI_ACTIVITY_CONTEXT).
            try:
                state.activity_context = _cli_get_activity_context()
            except Exception:
                state.activity_context = None

            trace_id = new_trace_id()
            nlu = nlu_parse(text, trace_id=trace_id)

            # Cold-start notice: if the local model isn't resident yet, the
            # first token can take 30s+ — say so instead of dead air.
            if not _ollama_coord.model_loaded:
                _cold_line = "Give me a sec — my brain's still spinning up."
                print(f"\nRIN (cold-start): {_cold_line}")
                speak_with_barge_in(tts, _cold_line, ux, allow_barge_in=False)

            _use_streaming = True
            check_stop()
            _stream_cancel = threading.Event()
            _audio_q: queue.Queue = queue.Queue()
            ux.update(_stream_cancel=_stream_cancel, _audio_q=_audio_q)
            # Reuse the tone already detected by ConversationContext above
            # — see audit LAT-2.
            _detected_tone_name = ctx.current_tone.name

            _stream_callback = StreamingSentenceCallback(
                synthesize_fn=tts.synthesize_to_file,
                audio_queue=_audio_q,
                config=StreamingTTSConfig(
                    avatar_reactions=True,
                    enable_speech_effects=ENABLE_SPEECH_EFFECTS,
                    enable_reactions=ENABLE_SPEECH_EFFECTS,
                    tone_name=_detected_tone_name,
                    mood_energy=_cli_mood.energy,
                    mood_valence=_cli_mood.valence,
                ),
                cancel_flag=_stream_cancel.is_set,
            )
            ux["_stream_callback"] = _stream_callback

            # Start playback worker NOW — it blocks on the queue until
            # the on_sentence callback puts WAV files.  This means audio
            # starts playing as soon as the first sentence is synthesized,
            # while the LLM is still generating the rest.
            _playback_thread = start_playback_worker(
                _audio_q, _stream_cancel, cleanup=True,
            )

            # Watch the mic for the whole reply, not just the tail after the
            # model finishes. The old monitor started once synthesis was done,
            # so talking over the first sentences did nothing.
            _barge_stop = threading.Event()
            ux["_barge_stop"] = _barge_stop
            _barge_thread: Optional[threading.Thread] = None
            if _allow_barge_in_for_user(state.user_id):
                def _cancel_streamed_reply() -> None:
                    _stream_cancel.set()
                    _stream_callback.cancel()

                def _run_barge_monitor() -> None:
                    try:
                        _monitor_barge_in_blocking(
                            stop_event=_barge_stop,
                            on_barge_in=_cancel_streamed_reply,
                            state_label="speaking",
                            ux=ux,
                        )
                    except Exception as e:
                        print(f"[BARGE] monitor failed: {e}")
                _barge_thread = threading.Thread(target=_run_barge_monitor, daemon=True)
                _barge_thread.start()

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
                    nlu_result=nlu,
                    on_sentence=_stream_callback,
                    chat_callers=chat_callers,
                )
            elif should_use_backchannel(nlu.confidence, threshold=BACKCHANNEL_CONFIDENCE_THRESHOLD):
                _use_streaming = False
                reply_bc = _backchannel_reply(text, call_local, call_openai, tone=ctx.current_tone)
                session_add_turn_to_history(
                    state.user_id, text, reply_bc, persist=state.memory_write_enabled,
                )
                turn_result = TurnResult(
                    reply=reply_bc,
                    allow_persistence=MEMORY_ENABLED and state.memory_write_enabled,
                )
                if PRINT_ROUTER_DEBUG:
                    print("[CONV] backchannel reply (low intent confidence)")
                print(f"\nRIN (BACKCHANNEL): {reply_bc}", flush=True)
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
                    nlu_result=nlu,
                    on_sentence=_stream_callback,
                    chat_callers=chat_callers,
                )

            _touch_ollama_activity()
            # NOTE: user_turn_end() is deferred until AFTER audio playback
            # so screen awareness can't sneak in a vision request while
            # Rin is still speaking.

            reply = turn_result.reply

            def _end_barge_watch() -> None:
                _barge_stop.set()
                if _barge_thread is not None:
                    # Phase 2 keeps the mic until they finish the interruption,
                    # so this can outlast playback.
                    _barge_thread.join(timeout=16.0)

            # Join the synth thread either way so it can't outlive the turn.
            _stream_callback.finish()
            interrupted = _stream_cancel.is_set() or bool(ux.get("barge_utterance"))
            if (not interrupted and _use_streaming and _stream_callback.synthesis_failures
                    and not _stream_callback.clips_queued):
                # Every clip failed (speech service down, no network): the answer exists as text only.
                # A turn that just ends in silence looks like she ignored you, so say it in the log
                # and give an audible cue.
                print("\n[TTS] None of that reply could be spoken (the speech service failed "
                      f"{_stream_callback.synthesis_failures} time(s)). The text is above.")
                try:
                    import winsound
                    winsound.MessageBeep(winsound.MB_ICONEXCLAMATION)
                except Exception:
                    pass
            if interrupted:
                _audio_q.put(SENTINEL_CANCEL)
                _playback_thread.join(timeout=1.5)
                _end_barge_watch()
                print("\n[BARGE] interrupted — listening to you")
            elif _use_streaming and _stream_callback.sentence_count > 0:
                _audio_q.put(SENTINEL_DONE)
                _set_state(ux, UXState.SPEAKING)
                if PRINT_ROUTER_DEBUG:
                    print(f"[STREAM] streamed {_stream_callback.sentence_count} sentence(s)")
                _playback_thread.join()
                _end_barge_watch()
            else:
                # No sentences were streamed (backchannel, early return, error).
                _audio_q.put(SENTINEL_DONE)
                _playback_thread.join(timeout=1.5)
                _end_barge_watch()
                if not ux.get("barge_utterance"):
                    if PRINT_ROUTER_DEBUG:
                        print("[STREAM] fallback to speak_with_barge_in")
                    speak_with_barge_in(tts, reply, ux, allow_barge_in=_allow_barge_in_for_user(state.user_id))

            # Now that audio playback is complete, release the coordinator
            _ollama_coord.user_turn_end()

            ctx.set_rin_spoke(reply, is_question=is_rin_question(reply))
            ctx.set_rin_finished_speaking()

            # Keep the (optional) spontaneous-loop's group ctx in sync so it
            # can use silence_since_anyone() correctly. Best-effort.
            if _cli_group_ctx is not None:
                try:
                    _cli_group_ctx.record_rin_speech()
                except Exception:
                    pass

            # Update + persist Rin's mood (CLI parity with Discord). Best-effort
            # — never let mood persistence break the turn.
            try:
                _cli_mood.update_from_interaction(ctx.current_tone)
                if turn_result.allow_persistence and hasattr(mem_store, "_conn"):
                    _save_mood_fn(mem_store._conn, _cli_mood)  # type: ignore[attr-defined]
            except Exception:
                pass

            # Memorable-moment capture: high-energy exchanges may be stored
            # as "moment" memories for later inside-joke callbacks.
            try:
                from runtime.moments import maybe_capture_moment
                maybe_capture_moment(
                    mem_store,
                    user_id=state.user_id,
                    user_text=text,
                    reply_text=turn_result.reply or "",
                    tone_name=state.current_tone,
                    allow_persistence=turn_result.allow_persistence,
                )
            except Exception:
                pass

            _set_state(ux, UXState.IDLE)

            if turn_result.should_sleep:
                awake = False
                # Don't carry a pending question across sleep — the goodnight
                # line being phrased as a question caused a bizarre nudge
                # right after the next wake (CLI session audit).
                for _ctx in _conversation_context_by_user.values():
                    _ctx.reset_pending_question()
                continue

            if turn_result.should_exit:
                break

    finally:
        _stop_active_runtime(ux)
        # Order matters: stop everything that can send Ollama requests, let
        # the queued memory/summary work finish on the chat model, and only
        # then unload. Unloading first let a late screen check reload the
        # vision model after exit.
        from avatar.runtime import close as _close_avatar
        _close_avatar()
        _warmup_stop.set()
        for _ev in (_screen_stop, _agenda_stop, _spontaneous_stop):
            _ev.set()
        if _startup_warmup_thread is not None:
            _startup_warmup_thread.join(timeout=3.0)
        if _screen_thread is not None:
            _screen_thread.join(timeout=3.0)
        _close_active_stt(ux)
        try:
            get_background_scheduler().flush(timeout=1.0 if os.environ.get("RIN_CONTROL_STOP_FILE") else 15.0)
        except Exception as e:
            print(f"[BACKGROUND] flush on exit failed: {e}")
        try:
            session_log.flush_session_log()
        except Exception:
            pass
        try:
            from runtime.retention import stop_daily_sweep_thread
            stop_daily_sweep_thread(timeout=1.0)
        except Exception:
            pass
        _ollama_coord.unload_all()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nRin stopped.")
