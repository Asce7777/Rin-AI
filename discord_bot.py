import asyncio
import json
import logging
import atexit
import subprocess
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()

import numpy as np
import re

try:
    import torch
except Exception:
    torch = None

from discord.opus import OpusError
import discord
from discord.ext import commands, voice_recv
import azure.cognitiveservices.speech as speechsdk
from openwakeword.model import Model as OWWModel

# Patch voice_recv to ignore occasional Opus decode errors
_orig_decode_packet = voice_recv.opus.PacketDecoder._decode_packet


def _decode_packet_safe(self, packet):
    try:
        return _orig_decode_packet(self, packet)
    except OpusError:
        return packet, b""


voice_recv.opus.PacketDecoder._decode_packet = _decode_packet_safe

# Reduce noisy discord voice/ffmpeg logs in terminal
logging.getLogger("discord.player").setLevel(logging.WARNING)
logging.getLogger("discord.ext.voice_recv.reader").setLevel(logging.WARNING)

from brains.ollama_coordinator import OllamaCoordinator
_ollama_coord = OllamaCoordinator()
_ollama_warm_lock = threading.Lock()
_screen_ctx_discord = None
_game_mode_active = False


def _touch_ollama_activity() -> None:
    _ollama_coord.touch()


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


def _log_sleep_transcript(
    *,
    guild_id: Optional[int],
    channel_id: Optional[int],
    user_id: str,
    user_label: str,
    text: str,
    ts: float,
) -> None:
    try:
        session_log._cleanup_logs(
            DISCORD_SLEEP_LOG_DIR,
            prefix="sleep_",
            max_age_days=LOG_RETENTION_DAYS,
            max_files=LOG_MAX_FILES,
            archive_enabled=LOG_ARCHIVE_ENABLED,
            archive_dir=LOG_ARCHIVE_DIR,
        )
        Path(DISCORD_SLEEP_LOG_DIR).mkdir(parents=True, exist_ok=True)
        p = Path(DISCORD_SLEEP_LOG_DIR) / "sleep_transcripts.jsonl"
        obj = {
            "ts": ts,
            "guild_id": guild_id,
            "channel_id": channel_id,
            "user_id": user_id,
            "user_label": user_label,
            "text": text,
        }
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentence-sized chunks for streaming TTS.
    Groups very short sentences together to avoid choppy playback.
    """
    if not text or not text.strip():
        return []
    text = text.strip()
    # If text is short enough, don't split
    if len(text) <= 80:
        return [text]
    # Split on sentence boundaries
    raw_sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(raw_sentences) <= 1:
        return [text]
    # Group very short sentences together (min ~30 chars per TTS chunk)
    chunks: list[str] = []
    current = ""
    for s in raw_sentences:
        s = s.strip()
        if not s:
            continue
        if current and len(current) + len(s) + 1 > 120:
            chunks.append(current.strip())
            current = s
        else:
            current = (current + " " + s).strip() if current else s
    if current.strip():
        chunks.append(current.strip())
    return chunks if chunks else [text]


def _split_discord_message(text: str, limit: int = 2000) -> list[str]:
    s = (text or "").strip()
    if not s:
        return []
    if len(s) <= limit:
        return [s]
    parts: list[str] = []
    remaining = s
    while remaining:
        if len(remaining) <= limit:
            parts.append(remaining)
            break
        # Prefer splitting on blank lines, then single newlines, then spaces.
        cut = remaining.rfind("\n\n", 0, limit)
        if cut == -1:
            cut = remaining.rfind("\n", 0, limit)
        if cut == -1:
            cut = remaining.rfind(" ", 0, limit)
        if cut == -1:
            cut = limit
        chunk = remaining[:cut].rstrip()
        parts.append(chunk)
        remaining = remaining[cut:].lstrip()
    return parts


async def _send_discord_message(channel: discord.abc.Messageable, text: str) -> None:
    for part in _split_discord_message(text):
        await channel.send(part)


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


atexit.register(_unload_ollama_on_exit)

from config import (
    DISCORD_BOT_TOKEN,
    DISCORD_COMMAND_PREFIX,
    DISCORD_ALLOWED_CHANNELS,
    DISCORD_ALLOWED_GUILDS,
    DISCORD_ADMIN_USER_IDS,
    DISCORD_USE_VOICE_ID,
    DISCORD_SINGLE_TURN_MODE,
    DISCORD_VOICE_SAMPLE_RATE,
    DISCORD_VOICE_FRAME_MS,
    DISCORD_VOICE_MIN_SECONDS,
    DISCORD_VOICE_RMS_THRESHOLD,
    DISCORD_BARGE_RMS_THRESHOLD,
    DISCORD_BARGE_HOLD_WRITES,
    DISCORD_EOT_SILENCE_WRITES,
    DISCORD_WHISPER_MODEL,
    DISCORD_WHISPER_BEAM_SIZE,
    DISCORD_WHISPER_CONDITION_ON_PREV,
    DISCORD_WHISPER_INITIAL_PROMPT,
    DISCORD_AUDIO_HIGH_PASS,
    DISCORD_AUDIO_NOISE_GATE,
    DISCORD_AUDIO_NORMALIZE,
    DISCORD_AUDIO_NOISE_GATE_THRESHOLD,
    DISCORD_AUDIO_HIGH_PASS_CUTOFF,
    STT_HALLUCINATION_FILTER,
    DISCORD_DEBUG,
    DISCORD_TTS_KEEP_FILES,
    DISCORD_SLEEP_LOG,
    DISCORD_SLEEP_LOG_DIR,
    TOOLS_ENABLED,
    TOOLS_AUDIT_DIR,
    TOOLS_ALLOW_DELETE,
    TOOLS_RATE_LIMIT_PER_MIN,
    LOG_RETENTION_DAYS,
    LOG_MAX_FILES,
    LOG_ARCHIVE_ENABLED,
    LOG_ARCHIVE_DIR,
    TOOL_COOLDOWN_HEAVY_SECONDS,
    MEMORY_ENABLED,
    MEMORY_MAX_CONTEXT_ITEMS,
    MEMORY_DB_DIR,
    MEMORY_BACKEND,
    MEMORY_SQLITE_PATH,
    RAG_ENABLED,
    RAG_TOP_K,
    RAG_MIN_SCORE,
    DEFAULT_STT_MODE,
    DEFAULT_CHAT_MODE,
    OPENAI_CHAT_MODEL,
    OPENAI_STORE,
    ROUTER_LOCAL_MAX_CHARS,
    ROUTER_FORCE_OPENAI_WORDS,
    OLLAMA_HOST,
    OLLAMA_AUTO_START,
    OLLAMA_AUTO_PULL,
    OLLAMA_WARMUP,
    OLLAMA_IDLE_UNLOAD_SECONDS,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    OLLAMA_TEMPERATURE,
    OLLAMA_REPEAT_PENALTY,
    LOCAL_MODEL_NAME,
    LOCAL_VISION_MODEL,
    BRAIN_FALLBACK_TO_CLOUD,
    PRINT_ROUTER_DEBUG,
    SCREEN_AWARENESS_ENABLED,
    SCREEN_AWARENESS_IN_DISCORD,
    SCREEN_CAPTURE_INTERVAL_SEC,
    SCREEN_VISION_MODEL,
    SCREEN_CHANGE_THRESHOLD,
    SCREEN_VISION_BACKEND,
    SCREEN_GAME_MODE,
    SCREEN_GAME_CAPTURE_SEC,
    SCREEN_GAME_VISION_BACKEND,
    SCREEN_VISION_MODEL_CLOUD,
    VOICE_ID_ENABLED,
    VOICE_DB_DIR,
    VOICE_MATCH_THRESHOLD,
    VOICE_MATCH_THRESHOLD_ECAPA,
    VOICE_MATCH_THRESHOLD_MAX,
    VOICE_MATCH_THRESHOLD_MAX_ECAPA,
    VOICE_MATCH_THRESHOLD_GUARD,
    VOICE_MATCH_THRESHOLD_GUARD_ECAPA,
    VOICE_CALIB_SIGMA,
    VOICE_EMB_HISTORY,
    VOICE_EMB_UPDATE_MIN_SCORE,
    AZURE_VOICE,
    VOICE_MIN_SECONDS,
    VOICE_ENROLL_MIN_SECONDS,
    VOICE_ENROLL_PHRASES,
    VOICE_EMBED_BACKEND,
    VOICE_EMBED_MODEL,
    VOICE_EMBED_DEVICE,
    IDENTITY_MAP_PATH,
    IDENTITY_PROTECTED_IDS,
    LOCAL_WHISPER_MODEL_SIZE,
    LOCAL_WHISPER_LANGUAGE,
    LOCAL_WHISPER_DEVICE,
    LOCAL_WHISPER_COMPUTE_TYPE,
    LOCAL_WHISPER_BEAM_SIZE,
    LOCAL_WHISPER_TEMPERATURE,
    LOCAL_WHISPER_CPU_FALLBACK,
    LOCAL_WHISPER_CPU_FALLBACK_COMPUTE,
    LOCAL_WHISPER_CPU_FALLBACK_MIN_SECONDS,
    LOCAL_WHISPER_VAD_FILTER,
    LOCAL_WHISPER_CONDITION_ON_PREV,
    WAKEWORD_CHUNK_SAMPLES,
    WAKEWORD_THRESHOLD,
    WAKEWORD_HOLD_CHUNKS,
    WAKEWORD_COOLDOWN_SEC,
    WAKEWORD_MODEL_PATH,
    WAKEWORD_INFERENCE,
)
from contracts import RuntimeState, Transcript, IntentResult, new_trace_id
from brains.orchestrator import BrainKnobs, build_brain_callers
from brains.local_brain import OllamaConfig, unload_model
from tools import (
    ToolAuditLogger,
    ToolExecutor,
    build_default_registry,
    ToolPermissions,
    default_permissions,
    parse_tool_calls,
)
from voice import VoiceRecognizer, VoiceProfileStore
from memory import MemoryStore, get_memory_store
from local_stt_faster_whisper import FasterWhisperSTT
from audio.preprocessing import AudioPreprocessor
from runtime.text_turn import process_text_turn, runtime_context as build_runtime_context
from runtime import session_log
from runtime.identity import IdentityMap
from runtime.conversation_manager import (
    ConversationContext,
    GroupConversationContext,
    is_rin_question,
    should_use_backchannel,
    generate_backchannel_prompt,
    should_rin_engage,
    is_addressed_to_rin,
)
from runtime.session import add_turn_to_history as session_add_turn_to_history
from runtime.text_turn import TurnResult
from training.data_collector import get_collector as get_training_collector
from training.feedback import get_feedback_manager
from config import (
    BACKCHANNEL_CONFIDENCE_THRESHOLD,
    DISCORD_GROUP_MODE_THRESHOLD,
    DISCORD_GROUP_SILENCE_BEFORE_INTERJECT,
    DISCORD_ADDRESS_KEYWORDS,
    DISCORD_GROUP_SPEAKER_WINDOW,
    DISCORD_GROUP_BUSY_UTTERANCES,
    DISCORD_GROUP_BUSY_WINDOW,
    ENABLE_SPEECH_EFFECTS,
    TRAINING_DATA_ENABLED,
)

_sleep_log_enabled = bool(DISCORD_SLEEP_LOG)

from nlu.parser import nlu_parse, nlu_parse_with_llm_fallback
from runtime.backchannel import backchannel_reply as _backchannel_reply


def _parse_id_list(values: list[str]) -> set[str]:
    return {v.strip() for v in values if str(v).strip()}


def _discord_user_label(user: discord.abc.User) -> str:
    for attr in ("display_name", "global_name", "name"):
        val = getattr(user, attr, None)
        if val:
            return str(val)
    return str(getattr(user, "id", ""))


def _normalize_canonical_id(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r"[\x00-\x1F\x7F]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_discord_id(raw: str) -> str:
    s = (raw or "").strip()
    s = re.sub(r"^discord\s*:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\D", "", s)
    return s


ALLOWED_CHANNELS = _parse_id_list(DISCORD_ALLOWED_CHANNELS)
ALLOWED_GUILDS = _parse_id_list(DISCORD_ALLOWED_GUILDS)
ADMIN_USER_IDS = _parse_id_list(DISCORD_ADMIN_USER_IDS)
IDENTITY = IdentityMap(MEMORY_SQLITE_PATH, legacy_json_path=IDENTITY_MAP_PATH)
PROTECTED_IDS = {str(v).strip().lower() for v in IDENTITY_PROTECTED_IDS if str(v).strip()}
_pending_link_confirm: Dict[str, Tuple[str, float]] = {}


def _is_protected_canonical(canonical_id: str) -> bool:
    return (canonical_id or "").strip().lower() in PROTECTED_IDS


def _check_link_confirm(discord_user_id: str, target_canonical: str) -> bool:
    key = str(discord_user_id)
    pending = _pending_link_confirm.get(key)
    if not pending:
        return False
    canon, exp = pending
    if time.time() > exp:
        _pending_link_confirm.pop(key, None)
        return False
    return canon == target_canonical


def _set_link_confirm(discord_user_id: str, target_canonical: str, ttl_s: float = 60.0) -> None:
    _pending_link_confirm[str(discord_user_id)] = (target_canonical, time.time() + ttl_s)


def _allow_discord_context(message: discord.Message) -> bool:
    if message.guild and ALLOWED_GUILDS:
        if str(message.guild.id) not in ALLOWED_GUILDS:
            return False
    if message.channel and ALLOWED_CHANNELS:
        if str(message.channel.id) not in ALLOWED_CHANNELS:
            return False
    return True


def _allow_tools_for_discord(state: RuntimeState, discord_user_id: str) -> bool:
    if str(discord_user_id) not in ADMIN_USER_IDS:
        return False
    if not DISCORD_USE_VOICE_ID:
        return True
    score = state.recognized_voice_score
    threshold = state.recognized_voice_threshold
    canonical = IDENTITY.resolve(transport="discord", discord_user_id=str(discord_user_id))
    return (score is not None) and (threshold is not None) and (score >= threshold) and (state.user_id == canonical)

def _allow_tools_for_discord_text(state: RuntimeState, discord_user_id: str) -> bool:
    # Text-only commands cannot verify voice; allow admin-only tools here.
    return str(discord_user_id) in ADMIN_USER_IDS

def _voice_threshold(voice_recognizer: Optional[VoiceRecognizer], kind: str) -> float:
    is_ecapa = bool(voice_recognizer and voice_recognizer.backend_name() == "ecapa")
    if kind == "match":
        return VOICE_MATCH_THRESHOLD_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD
    if kind == "max":
        return VOICE_MATCH_THRESHOLD_MAX_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD_MAX
    if kind == "guard":
        return VOICE_MATCH_THRESHOLD_GUARD_ECAPA if is_ecapa else VOICE_MATCH_THRESHOLD_GUARD
    raise ValueError("unknown_threshold_kind")


def _calibrated_threshold(prof, *, kind: str, voice_recognizer: Optional[VoiceRecognizer]) -> float:
    base = _voice_threshold(voice_recognizer, kind)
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


def _downsample(samples: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    """Resample audio to out_rate. Delegates to audio.preprocessing."""
    from audio.preprocessing import resample
    return resample(samples, in_rate, out_rate)


def _to_mono(samples: np.ndarray) -> np.ndarray:
    """Convert stereo to mono. Delegates to audio.preprocessing."""
    from audio.preprocessing import to_mono
    return to_mono(samples)


# Shared audio preprocessor instance for Discord -> STT pipeline
_discord_audio_preprocessor = AudioPreprocessor(
    target_sample_rate=16000,
    enable_high_pass=DISCORD_AUDIO_HIGH_PASS,
    high_pass_cutoff_hz=DISCORD_AUDIO_HIGH_PASS_CUTOFF,
    enable_noise_gate=DISCORD_AUDIO_NOISE_GATE,
    noise_gate_threshold_rms=DISCORD_AUDIO_NOISE_GATE_THRESHOLD,
    enable_normalize=DISCORD_AUDIO_NORMALIZE,
)


def _average_embeddings(embs: list[np.ndarray]) -> Optional[np.ndarray]:
    items = [e for e in embs if isinstance(e, np.ndarray) and e.size > 0]
    if not items:
        return None
    try:
        return np.mean(np.stack(items), axis=0)
    except Exception:
        return items[0]


@dataclass
class VoiceSegment:
    user_id: str
    audio_i16: np.ndarray
    rms: float
    ts: float


class DiscordVoiceRouter(voice_recv.AudioSink):
    def wants_opus(self) -> bool:
        return False

    def __init__(
        self,
        *,
        bot: commands.Bot,
        voice_client: discord.VoiceClient,
        text_channel: discord.TextChannel,
        mem_store: MemoryStore,
        tool_executor: Optional[ToolExecutor],
        voice_store: Optional[VoiceProfileStore],
        voice_recognizer: Optional[VoiceRecognizer],
        stt: Optional[FasterWhisperSTT],
        stt_ready: Optional[threading.Event],
        brain_knobs: BrainKnobs,
        call_local,
        call_openai,
        call_local_stream=None,
    ):
        super().__init__()
        self.bot = bot
        self._voice_client = voice_client
        self.text_channel = text_channel
        self.mem_store = mem_store
        self.tool_executor = tool_executor
        self.voice_store = voice_store
        self.voice_recognizer = voice_recognizer
        self._stt = stt or FasterWhisperSTT()
        self._owns_stt = stt is None
        self._stt_ready = stt_ready
        self._stt_warned = False
        self.brain_knobs = brain_knobs
        self.call_local = call_local
        self.call_openai = call_openai
        self.call_local_stream = call_local_stream

        self._buffers: Dict[str, list[np.ndarray]] = {}
        self._silence_frames: Dict[str, int] = {}
        self._in_speech: Dict[str, bool] = {}
        self._user_labels: Dict[str, str] = {}
        self._queue: "queue.PriorityQueue[Tuple[float, float, VoiceSegment]]" = queue.PriorityQueue()
        self._lock = threading.Lock()
        self._processing = False
        self._queued_count = 0
        self._single_turn_mode = bool(DISCORD_SINGLE_TURN_MODE)

        self._worker = threading.Thread(target=self._process_queue, daemon=True)
        self._worker.start()

        self._tts_queue: "queue.Queue[str]" = queue.Queue()
        self._tts_worker = threading.Thread(target=self._process_tts, daemon=True)
        self._tts_worker.start()
        self._music_queue: "queue.Queue[str]" = queue.Queue()
        self._music_worker = threading.Thread(target=self._process_music, daemon=True)
        self._music_worker.start()
        self._music_playing = False
        self._music_stop = False
        self._rin_speaking = False
        self._rin_speaking_since: float = 0.0
        self._barge_run = 0
        self._tts_cancel = False
        self._conversation_ctx: Dict[str, ConversationContext] = {}
        self._group_ctx = GroupConversationContext()
        self._processing_user: Optional[str] = None  # per-user gate (replaces blanket single-turn drop)

        # Seed group context with current voice channel members so group mode
        # is detected immediately on join/rejoin (not only after everyone speaks).
        try:
            channel = voice_client.channel
            if channel and hasattr(channel, 'members'):
                human_ids = [str(m.id) for m in channel.members if not m.bot]
                if human_ids:
                    self._group_ctx.seed_members(human_ids)
        except Exception:
            pass

        self._disconnecting = False
        self._sleeping = False
        self._sleep_epoch = 0.0
        self._last_drop_log: float = 0.0

        # Dynamic mood system
        from runtime.mood import MoodState, load_mood, save_mood
        self._mood = MoodState(last_updated=time.time())
        try:
            if hasattr(mem_store, '_conn'):
                self._mood = load_mood(mem_store._conn)
        except Exception:
            pass

        # Spontaneous interjection background thread
        self._spontaneous_stop = threading.Event()
        from runtime.spontaneous import spontaneous_loop
        self._spontaneous_thread = threading.Thread(
            target=spontaneous_loop,
            kwargs={
                "group_ctx": self._group_ctx,
                "conversation_ctxs": self._conversation_ctx,
                "mood": self._mood,
                "call_local": self.call_local,
                "synthesize_fn": self._synthesize_to_wav,
                "tts_queue": self._tts_queue,
                "is_sleeping_fn": lambda: self._sleeping,
                "is_speaking_fn": lambda: self._rin_speaking,
                "stop_event": self._spontaneous_stop,
            },
            daemon=True,
        )
        self._spontaneous_thread.start()

        self._wakeword: Optional[OWWModel] = None
        self._wakeword_hits: Dict[str, int] = {}
        self._wakeword_last_fire = 0.0
        try:
            if WAKEWORD_MODEL_PATH:
                self._wakeword = OWWModel(
                    wakeword_models=[WAKEWORD_MODEL_PATH],
                    inference_framework=WAKEWORD_INFERENCE,
                )
            else:
                self._wakeword = OWWModel(inference_framework=WAKEWORD_INFERENCE)
            self._wakeword_hits = {k: 0 for k in self._wakeword.models.keys()}
        except Exception as e:
            self._wakeword = None
            print(f"[DISCORD] wakeword disabled: {e}")

        self._tts_enabled = bool(os.environ.get("AZURE_SPEECH_KEY")) and bool(os.environ.get("AZURE_SPEECH_REGION"))
        if self._tts_enabled:
            self._speech_config = speechsdk.SpeechConfig(
                subscription=os.environ.get("AZURE_SPEECH_KEY"),
                region=os.environ.get("AZURE_SPEECH_REGION"),
            )
            self._speech_config.speech_synthesis_voice_name = AZURE_VOICE
            # Pre-generate reaction clips in background
            def _gen_reactions():
                try:
                    from audio.reactions import generate_all_reactions
                    n = generate_all_reactions(self._speech_config, AZURE_VOICE)
                    if n:
                        print(f"[REACTIONS] {n} clips ready")
                except Exception as e:
                    print(f"[REACTIONS] generation error: {e}")
            threading.Thread(target=_gen_reactions, daemon=True).start()

    _SPEAKING_WATCHDOG_SEC = 120.0

    def write(self, user: discord.User, data: voice_recv.VoiceData) -> None:
        if user.bot:
            return
        pcm = data.pcm
        if not pcm:
            return
        # Watchdog: if _rin_speaking has been True for too long, force-clear it.
        if self._rin_speaking and self._rin_speaking_since > 0:
            if (time.time() - self._rin_speaking_since) > self._SPEAKING_WATCHDOG_SEC:
                print("[TTS] watchdog: _rin_speaking stuck, force-clearing")
                self._rin_speaking = False
                self._rin_speaking_since = 0.0
                self._tts_cancel = False
        samples = np.frombuffer(pcm, dtype=np.int16)
        rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2))) if samples.size else 0.0
        uid = str(user.id)
        self._user_labels[uid] = _discord_user_label(user)
        with self._lock:
            # Per-user processing gate: only drop audio from the user currently
            # being processed, allowing other users to still buffer their audio.
            if self._single_turn_mode and not (self._sleeping and _sleep_log_enabled):
                if self._processing_user == uid and (self._processing or self._queued_count > 0):
                    self._buffers[uid] = []
                    self._silence_frames[uid] = 0
                    self._in_speech[uid] = False
                    now_drop = time.time()
                    if now_drop - self._last_drop_log > 5.0:
                        if PRINT_ROUTER_DEBUG:
                            print(f"[DISCORD] single-turn drop user={uid} (suppressing repeats for 5s)")
                        self._last_drop_log = now_drop
                    return
            buf = self._buffers.setdefault(uid, [])
            buf.append(samples)
            silence = self._silence_frames.get(uid, 0)
            in_speech = self._in_speech.get(uid, False)
            if rms > DISCORD_VOICE_RMS_THRESHOLD:
                in_speech = True
                silence = 0
            elif in_speech:
                silence += 1
            self._in_speech[uid] = in_speech
            self._silence_frames[uid] = silence

            if self._rin_speaking and rms > DISCORD_BARGE_RMS_THRESHOLD:
                self._barge_run += 1
                if self._barge_run >= DISCORD_BARGE_HOLD_WRITES:
                    self._tts_cancel = True
                    self._barge_run = 0
                    self._rin_speaking = False
                    try:
                        self._voice_client.stop()
                    except Exception:
                        pass
                    self._tts_queue.put("CANCEL")
            else:
                self._barge_run = 0

            if in_speech and silence >= DISCORD_EOT_SILENCE_WRITES:
                audio = np.concatenate(buf, axis=0)
                self._buffers[uid] = []
                self._in_speech[uid] = False
                self._silence_frames[uid] = 0
                # audio is interleaved stereo (2 samples per time-step)
                duration_s = float(audio.size) / float(DISCORD_VOICE_SAMPLE_RATE * 2)
                if duration_s < DISCORD_VOICE_MIN_SECONDS:
                    return
                seg = VoiceSegment(user_id=uid, audio_i16=audio, rms=rms, ts=time.time())
                if self._single_turn_mode and not (self._sleeping and _sleep_log_enabled):
                    if self._processing_user == uid and (self._processing or self._queued_count > 0):
                        return
                self._queue.put((-rms, seg.ts, seg))
                self._queued_count += 1

    def cleanup(self) -> None:
        try:
            self._spontaneous_stop.set()
        except Exception:
            pass
        try:
            if self._owns_stt:
                self._stt.close()
        except Exception:
            pass

    def _process_queue(self) -> None:
        while True:
            _priority, _ts, seg = self._queue.get()
            try:
                with self._lock:
                    self._queued_count = max(0, self._queued_count - 1)
                    self._processing = True
                    self._processing_user = seg.user_id
                self._handle_segment(seg)
            except Exception as e:
                _ollama_coord.user_turn_end()
                print(f"[DISCORD] voice segment error: {e}")
            finally:
                with self._lock:
                    self._processing = False
                    self._processing_user = None

    def set_sleeping(self, sleeping: bool) -> None:
        self._sleeping = sleeping
        if sleeping:
            self._sleep_epoch = time.time()
            self._reset_buffers()
            self._reset_wakeword_state()

    def _disconnect_voice(self, *, reason: str, wait_for_tts: bool = False, wait_timeout_s: float = 6.0) -> None:
        if self._disconnecting:
            return
        self._disconnecting = True

        async def _do_disconnect():
            if wait_for_tts and self._tts_enabled:
                start = time.time()
                while (time.time() - start) < max(0.5, float(wait_timeout_s)):
                    try:
                        playing = self._voice_client.is_playing()
                    except Exception:
                        playing = False
                    queued = not self._tts_queue.empty()
                    if not playing and not queued:
                        break
                    await asyncio.sleep(0.1)
            try:
                await self.text_channel.send(reason)
            except Exception:
                pass
            try:
                await self._voice_client.disconnect()
            except Exception:
                pass
            try:
                gid = self._voice_client.guild.id
                _voice_router_by_guild.pop(int(gid), None)
            except Exception:
                pass

        asyncio.run_coroutine_threadsafe(_do_disconnect(), self.bot.loop)

    def _reset_wakeword_state(self) -> None:
        self._wakeword_last_fire = 0.0
        if self._wakeword:
            self._wakeword_hits = {k: 0 for k in self._wakeword.models.keys()}
            if hasattr(self._wakeword, "reset") and callable(getattr(self._wakeword, "reset")):
                try:
                    self._wakeword.reset()
                except Exception:
                    pass

    def _reset_buffers(self) -> None:
        with self._lock:
            self._buffers = {}
            self._silence_frames = {}
            self._in_speech = {}

    def _detect_wakeword(self, samples_16k: np.ndarray) -> bool:
        if not self._wakeword:
            return False
        if samples_16k.size == 0:
            return False
        chunk = max(1, int(WAKEWORD_CHUNK_SAMPLES))
        audio = samples_16k.astype(np.int16, copy=False)
        now = time.time()
        for i in range(0, audio.size, chunk):
            chunk_audio = audio[i:i + chunk]
            if chunk_audio.size == 0:
                continue
            pred = self._wakeword.predict(chunk_audio)
            for name, score in pred.items():
                if score >= WAKEWORD_THRESHOLD:
                    self._wakeword_hits[name] = self._wakeword_hits.get(name, 0) + 1
                else:
                    self._wakeword_hits[name] = 0
                if self._wakeword_hits[name] >= WAKEWORD_HOLD_CHUNKS:
                    if (now - self._wakeword_last_fire) < WAKEWORD_COOLDOWN_SEC:
                        self._wakeword_hits[name] = 0
                        continue
                    self._wakeword_last_fire = now
                    return True
        return False

    def _handle_segment(self, seg: VoiceSegment) -> None:
        if self._sleeping and seg.ts < self._sleep_epoch:
            return
        user_id = seg.user_id
        canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(user_id))
        state = get_state_for_canonical(canonical_id)
        label = self._user_labels.get(str(user_id))
        if label:
            state.user_label = label

        # Full audio preprocessing: stereo→mono + resample + high-pass + noise gate + normalize
        samples_16k = _discord_audio_preprocessor.process(
            seg.audio_i16, input_sample_rate=DISCORD_VOICE_SAMPLE_RATE, is_stereo=True,
        )

        if self._sleeping:
            if self._detect_wakeword(samples_16k):
                self._sleeping = False
                self._reset_wakeword_state()
                _maybe_warm_ollama(reason="wakeword")
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send("Awake. I'm listening."),
                    self.bot.loop,
                )
                return
            if _sleep_log_enabled:
                if self._stt_ready is not None and not self._stt_ready.is_set():
                    return
                if _discord_stt_error:
                    return
                try:
                    self._stt.begin_turn()
                    self._stt.append_frame_16k(samples_16k)
                    text = self._stt.commit_and_wait_final().strip()
                except Exception:
                    text = ""
                if text:
                    label = self._user_labels.get(str(user_id)) or str(user_id)
                    gid = self.text_channel.guild.id if self.text_channel.guild else None
                    _log_sleep_transcript(
                        guild_id=gid,
                        channel_id=self.text_channel.id,
                        user_id=str(user_id),
                        user_label=label,
                        text=text,
                        ts=time.time(),
                    )
            return

        if state.pending_voice_enroll is not None:
            if (samples_16k.size / 16000.0) < VOICE_ENROLL_MIN_SECONDS:
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send("Please speak a bit longer for enrollment."),
                    self.bot.loop,
                )
                return
            if not (self.voice_recognizer and self.voice_store and self.voice_recognizer.is_ready()):
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send("Voice enrollment isn't available right now."),
                    self.bot.loop,
                )
                state.pending_voice_enroll = None
                return
            emb = self.voice_recognizer.embed(samples_16k)
            if emb is None:
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send("I couldn't capture that phrase. Try again."),
                    self.bot.loop,
                )
                return
            pending = state.pending_voice_enroll
            pending.setdefault("embeddings", []).append(emb)
            remaining = int(pending.get("remaining", VOICE_ENROLL_PHRASES))
            remaining = max(0, remaining - 1)
            pending["remaining"] = remaining
            if remaining > 0:
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send(f"Captured phrase. {remaining} more to go."),
                    self.bot.loop,
                )
                return
            name = pending.get("name") or str(user_id)
            emb_avg = _average_embeddings(pending.get("embeddings") or [])
            if emb_avg is None:
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send("Enrollment failed; no usable audio."),
                    self.bot.loop,
                )
                state.pending_voice_enroll = None
                return
            try:
                canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(user_id))
                self.voice_store.upsert_profile_with_id(
                    user_id=str(canonical_id),
                    name=name,
                    embeddings=pending.get("embeddings") or [emb_avg],
                )
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send("Voice enrollment complete."),
                    self.bot.loop,
                )
            except Exception as e:
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send(f"Enrollment failed: {e}"),
                    self.bot.loop,
                )
            state.pending_voice_enroll = None
            return

        if self.voice_recognizer and self.voice_store and self.voice_recognizer.is_ready():
            emb = self.voice_recognizer.embed(samples_16k)
            if emb is not None:
                prof, score_max, score_avg = self.voice_store.match(emb)
                if prof and score_max is not None and score_avg is not None:
                    t_avg = _calibrated_threshold(prof, kind="match", voice_recognizer=self.voice_recognizer)
                    t_max = _calibrated_threshold(prof, kind="max", voice_recognizer=self.voice_recognizer)
                    t_guard = _calibrated_threshold(prof, kind="guard", voice_recognizer=self.voice_recognizer)
                    accept = (score_avg >= t_avg) or (score_max >= t_max and score_avg >= t_guard)
                    if PRINT_ROUTER_DEBUG:
                        label = prof.user_id if accept else f"~{prof.user_id}(rejected)"
                        print(
                            f"[VOICE_ID] prof={label} score_avg={score_avg:.3f} "
                            f"score_max={score_max:.3f} t_avg={t_avg:.3f} "
                            f"t_max={t_max:.3f} t_guard={t_guard:.3f} "
                            f"accept={accept} discord_uid={user_id}"
                        )
                    if accept:
                        resolved = IDENTITY.resolve(
                            transport="discord",
                            discord_user_id=str(user_id),
                            local_voice_id=prof.user_id,
                        )
                        state.user_id = resolved
                        state.recognized_voice_id = prof.user_id
                        state.recognized_voice_score = float(score_avg)
                        state.recognized_voice_threshold = float(t_avg)
                        self.voice_store.update_last_seen(prof.user_id)
                        if score_max >= VOICE_EMB_UPDATE_MIN_SCORE:
                            self.voice_store.merge_embedding(prof.user_id, emb, max_history=VOICE_EMB_HISTORY)
                    else:
                        state.recognized_voice_id = None
                        state.recognized_voice_score = None
                        state.recognized_voice_threshold = None
                elif PRINT_ROUTER_DEBUG:
                    print("[VOICE_ID] no profile match")

        if self._stt_ready is not None and not self._stt_ready.is_set():
            if not self._stt_warned:
                self._stt_warned = True
                msg = "[DISCORD] STT not ready yet; waiting for model download."
                print(msg)
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send("STT is still loading. Try again in a minute."),
                    self.bot.loop,
                )
            return

        if _discord_stt_error:
            if not self._stt_warned:
                self._stt_warned = True
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send(f"STT failed to start: {_discord_stt_error}"),
                    self.bot.loop,
                )
            return

        ctx = self._conversation_ctx.setdefault(canonical_id, ConversationContext())
        self._stt.begin_turn()
        self._stt.append_frame_16k(samples_16k)

        # Build initial_prompt: domain vocabulary + optional previous text
        initial_parts = []
        if DISCORD_WHISPER_INITIAL_PROMPT:
            initial_parts.append(DISCORD_WHISPER_INITIAL_PROMPT)
        if DISCORD_WHISPER_CONDITION_ON_PREV and ctx.last_user_text:
            initial_parts.append(ctx.last_user_text)
        initial_prompt = " ".join(initial_parts).strip() or None

        text = self._stt.commit_and_wait_final(initial_prompt=initial_prompt).strip()
        if not text:
            return
        print(f"[DISCORD] STT text: {text}")

        # Record speech in group context
        self._group_ctx.record_speech(canonical_id)

        # Group mode engagement check: skip response if Rin shouldn't engage
        if not should_rin_engage(
            text,
            canonical_id,
            self._group_ctx,
            ctx,
            address_keywords=DISCORD_ADDRESS_KEYWORDS,
            group_threshold=DISCORD_GROUP_MODE_THRESHOLD,
            speaker_window=DISCORD_GROUP_SPEAKER_WINDOW,
            busy_utterances=DISCORD_GROUP_BUSY_UTTERANCES,
            busy_window=DISCORD_GROUP_BUSY_WINDOW,
            silence_before_interject=DISCORD_GROUP_SILENCE_BEFORE_INTERJECT,
        ):
            if PRINT_ROUTER_DEBUG:
                print(f"[DISCORD GROUP] skipping response (not addressed, group mode active)")
            # Still update conversation context for history
            ctx.set_user_spoke(text)
            session_add_turn_to_history(canonical_id, text, "")
            return

        ctx.set_user_spoke(text)
        _ollama_coord.user_turn_start()

        # Set group mode hint on state so process_text_turn includes it in the LLM context
        if self._group_ctx.is_group_mode(
            threshold=DISCORD_GROUP_MODE_THRESHOLD,
            window_sec=DISCORD_GROUP_SPEAKER_WINDOW,
        ):
            n_speakers = self._group_ctx.get_active_speaker_count(DISCORD_GROUP_SPEAKER_WINDOW)
            state.group_mode_hint = (
                f"GROUP MODE ({n_speakers} speakers active): "
                "Keep responses to 1-2 short sentences max. "
                "You're one of several people talking."
            )
        else:
            state.group_mode_hint = None

        # Inject mood hint
        mood_hint = self._mood.get_mood_instruction()
        state.mood_hint = mood_hint if mood_hint else None

        # Inject game/activity context from Discord Rich Presence
        try:
            from runtime.activity import get_channel_activities, format_activity_context
            activities = get_channel_activities(self._voice_client)
            act_ctx = format_activity_context(activities)
            state.activity_context = act_ctx if act_ctx else None
        except Exception:
            state.activity_context = None

        # Inject per-user relationship hint
        try:
            from runtime.relationships import load_relationship, save_relationship
            if hasattr(self.mem_store, '_conn'):
                rel = load_relationship(self.mem_store._conn, canonical_id)
                rel.update_from_interaction(ctx.current_tone)
                save_relationship(self.mem_store._conn, rel)
                rel_hint = rel.get_relationship_instruction()
                state.relationship_hint = rel_hint if rel_hint else None
            else:
                state.relationship_hint = None
        except Exception:
            state.relationship_hint = None

        # Inject screen context into runtime state.
        # Use a generous staleness window (5 min) so screen context survives
        # active group conversations where the vision model can't run.
        if _screen_ctx_discord is not None and not _screen_ctx_discord.is_stale(max_age_sec=300):
            state.screen_context = _screen_ctx_discord.to_context_string()
        elif _screen_ctx_discord is not None and _screen_ctx_discord.scene_description:
            state.screen_context = _screen_ctx_discord.to_context_string() + " (note: this may be outdated)"
        else:
            state.screen_context = None

        trace_id = new_trace_id()
        nlu = nlu_parse(text, trace_id=trace_id)
        if nlu.actions:
            result = process_text_turn(
                text=text,
                state=state,
                mem_store=self.mem_store,
                tool_executor=self.tool_executor,
                voice_store=self.voice_store,
                voice_recognizer=self.voice_recognizer,
                brain_knobs=self.brain_knobs,
                call_local=self.call_local,
                call_openai=self.call_openai,
                stt=None,
                tts=None,
                allow_tools_for_user=lambda _uid: _allow_tools_for_discord(state, str(user_id)),
                set_stt_callback=None,
                allow_voice_enroll=False,
                nlu_parse_fn=nlu_parse,
            )
        elif should_use_backchannel(nlu.confidence, threshold=BACKCHANNEL_CONFIDENCE_THRESHOLD):
            # Generate emotionally-aware backchannel using conversation context
            bc_prompt = generate_backchannel_prompt(text, ctx.current_tone)
            try:
                meta_bc: dict = {}
                reply_bc = self.call_local(text, bc_prompt, meta_bc)
                reply_bc = (reply_bc or "").strip()
                if not reply_bc:
                    reply_bc = _backchannel_reply(text, self.call_local, self.call_openai)
            except Exception:
                reply_bc = _backchannel_reply(text, self.call_local, self.call_openai)
            session_add_turn_to_history(canonical_id, text, reply_bc)
            result = TurnResult(reply=reply_bc)
            if PRINT_ROUTER_DEBUG:
                print(f"[DISCORD CONV] backchannel reply (low confidence, tone={ctx.current_tone.name})")
        else:
            # Try streaming path for voice (overlapped LLM + TTS like Neuro-sama)
            streamed = self._try_streaming_voice_reply(text, state, ctx, canonical_id)
            if not streamed:
                result = process_text_turn(
                    text=text,
                    state=state,
                    mem_store=self.mem_store,
                    tool_executor=self.tool_executor,
                    voice_store=self.voice_store,
                    voice_recognizer=self.voice_recognizer,
                    brain_knobs=self.brain_knobs,
                    call_local=self.call_local,
                    call_openai=self.call_openai,
                    stt=None,
                    tts=None,
                    allow_tools_for_user=lambda _uid: _allow_tools_for_discord(state, str(user_id)),
                    set_stt_callback=None,
                    allow_voice_enroll=False,
                    nlu_parse_fn=nlu_parse,
                )
            else:
                # Streaming path handled everything (TTS already queued)
                _touch_ollama_activity()
                _ollama_coord.user_turn_end()
                return
        _touch_ollama_activity()

        reply = result.reply
        ctx.set_rin_spoke(reply, is_question=is_rin_question(reply))
        self._group_ctx.record_rin_speech(addressed_user=canonical_id)
        # Update mood based on interaction tone
        self._mood.update_from_interaction(ctx.current_tone)
        try:
            if hasattr(self.mem_store, '_conn'):
                from runtime.mood import save_mood
                save_mood(self.mem_store._conn, self._mood)
        except Exception:
            pass
        if reply:
            print(f"[DISCORD] Reply: {reply}")
        # Training data collection (voice path, non-streaming) — background thread
        if TRAINING_DATA_ENABLED and reply:
            _t_uid, _t_text, _t_reply = canonical_id, text, reply
            _t_brain = getattr(result, "brain_source", "")
            _t_tone = ctx.current_tone.name if ctx.current_tone else ""
            def _bg_training_voice():
                try:
                    _tc = get_training_collector()
                    _conv = _tc.start_conversation(user_id=_t_uid)
                    _tc.add_user_message(_conv.conversation_id, _t_text)
                    _tc.add_assistant_message(
                        _conv.conversation_id, _t_reply,
                        brain_source=_t_brain, emotional_tone=_t_tone,
                    )
                    _tc.save_conversation(_conv.conversation_id)
                    _fm = get_feedback_manager()
                    _fm.record_turn(
                        user_id=_t_uid, user_text=_t_text,
                        assistant_text=_t_reply, brain_source=_t_brain,
                        conversation_id=_conv.conversation_id,
                    )
                except Exception as _te:
                    print(f"[TRAINING] voice collect error: {_te}")
            threading.Thread(target=_bg_training_voice, daemon=True).start()
        if self._tts_enabled and reply:
            # Sentence-level streaming: split into sentences and queue each
            # so the first sentence starts playing while the rest synthesize
            sentences = _split_into_sentences(reply)
            if sentences:
                self._rin_speaking = True
                self._rin_speaking_since = time.time()
                _reply_tone = ctx.current_tone
                # Queue a reaction sound before the first sentence
                try:
                    from audio.reactions import get_reaction_sound
                    _rxn = get_reaction_sound(_reply_tone)
                    if _rxn:
                        self._tts_queue.put(_rxn)
                except Exception:
                    pass
                for sentence in sentences:
                    if self._tts_cancel:
                        break
                    from runtime.speech_effects import strip_emojis
                    sentence = strip_emojis(sentence)
                    if ENABLE_SPEECH_EFFECTS:
                        try:
                            from runtime.speech_effects import apply_speech_effects
                            sentence = apply_speech_effects(
                                sentence,
                                mood_energy=self._mood.energy,
                                mood_valence=self._mood.valence,
                                tone_name=_reply_tone.name if _reply_tone else "NEUTRAL",
                            )
                        except Exception:
                            pass
                    wav_path = self._synthesize_to_wav(sentence, tone=_reply_tone)
                    if wav_path:
                        self._tts_queue.put(wav_path)

        _ollama_coord.user_turn_end()

        urls: list[str] = []
        results_lines: list[str] = []
        for action in result.actions_executed or []:
            if action.get("type") != "TOOL_CALL":
                continue
            if not action.get("success"):
                continue
            payload = action.get("payload") or {}
            name = payload.get("name")
            args = payload.get("args") or {}
            if name == "open_url":
                url = str(args.get("url") or "").strip()
                if url:
                    urls.append(url)
            elif name == "web_search":
                for entry in (state.last_web_search_results or [])[:3]:
                    url = str(entry.get("url") or "").strip()
                    title = str(entry.get("title") or "").strip()
                    if url:
                        results_lines.append(f"- {title}: {url}" if title else f"- {url}")

        if urls or results_lines:
            parts: list[str] = []
            if urls:
                parts.append("Opened:")
                parts.extend(f"- {u}" for u in urls)
            if results_lines:
                parts.append("Search results:")
                parts.extend(results_lines)
            msg = "\n".join(parts)
            asyncio.run_coroutine_threadsafe(self.text_channel.send(msg), self.bot.loop)

        if result.should_exit:
            self._disconnect_voice(
                reason="Leaving voice. Use !join when you want me back.",
                wait_for_tts=True,
            )
            return
        if result.should_sleep:
            self.set_sleeping(True)
            asyncio.run_coroutine_threadsafe(
                self.text_channel.send("Sleeping. Say the wakeword to wake me."),
                self.bot.loop,
            )
            return

    def _try_streaming_voice_reply(
        self,
        text: str,
        state: RuntimeState,
        ctx: ConversationContext,
        canonical_id: str,
    ) -> bool:
        """Attempt streaming LLM → overlapped TTS for faster voice response.

        Returns True if streaming was used (caller should skip normal path).
        Returns False if streaming isn't available (fall back to normal path).
        """
        if not self.call_local_stream:
            return False
        if not self._tts_enabled:
            return False
        # Only use streaming for the normal conversation path (auto/local route)
        if state.chat_mode == "cloud":
            return False

        from brains.prompts import rin_system_prompt
        from brains.router import decide_route
        from runtime.session import (
            add_turn_to_history as _add_turn,
            render_history_block as _render_history,
            render_summary_block as _render_summary,
        )
        from runtime.conversation_manager import detect_emotional_tone, tone_instruction

        # Build context the same way process_text_turn does
        trace_id = new_trace_id()
        transcript = Transcript(
            trace_id=trace_id,
            raw_text=text,
            normalized_text=text,
            confidence=0.0,
            language="en",
        )
        intent_result = IntentResult(
            trace_id=trace_id,
            exit=False,
            override=False,
            action_request=None,
            name="chat",
            slots={},
            confidence=0.6,
        )

        # Check if route would be LOCAL
        decision = decide_route(
            transcript,
            intent_result,
            force_openai_words=self.brain_knobs.force_openai_words,
            local_max_chars=self.brain_knobs.local_max_chars,
            state=state,
        )
        if decision.route != "LOCAL":
            return False

        if PRINT_ROUTER_DEBUG:
            print(f"[ROUTER] trace={decision.trace_id} route={decision.route} why={decision.why} meta={decision.meta} [STREAMING]")
        print(f"[ROUTER_DECISION] {{'route': '{decision.route}', 'why': '{decision.why}', 'meta': {decision.meta}}}")

        # Build runtime context (memory, history, summary, tone) — same as process_text_turn
        ctx_parts = [build_runtime_context(state)]

        if MEMORY_ENABLED and getattr(state, "memory_read_enabled", True):
            semantic_items = []
            if RAG_ENABLED:
                semantic_items = self.mem_store.query_semantic(
                    state.user_id, text, top_k=RAG_TOP_K, min_score=RAG_MIN_SCORE,
                )
            mem_block = self.mem_store.render_context_block(
                state.user_id, max_items=MEMORY_MAX_CONTEXT_ITEMS, semantic_items=semantic_items,
            )
            if mem_block.strip():
                ctx_parts.append(mem_block)

        # Session summary and conversation history (critical for continuity)
        try:
            sum_block = _render_summary(canonical_id)
            if sum_block.strip():
                ctx_parts.append(sum_block)
        except Exception:
            pass

        try:
            hist_block = _render_history(canonical_id)
            if hist_block.strip():
                ctx_parts.append(hist_block)
        except Exception:
            pass

        try:
            tone = detect_emotional_tone(text)
            hint = tone_instruction(tone)
            if hint:
                ctx_parts.append(f"TONE HINT: {hint}")
        except Exception:
            pass

        # Mood hint
        mood_hint = self._mood.get_mood_instruction()
        if mood_hint:
            ctx_parts.append(mood_hint)

        # Activity context (games, music)
        try:
            from runtime.activity import get_channel_activities, format_activity_context
            activities = get_channel_activities(self._voice_client)
            act_ctx = format_activity_context(activities)
            if act_ctx:
                ctx_parts.append(f"ACTIVITY CONTEXT: {act_ctx}")
        except Exception:
            pass

        # Per-user relationship hint
        try:
            from runtime.relationships import load_relationship, save_relationship
            if hasattr(self.mem_store, '_conn'):
                rel = load_relationship(self.mem_store._conn, canonical_id)
                rel_hint = rel.get_relationship_instruction()
                if rel_hint:
                    ctx_parts.append(rel_hint)
                # Update after building context (so current interaction counts)
                rel.update_from_interaction(ctx.current_tone)
                save_relationship(self.mem_store._conn, rel)
        except Exception:
            pass

        # Group mode: append a length constraint when multiple speakers are active
        if self._group_ctx.is_group_mode(
            threshold=DISCORD_GROUP_MODE_THRESHOLD,
            window_sec=DISCORD_GROUP_SPEAKER_WINDOW,
        ):
            n_speakers = self._group_ctx.get_active_speaker_count(DISCORD_GROUP_SPEAKER_WINDOW)
            ctx_parts.append(
                f"GROUP MODE ({n_speakers} speakers active): "
                "Keep responses to 1-2 short sentences max. "
                "You're one of several people talking."
            )

        full_context = "\n\n".join(ctx_parts)

        # Dynamic few-shot injection from style DB
        _few_shot = ""
        _variant = ""
        try:
            from config import TRAINING_FEW_SHOT_ENABLED, TRAINING_FEW_SHOT_COUNT, TRAINING_PROMPT_AB_ENABLED
            if TRAINING_FEW_SHOT_ENABLED:
                from training.style_db import get_style_db
                _sdb = get_style_db()
                _few_shot = _sdb.get_few_shot_examples(text, n=TRAINING_FEW_SHOT_COUNT)
            if TRAINING_PROMPT_AB_ENABLED:
                from training.prompt_ab import get_current_variant
                _variant = get_current_variant()
        except ImportError:
            pass  # training deps not installed
        except Exception as _train_err:
            print(f"[TRAINING] stream few-shot/AB error: {_train_err}")

        sys_prompt = rin_system_prompt(
            runtime_context=full_context,
            few_shot_examples=_few_shot,
            prompt_variant=_variant,
        )

        # Stream from Ollama with overlapped TTS.
        # Synthesis runs in a background thread so the LLM stream isn't blocked
        # while Azure TTS generates audio.  A small thread pool (2 workers)
        # lets sentence N+1 begin synthesizing while N is still in-flight,
        # eliminating the inter-sentence gap.
        self._rin_speaking = True
        self._rin_speaking_since = time.time()
        meta: dict = {}
        sentence_count = 0
        _ACTION_LINE_RE = re.compile(r'^ACTION:\S+.*$', re.IGNORECASE | re.MULTILINE)

        _current_tone = ctx.current_tone
        _reaction_played = False
        _synth_q: "queue.Queue[object]" = queue.Queue()
        _SYNTH_DONE = object()

        def _on_sentence(sentence: str) -> None:
            nonlocal sentence_count, _reaction_played
            if self._tts_cancel:
                return
            spoken = _ACTION_LINE_RE.sub('', sentence).strip()
            if not spoken:
                return
            sentence_count += 1
            if sentence_count == 1 and not _reaction_played:
                _reaction_played = True
                try:
                    from audio.reactions import get_reaction_sound
                    reaction_path = get_reaction_sound(_current_tone)
                    if reaction_path:
                        self._tts_queue.put(reaction_path)
                except Exception:
                    pass
            from runtime.speech_effects import strip_emojis
            spoken = strip_emojis(spoken)
            if ENABLE_SPEECH_EFFECTS:
                try:
                    from runtime.speech_effects import apply_speech_effects
                    spoken = apply_speech_effects(
                        spoken,
                        mood_energy=self._mood.energy,
                        mood_valence=self._mood.valence,
                        tone_name=_current_tone.name,
                    )
                except Exception:
                    pass
            if PRINT_ROUTER_DEBUG and sentence_count == 1:
                print(f"[STREAM] first sentence ready ({len(spoken)} chars)")
            _synth_q.put(spoken)

        def _synth_worker() -> None:
            """Background worker: synthesizes sentences and queues wav paths."""
            from concurrent.futures import ThreadPoolExecutor
            pending = []
            def _drain():
                while pending:
                    f = pending[0]
                    if not f.done():
                        break
                    pending.pop(0)
                    try:
                        wp = f.result()
                        if wp and not self._tts_cancel:
                            self._tts_queue.put(wp)
                    except Exception as e:
                        print(f"[STREAM] synth error: {e}")
            with ThreadPoolExecutor(max_workers=2) as pool:
                while True:
                    _drain()
                    try:
                        item = _synth_q.get(timeout=0.1)
                    except queue.Empty:
                        if self._tts_cancel:
                            break
                        continue
                    if item is _SYNTH_DONE:
                        break
                    if self._tts_cancel:
                        break
                    fut = pool.submit(self._synthesize_to_wav, item, _current_tone)
                    pending.append(fut)
                for f in pending:
                    if self._tts_cancel:
                        f.cancel()
                        continue
                    try:
                        wp = f.result(timeout=15.0)
                        if wp and not self._tts_cancel:
                            self._tts_queue.put(wp)
                    except Exception:
                        pass

        _synth_thread = threading.Thread(target=_synth_worker, daemon=True)
        _synth_thread.start()

        try:
            full_reply = self.call_local_stream(
                text, sys_prompt, meta, on_sentence=_on_sentence,
            )
        except Exception as e:
            print(f"[STREAM] error: {e}, falling back to normal path")
            _synth_q.put(_SYNTH_DONE)
            _synth_thread.join(timeout=5.0)
            self._rin_speaking = False
            return False

        # Signal synth worker that streaming is done, wait for remaining synthesis
        _synth_q.put(_SYNTH_DONE)
        _synth_thread.join(timeout=30.0)

        full_reply = (full_reply or "").strip()
        if not full_reply:
            self._rin_speaking = False
            return True

        # Execute any ACTION:TOOL commands the LLM emitted (e.g. open_url)
        from tools import render_tool_results_block, ToolResult as _ToolResult
        tool_results: list = []
        if self.tool_executor and "ACTION:TOOL" in full_reply:
            try:
                tool_calls_parsed, _, tool_parse_errors = parse_tool_calls(full_reply)
                if tool_parse_errors and PRINT_ROUTER_DEBUG:
                    print(f"[STREAM] tool parse errors: {tool_parse_errors}")
                for tc in tool_calls_parsed:
                    try:
                        tres = self.tool_executor.execute(
                            tc.name, tc.args,
                            user_prompt=text,
                            confirmed=True,
                            trace_id=trace_id,
                        )
                        tool_results.append(tres)
                        if PRINT_ROUTER_DEBUG:
                            print(f"[STREAM] tool executed: {tc.name} -> success={tres.success}")
                    except Exception as te:
                        if PRINT_ROUTER_DEBUG:
                            print(f"[STREAM] tool exec error ({tc.name}): {te}")
            except Exception as tpe:
                if PRINT_ROUTER_DEBUG:
                    print(f"[STREAM] tool parsing error: {tpe}")

        # Queue music if play_music tool was used
        for tr in tool_results:
            if tr.success and tr.tool_name == "play_music" and tr.data:
                music_path = tr.data.get("path")
                if music_path:
                    self.queue_music(music_path)

        # Clean reply: strip ACTION: lines and emojis (TTS reads them literally)
        from runtime.speech_effects import strip_emojis
        clean_reply = _ACTION_LINE_RE.sub('', full_reply).strip()
        clean_reply = strip_emojis(clean_reply)

        # If tools returned data (e.g. web_search results), do a follow-up LLM
        # call so Rin can summarize the results to the user.
        data_results = [r for r in tool_results if r.success and r.data and r.tool_name not in {"open_url", "play_music"}]
        if data_results:
            try:
                results_block = render_tool_results_block(data_results)
                followup_prompt = (
                    f"You just ran tools for the user. Here are the results:\n"
                    f"{results_block}\n\n"
                    f"User's original request: {text}\n"
                    f"Summarize the results naturally and conversationally. Be concise."
                )
                followup_meta: dict = {}
                followup_reply = self.call_local(followup_prompt, sys_prompt, followup_meta)
                followup_reply = (followup_reply or "").strip()
                followup_reply = _ACTION_LINE_RE.sub('', followup_reply).strip()
                if followup_reply:
                    wav_path = self._synthesize_to_wav(followup_reply)
                    if wav_path:
                        self._tts_queue.put(wav_path)
                    clean_reply = (clean_reply + " " + followup_reply).strip() if clean_reply else followup_reply
                    if PRINT_ROUTER_DEBUG:
                        print(f"[STREAM] tool followup: {followup_reply[:100]}")
            except Exception as fe:
                if PRINT_ROUTER_DEBUG:
                    print(f"[STREAM] tool followup error: {fe}")

        # If the LLM only emitted a tool command with no spoken text, provide a
        # short confirmation so Rin doesn't go silent after executing the action.
        if not clean_reply:
            clean_reply = "Done!"
            wav_path = self._synthesize_to_wav(clean_reply)
            if wav_path:
                self._tts_queue.put(wav_path)

        print(f"\nRIN (LOCAL/STREAM): {clean_reply}")
        print(f"[DISCORD] Reply: {clean_reply}")

        ctx.set_rin_spoke(clean_reply, is_question=is_rin_question(clean_reply))
        self._group_ctx.record_rin_speech(addressed_user=canonical_id)
        self._mood.update_from_interaction(ctx.current_tone)
        try:
            if hasattr(self.mem_store, '_conn'):
                from runtime.mood import save_mood
                save_mood(self.mem_store._conn, self._mood)
        except Exception:
            pass

        # Post-processing: session history (no text channel echo for voice replies)
        _add_turn(canonical_id, text, clean_reply)

        # Training data collection (streaming voice path) — background thread
        if TRAINING_DATA_ENABLED and clean_reply:
            _ts_uid, _ts_text, _ts_reply = canonical_id, text, clean_reply
            _ts_prompt = sys_prompt
            _ts_tone = ctx.current_tone.name if ctx.current_tone else ""
            _ts_latency = meta.get("local_s", 0.0)
            def _bg_training_stream():
                try:
                    _tc = get_training_collector()
                    _conv = _tc.start_conversation(
                        user_id=_ts_uid, system_prompt=_ts_prompt,
                    )
                    _tc.add_user_message(_conv.conversation_id, _ts_text)
                    _tc.add_assistant_message(
                        _conv.conversation_id, _ts_reply,
                        brain_source="local/stream",
                        emotional_tone=_ts_tone, latency_s=_ts_latency,
                    )
                    _tc.save_conversation(_conv.conversation_id)
                    _fm = get_feedback_manager()
                    _fm.record_turn(
                        user_id=_ts_uid, user_text=_ts_text,
                        assistant_text=_ts_reply, system_prompt=_ts_prompt,
                        brain_source="local/stream",
                        conversation_id=_conv.conversation_id,
                    )
                except Exception as _te:
                    print(f"[TRAINING] stream collect error: {_te}")
            threading.Thread(target=_bg_training_stream, daemon=True).start()

        # Trigger memory write in background (same as process_text_turn)
        if MEMORY_ENABLED and state.memory_write_enabled:
            _mem_call_local = self.call_local
            _mem_store = self.mem_store
            _mem_user_id = state.user_id
            _mem_user_text = text
            _mem_assistant_text = clean_reply
            _mem_canonical = canonical_id

            def _mem_write():
                try:
                    from memory.decider import decide_and_write_memory

                    def _decider_call(convo_text: str, sys_prompt: str) -> str:
                        meta2: dict = {}
                        return _mem_call_local(convo_text, sys_prompt, meta2)

                    result = decide_and_write_memory(
                        store=_mem_store,
                        user_id=_mem_user_id,
                        user_text=_mem_user_text,
                        assistant_text=_mem_assistant_text,
                        decider_call=_decider_call,
                        decider_source="local",
                        allow_store_assistant_commitments=True,
                        user_display_name=_mem_canonical,
                    )
                    wrote = result.get("wrote", 0)
                    if wrote > 0:
                        print(f"\n[MEMORY] wrote={wrote} items={result.get('written')}")
                    elif result.get("errors"):
                        print(f"[STREAM] memory decider errors: {result.get('errors')}")
                except Exception as e:
                    print(f"[STREAM] memory write error: {e}")
            threading.Thread(target=_mem_write, daemon=True).start()

        return True

    def _synthesize_to_wav(self, text: str, tone: Optional["EmotionalTone"] = None) -> Optional[str]:
        try:
            from audio.ssml import wrap_ssml_enhanced
            out_dir = Path("discord_tts")
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"tts_{int(time.time() * 1000)}.wav"
            out_path = out_dir / filename
            audio_config = speechsdk.audio.AudioOutputConfig(filename=str(out_path))
            synth = speechsdk.SpeechSynthesizer(
                speech_config=self._speech_config,
                audio_config=audio_config,
            )
            if tone is not None:
                ssml = wrap_ssml_enhanced(
                    text, tone, AZURE_VOICE,
                    mood_energy=self._mood.energy,
                    mood_valence=self._mood.valence,
                )
                result = synth.speak_ssml_async(ssml).get()
            else:
                result = synth.speak_text_async(text).get()
            if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
                return None
            return str(out_path)
        except Exception:
            return None

    def _process_tts(self) -> None:
        while True:
            path = self._tts_queue.get()
            if not path or path == "CANCEL":
                self._tts_cancel = False
                self._rin_speaking = False
                continue
            while self._voice_client.is_playing():
                time.sleep(0.05)
            if self._tts_cancel:
                self._rin_speaking = False
                try:
                    os.remove(path)
                except Exception:
                    pass
                continue

            try:
                # Capture path in default arg to avoid closure issues across loop iterations
                def _play(_p=path):
                    try:
                        source = discord.FFmpegPCMAudio(_p)
                        self._voice_client.play(source)
                    except Exception as e:
                        print(f"[TTS] play error: {e}")
                self.bot.loop.call_soon_threadsafe(_play)

                _start_wait = 0
                while _start_wait < 2.0:
                    time.sleep(0.05)
                    _start_wait += 0.05
                    try:
                        if self._voice_client.is_playing():
                            break
                    except Exception:
                        pass

                if not DISCORD_TTS_KEEP_FILES:
                    while True:
                        if self._tts_cancel:
                            try:
                                self._voice_client.stop()
                            except Exception:
                                pass
                            break
                        try:
                            playing = self._voice_client.is_playing()
                        except Exception:
                            playing = False
                        if not playing:
                            break
                        time.sleep(0.1)
                    try:
                        os.remove(path)
                    except Exception:
                        pass
            except Exception as e:
                print(f"[TTS] process error: {e}")

            # Only clear _rin_speaking when no more TTS files are queued
            if self._tts_queue.empty():
                self._rin_speaking = False

    def _process_music(self) -> None:
        """Background worker for music playback (lower priority than TTS)."""
        while True:
            path = self._music_queue.get()
            if not path or path == "STOP":
                self._music_stop = False
                self._music_playing = False
                continue
            # Wait for TTS to finish before playing music
            while self._rin_speaking:
                time.sleep(0.2)
            if self._music_stop:
                self._music_playing = False
                continue
            self._music_playing = True

            def _play_music(_p=path):
                try:
                    source = discord.FFmpegPCMAudio(_p)
                    self._voice_client.play(source)
                except Exception as e:
                    print(f"[MUSIC] play error: {e}")
            self.bot.loop.call_soon_threadsafe(_play_music)

            # Wait for playback to start
            _wait = 0
            while _wait < 3.0:
                time.sleep(0.1)
                _wait += 0.1
                try:
                    if self._voice_client.is_playing():
                        break
                except Exception:
                    pass

            # Wait for playback to finish
            while True:
                if self._music_stop:
                    try:
                        self._voice_client.stop()
                    except Exception:
                        pass
                    break
                # Pause music if Rin needs to speak
                if self._rin_speaking:
                    try:
                        self._voice_client.stop()
                    except Exception:
                        pass
                    break
                try:
                    if not self._voice_client.is_playing():
                        break
                except Exception:
                    break
                time.sleep(0.2)
            self._music_playing = False

    def queue_music(self, audio_path: str) -> None:
        """Add an audio file to the music queue (called from tool handler)."""
        self._music_queue.put(audio_path)

    def stop_music(self) -> None:
        """Stop current music playback."""
        self._music_stop = True
        try:
            self._voice_client.stop()
        except Exception:
            pass
        self._music_queue.put("STOP")


_states: Dict[str, RuntimeState] = {}
_voice_router_by_guild: Dict[int, "DiscordVoiceRouter"] = {}
_discord_stt: Optional[FasterWhisperSTT] = None
_discord_stt_ready = threading.Event()
_discord_stt_lock = threading.Lock()
_discord_stt_error: Optional[str] = None


def _start_discord_stt_async() -> None:
    global _discord_stt, _discord_stt_error
    with _discord_stt_lock:
        if _discord_stt is None:
            _discord_stt = FasterWhisperSTT(
                model_size=(DISCORD_WHISPER_MODEL or LOCAL_WHISPER_MODEL_SIZE),
                language=LOCAL_WHISPER_LANGUAGE,
                device=LOCAL_WHISPER_DEVICE,
                compute_type=LOCAL_WHISPER_COMPUTE_TYPE,
                beam_size=DISCORD_WHISPER_BEAM_SIZE,
                vad_filter=LOCAL_WHISPER_VAD_FILTER,
                condition_on_previous_text=DISCORD_WHISPER_CONDITION_ON_PREV,
                temperature=LOCAL_WHISPER_TEMPERATURE,
                fallback_to_cpu=LOCAL_WHISPER_CPU_FALLBACK,
                fallback_compute_type=LOCAL_WHISPER_CPU_FALLBACK_COMPUTE,
                fallback_min_seconds=LOCAL_WHISPER_CPU_FALLBACK_MIN_SECONDS,
                enable_hallucination_filter=STT_HALLUCINATION_FILTER,
            )
        if _discord_stt_ready.is_set() or _discord_stt_error:
            return

        def _init():
            global _discord_stt_error
            try:
                _discord_stt.start()
                _discord_stt_ready.set()
                print("[DISCORD] STT ready.")
            except Exception as e:
                _discord_stt_error = str(e)
                print(f"[DISCORD] STT init failed: {_discord_stt_error}")

        threading.Thread(target=_init, daemon=True).start()


def get_state_for_canonical(canonical_id: str) -> RuntimeState:
    state = _states.get(canonical_id)
    if state is None:
        state = RuntimeState(
            user_id=canonical_id,
            stt_mode=DEFAULT_STT_MODE,
            chat_mode=DEFAULT_CHAT_MODE,
            memory_write_enabled=True,
            memory_read_enabled=True,
        )
        _states[canonical_id] = state
    return state


intents = discord.Intents.default()
intents.message_content = True
intents.messages = True
intents.guilds = True
intents.voice_states = True

bot = commands.Bot(command_prefix=DISCORD_COMMAND_PREFIX, intents=intents, help_command=None)


@bot.event
async def on_ready():
    print(f"[DISCORD] Logged in as {bot.user}")
    # Clean up stale TTS wav files from previous sessions
    _tts_dir = Path("discord_tts")
    if _tts_dir.is_dir():
        _stale = list(_tts_dir.glob("tts_*.wav"))
        if _stale:
            for f in _stale:
                try:
                    f.unlink()
                except Exception:
                    pass
            print(f"[TTS] cleaned up {len(_stale)} stale wav files from discord_tts/")
    if torch is not None:
        try:
            print(f"[CUDA] available={torch.cuda.is_available()} cuda={torch.version.cuda}")
        except Exception:
            print("[CUDA] status unavailable")
    try:
        result = subprocess.run(["ollama", "ps"], capture_output=True, text=True, check=False)
        if result.stdout.strip():
            print("[OLLAMA] ps\n" + result.stdout.strip())
        elif result.stderr.strip():
            print("[OLLAMA] ps error\n" + result.stderr.strip())
    except Exception:
        print("[OLLAMA] ps unavailable")
    session_log._init_session_log()

    # Rebuild RAG index for all users on startup so confirmed memories are searchable
    # even after a ChromaDB directory reset.
    def _startup_rag_rebuild():
        try:
            for p in Path(MEMORY_DB_DIR).glob("*.jsonl"):
                uid = p.stem
                ok, count = mem_store.rebuild_rag_index(uid)
                if ok and count > 0:
                    print(f"[RAG] rebuilt index for {uid}: {count} items indexed")
        except Exception as e:
            print(f"[RAG] startup rebuild error: {e}")
    threading.Thread(target=_startup_rag_rebuild, daemon=True).start()

    if OLLAMA_IDLE_UNLOAD_SECONDS > 0:
        def _idle_monitor():
            cfg = OllamaConfig(
                host=OLLAMA_HOST,
                model=LOCAL_MODEL_NAME,
                auto_start=OLLAMA_AUTO_START,
                auto_pull=OLLAMA_AUTO_PULL,
            )
            while True:
                time.sleep(10.0)
                if _ollama_coord.model_loaded and _ollama_coord.idle_seconds >= float(OLLAMA_IDLE_UNLOAD_SECONDS):
                    unload_model(cfg)
                    _ollama_coord.mark_unloaded()
        threading.Thread(target=_idle_monitor, daemon=True).start()

    # --- Screen awareness background thread ---
    global _screen_ctx_discord, _game_mode_active
    _game_mode_active = SCREEN_GAME_MODE
    _screen_stop_discord = threading.Event()
    if SCREEN_AWARENESS_ENABLED and SCREEN_AWARENESS_IN_DISCORD:
        try:
            from runtime.screen_awareness import ScreenContext, screen_awareness_loop
            from tools.builtins import set_screen_context
            _screen_ctx_discord = ScreenContext()
            set_screen_context(_screen_ctx_discord)

            def _screen_thread_discord():
                screen_awareness_loop(
                    context=_screen_ctx_discord,
                    capture_interval_sec=SCREEN_CAPTURE_INTERVAL_SEC,
                    change_threshold=SCREEN_CHANGE_THRESHOLD,
                    vision_model=SCREEN_VISION_MODEL,
                    vision_backend=SCREEN_VISION_BACKEND,
                    ollama_host=OLLAMA_HOST,
                    ollama_coordinator=_ollama_coord,
                    stop_event=_screen_stop_discord,
                    game_mode_fn=lambda: _game_mode_active,
                    game_capture_sec=SCREEN_GAME_CAPTURE_SEC,
                    game_vision_backend=SCREEN_GAME_VISION_BACKEND,
                    vision_model_cloud=SCREEN_VISION_MODEL_CLOUD,
                )

            threading.Thread(target=_screen_thread_discord, daemon=True).start()
            print(f"[SCREEN] Screen awareness started (Discord, model={SCREEN_VISION_MODEL}, backend={SCREEN_VISION_BACKEND}).")
        except Exception as _screen_err:
            print(f"[SCREEN] Screen awareness not available (Discord): {_screen_err}")


def _build_tools() -> Optional[ToolExecutor]:
    if not TOOLS_ENABLED:
        return None
    tool_registry = build_default_registry()
    tool_audit = ToolAuditLogger(log_dir=Path(TOOLS_AUDIT_DIR))
    session_log._cleanup_logs(
        TOOLS_AUDIT_DIR,
        prefix="tool_calls_",
        max_age_days=LOG_RETENTION_DAYS,
        max_files=LOG_MAX_FILES,
        archive_enabled=LOG_ARCHIVE_ENABLED,
        archive_dir=LOG_ARCHIVE_DIR,
    )
    perms = default_permissions(Path(__file__).resolve().parent)
    if TOOLS_ALLOW_DELETE:
        perms = ToolPermissions(
            allowed_read_roots=perms.allowed_read_roots,
            allowed_write_roots=perms.allowed_write_roots,
            allow_delete=True,
            max_total_arg_bytes=perms.max_total_arg_bytes,
        )
    return ToolExecutor(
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


mem_store = get_memory_store(backend=MEMORY_BACKEND, root_dir=MEMORY_DB_DIR, sqlite_path=MEMORY_SQLITE_PATH)
tool_executor = _build_tools()

voice_store: Optional[VoiceProfileStore] = None
voice_recognizer: Optional[VoiceRecognizer] = None
if VOICE_ID_ENABLED:
    voice_store = VoiceProfileStore(MEMORY_SQLITE_PATH, legacy_dir=VOICE_DB_DIR)
    voice_recognizer = VoiceRecognizer(
        min_seconds=VOICE_MIN_SECONDS,
        backend=VOICE_EMBED_BACKEND,
        model_name=VOICE_EMBED_MODEL,
        device=VOICE_EMBED_DEVICE,
    )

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
call_local, call_openai, call_local_stream, call_openai_stream, call_local_vision = build_brain_callers(knobs=brain_knobs)


@bot.command(name="join")
async def join(ctx: commands.Context):
    if not ctx.author.voice or not ctx.author.voice.channel:
        await ctx.send("Join a voice channel first.")
        return
    _start_discord_stt_async()
    channel = ctx.author.voice.channel
    vc = await channel.connect(cls=voice_recv.VoiceRecvClient)
    sink = DiscordVoiceRouter(
        bot=bot,
        voice_client=vc,
        text_channel=ctx.channel,
        mem_store=mem_store,
        tool_executor=tool_executor,
        voice_store=voice_store,
        voice_recognizer=voice_recognizer,
        stt=_discord_stt,
        stt_ready=_discord_stt_ready,
        brain_knobs=brain_knobs,
        call_local=call_local,
        call_openai=call_openai,
        call_local_stream=call_local_stream,
    )
    vc.listen(sink)
    if ctx.guild:
        _voice_router_by_guild[int(ctx.guild.id)] = sink
    _maybe_warm_ollama(reason="join")
    await ctx.send(f"Listening in {channel.name}.")


@bot.command(name="join_sleep")
async def join_sleep(ctx: commands.Context):
    if not ctx.author.voice or not ctx.author.voice.channel:
        await ctx.send("Join a voice channel first.")
        return
    _start_discord_stt_async()
    channel = ctx.author.voice.channel
    vc = await channel.connect(cls=voice_recv.VoiceRecvClient)
    sink = DiscordVoiceRouter(
        bot=bot,
        voice_client=vc,
        text_channel=ctx.channel,
        mem_store=mem_store,
        tool_executor=tool_executor,
        voice_store=voice_store,
        voice_recognizer=voice_recognizer,
        stt=_discord_stt,
        stt_ready=_discord_stt_ready,
        brain_knobs=brain_knobs,
        call_local=call_local,
        call_openai=call_openai,
        call_local_stream=call_local_stream,
    )
    sink.set_sleeping(True)
    vc.listen(sink)
    if ctx.guild:
        _voice_router_by_guild[int(ctx.guild.id)] = sink
    await ctx.send(f"Sleeping in {channel.name}. Logging is {'on' if _sleep_log_enabled else 'off'}.")


@bot.command(name="leave")
async def leave(ctx: commands.Context):
    if ctx.voice_client:
        if ctx.guild:
            _voice_router_by_guild.pop(int(ctx.guild.id), None)
        await ctx.voice_client.disconnect()
        await ctx.send("Disconnected.")


@bot.event
async def on_voice_state_update(
    member: discord.Member,
    before: discord.VoiceState,
    after: discord.VoiceState,
):
    """Keep group context in sync when users join/leave the voice channel."""
    if member.bot:
        return
    guild_id = member.guild.id if member.guild else None
    if not guild_id:
        return
    router = _voice_router_by_guild.get(int(guild_id))
    if not router:
        return
    bot_channel = router._voice_client.channel
    if not bot_channel:
        return

    uid = str(member.id)
    left_our_channel = (
        before.channel and before.channel.id == bot_channel.id
        and (after.channel is None or after.channel.id != bot_channel.id)
    )
    joined_our_channel = (
        after.channel and after.channel.id == bot_channel.id
        and (before.channel is None or before.channel.id != bot_channel.id)
    )

    if left_our_channel:
        router._group_ctx.remove_participant(uid)
        if PRINT_ROUTER_DEBUG:
            n = router._group_ctx.get_active_speaker_count(DISCORD_GROUP_SPEAKER_WINDOW)
            print(f"[GROUP] {member.display_name} left channel ({n} active speakers)")
    elif joined_our_channel:
        router._group_ctx.add_participant(uid)
        router._group_ctx.active_speakers[uid] = time.time()
        if PRINT_ROUTER_DEBUG:
            n = router._group_ctx.get_active_speaker_count(DISCORD_GROUP_SPEAKER_WINDOW)
            print(f"[GROUP] {member.display_name} joined channel ({n} active speakers)")


@bot.command(name="play")
async def play_music_cmd(ctx: commands.Context, *, query: str = ""):
    if not query:
        await ctx.send("Usage: !play <song name or YouTube URL>")
        return
    if not ctx.voice_client:
        await ctx.send("I need to be in a voice channel first. Use !join.")
        return
    router = _voice_router_by_guild.get(int(ctx.guild.id)) if ctx.guild else None
    if not router:
        await ctx.send("No voice session active.")
        return
    await ctx.send(f"Searching for: {query}...")

    def _download():
        from tools.music import search_and_download
        return search_and_download(query)

    import asyncio
    result = await asyncio.get_event_loop().run_in_executor(None, _download)
    if not result:
        await ctx.send("Couldn't find or download that. Try a different search term.")
        return
    router.queue_music(result["path"])
    await ctx.send(f"Now playing: **{result['title']}**")


@bot.command(name="stop")
async def stop_music_cmd(ctx: commands.Context):
    if not ctx.guild:
        return
    router = _voice_router_by_guild.get(int(ctx.guild.id))
    if router:
        router.stop_music()
        await ctx.send("Music stopped.")
    else:
        await ctx.send("No voice session active.")


# ---------------------------------------------------------------------------
# Training feedback commands
# ---------------------------------------------------------------------------
@bot.command(name="good")
async def feedback_good(ctx: commands.Context):
    """Rate Rin's last response as good (for training data)."""
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    fm = get_feedback_manager()
    entry = fm.rate_last(canonical_id, rating=1, source="command")
    if entry:
        await ctx.send("Thanks! Noted as a good response.")
    else:
        await ctx.send("No recent response to rate.")


@bot.command(name="bad")
async def feedback_bad(ctx: commands.Context):
    """Rate Rin's last response as bad (for training data)."""
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    fm = get_feedback_manager()
    entry = fm.rate_last(canonical_id, rating=-1, source="command")
    if entry:
        await ctx.send("Got it. I'll try to do better.")
    else:
        await ctx.send("No recent response to rate.")


@bot.command(name="regen")
async def feedback_regen(ctx: commands.Context):
    """Regenerate Rin's last response and save both as a DPO training pair."""
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    fm = get_feedback_manager()
    last_turn = fm.get_last_turn(canonical_id)
    if not last_turn:
        await ctx.send("No recent response to regenerate.")
        return
    original_reply = last_turn.get("assistant_text", "")
    user_text = last_turn.get("user_text", "")
    sys_prompt = last_turn.get("system_prompt", "")
    if not user_text:
        await ctx.send("No recent prompt to regenerate from.")
        return
    await ctx.send("Regenerating...")
    try:
        meta_regen: dict = {}
        new_reply = call_local(user_text, sys_prompt or "", meta_regen)
        new_reply = (new_reply or "").strip()
        if not new_reply:
            await ctx.send("Regeneration failed — empty response.")
            return
        await _send_discord_message(ctx.channel, f"**Regenerated:** {new_reply}")
        # Save DPO pair: user chose the NEW response (rejected the original)
        fm.save_dpo_pair(
            user_id=canonical_id,
            system_prompt=sys_prompt,
            user_text=user_text,
            chosen=new_reply,
            rejected=original_reply,
            metadata={"source": "regen_command"},
        )
        # Also update the feedback manager with the new response
        _tc = get_training_collector()
        _conv = _tc.start_conversation(user_id=canonical_id)
        _tc.add_user_message(_conv.conversation_id, user_text, metadata={"regen": True})
        _tc.add_assistant_message(_conv.conversation_id, new_reply, brain_source="local")
        _tc.save_conversation(_conv.conversation_id)
    except Exception as e:
        await ctx.send(f"Regeneration failed: {e}")


@bot.event
async def on_raw_reaction_add(payload: discord.RawReactionActionEvent):
    """Handle reaction-based feedback on Rin's messages."""
    if not TRAINING_DATA_ENABLED:
        return
    if payload.user_id == bot.user.id:
        return
    emoji = str(payload.emoji)
    if emoji not in ("\N{THUMBS UP SIGN}", "\N{THUMBS DOWN SIGN}"):
        return
    rating = 1 if emoji == "\N{THUMBS UP SIGN}" else -1
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(payload.user_id))
    fm = get_feedback_manager()
    fm.rate_message(payload.message_id, rating, user_id=canonical_id)


@bot.command(name="voice_enroll")
async def voice_enroll(ctx: commands.Context):
    if not (voice_store and voice_recognizer and voice_recognizer.is_ready()):
        await ctx.send("Voice enrollment isn't available right now.")
        return
    if not ctx.voice_client:
        await ctx.send("I need to be in a voice channel first. Use !join.")
        return
    if not ctx.author.voice or not ctx.author.voice.channel:
        await ctx.send("Join a voice channel first.")
        return
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    state = get_state_for_canonical(canonical_id)
    state.pending_voice_enroll = {
        "embeddings": [],
        "remaining": VOICE_ENROLL_PHRASES,
        "stage": "discord_capture",
        "name": ctx.author.display_name or str(ctx.author.id),
    }
    await ctx.send(f"Voice enrollment started. Please say {VOICE_ENROLL_PHRASES} phrases.")


@bot.command(name="voice_cancel")
async def voice_cancel(ctx: commands.Context):
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    state = get_state_for_canonical(canonical_id)
    state.pending_voice_enroll = None
    await ctx.send("Voice enrollment cancelled.")


@bot.command(name="link_voice")
async def link_voice(ctx: commands.Context, source: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    if not voice_store:
        await ctx.send("Voice store not available.")
        return
    source_id = source.strip()
    prof = voice_store._profiles.get(source_id)
    if not prof:
        prof = voice_store.find_by_name(source_id)
    if not prof:
        await ctx.send("I couldn't find that voice profile.")
        return
    if _is_protected_canonical(prof.user_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That profile is protected.")
        return
    existing = IDENTITY.get_alias(f"discord:{ctx.author.id}")
    if existing and existing != prof.user_id and not _check_link_confirm(str(ctx.author.id), prof.user_id):
        _set_link_confirm(str(ctx.author.id), prof.user_id)
        await ctx.send(f"Your Discord ID is already linked to '{existing}'. Run !link_confirm to replace it.")
        return
    try:
        IDENTITY.link_discord_to_canonical(str(ctx.author.id), prof.user_id)
        IDENTITY.link_local_to_canonical(prof.user_id, prof.user_id)
        await ctx.send(f"Linked your Discord ID to voice profile '{prof.user_id}'.")
    except Exception as e:
        await ctx.send(f"Link failed: {e}")


@bot.command(name="link_me")
async def link_me(ctx: commands.Context, source: str):
    if not voice_store:
        await ctx.send("Voice store not available.")
        return
    source_id = source.strip()
    prof = voice_store._profiles.get(source_id)
    if not prof:
        prof = voice_store.find_by_name(source_id)
    if not prof:
        await ctx.send("I couldn't find that voice profile.")
        return
    if _is_protected_canonical(prof.user_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That profile is protected.")
        return
    existing = IDENTITY.get_alias(f"discord:{ctx.author.id}")
    if existing and existing != prof.user_id and not _check_link_confirm(str(ctx.author.id), prof.user_id):
        _set_link_confirm(str(ctx.author.id), prof.user_id)
        await ctx.send(f"Your Discord ID is already linked to '{existing}'. Run !link_confirm to replace it.")
        return
    IDENTITY.link_discord_to_canonical(str(ctx.author.id), prof.user_id)
    IDENTITY.link_local_to_canonical(prof.user_id, prof.user_id)
    await ctx.send(f"Linked your Discord ID to voice profile '{prof.user_id}'.")


@bot.command(name="link_user")
async def link_user(ctx: commands.Context, member: discord.Member, source: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    if not voice_store:
        await ctx.send("Voice store not available.")
        return
    source_id = source.strip()
    prof = voice_store._profiles.get(source_id)
    if not prof:
        prof = voice_store.find_by_name(source_id)
    if not prof:
        await ctx.send("I couldn't find that voice profile.")
        return
    if _is_protected_canonical(prof.user_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That profile is protected.")
        return
    existing = IDENTITY.get_alias(f"discord:{member.id}")
    if existing and existing != prof.user_id and not _check_link_confirm(str(ctx.author.id), f"{member.id}:{prof.user_id}"):
        _set_link_confirm(str(ctx.author.id), f"{member.id}:{prof.user_id}")
        await ctx.send(f"{member.display_name} is already linked to '{existing}'. Run !link_user_confirm @{member.display_name} to replace it.")
        return
    IDENTITY.link_discord_to_canonical(str(member.id), prof.user_id)
    IDENTITY.link_local_to_canonical(prof.user_id, prof.user_id)
    await ctx.send(f"Linked {member.display_name} to voice profile '{prof.user_id}'.")


@bot.command(name="link_name")
async def link_name(ctx: commands.Context, *, canonical: str):
    canonical_id = _normalize_canonical_id(canonical)
    if not canonical_id:
        await ctx.send("Provide a canonical name, e.g. !link_name alice")
        return
    if _is_protected_canonical(canonical_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That profile is protected.")
        return
    existing = IDENTITY.get_alias(f"discord:{ctx.author.id}")
    if existing and existing == canonical_id:
        source_id = f"discord:{ctx.author.id}"
        merged = mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
        msg = f"You're already linked to '{canonical_id}'."
        if merged:
            msg += " Merged existing Discord memory into canonical."
        await ctx.send(msg)
        return
    if existing and existing != canonical_id and not _check_link_confirm(str(ctx.author.id), canonical_id):
        _set_link_confirm(str(ctx.author.id), canonical_id)
        await ctx.send(f"You're already linked to '{existing}'. Run !link_confirm to replace it.")
        return
    prev = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    IDENTITY.link_discord_to_canonical(str(ctx.author.id), canonical_id)
    if prev and prev != canonical_id:
        mem_store.merge_user_files(prev, canonical_id, keep_source=True)
    await ctx.send(f"Linked your Discord ID to '{canonical_id}'.")


@bot.command(name="link_user_name")
async def link_user_name(ctx: commands.Context, member: discord.Member, *, canonical: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    canonical_id = _normalize_canonical_id(canonical)
    if not canonical_id:
        await ctx.send("Provide a canonical name, e.g. !link_user_name @member alice")
        return
    if _is_protected_canonical(canonical_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That profile is protected.")
        return
    existing = IDENTITY.get_alias(f"discord:{member.id}")
    if existing and existing == canonical_id:
        source_id = f"discord:{member.id}"
        merged = mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
        msg = f"{member.display_name} is already linked to '{canonical_id}'."
        if merged:
            msg += " Merged existing Discord memory into canonical."
        await ctx.send(msg)
        return
    if existing and existing != canonical_id and not _check_link_confirm(str(ctx.author.id), f"{member.id}:{canonical_id}"):
        _set_link_confirm(str(ctx.author.id), f"{member.id}:{canonical_id}")
        await ctx.send(f"{member.display_name} is already linked to '{existing}'. Run !link_user_confirm @{member.display_name} to replace it.")
        return
    prev = IDENTITY.resolve(transport="discord", discord_user_id=str(member.id))
    IDENTITY.link_discord_to_canonical(str(member.id), canonical_id)
    source_id = f"discord:{member.id}"
    if source_id != canonical_id:
        mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
    elif prev and prev != canonical_id:
        mem_store.merge_user_files(prev, canonical_id, keep_source=True)
    await ctx.send(f"Linked {member.display_name} to '{canonical_id}'.")


@bot.command(name="link_user_id")
async def link_user_id(ctx: commands.Context, discord_id: str, *, canonical: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    raw_id = (discord_id or "").strip()
    if not raw_id.isdigit():
        await ctx.send("Provide a numeric Discord user ID, e.g. !link_user_id 1234567890 alice")
        return
    canonical_id = _normalize_canonical_id(canonical)
    if not canonical_id:
        await ctx.send("Provide a canonical name, e.g. !link_user_id 1234567890 alice")
        return
    if _is_protected_canonical(canonical_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That profile is protected.")
        return
    existing = IDENTITY.get_alias(f"discord:{raw_id}")
    if existing and existing == canonical_id:
        source_id = f"discord:{raw_id}"
        merged = mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
        msg = f"discord:{raw_id} is already linked to '{canonical_id}'."
        if merged:
            msg += " Merged existing Discord memory into canonical."
        await ctx.send(msg)
        return
    if existing and existing != canonical_id and not _check_link_confirm(str(ctx.author.id), f"{raw_id}:{canonical_id}"):
        _set_link_confirm(str(ctx.author.id), f"{raw_id}:{canonical_id}")
        await ctx.send(f"That Discord ID is already linked to '{existing}'. Run !link_user_confirm_id {raw_id} to replace it.")
        return
    prev = IDENTITY.resolve(transport="discord", discord_user_id=str(raw_id))
    IDENTITY.link_discord_to_canonical(str(raw_id), canonical_id)
    source_id = f"discord:{raw_id}"
    if source_id != canonical_id:
        mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
    elif prev and prev != canonical_id:
        mem_store.merge_user_files(prev, canonical_id, keep_source=True)
    await ctx.send(f"Linked discord:{raw_id} to '{canonical_id}'.")


@bot.command(name="link_confirm")
async def link_confirm(ctx: commands.Context):
    pending = _pending_link_confirm.get(str(ctx.author.id))
    if not pending:
        await ctx.send("No pending link to confirm.")
        return
    canon, exp = pending
    if time.time() > exp:
        _pending_link_confirm.pop(str(ctx.author.id), None)
        await ctx.send("Link confirmation expired. Run link again.")
        return
    target = _normalize_canonical_id(canon)
    prev = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    IDENTITY.link_discord_to_canonical(str(ctx.author.id), target)
    source_id = f"discord:{ctx.author.id}"
    if source_id != target:
        mem_store.merge_user_files(source_id, target, keep_source=True)
    elif prev and prev != target:
        mem_store.merge_user_files(prev, target, keep_source=True)
    await ctx.send(f"Link updated to '{target}'.")


@bot.command(name="link_user_confirm")
async def link_user_confirm(ctx: commands.Context, member: discord.Member):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    token = f"{member.id}:"
    pending = _pending_link_confirm.get(str(ctx.author.id))
    if not pending:
        await ctx.send("No pending link to confirm.")
        return
    canon, exp = pending
    if time.time() > exp:
        _pending_link_confirm.pop(str(ctx.author.id), None)
        await ctx.send("Link confirmation expired. Run link again.")
        return
    if not canon.startswith(token):
        await ctx.send("Pending link does not match that user.")
        return
    target = _normalize_canonical_id(canon.split(":", 1)[1])
    prev = IDENTITY.resolve(transport="discord", discord_user_id=str(member.id))
    IDENTITY.link_discord_to_canonical(str(member.id), target)
    source_id = f"discord:{member.id}"
    if source_id != target:
        mem_store.merge_user_files(source_id, target, keep_source=True)
    elif prev and prev != target:
        mem_store.merge_user_files(prev, target, keep_source=True)
    await ctx.send(f"Link updated for {member.display_name} to '{target}'.")


@bot.command(name="link_user_confirm_id")
async def link_user_confirm_id(ctx: commands.Context, discord_id: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    raw_id = (discord_id or "").strip()
    if not raw_id.isdigit():
        await ctx.send("Provide a numeric Discord user ID, e.g. !link_user_confirm_id 1234567890")
        return
    token = f"{raw_id}:"
    pending = _pending_link_confirm.get(str(ctx.author.id))
    if not pending:
        await ctx.send("No pending link to confirm.")
        return
    canon, exp = pending
    if time.time() > exp:
        _pending_link_confirm.pop(str(ctx.author.id), None)
        await ctx.send("Link confirmation expired. Run link again.")
        return
    if not canon.startswith(token):
        await ctx.send("Pending link does not match that user.")
        return
    target = canon.split(":", 1)[1]
    target = _normalize_canonical_id(target)
    prev = IDENTITY.resolve(transport="discord", discord_user_id=str(raw_id))
    IDENTITY.link_discord_to_canonical(str(raw_id), target)
    source_id = f"discord:{raw_id}"
    if source_id != target:
        mem_store.merge_user_files(source_id, target, keep_source=True)
    elif prev and prev != target:
        mem_store.merge_user_files(prev, target, keep_source=True)
    await ctx.send(f"Link updated for discord:{raw_id} to '{target}'.")


@bot.command(name="merge_memfiles")
async def merge_memfiles(ctx: commands.Context, from_user: str, to_user: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    raw_from = _normalize_discord_id(from_user)
    from_id = f"discord:{raw_from}" if raw_from else _normalize_canonical_id(from_user)
    to_id = _normalize_canonical_id(to_user)
    if not from_id or not to_id:
        await ctx.send("Usage: !merge_memfiles <from_user_id> <to_user_id>")
        return
    ok = mem_store.merge_user_files(from_id, to_id, keep_source=True)
    if ok:
        await ctx.send(f"Merged memories from '{from_id}' into '{to_id}'.")
    else:
        await ctx.send("Merge failed (source file missing or same target).")


@bot.command(name="merge_memfiles_purge")
async def merge_memfiles_purge(ctx: commands.Context, from_user: str, to_user: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    raw_from = _normalize_discord_id(from_user)
    from_id = f"discord:{raw_from}" if raw_from else _normalize_canonical_id(from_user)
    to_id = _normalize_canonical_id(to_user)
    if not from_id or not to_id:
        await ctx.send("Usage: !merge_memfiles_purge <from_user_id> <to_user_id>")
        return
    ok = mem_store.merge_user_files(from_id, to_id, keep_source=False)
    if ok:
        await ctx.send(f"Merged and removed source: '{from_id}' → '{to_id}'.")
    else:
        await ctx.send("Merge failed (source file missing or same target).")


@bot.command(name="relabel_canonical")
async def relabel_canonical(ctx: commands.Context, old_id: str, new_id: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    old_canon = _normalize_canonical_id(old_id)
    new_canon = _normalize_canonical_id(new_id)
    if not old_canon or not new_canon:
        await ctx.send("Usage: !relabel_canonical <old_id> <new_id>")
        return
    if _is_protected_canonical(old_canon) and str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That profile is protected.")
        return
    if _is_protected_canonical(new_canon) and str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That profile is protected.")
        return
    changed = IDENTITY.rename_canonical(old_canon, new_canon)
    mem_store.merge_user_files(old_canon, new_canon, keep_source=True)
    await ctx.send(f"Relabeled canonical '{old_canon}' → '{new_canon}'. Aliases updated: {changed}.")


@bot.command(name="unlink_me")
async def unlink_me(ctx: commands.Context):
    IDENTITY.unlink_discord(str(ctx.author.id))
    await ctx.send("Your Discord ID has been unlinked.")


@bot.command(name="repair_memfiles")
async def repair_memfiles(ctx: commands.Context):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    moved = mem_store.repair_legacy_filenames()
    await ctx.send(f"Memory file repair complete. Files fixed: {moved}")


@bot.command(name="repair_memfiles_debug")
async def repair_memfiles_debug(ctx: commands.Context):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    moved, skipped, errors, details = mem_store.repair_legacy_filenames_debug()
    header = f"Repair debug: fixed={moved}, skipped={skipped}, errors={errors}"
    lines = [header]
    for d in details[:5]:
        parts = [f"`{d.get('file', '')}`"]
        action = d.get("action", "")
        if action:
            parts.append(f"action={action}")
        if d.get("expected"):
            parts.append(f"expected=`{d['expected']}`")
        if d.get("user_id"):
            parts.append(f"user_id={d['user_id']}")
        if d.get("reason"):
            parts.append(f"reason={d['reason']}")
        lines.append("- " + " ".join(parts).strip())
    await ctx.send("\n".join(lines))


@bot.command(name="split_memfile")
async def split_memfile(ctx: commands.Context, filename: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    result = mem_store.split_mixed_file(filename)
    if not result.get("ok"):
        await ctx.send(f"Split failed: {result.get('reason')}")
        return
    targets = ", ".join(result.get("targets", []))
    msg = f"Split complete. Targets: {targets}. Backup: {result.get('backup')}. Parse errors: {result.get('parse_errors')}."
    await ctx.send(msg)


@bot.command(name="inspect_memfile")
async def inspect_memfile(ctx: commands.Context, filename: str):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    result = mem_store.inspect_file_user_ids(filename)
    if not result.get("ok"):
        await ctx.send(f"Inspect failed: {result.get('reason')}")
        return
    items = result.get("items", [])
    lines = [f"Found {len(items)} user_id(s) in `{filename}`:"]
    for item in items[:5]:
        lines.append(
            f"- user_id={item['user_id']} normalized={item.get('normalized','')} count={item['count']} expected=`{item['expected']}`"
        )
    await ctx.send("\n".join(lines))


@bot.command(name="cleanup_memdb")
async def cleanup_memdb(ctx: commands.Context):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    result = mem_store.cleanup_legacy_files()
    moved = result.get("moved", [])
    archive = result.get("archive", "")
    await ctx.send(f"Cleanup complete. Moved {len(moved)} file(s) to `{archive}`.")


@bot.command(name="sleep_log_on")
async def sleep_log_on(ctx: commands.Context):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    global _sleep_log_enabled
    _sleep_log_enabled = True
    await ctx.send("Sleep-mode transcript logging enabled.")


@bot.command(name="sleep_log_off")
async def sleep_log_off(ctx: commands.Context):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    global _sleep_log_enabled
    _sleep_log_enabled = False
    await ctx.send("Sleep-mode transcript logging disabled.")


@bot.command(name="gamemode")
async def gamemode_toggle(ctx: commands.Context, state: str = ""):
    """Toggle game mode for screen awareness (faster capture, cloud vision)."""
    global _game_mode_active
    if state.lower() in ("on", "1", "true", "yes"):
        _game_mode_active = True
    elif state.lower() in ("off", "0", "false", "no"):
        _game_mode_active = False
    else:
        _game_mode_active = not _game_mode_active
    status = "ON" if _game_mode_active else "OFF"
    detail = f"capture every {SCREEN_GAME_CAPTURE_SEC}s, backend={SCREEN_GAME_VISION_BACKEND}" if _game_mode_active else f"capture every {SCREEN_CAPTURE_INTERVAL_SEC}s, backend={SCREEN_VISION_BACKEND}"
    await ctx.send(f"Game mode: **{status}** ({detail})")



@bot.command(name="today_summaries_all")
async def today_summaries_all(ctx: commands.Context):
    if str(ctx.author.id) not in ADMIN_USER_IDS:
        await ctx.send("That command is restricted.")
        return
    day = datetime.now().strftime("%Y-%m-%d")
    all_items = mem_store.list_daily_summaries_all(day=day)
    if not all_items:
        await ctx.send("No daily summaries found for today.")
        return
    lines = [f"Daily summaries for {day}:"]
    for user_id, items in all_items.items():
        values = [str(it.get("value", "")).strip() for it in items if it.get("value")]
        if not values:
            continue
        lines.append(f"\n{user_id}:")
        for v in values[:3]:
            lines.append(f"- {v}")
    await _send_discord_message(ctx.channel, "\n".join(lines))


@bot.command(name="whoami")
async def whoami(ctx: commands.Context):
    canonical = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    await ctx.send(f"Canonical ID: {canonical}")


@bot.command(name="help")
async def help_cmd(ctx: commands.Context):
    text = "\n".join([
        "Rin commands:",
        "Voice: !join, !join_sleep, !leave, !sleep, !quit, !voice_enroll, !voice_cancel",
        "Screen: !gamemode [on/off] (toggle game mode: faster capture + cloud vision)",
        "Training: !good (rate last response +1), !bad (rate -1), !regen (regenerate & create DPO pair)",
        "Identity: !whoami, !link_name <name>, !unlink_me",
        "Admin link: !link_user_name @user <name>, !link_user_id <id> <name>",
        "Admin confirm: !link_confirm, !link_user_confirm @user, !link_user_confirm_id <id>",
        "Admin merge: !merge_memfiles <id|discord:id> <canonical>, !merge_memfiles_purge <id|discord:id> <canonical>",
        "Admin relabel: !relabel_canonical <old> <new>",
        "Memdb tools: !repair_memfiles, !repair_memfiles_debug, !split_memfile <file>, !inspect_memfile <file>, !cleanup_memdb",
        "Sleep log: !sleep_log_on, !sleep_log_off",
    ])
    await _send_discord_message(ctx.channel, text)


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if not _allow_discord_context(message):
        if DISCORD_DEBUG:
            print(f"[DISCORD] ignore message: channel/guild not allowed user={message.author.id}")
        return
    await bot.process_commands(message)

    text = (message.content or "").strip()
    if not text:
        return
    if bot.user is None:
        return
    mentioned = bot.user in message.mentions
    if not mentioned:
        display = getattr(bot.user, "display_name", None) or bot.user.name
        if display:
            if re.match(rf"^@{re.escape(display)}\b", text, re.IGNORECASE):
                mentioned = True
                text = re.sub(rf"^@{re.escape(display)}\b", "", text, flags=re.IGNORECASE).strip()
    if not mentioned:
        # Treat role-mentions that match bot display name as a mention.
        display = getattr(bot.user, "display_name", None) or bot.user.name
        if display and message.role_mentions:
            for role in message.role_mentions:
                if role and str(role.name).strip().lower() == str(display).strip().lower():
                    mentioned = True
                    text = re.sub(r"<@&\d+>", "", text).strip()
                    break
    if not mentioned:
        if DISCORD_DEBUG:
            print(f"[DISCORD] ignore message: no mention user={message.author.id} text='{text}'")
        return
    mention_pattern = rf"<@!?{bot.user.id}>"
    text = re.sub(mention_pattern, "", text).strip()
    if not text:
        return
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(message.author.id))
    state = get_state_for_canonical(canonical_id)
    state.user_label = _discord_user_label(message.author)

    if _screen_ctx_discord is not None and not _screen_ctx_discord.is_stale(max_age_sec=300):
        state.screen_context = _screen_ctx_discord.to_context_string()
    elif _screen_ctx_discord is not None and _screen_ctx_discord.scene_description:
        state.screen_context = _screen_ctx_discord.to_context_string() + " (note: this may be outdated)"
    else:
        state.screen_context = None

    _ollama_coord.user_turn_start()
    result = process_text_turn(
        text=text,
        state=state,
        mem_store=mem_store,
        tool_executor=tool_executor,
        voice_store=voice_store,
        voice_recognizer=voice_recognizer,
        brain_knobs=brain_knobs,
        call_local=call_local,
        call_openai=call_openai,
        stt=None,
        tts=None,
        allow_tools_for_user=lambda _uid: _allow_tools_for_discord_text(state, str(message.author.id)),
        set_stt_callback=None,
        allow_voice_enroll=False,
        nlu_parse_fn=nlu_parse,
    )
    reply_text = (result.reply or "").strip()
    _sent_msgs: list = []
    if reply_text:
        parts = _split_discord_message(reply_text)
        for _part in parts:
            _msg = await message.channel.send(_part)
            _sent_msgs.append(_msg)
    _touch_ollama_activity()
    _ollama_coord.user_turn_end()

    # Training data collection (text path) — background thread
    if TRAINING_DATA_ENABLED and reply_text:
        _tt_uid, _tt_text, _tt_reply = canonical_id, text, reply_text
        _tt_brain = getattr(result, "brain_source", "")
        _tt_msg_ids = [m.id for m in _sent_msgs]
        def _bg_training_text():
            try:
                _tc = get_training_collector()
                _conv = _tc.start_conversation(user_id=_tt_uid)
                _tc.add_user_message(_conv.conversation_id, _tt_text)
                _tc.add_assistant_message(
                    _conv.conversation_id, _tt_reply,
                    brain_source=_tt_brain,
                )
                _tc.save_conversation(_conv.conversation_id)
                _fm = get_feedback_manager()
                # Register all message parts so reactions on any part count
                for _mid in _tt_msg_ids:
                    _fm.record_turn(
                        user_id=_tt_uid, user_text=_tt_text,
                        assistant_text=_tt_reply, brain_source=_tt_brain,
                        conversation_id=_conv.conversation_id,
                        discord_message_id=_mid,
                    )
            except Exception as _te:
                print(f"[TRAINING] text collect error: {_te}")
        threading.Thread(target=_bg_training_text, daemon=True).start()

    if result.should_exit:
        if message.guild and message.guild.voice_client:
            try:
                await message.guild.voice_client.disconnect()
            except Exception:
                pass
        if message.guild:
            _voice_router_by_guild.pop(int(message.guild.id), None)
        await message.channel.send("Leaving voice. Use !join when you want me back.")
        return
    if result.should_sleep:
        if message.guild:
            router = _voice_router_by_guild.get(int(message.guild.id))
            if router:
                router.set_sleeping(True)
        await message.channel.send("Sleeping. Say the wakeword to wake me.")
        return


def main():
    if not DISCORD_BOT_TOKEN:
        raise RuntimeError("RIN_DISCORD_BOT_TOKEN is not set in .env")
    bot.run(DISCORD_BOT_TOKEN)


if __name__ == "__main__":
    main()
