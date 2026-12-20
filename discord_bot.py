import asyncio
import atexit
import json
import logging
import subprocess
import os
import queue
import threading
import time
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
from runtime.background import get_background_scheduler
_ollama_coord = OllamaCoordinator()
get_background_scheduler().set_coordinator(_ollama_coord)
_ollama_warm_lock = threading.Lock()
_screen_ctx_discord = None
# Module-scope so atexit can signal it on shutdown — see audit BUG-6.
# Otherwise the screen-awareness daemon thread keeps polling forever.
_screen_stop_discord: threading.Event = threading.Event()
_screen_thread_discord: Optional[threading.Thread] = None
_startup_done = False
_reminder_stop_discord = threading.Event()
_reminder_task_discord: Optional[asyncio.Task] = None


def _touch_ollama_activity() -> None:
    _ollama_coord.touch()


# Audit REF-3: warmup is built lazily after ``call_local`` is constructed
# (further down in the module). A module-level placeholder lets early
# callers (e.g. the on_ready hook) invoke it safely with a no-op until the
# real factory has been bound.
def _maybe_warm_ollama(*, reason: str = "") -> None:  # pragma: no cover - replaced at runtime
    return None


from discord_app.sleep_log import log_sleep_transcript as _log_sleep_transcript  # noqa: E402

from runtime.streaming_tts import split_into_sentence_chunks as _split_into_sentences  # noqa: E402


from discord_app.messaging import (
    addressed_text,
    split_discord_message as _split_discord_message,
    send_discord_message as _send_discord_message,
)


from config import (
    DISCORD_BOT_TOKEN,
    DISCORD_COMMAND_PREFIX,
    DISCORD_SINGLE_TURN_MODE,
    DISCORD_VOICE_SAMPLE_RATE,
    DISCORD_VOICE_MIN_SECONDS,
    DISCORD_VOICE_RMS_THRESHOLD,
    DISCORD_BARGE_RMS_THRESHOLD,
    DISCORD_BARGE_HOLD_WRITES,
    DISCORD_EOT_SILENCE_WRITES,
    DISCORD_WHISPER_MODEL,
    DISCORD_WHISPER_BEAM_SIZE,
    DISCORD_WHISPER_HOTWORDS,
    DISCORD_WHISPER_CONDITION_ON_PREV,
    DISCORD_WHISPER_INITIAL_PROMPT,
    STT_HALLUCINATION_FILTER,
    DISCORD_DEBUG,
    DISCORD_TTS_KEEP_FILES,
    MEMORY_ENABLED,
    MEMORY_DB_DIR,
    MEMORY_BACKEND,
    MEMORY_SQLITE_PATH,
    OLLAMA_HOST,
    OLLAMA_AUTO_START,
    OLLAMA_AUTO_PULL,
    OLLAMA_IDLE_UNLOAD_SECONDS,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    LOCAL_MODEL_NAME,
    PRINT_ROUTER_DEBUG,
    SCREEN_AWARENESS_ENABLED,
    SCREEN_AWARENESS_IN_DISCORD,
    SCREEN_GAME_MODE,
    VOICE_ID_ENABLED,
    VOICE_DB_DIR,
    VOICE_EMB_HISTORY,
    VOICE_EMB_UPDATE_MIN_SCORE,
    AZURE_VOICE,
    VOICE_MIN_SECONDS,
    VOICE_ENROLL_MIN_SECONDS,
    VOICE_EMBED_BACKEND,
    VOICE_EMBED_MODEL,
    VOICE_EMBED_DEVICE,
    LOCAL_WHISPER_MODEL_SIZE,
    LOCAL_WHISPER_LANGUAGE,
    LOCAL_WHISPER_DEVICE,
    LOCAL_WHISPER_COMPUTE_TYPE,
    LOCAL_WHISPER_TEMPERATURE,
    LOCAL_WHISPER_CPU_FALLBACK,
    LOCAL_WHISPER_CPU_FALLBACK_COMPUTE,
    LOCAL_WHISPER_CPU_FALLBACK_MIN_SECONDS,
    LOCAL_WHISPER_VAD_FILTER,
    WAKEWORD_CHUNK_SAMPLES,
    WAKEWORD_THRESHOLD,
    WAKEWORD_HOLD_CHUNKS,
    WAKEWORD_COOLDOWN_SEC,
    WAKEWORD_MODEL_PATH,
    WAKEWORD_INFERENCE,
)
from contracts import RuntimeState, new_trace_id
from brains.orchestrator import BrainKnobs, build_brain_callers, build_chat_callers
from brains.bootstrap import build_brain_knobs_from_config, vision_ollama_config
from tools.bootstrap import build_tool_executor
from brains.local_brain import OllamaConfig
from tools import ToolExecutor
from voice import VoiceRecognizer, VoiceProfileStore
from voice.thresholds import voice_threshold
from memory import MemoryStore, get_memory_store
from local_stt_faster_whisper import FasterWhisperSTT
from runtime.text_turn import process_text_turn
from runtime import session_log
from runtime.voice_identity import (
    apply_voice_match_to_state,
    change_voice_user,
    clear_voice_match,
    compute_acceptance_thresholds,
    should_accept_voice_match,
)
from runtime.voice_enroll import step_capture_phrase
from runtime.conversation_manager import (
    ConversationContext,
    GroupConversationContext,
    is_rin_question,
    should_use_backchannel,
    should_rin_engage,
)
from runtime.streaming_tts import StreamingSentenceCallback, StreamingTTSConfig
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
    NATIVE_TOOLS_ENABLED,
    TRAINING_DATA_ENABLED,
)

from nlu.parser import nlu_parse
from runtime.backchannel import backchannel_reply as _backchannel_reply
from audio.reactions import is_reaction_clip


from discord_app.audio_pipeline import (
    VoiceSegment,
    discord_audio_preprocessor as _discord_audio_preprocessor,
)
from discord_app.identity_link import (
    discord_user_label as _discord_user_label,
)
from discord_app.permissions import (
    allow_discord_context as _allow_discord_context,
    allow_tools_for_discord_text as _allow_tools_for_discord_text,
)
from discord_app.permissions import allow_tools_for_discord as _allow_tools_for_discord_impl
from discord_app.state import IDENTITY, _states, get_state_for_canonical
from discord_app.runtime_flags import FLAGS as _FLAGS
from discord_app.commands_admin import register_admin_commands
from discord_app.commands_info import register_info_commands
from discord_app.commands_link import register_link_commands
from discord_app.commands_modes import register_mode_commands
from discord_app.commands_voice_enroll import register_voice_enroll_commands


def _allow_tools_for_discord(state: RuntimeState, discord_user_id: str) -> bool:
    return _allow_tools_for_discord_impl(state, discord_user_id, identity=IDENTITY)


def _screen_context_for(canonical_id: str) -> Optional[str]:
    """Screen awareness describes the owner's PC, so only the owner's turns see it."""
    from config import OWNER_CANONICAL_ID
    ctx = _screen_ctx_discord
    if ctx is None or not OWNER_CANONICAL_ID:
        return None
    if (canonical_id or "").strip().lower() != OWNER_CANONICAL_ID:
        return None
    if not ctx.is_stale(max_age_sec=300):
        return ctx.to_context_string()
    if ctx.scene_description:
        return ctx.to_context_string() + " (note: this may be outdated)"
    return None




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
        call_openai_stream=None,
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
        self.call_openai_stream = call_openai_stream

        self._buffers: Dict[str, list[np.ndarray]] = {}
        self._buffer_sample_counts: Dict[str, int] = {}
        self._silence_frames: Dict[str, int] = {}
        self._in_speech: Dict[str, bool] = {}
        self._user_labels: Dict[str, str] = {}
        # FIFO ordering by arrival time (audit Discord-latency item).
        # The previous PriorityQueue was keyed on (-rms, ts) which let
        # loud utterances jump ahead of quieter ones — unfair and made
        # debug logs hard to follow. The (priority, ts) tuple is kept so
        # nothing downstream needs to change; we just always use the same
        # priority so ordering collapses to ts.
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

        # Per-discord-user voice-id cache (audit Discord-latency item).
        # Each utterance previously ran ECAPA + profile match in full; if
        # the same discord_uid had a high-confidence match very recently
        # we can skip the embed entirely on follow-ups. Cache shape:
        #   discord_uid -> (canonical_user_id, score_avg, threshold, expires_at)
        self._voice_id_cache: Dict[str, Tuple[str, float, float, float]] = {}
        # How long a cached identity is trusted for follow-up turns.
        self._voice_id_cache_ttl_sec: float = 8.0
        # Confidence band that qualifies for caching (must be solidly
        # above threshold; we deliberately don't cache borderline matches).
        self._voice_id_cache_min_margin: float = 0.10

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

        # Barge-in acknowledgment: set by the audio callback when the user
        # talks over Rin; consumed by the next _handle_segment turn.
        self._was_interrupted = False
        # Most recent canonical speaker — used by the agenda loop and
        # moment callbacks to scope per-user data.
        self._last_canonical_user: str = ""

        # Persistent agenda: reminders, commitment follow-ups, proactive
        # screen-help offers (runtime/agenda.py).
        from runtime.agenda import agenda_loop, get_reminder_store
        self._reminder_store = get_reminder_store()
        self._agenda_stop = threading.Event()

        def _agenda_speak(text: str) -> None:
            wav = self._synthesize_to_wav(text)
            if wav:
                self._tts_queue.put(wav)
                self._group_ctx.record_rin_speech()

        self._agenda_thread = threading.Thread(
            target=agenda_loop,
            kwargs={
                "reminder_store": self._reminder_store,
                "mem_store": mem_store,
                "get_user_id_fn": lambda: self._last_canonical_user,
                "speak_fn": _agenda_speak,
                "is_sleeping_fn": lambda: self._sleeping,
                "is_speaking_fn": lambda: self._rin_speaking,
                "stop_event": self._agenda_stop,
                # Read the module global at call time — the screen context
                # may be created after this router. Offers describe the
                # owner's screen, so only voice them when nobody else is in
                # the channel.
                "screen_offer_fn": (
                    lambda: _screen_ctx_discord.pop_help_offer()
                    if _screen_ctx_discord is not None and self._humans_in_channel() <= 1
                    else None
                ),
            },
            daemon=True,
        )
        self._agenda_thread.start()

        # Spontaneous interjection background thread
        self._spontaneous_stop = threading.Event()
        from runtime.spontaneous import spontaneous_loop
        from runtime.moments import get_random_moment

        def _moment_fn():
            uid = self._last_canonical_user
            return get_random_moment(self.mem_store, uid) if uid else None

        self._spontaneous_thread = threading.Thread(
            target=spontaneous_loop,
            kwargs={
                "group_ctx": self._group_ctx,
                "mood": self._mood,
                "call_local": self.call_local,
                "synthesize_fn": self._synthesize_to_wav,
                "tts_queue": self._tts_queue,
                "is_sleeping_fn": lambda: self._sleeping,
                "is_speaking_fn": lambda: self._rin_speaking,
                "stop_event": self._spontaneous_stop,
                "moment_fn": _moment_fn,
                "save_thought_fn": self._reminder_store.add_thought,
                "pop_thought_fn": self._reminder_store.pop_unspoken_thought,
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
            from audio.azure_tts import prewarm_synthesizer
            threading.Thread(target=prewarm_synthesizer, args=(self._speech_config,), daemon=True).start()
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
            if self._single_turn_mode and not (self._sleeping and _FLAGS.sleep_log_enabled):
                if self._processing_user == uid and (self._processing or self._queued_count > 0):
                    self._buffers[uid] = []
                    self._buffer_sample_counts[uid] = 0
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
            sample_count = self._buffer_sample_counts.get(uid, 0) + samples.size
            silence = self._silence_frames.get(uid, 0)
            in_speech = self._in_speech.get(uid, False)
            if rms > DISCORD_VOICE_RMS_THRESHOLD:
                in_speech = True
                silence = 0
            elif in_speech:
                silence += 1
            self._in_speech[uid] = in_speech
            self._silence_frames[uid] = silence
            if not in_speech:
                # Keep only 300ms before speech. An idle Discord connection
                # can otherwise accumulate minutes of silence per user and
                # feed it all into the next transcription.
                pre_roll_samples = int(DISCORD_VOICE_SAMPLE_RATE * 2 * 0.3)
                while sample_count > pre_roll_samples and buf:
                    excess = sample_count - pre_roll_samples
                    if buf[0].size <= excess:
                        sample_count -= buf.pop(0).size
                    else:
                        buf[0] = buf[0][excess:].copy()
                        sample_count -= excess
            self._buffer_sample_counts[uid] = sample_count

            if self._rin_speaking and rms > DISCORD_BARGE_RMS_THRESHOLD:
                self._barge_run += 1
                if self._barge_run >= DISCORD_BARGE_HOLD_WRITES:
                    self._tts_cancel = True
                    self._was_interrupted = True
                    self._barge_run = 0
                    self._rin_speaking = False
                    try:
                        self._voice_client.stop()
                    except Exception:
                        pass
                    self._tts_queue.put("CANCEL")
            else:
                self._barge_run = 0

            from config import MAX_TURN_SECONDS
            reached_limit = sample_count >= max(1, int(MAX_TURN_SECONDS * DISCORD_VOICE_SAMPLE_RATE * 2))
            if in_speech and (silence >= DISCORD_EOT_SILENCE_WRITES or reached_limit):
                audio = np.concatenate(buf, axis=0)
                self._buffers[uid] = []
                self._buffer_sample_counts[uid] = 0
                self._in_speech[uid] = False
                self._silence_frames[uid] = 0
                # audio is interleaved stereo (2 samples per time-step)
                duration_s = float(audio.size) / float(DISCORD_VOICE_SAMPLE_RATE * 2)
                if duration_s < DISCORD_VOICE_MIN_SECONDS:
                    return
                segment_rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
                seg = VoiceSegment(user_id=uid, audio_i16=audio, rms=segment_rms, ts=time.time())
                if self._single_turn_mode and not (self._sleeping and _FLAGS.sleep_log_enabled):
                    if self._processing_user == uid and (self._processing or self._queued_count > 0):
                        return
                # FIFO: use seg.ts as the sort key (audit Discord-latency).
                self._queue.put((seg.ts, seg.ts, seg))
                self._queued_count += 1

    def cleanup(self) -> None:
        try:
            self._spontaneous_stop.set()
        except Exception:
            pass
        try:
            self._agenda_stop.set()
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
            # A goodnight line phrased as a question must not nudge users
            # ("Take your time — what do you think?") after the next wake.
            for _ctx in self._conversation_ctx.values():
                _ctx.reset_pending_question()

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
            # Stop spontaneous timer + close owned STT — see audit BUG-5.
            try:
                self.cleanup()
            except Exception as e:
                print(f"[DISCORD] router cleanup failed on disconnect: {e}")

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
            self._buffer_sample_counts = {}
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
            if _FLAGS.sleep_log_enabled:
                if self._stt_ready is not None and not self._stt_ready.is_set():
                    return
                if _discord_stt_error:
                    return
                try:
                    with _discord_stt_turn_lock:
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
            if not (self.voice_recognizer and self.voice_store and self.voice_recognizer.is_ready()):
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send("Voice enrollment isn't available right now."),
                    self.bot.loop,
                )
                state.pending_voice_enroll = None
                return
            audio_seconds = float(samples_16k.size) / 16000.0
            emb = self.voice_recognizer.embed(samples_16k) if audio_seconds >= VOICE_ENROLL_MIN_SECONDS else None
            step = step_capture_phrase(
                state.pending_voice_enroll,
                embedding=emb,
                audio_seconds=audio_seconds,
                min_seconds=VOICE_ENROLL_MIN_SECONDS,
                min_similarity=voice_threshold(self.voice_recognizer, "guard"),
            )
            asyncio.run_coroutine_threadsafe(
                self.text_channel.send(step.reply or "Captured."),
                self.bot.loop,
            )
            if not step.finalized:
                state.pending_voice_enroll = step.pending
                return
            # Finalized — persist and clear.
            pending = state.pending_voice_enroll or {}
            name = pending.get("pending_name") or pending.get("name") or str(user_id)
            try:
                # Reuse the canonical_id resolved at the top of
                # _handle_segment instead of doing a second lookup
                # (audit §5).
                self.voice_store.upsert_profile_with_id(
                    user_id=str(canonical_id),
                    name=name,
                    embeddings=pending.get("embeddings") or [step.avg_embedding],
                    replace_existing=True,
                )
                asyncio.run_coroutine_threadsafe(
                    self.text_channel.send(f"Voice enrollment complete for {name}."),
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
            now_ts = time.time()
            cached = self._voice_id_cache.get(str(user_id))
            cache_hit = False
            if cached is not None:
                cached_uid, cached_score, cached_thr, cached_exp = cached
                if cached_exp >= now_ts:
                    cached_canonical = IDENTITY.resolve(
                        transport="discord",
                        discord_user_id=str(user_id),
                        local_voice_id=cached_uid,
                    )
                    change_voice_user(state, cached_canonical)
                    state.recognized_voice_id = cached_uid
                    state.recognized_voice_score = float(cached_score)
                    state.recognized_voice_threshold = float(cached_thr)
                    if PRINT_ROUTER_DEBUG:
                        print(
                            f"[VOICE_ID] cache hit uid={cached_uid} "
                            f"score={cached_score:.3f} ttl={cached_exp - now_ts:.1f}s "
                            f"discord_uid={user_id} (skipping embed)"
                        )
                    cache_hit = True
                else:
                    self._voice_id_cache.pop(str(user_id), None)

            if not cache_hit:
                clear_voice_match(state)
            accepted_match = False
            emb = self.voice_recognizer.embed(samples_16k) if not cache_hit else None
            if emb is not None:
                match = self.voice_store.match(emb)
                prof, score_max, score_avg = match if match else (None, None, None)
                if prof and score_max is not None and score_avg is not None:
                    t_avg, t_max, t_guard = compute_acceptance_thresholds(
                        prof, recognizer=self.voice_recognizer
                    )
                    accept = should_accept_voice_match(
                        score_avg=score_avg,
                        score_max=score_max,
                        t_avg=t_avg,
                        t_max=t_max,
                        t_guard=t_guard,
                    )
                    if PRINT_ROUTER_DEBUG:
                        match_label = prof.user_id if accept else f"~{prof.user_id}(rejected)"
                        print(
                            f"[VOICE_ID] prof={match_label} score_avg={score_avg:.3f} "
                            f"score_max={score_max:.3f} t_avg={t_avg:.3f} "
                            f"t_max={t_max:.3f} t_guard={t_guard:.3f} "
                            f"accept={accept} discord_uid={user_id}"
                        )
                    if accept:
                        accepted_match = True
                        apply_voice_match_to_state(
                            state,
                            prof=prof,
                            score_avg=float(score_avg),
                            t_avg=float(t_avg),
                            score_max=score_max,
                            embedding=emb,
                            voice_store=self.voice_store,
                            identity=IDENTITY,
                            identity_kwargs={
                                "transport": "discord",
                                "discord_user_id": str(user_id),
                            },
                            update_min_score=VOICE_EMB_UPDATE_MIN_SCORE,
                            history_size=VOICE_EMB_HISTORY,
                        )
                        # Cache this identity for follow-up turns within
                        # _voice_id_cache_ttl_sec, but only if the match
                        # is comfortably above threshold (audit Discord-
                        # latency item). Borderline matches re-embed every
                        # turn so identity can flip cleanly.
                        if (score_avg - t_avg) >= self._voice_id_cache_min_margin:
                            self._voice_id_cache[str(user_id)] = (
                                prof.user_id,
                                float(score_avg),
                                float(t_avg),
                                time.time() + self._voice_id_cache_ttl_sec,
                            )
                    else:
                        clear_voice_match(state)
                        # A rejection invalidates any prior cached identity
                        # for this discord_uid — they may have switched seats
                        # or been replaced by another speaker.
                        self._voice_id_cache.pop(str(user_id), None)
                elif PRINT_ROUTER_DEBUG:
                    print("[VOICE_ID] no profile match")
            if not cache_hit and not accepted_match:
                change_voice_user(state, canonical_id)
            if label:
                state.user_label = label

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

        # Build initial_prompt: domain vocabulary + optional previous text
        initial_parts = []
        if DISCORD_WHISPER_INITIAL_PROMPT:
            initial_parts.append(DISCORD_WHISPER_INITIAL_PROMPT)
        if DISCORD_WHISPER_CONDITION_ON_PREV and ctx.last_user_text:
            initial_parts.append(ctx.last_user_text)
        initial_prompt = " ".join(initial_parts).strip() or None

        with _discord_stt_turn_lock:
            self._stt.begin_turn()
            self._stt.append_frame_16k(samples_16k)
            text = self._stt.commit_and_wait_final(initial_prompt=initial_prompt).strip()
        if not text:
            return
        print(f"[DISCORD] STT text: {text}")

        # Record speech in group context. Capture silence *before* recording,
        # otherwise the just-updated timestamp makes silence ~0 and the
        # natural-pause branch in should_rin_engage() can never fire.
        silence_before = self._group_ctx.silence_since_anyone()
        self._group_ctx.record_speech(canonical_id, text)
        self._last_canonical_user = canonical_id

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
            silence_sec=silence_before,
        ):
            if PRINT_ROUTER_DEBUG:
                print(f"[DISCORD GROUP] skipping response (not addressed, group mode active)")
            # Still update conversation context for history (RAM only — this is
            # overheard group chat, not a conversation with Rin).
            ctx.set_user_spoke(text)
            session_add_turn_to_history(canonical_id, text, "", persist=False)
            return

        ctx.set_user_spoke(text)

        # Voice-requested daily briefing ("Rin, give me my briefing" /
        # "...dm me my briefing"). Owner-only: the briefing carries the
        # owner's personal reminders and summaries. Handled before the LLM
        # turn — it's a deterministic feature, not a chat response.
        from config import OWNER_CANONICAL_ID as _OWNER_ID
        if (
            _OWNER_ID
            and canonical_id.strip().lower() == _OWNER_ID
            and re.search(r"\bbriefing\b|\bbrief me\b", text, re.IGNORECASE)
        ):
            via_dm = bool(re.search(r"\bdm\b|\bdirect message\b", text, re.IGNORECASE))
            try:
                self.deliver_briefing(
                    canonical_id=canonical_id,
                    discord_user_id=str(user_id),
                    via_dm=via_dm,
                )
            except Exception as e:
                print(f"[BRIEFING] voice request failed: {e}")
            session_add_turn_to_history(canonical_id, text, "(delivered daily briefing)")
            return

        _ollama_coord.user_turn_start()

        # Set group mode hint on state so process_text_turn includes it in the
        # LLM context. In group mode, also attach the recent group chat buffer
        # so Rin sees the conversational flow, not just the triggering line.
        gm_hint = self._group_ctx.group_mode_hint(
            threshold=DISCORD_GROUP_MODE_THRESHOLD,
            window_sec=DISCORD_GROUP_SPEAKER_WINDOW,
        )
        if gm_hint:
            buffered = self._group_ctx.get_buffered_context()
            if buffered:
                gm_hint = f"{gm_hint}\n{buffered}"
        state.group_mode_hint = gm_hint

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

        state.screen_context = _screen_context_for(canonical_id)

        # Barge-in acknowledgment: consume the interruption flag set by the
        # audio callback so this turn's prompt opens with a natural nod to
        # being cut off. Cleared after the turn (state objects persist).
        state.was_interrupted = self._was_interrupted
        self._was_interrupted = False

        trace_id = new_trace_id()
        nlu = nlu_parse(text, trace_id=trace_id)

        # Streaming LLM → TTS pipeline (same StreamingSentenceCallback the
        # CLI uses): sentences are synthesized and queued for playback while
        # the LLM is still generating, Neuro-sama style. process_text_turn
        # owns routing, context, tools, memory, and history — this method
        # only adapts the audio side. This replaced the ~400-line
        # ``_try_streaming_voice_reply`` fork of the turn pipeline.
        _stream_cb: Optional[StreamingSentenceCallback] = None
        if self._tts_enabled:
            _stream_cb = StreamingSentenceCallback(
                synthesize_fn=self._synthesize_to_wav,
                audio_queue=self._tts_queue,
                config=StreamingTTSConfig(
                    enable_speech_effects=ENABLE_SPEECH_EFFECTS,
                    enable_reactions=ENABLE_SPEECH_EFFECTS,
                    tone_name=ctx.current_tone.name if ctx.current_tone else "NEUTRAL",
                    mood_energy=self._mood.energy,
                    mood_valence=self._mood.valence,
                ),
                cancel_flag=lambda: self._tts_cancel,
            )
            self._rin_speaking = True
            self._rin_speaking_since = time.time()

        streamed_sentences = 0
        try:
            if not nlu.actions and should_use_backchannel(nlu.confidence, threshold=BACKCHANNEL_CONFIDENCE_THRESHOLD):
                # Emotionally-aware backchannel (cloud-first with local fallback
                # inside backchannel_reply — see audit LAT-7).
                reply_bc = _backchannel_reply(
                    text, self.call_local, self.call_openai, tone=ctx.current_tone,
                )
                session_add_turn_to_history(
                    canonical_id, text, reply_bc, persist=state.memory_write_enabled,
                )
                result = TurnResult(
                    reply=reply_bc,
                    allow_persistence=MEMORY_ENABLED and state.memory_write_enabled,
                )
                if PRINT_ROUTER_DEBUG:
                    print(f"[DISCORD CONV] backchannel reply (low confidence, tone={ctx.current_tone.name})")
            else:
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
                    call_local_stream=self.call_local_stream,
                    call_openai_stream=self.call_openai_stream,
                    stt=None,
                    tts=None,
                    allow_tools_for_user=lambda _uid: _allow_tools_for_discord(state, str(user_id)),
                    set_stt_callback=None,
                    allow_voice_enroll=False,
                    nlu_parse_fn=nlu_parse,
                    nlu_result=nlu,
                    on_sentence=_stream_cb,
                    chat_callers=_chat_callers,
                    response_mode="voice",
                    reminder_surface=f"discord:{user_id}",
                )
        finally:
            # Always shut the synthesis worker down (even on turn errors —
            # otherwise the thread leaks and _rin_speaking sticks True,
            # muting Rin permanently). Blocks until in-flight sentences
            # have landed on the playback queue.
            if _stream_cb is not None:
                _stream_cb.finish()
                streamed_sentences = _stream_cb.sentence_count
                if streamed_sentences and PRINT_ROUTER_DEBUG:
                    print(f"[STREAM] streamed {streamed_sentences} sentence(s)")
                if streamed_sentences == 0:
                    # Nothing queued by the stream; the post-turn TTS block
                    # re-raises the flag if it queues the reply itself.
                    self._rin_speaking = False
        _touch_ollama_activity()

        reply = result.reply
        state.was_interrupted = False
        ctx.set_rin_spoke(reply, is_question=is_rin_question(reply))
        self._group_ctx.record_rin_speech(addressed_user=canonical_id)
        # Update mood based on interaction tone
        self._mood.update_from_interaction(ctx.current_tone)
        try:
            if result.allow_persistence and hasattr(self.mem_store, '_conn'):
                from runtime.mood import save_mood
                save_mood(self.mem_store._conn, self._mood)
        except Exception:
            pass
        # Memorable-moment capture (inside-joke callbacks later).
        try:
            from runtime.moments import maybe_capture_moment
            maybe_capture_moment(
                self.mem_store,
                user_id=canonical_id,
                user_text=text,
                reply_text=reply or "",
                tone_name=ctx.current_tone.name if ctx.current_tone else None,
                allow_persistence=result.allow_persistence,
            )
        except Exception:
            pass
        # First interaction of the day: queue the spoken daily briefing
        # right after this reply (yesterday's summary, today's reminders,
        # idle thoughts from while the user was away). Owner-only AND
        # solo-only on Discord: in a group call the briefing is by request
        # instead ("Rin, [dm me] my briefing" or !briefing) so personal
        # reminders aren't auto-announced to the room.
        try:
            from config import OWNER_CANONICAL_ID
            if (
                OWNER_CANONICAL_ID
                and canonical_id.strip().lower() == OWNER_CANONICAL_ID
                and self._humans_in_channel() <= 1
            ):
                from runtime.briefing import build_daily_briefing
                _briefing = build_daily_briefing(
                    mem_store=self.mem_store,
                    reminder_store=self._reminder_store,
                    user_id=canonical_id,
                )
                if _briefing and self._tts_enabled:
                    _wav = self._synthesize_to_wav(_briefing)
                    if _wav:
                        self._tts_queue.put(_wav)
                        print(f"[BRIEFING] {_briefing}")
        except Exception as _brief_err:
            print(f"[BRIEFING] failed: {_brief_err}")
        if reply:
            print(f"[DISCORD] Reply: {reply}")
        # Training data collection (voice path, non-streaming) — background thread
        if not result.allow_persistence:
            get_feedback_manager().forget_user(canonical_id)
        if TRAINING_DATA_ENABLED and result.allow_persistence and reply:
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
        if self._tts_enabled and reply and streamed_sentences == 0:
            # Non-streamed reply (backchannel, NLU action, pending confirm):
            # split into sentences and queue each so the first sentence
            # starts playing while the rest synthesize.
            sentences = _split_into_sentences(reply)
            if sentences:
                self._rin_speaking = True
                self._rin_speaking_since = time.time()
                # Share opening effects and ordered synthesis with streamed
                # replies; per-sentence effects inserted words into continuations.
                fallback_cb = StreamingSentenceCallback(
                    synthesize_fn=self._synthesize_to_wav,
                    audio_queue=self._tts_queue,
                    config=StreamingTTSConfig(
                        enable_speech_effects=ENABLE_SPEECH_EFFECTS,
                        enable_reactions=ENABLE_SPEECH_EFFECTS,
                        tone_name=ctx.current_tone.name if ctx.current_tone else "NEUTRAL",
                        mood_energy=self._mood.energy,
                        mood_valence=self._mood.valence,
                    ),
                    cancel_flag=lambda: self._tts_cancel,
                )
                try:
                    for sentence in sentences:
                        fallback_cb(sentence)
                finally:
                    fallback_cb.finish()

        _ollama_coord.user_turn_end()

        urls: list[str] = []
        video_links: list[str] = []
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
            elif name == "play_video":
                url = str((action.get("data") or {}).get("url") or "").strip()
                if url:
                    video_links.append(url)
            elif name == "play_music":
                # Result data is forwarded by handle_brain_tool_calls for
                # playback tools — queue the resolved audio file.
                music_path = str((action.get("data") or {}).get("path") or "").strip()
                if music_path:
                    self.queue_music(music_path)
            elif name == "web_search":
                for entry in (state.last_web_search_results or [])[:3]:
                    url = str(entry.get("url") or "").strip()
                    title = str(entry.get("title") or "").strip()
                    if url:
                        results_lines.append(f"- {title}: {url}" if title else f"- {url}")

        if urls or video_links or results_lines:
            parts: list[str] = []
            if urls:
                parts.append("Opened:")
                parts.extend(f"- {u}" for u in urls)
            if video_links:
                parts.append("Video links:")
                parts.extend(f"- {u}" for u in video_links)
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

    def _humans_in_channel(self) -> int:
        """Number of non-bot members currently in Rin's voice channel."""
        try:
            ch = self._voice_client.channel
            return sum(1 for m in getattr(ch, "members", []) if not m.bot)
        except Exception:
            return 1

    def _dm_user(self, discord_user_id: str, text: str) -> None:
        """Send a DM to a Discord user from a worker thread (best-effort)."""
        async def _send():
            try:
                user = self.bot.get_user(int(discord_user_id)) or await self.bot.fetch_user(int(discord_user_id))
                await user.send(text)
            except Exception as e:
                print(f"[DISCORD] DM failed: {e}")
        asyncio.run_coroutine_threadsafe(_send(), self.bot.loop)

    def speak_text(self, text: str) -> bool:
        """Synthesize ``text`` and queue it for voice playback. Thread-safe."""
        if not self._tts_enabled or not text:
            return False
        wav = self._synthesize_to_wav(text)
        if not wav:
            return False
        self._tts_queue.put(wav)
        self._group_ctx.record_rin_speech()
        return True

    def deliver_briefing(self, *, canonical_id: str, discord_user_id: str,
                         via_dm: bool) -> None:
        """Build the requester's briefing (forced) and deliver it.

        Spoken in the voice channel by default; DM'd when ``via_dm``. Called
        from worker threads and from the !briefing command (via to_thread).
        """
        from runtime.briefing import build_daily_briefing
        briefing = build_daily_briefing(
            mem_store=self.mem_store,
            reminder_store=self._reminder_store,
            user_id=canonical_id,
            force=True,
        )
        if not briefing:
            no_news = "Nothing new to brief you on today, honestly."
            if via_dm:
                self._dm_user(discord_user_id, no_news)
            else:
                self.speak_text(no_news)
            return
        print(f"[BRIEFING] (requested, dm={via_dm}) {briefing}")
        if via_dm:
            self._dm_user(discord_user_id, briefing)
            self.speak_text("Sent it to your DMs.")
        else:
            self.speak_text(briefing)

    def _synthesize_to_wav(self, text: str, tone=None) -> Optional[str]:
        """Synthesize text to a WAV file via the shared Azure TTS helper.

        ``tone`` accepts an EmotionalTone, its name as a string (what
        StreamingSentenceCallback passes), or None for plain synthesis.
        """
        try:
            from audio.azure_tts import synthesize_to_wav_file
            return synthesize_to_wav_file(
                self._speech_config,
                text,
                Path("discord_tts"),
                voice=AZURE_VOICE,
                tone=tone,
                mood_energy=self._mood.energy,
                mood_valence=self._mood.valence,
            )
        except Exception as e:
            print(f"[TTS] _synthesize_to_wav error: {e}")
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
                if not is_reaction_clip(path):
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
                        time.sleep(0.03)
                    if not is_reaction_clip(path):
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


_voice_router_by_guild: Dict[int, "DiscordVoiceRouter"] = {}
_discord_stt: Optional[FasterWhisperSTT] = None
_discord_stt_ready = threading.Event()
_discord_stt_lock = threading.Lock()
_discord_stt_error: Optional[str] = None

# Serializes stateful (begin_turn / append / commit) interactions with the
# shared FasterWhisperSTT. Voice routers run one per guild, and the Whisper
# model itself is not re-entrant, so without this lock two concurrent guild
# turns could interleave frames into each other's transcripts.
_discord_stt_turn_lock = threading.Lock()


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
                hotwords=DISCORD_WHISPER_HOTWORDS,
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


intents = discord.Intents.default()
intents.message_content = True
intents.messages = True
intents.guilds = True
intents.voice_states = True

bot = commands.Bot(command_prefix=DISCORD_COMMAND_PREFIX, intents=intents, help_command=None)
# Text turns run in worker threads; this keeps them one-at-a-time like before.
_text_turn_lock = asyncio.Lock()


@bot.event
async def on_ready():
    global _startup_done, _reminder_task_discord
    print(f"[DISCORD] Logged in as {bot.user}")
    if _startup_done:
        # discord.py fires on_ready again after a failed RESUME; repeating the
        # startup below would add a second screen thread and idle monitor.
        return
    _startup_done = True
    from runtime.agenda import get_reminder_store
    from discord_app.reminders import reminder_delivery_loop
    _reminder_stop_discord.clear()
    _reminder_task_discord = asyncio.create_task(
        reminder_delivery_loop(bot, get_reminder_store(), _reminder_stop_discord),
        name="discord-reminders",
    )
    # Clean up stale TTS wav files from previous sessions (audit REF-3 —
    # shared helper used by both CLI and Discord).
    from runtime.audio_cleanup import cleanup_flat_tts_dir as _cleanup_flat
    _cleanup_flat(Path("discord_tts"), label="discord_tts")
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

    # Run the disk retention sweep once at startup, then schedule a daily
    # background sweep so a long-running bot doesn't accumulate stale
    # screenshots / training conversation snapshots / archived logs.
    try:
        from runtime.retention import start_daily_sweep_thread
        start_daily_sweep_thread()
    except Exception as exc:
        print(f"[RETENTION] startup sweep skipped: {exc}")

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

    # --- Screen awareness background thread (audit REF-3 — shared starter) ---
    global _screen_ctx_discord, _screen_thread_discord
    _FLAGS.game_mode_active = bool(SCREEN_GAME_MODE)
    if SCREEN_AWARENESS_ENABLED and SCREEN_AWARENESS_IN_DISCORD:
        from runtime.screen_thread import start_screen_awareness_thread as _start_screen
        _screen_ctx_discord, _screen_thread_discord = _start_screen(
            ollama_host=OLLAMA_HOST,
            ollama_coordinator=_ollama_coord,
            stop_event=_screen_stop_discord,
            game_mode_fn=lambda: _FLAGS.game_mode_active,
            label="Discord",
        )


mem_store = get_memory_store(backend=MEMORY_BACKEND, root_dir=MEMORY_DB_DIR, sqlite_path=MEMORY_SQLITE_PATH)
tool_executor = build_tool_executor(workspace_root=Path(__file__).resolve().parent)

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

brain_knobs = build_brain_knobs_from_config()
call_local, call_openai, call_local_stream, call_openai_stream, call_local_vision = build_brain_callers(knobs=brain_knobs)
_chat_callers = build_chat_callers(knobs=brain_knobs) if NATIVE_TOOLS_ENABLED else None

# Audit REF-3: now that ``call_local`` is bound, swap the placeholder for
# the real warmup callable. ``main.py`` does the equivalent inline.
from runtime.ollama_warmup import make_ollama_warmup as _make_ollama_warmup  # noqa: E402
_maybe_warm_ollama = _make_ollama_warmup(
    coordinator=_ollama_coord,
    warm_lock=_ollama_warm_lock,
    call_local=call_local,
    stop_event=_screen_stop_discord,
)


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
        call_openai_stream=call_openai_stream,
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
        call_openai_stream=call_openai_stream,
    )
    sink.set_sleeping(True)
    vc.listen(sink)
    if ctx.guild:
        _voice_router_by_guild[int(ctx.guild.id)] = sink
    await ctx.send(f"Sleeping in {channel.name}. Logging is {'on' if _FLAGS.sleep_log_enabled else 'off'}.")


@bot.command(name="leave")
async def leave(ctx: commands.Context):
    if ctx.voice_client:
        if ctx.guild:
            sink = _voice_router_by_guild.pop(int(ctx.guild.id), None)
            if sink is not None:
                try:
                    sink.cleanup()
                except Exception as e:
                    print(f"[DISCORD] router cleanup failed on leave: {e}")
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
        new_reply = await asyncio.to_thread(call_local, user_text, sys_prompt or "", meta_regen)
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


# Voice-enrollment commands (voice_enroll/voice_cancel) live in
# discord_app.commands_voice_enroll. The capture loop itself stays
# inside DiscordVoiceRouter (audit REF-1).
register_voice_enroll_commands(
    bot,
    voice_store=voice_store,
    voice_recognizer=voice_recognizer,
)


# Identity-link commands (link_voice/link_me/link_user/link_name/
# link_user_name/link_user_id/link_confirm/link_user_confirm/
# link_user_confirm_id/merge_memfiles/merge_memfiles_purge/
# relabel_canonical/unlink_me) live in discord_app.commands_link.
register_link_commands(bot, mem_store=mem_store, voice_store=voice_store)


# NOTE: ``repair_memfiles`` and ``repair_memfiles_debug`` admin commands were
# removed — see audit §4. They wrapped JSONL-era helpers that always returned
# zero on the SQLite backend (the only backend now).


# Memory + summary admin commands (split_memfile / inspect_memfile /
# cleanup_memdb / today_summaries_all) live in discord_app.commands_admin.
register_admin_commands(
    bot,
    mem_store=mem_store,
    send_long_message=_send_discord_message,
)


# Mode-toggle commands (sleep_log_on/off, gamemode) live in
# discord_app.commands_modes. They flip the FLAGS singleton in
# discord_app.runtime_flags so the voice router + screen-awareness
# thread see the change.
register_mode_commands(bot)

# Info commands (whoami, help) live in discord_app.commands_info.
register_info_commands(bot, send_long_message=_send_discord_message)

# Phone-to-PC workflows have their own DM-only, immutable-account boundary.
from discord_app.commands_work import register_work_commands
register_work_commands(bot)
from discord_app.commands_jobs import register_job_commands
register_job_commands(bot)

# Mini-games (!trivia, !wyr, !20q) live in discord_app.games — LLM-driven
# party games on the local model.
from discord_app.games import register_game_commands
register_game_commands(bot, call_llm=call_local)


@bot.command(name="briefing")
async def briefing_cmd(ctx: commands.Context, mode: str = "dm"):
    """On-request daily briefing. ``!briefing`` DMs it; ``!briefing say``
    speaks it in the active voice session instead."""
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
    router = _voice_router_by_guild.get(int(ctx.guild.id)) if ctx.guild else None
    say = mode.strip().lower() in ("say", "speak", "voice")

    if say:
        if router is None:
            await ctx.send("No voice session active — use `!join` first, or `!briefing` for a DM.")
            return
        await asyncio.to_thread(
            router.deliver_briefing,
            canonical_id=canonical_id,
            discord_user_id=str(ctx.author.id),
            via_dm=False,
        )
        return

    # DM path works with or without a voice session.
    from runtime.agenda import get_reminder_store
    from runtime.briefing import build_daily_briefing
    briefing = await asyncio.to_thread(
        lambda: build_daily_briefing(
            mem_store=mem_store,
            reminder_store=get_reminder_store(),
            user_id=canonical_id,
            force=True,
        )
    )
    try:
        await ctx.author.send(briefing or "Nothing new to brief you on today, honestly.")
        if ctx.guild:
            await ctx.send("Sent it to your DMs.")
    except Exception:
        await ctx.send("I couldn't DM you — are your DMs open?")


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    if not _allow_discord_context(message):
        if DISCORD_DEBUG:
            print(f"[DISCORD] ignore message: channel/guild not allowed user={message.author.id}")
        return
    await bot.process_commands(message)

    text = addressed_text(message, bot.user, DISCORD_COMMAND_PREFIX)
    if not text:
        return
    canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(message.author.id))
    state = get_state_for_canonical(canonical_id)
    state.user_label = _discord_user_label(message.author)

    state.screen_context = _screen_context_for(canonical_id)

    _ollama_coord.user_turn_start()
    try:
        # process_text_turn blocks on LLM calls; running it on the event loop
        # freezes heartbeats, voice playback and every other command.
        async with _text_turn_lock:
            def process_message_turn():
                from tools.transport_context import private_discord_turn
                # A server turn explicitly clears any private grant. The scope
                # lives only in this worker thread, never shared RuntimeState.
                private_account = message.author.id if message.guild is None else None
                with private_discord_turn(private_account):
                    return process_text_turn(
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
                        chat_callers=_chat_callers,
                        response_mode="text",
                        reminder_surface=f"discord:{message.author.id}",
                    )

            result = await asyncio.to_thread(process_message_turn)
    finally:
        _touch_ollama_activity()
        _ollama_coord.user_turn_end()
    reply_text = (result.reply or "").strip()
    _sent_msgs: list = []
    if reply_text:
        parts = _split_discord_message(reply_text)
        for _part in parts:
            _msg = await message.channel.send(_part, allowed_mentions=discord.AllowedMentions.none())
            _sent_msgs.append(_msg)

    # Training data collection (text path) — background thread
    if not result.allow_persistence:
        get_feedback_manager().forget_user(canonical_id)
    if TRAINING_DATA_ENABLED and result.allow_persistence and reply_text:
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
            sink = _voice_router_by_guild.pop(int(message.guild.id), None)
            if sink is not None:
                try:
                    sink.cleanup()
                except Exception as e:
                    print(f"[DISCORD] router cleanup failed on exit: {e}")
        await message.channel.send("Leaving voice. Use !join when you want me back.")
        return
    if result.should_sleep:
        if message.guild:
            router = _voice_router_by_guild.get(int(message.guild.id))
            if router:
                router.set_sleeping(True)
        await message.channel.send("Sleeping. Say the wakeword to wake me.")
        return


def _shutdown_background_workers() -> None:
    """Signal background daemons to exit cleanly on process shutdown.

    Without this, the screen-awareness loop keeps capturing forever and
    DiscordVoiceRouter spontaneous timers keep firing — see audit BUG-6.
    Models are unloaded last, once nothing is left that could reload them.
    Safe to run twice (explicitly after ``bot.run`` and again from atexit).
    """
    _reminder_stop_discord.set()
    try:
        _screen_stop_discord.set()
        if _screen_thread_discord is not None:
            _screen_thread_discord.join(timeout=3.0)
    except Exception:
        pass
    try:
        for sink in list(_voice_router_by_guild.values()):
            try:
                sink.cleanup()
            except Exception:
                pass
        _voice_router_by_guild.clear()
    except Exception:
        pass
    try:
        from runtime.retention import stop_daily_sweep_thread
        stop_daily_sweep_thread(timeout=1.0)
    except Exception:
        pass
    try:
        get_background_scheduler().flush(timeout=10.0)
    except Exception as e:
        print(f"[BACKGROUND] flush on exit failed: {e}")
    _ollama_coord.unload_all()


atexit.register(_shutdown_background_workers)


def main():
    if not DISCORD_BOT_TOKEN:
        raise RuntimeError("RIN_DISCORD_BOT_TOKEN is not set in .env")
    bot.run(DISCORD_BOT_TOKEN)
    # Run shutdown while the interpreter is still fully alive (the atexit
    # hook is only a fallback).
    _shutdown_background_workers()


if __name__ == "__main__":
    main()
