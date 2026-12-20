# config.py
import os
from pathlib import Path


def _env(*names: str, default: str = "") -> str:
    """
    Read the first non-empty env var from a list of names.
    This lets us support legacy .env keys while normalizing config.
    """
    for name in names:
        val = os.environ.get(name)
        if val is not None and str(val).strip() != "":
            return str(val)
    return default


def _env_list(name: str, default: str = "") -> list[str]:
    raw = _env(name, default=default)
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _resolve_path(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return s
    p = Path(s)
    if p.is_absolute():
        return str(p)
    base = Path(__file__).resolve().parent
    return str((base / p).resolve())


# =========================
# Audio / VAD
# =========================
SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)

VAD_MODE = int(_env("RIN_VAD_MODE", default="1"))

# Optional input gain to help low mic levels (1.0 = no change)
AUDIO_INPUT_GAIN = float(_env("RIN_INPUT_GAIN", default="1.0"))

# Pin a physical mic instead of following Windows' changing default. Accepts
# a device index or a sounddevice name, optionally qualified by its host API.
AUDIO_INPUT_DEVICE = _env("RIN_INPUT_DEVICE", default="").strip()
# An AEC speakerphone needs its playback endpoint as well as its microphone.
AUDIO_OUTPUT_DEVICE = _env("RIN_OUTPUT_DEVICE", default="").strip()

# Streaming microphone DSP; outdoor adds stronger rumble/noise reduction.
MIC_AUDIO_PROFILE = _env("RIN_MIC_AUDIO_PROFILE", default="standard").strip().lower()
if MIC_AUDIO_PROFILE not in {"off", "standard", "outdoor"}:
    raise ValueError("RIN_MIC_AUDIO_PROFILE must be off, standard, or outdoor")

START_SPEECH_FRAMES = int(_env("RIN_VAD_START_FRAMES", default="3"))
START_RMS_THRESHOLD = int(_env("RIN_VAD_START_RMS", default="90"))

# Treat very low energy as silence even if VAD says "speech"
END_RMS_SILENCE = int(_env("RIN_VAD_END_RMS", default="80"))

END_SILENCE_FRAMES = int(_env("RIN_VAD_END_SILENCE_FRAMES", default="20"))  # 20 * 30ms = 600ms pause
MIN_TURN_FRAMES = int(_env("RIN_VAD_MIN_TURN_FRAMES", default="10"))         # 10 * 30ms = 300ms
MAX_TURN_SECONDS = float(_env("RIN_VAD_MAX_TURN_SECONDS", default="60"))
TURN_CONTINUATION_ENABLED = _env("RIN_TURN_CONTINUATION_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
THINKING_PAUSE_SECONDS = max(0.0, float(_env("RIN_THINKING_PAUSE_SECONDS", default="2.0")))

POST_WAKE_IGNORE_MS = int(_env("RIN_POST_WAKE_IGNORE_MS", default="150"))

# Debug / telemetry
RMS_PRINT_HZ = float(_env("RIN_RMS_PRINT_HZ", default="10.0"))

# STT debug (optional)
STT_DEBUG_SAVE_WAV = _env("RIN_STT_DEBUG_SAVE_WAV", default="0").strip().lower() in {"1", "true", "yes"}
STT_DEBUG_DIR = _env("RIN_STT_DEBUG_DIR", default="stt_debug").strip() or "stt_debug"


# =========================
# Wakeword (openWakeWord)
# =========================
# openWakeWord expects 16kHz mono audio. Typical chunk is 80ms (1280 @ 16k).
WAKEWORD_CHUNK_SAMPLES = int(os.environ.get("RIN_WAKEWORD_CHUNK", "1280"))
WAKEWORD_THRESHOLD = float(os.environ.get("RIN_WAKEWORD_THRESHOLD", "0.6"))
WAKEWORD_HOLD_CHUNKS = int(os.environ.get("RIN_WAKEWORD_HOLD_CHUNKS", "2"))  # consecutive hits
WAKEWORD_COOLDOWN_SEC = float(os.environ.get("RIN_WAKEWORD_COOLDOWN_SEC", "1.0"))

WAKEWORD_MODEL_PATH = os.environ.get("RIN_WAKEWORD_MODEL_PATH", "").strip()
if WAKEWORD_MODEL_PATH and not os.path.isfile(WAKEWORD_MODEL_PATH):
    # The configured file is gone (it was set to a Downloads path, which gets tidied). A copy
    # with the same name kept in voice_models/ keeps "Hey Rin" working instead of failing at start.
    _wakeword_copy = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice_models",
                                  os.path.basename(WAKEWORD_MODEL_PATH))
    if os.path.isfile(_wakeword_copy):
        print(f"[WAKEWORD] {WAKEWORD_MODEL_PATH} is missing; using the copy in voice_models.")
        WAKEWORD_MODEL_PATH = _wakeword_copy
WAKEWORD_INFERENCE = os.environ.get("RIN_WAKEWORD_INFERENCE", "tflite").strip().lower()  # "tflite" or "onnx"

# Wakeword stream settle (your fix)
WAKEWORD_FLUSH_CHUNKS = int(os.environ.get("RIN_WAKEWORD_FLUSH_CHUNKS", "5"))  # ignore first N chunks after opening stream

# Dev convenience
START_MODE = _env("RIN_START_MODE", default="wakeword").strip().lower()  # "wakeword" or "enter"


# =========================
# STT mode (privacy)
# =========================
DEFAULT_STT_MODE_RAW = _env("RIN_STT_MODE", default="local").strip().lower()
DEFAULT_STT_MODE = "cloud" if DEFAULT_STT_MODE_RAW in {"cloud", "realtime", "openai"} else "local"
ALLOW_CLOUD_FALLBACK = _env("RIN_ALLOW_CLOUD_FALLBACK", default="0").strip().lower() in {"1", "true", "yes"}


# =========================
# Local STT (faster-whisper)
# =========================
LOCAL_WHISPER_MODEL_SIZE = _env("RIN_LOCAL_WHISPER_MODEL", default="small").strip()
LOCAL_WHISPER_LANGUAGE = _env("RIN_LOCAL_WHISPER_LANG", default="en").strip()
LOCAL_WHISPER_HOTWORDS = _env("RIN_LOCAL_WHISPER_HOTWORDS", default="Rin").strip()
LOCAL_WHISPER_DEVICE = _env("RIN_LOCAL_WHISPER_DEVICE", default="cuda").strip()  # "cuda" or "cpu"
LOCAL_WHISPER_COMPUTE_TYPE = _env("RIN_LOCAL_WHISPER_COMPUTE", default="float16").strip()
LOCAL_WHISPER_BEAM_SIZE = int(_env("RIN_LOCAL_WHISPER_BEAM", default="1"))
LOCAL_WHISPER_TEMPERATURE = float(_env("RIN_LOCAL_WHISPER_TEMP", default="0.0"))

# If local STT returns empty, optionally retry on CPU (int8)
LOCAL_WHISPER_CPU_FALLBACK = _env("RIN_LOCAL_WHISPER_CPU_FALLBACK", default="1").strip().lower() in {"1", "true", "yes"}
LOCAL_WHISPER_CPU_FALLBACK_COMPUTE = _env("RIN_LOCAL_WHISPER_CPU_FALLBACK_COMPUTE", default="int8").strip()
LOCAL_WHISPER_CPU_FALLBACK_MIN_SECONDS = float(_env("RIN_LOCAL_WHISPER_CPU_FALLBACK_MIN_SECONDS", default="1.0"))

# Keep these as explicit constants so behavior is stable unless you change code.
LOCAL_WHISPER_VAD_FILTER = _env("RIN_LOCAL_WHISPER_VAD_FILTER", default="0").strip().lower() in {"1", "true", "yes"}
LOCAL_WHISPER_CONDITION_ON_PREV = _env("RIN_LOCAL_WHISPER_CONDITION_ON_PREV", default="0").strip().lower() in {"1", "true", "yes"}

# Hallucination filter (multi-signal; safe for real short answers)
STT_HALLUCINATION_FILTER = _env("RIN_STT_HALLUCINATION_FILTER", default="1").strip().lower() in {"1", "true", "yes"}
STT_FILTER_ENERGY_THRESHOLD = float(_env("RIN_STT_FILTER_ENERGY_THRESHOLD", default="50.0"))
STT_FILTER_NO_SPEECH_THRESHOLD = float(_env("RIN_STT_FILTER_NO_SPEECH_THRESHOLD", default="0.6"))
STT_FILTER_LOGPROB_THRESHOLD = float(_env("RIN_STT_FILTER_LOGPROB_THRESHOLD", default="-0.8"))
STT_FILTER_MIN_SIGNALS = int(_env("RIN_STT_FILTER_MIN_SIGNALS", default="2"))


# =========================
# Cloud STT (OpenAI Realtime)
# =========================
OPENAI_REALTIME_STT_MODEL = _env("RIN_OPENAI_REALTIME_MODEL", default="gpt-4o-mini-transcribe").strip()
OPENAI_REALTIME_TIMEOUT_S = float(_env("RIN_OPENAI_REALTIME_TIMEOUT_S", default="20.0"))
OPENAI_REALTIME_INPUT_RATE = 24000  # your Realtime session uses 24k PCM16


# =========================
# UX + barge-in
# =========================
BARGE_RMS_THRESHOLD = int(_env("RIN_BARGE_RMS", default="160"))
BARGE_HOLD_SEC = float(_env("RIN_BARGE_HOLD_SEC", default="0.35"))
BARGE_HOLD_FRAMES = max(1, int(round(BARGE_HOLD_SEC / (FRAME_MS / 1000.0))))
# Mic must sit this far above speaker bleed (estimated from the playback
# signal) before it counts as the user talking over her.
BARGE_SPIKE_RATIO = float(_env("RIN_BARGE_SPIKE_RATIO", default="1.75"))
# How long to listen to her own voice before arming, so the first syllable
# of playback is not treated as an interruption.
BARGE_CALIBRATE_SEC = float(_env("RIN_BARGE_CALIBRATE_SEC", default="0.48"))
# After playback goes quiet, ignore the speaker tail for this long.
BARGE_HANGOVER_SEC = float(_env("RIN_BARGE_HANGOVER_SEC", default="0.42"))

# =========================
# Conversation manager (Neuro-style)
# =========================
# She asked something specific and the user went quiet. Long enough to think,
# short enough that a real pause doesn't feel ignored.
CONVERSATION_NUDGE_SILENCE_SEC = float(_env("RIN_CONV_NUDGE_SILENCE_SEC", default="14.0"))
# Kept for older env files. Follow-ups are spaced per attempt now
# (see runtime/conversation_manager.py); this is no longer a one-shot lockout.
CONVERSATION_NUDGE_COOLDOWN_SEC = float(_env("RIN_CONV_NUDGE_COOLDOWN_SEC", default="45.0"))
# Mutual silence after a finished exchange before she picks the thread back up.
# She may do this more than once; later attempts wait longer on their own.
CONVERSATION_CONTINUE_SILENCE_SEC = float(_env("RIN_CONV_CONTINUE_SILENCE_SEC", default="22.0"))
BACKCHANNEL_CONFIDENCE_THRESHOLD = float(_env("RIN_BACKCHANNEL_CONFIDENCE_THRESHOLD", default="0.5"))


# =========================
# TTS (Azure)
# =========================
AZURE_VOICE = _env("RIN_AZURE_VOICE", default="en-US-AvaNeural").strip()


# =========================
# Router knobs (brain selection)
# =========================
ROUTER_LOCAL_MAX_CHARS = int(_env("RIN_ROUTER_LOCAL_MAX_CHARS", default="220"))
ROUTER_FORCE_OPENAI_WORDS = tuple(
    w.strip().lower()
    for w in _env(
        "RIN_ROUTER_FORCE_OPENAI_WORDS",
        default="explain,deep,step-by-step,derive,prove,optimize,design,architecture",
    ).split(",")
    if w.strip()
)


# =========================
# OpenAI chat (Responses API)
# =========================
OPENAI_CHAT_MODEL = _env("RIN_OPENAI_CHAT_MODEL", "RIN_CLOUD_LLM_MODEL", default="gpt-4o-mini").strip()
OPENAI_STORE = _env("RIN_OPENAI_STORE", default="0").strip().lower() in {"1", "true", "yes"}


# =========================
# Ollama (local brain)
# =========================
OLLAMA_HOST = _env("RIN_OLLAMA_HOST", "RIN_OLLAMA_URL", default="http://127.0.0.1:11434").strip()
# Windows resolves "localhost" to IPv6 (::1) first while Ollama only listens on
# IPv4, so every request through "localhost" stalls ~2s before falling back.
from brains.ollama_http import normalize_ollama_host
OLLAMA_HOST = normalize_ollama_host(OLLAMA_HOST)
OLLAMA_AUTO_START = _env("RIN_OLLAMA_AUTO_START", default="1").strip().lower() in {"1", "true", "yes"}
OLLAMA_AUTO_PULL = _env("RIN_OLLAMA_AUTO_PULL", default="0").strip().lower() in {"1", "true", "yes"}
OLLAMA_WARMUP = _env("RIN_OLLAMA_WARMUP", default="1").strip().lower() in {"1", "true", "yes"}
# Run the Ollama warmup during main() startup (before the first wake word)
# instead of on the first wake-up. Helps hide model-load cost behind STT/TTS
# init time, but increases cold-boot wait if the model isn't already in RAM.
OLLAMA_WARMUP_ON_START = _env("RIN_OLLAMA_WARMUP_ON_START", default="1").strip().lower() in {"1", "true", "yes"}
OLLAMA_IDLE_UNLOAD_SECONDS = int(_env("RIN_OLLAMA_IDLE_UNLOAD_SECONDS", default="0"))
# Keep the local model resident in VRAM between turns. "30m" is a reasonable
# session default; use "-1" to keep it resident indefinitely, or "" to fall
# back to Ollama's 5-minute default. Empty is a bad UX for a voice assistant
# because the model gets evicted mid-conversation, so we default to 30m.
OLLAMA_KEEP_ALIVE = _env("RIN_OLLAMA_KEEP_ALIVE", default="30m").strip()
OLLAMA_NUM_CTX = int(_env("RIN_OLLAMA_NUM_CTX", default="0"))  # 0 = use model default
OLLAMA_TEMPERATURE = float(_env("RIN_OLLAMA_TEMPERATURE", default="0.7"))
OLLAMA_REPEAT_PENALTY = float(_env("RIN_OLLAMA_REPEAT_PENALTY", default="1.15"))
# Defaults follow Qwen3's recommended sampling for non-thinking mode.
OLLAMA_TOP_P = float(_env("RIN_OLLAMA_TOP_P", default="0.8"))
OLLAMA_TOP_K = int(_env("RIN_OLLAMA_TOP_K", default="20"))
# Qwen3 models think by default; the reasoning is discarded but still delays
# the first spoken word by seconds, so keep it off for conversation.
OLLAMA_THINK = _env("RIN_OLLAMA_THINK", default="0").strip().lower() in {"1", "true", "yes"}

# IMPORTANT: should match `ollama list`
LOCAL_MODEL_NAME = _env("RIN_LOCAL_LLM", "RIN_LOCAL_LLM_MODEL", default="qwen3:14b").strip()

# =========================
# Chat mode
# =========================
_chat_mode_raw = _env("RIN_CHAT_MODE", "RIN_BRAIN_MODE", default="auto").strip().lower()
DEFAULT_CHAT_MODE_RAW = "auto" if _chat_mode_raw == "hybrid" else _chat_mode_raw
DEFAULT_CHAT_MODE = DEFAULT_CHAT_MODE_RAW if DEFAULT_CHAT_MODE_RAW in {"auto", "local", "cloud"} else "auto"

# =========================
# Brain behavior
# =========================
BRAIN_FALLBACK_TO_CLOUD = _env("RIN_BRAIN_FALLBACK_TO_CLOUD", "RIN_CLOUD_FALLBACK", default="1").strip().lower() in {"1", "true", "yes"}
PRINT_ROUTER_DEBUG = _env("RIN_PRINT_ROUTER_DEBUG", default="1").strip().lower() in {"1", "true", "yes"}
DISCORD_DEBUG = _env("RIN_DISCORD_DEBUG", default="0").strip().lower() in {"1", "true", "yes"}

# Discord sleep-mode transcript logging
DISCORD_SLEEP_LOG = _env("RIN_DISCORD_SLEEP_LOG", default="0").strip().lower() in {"1", "true", "yes"}
DISCORD_SLEEP_LOG_DIR = _env("RIN_DISCORD_SLEEP_LOG_DIR", default="logs/discord_sleep").strip() or "logs/discord_sleep"


# =========================
# Memory (Tier B, multi-user)
# =========================
MEMORY_ENABLED = _env("RIN_MEMORY_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
MEMORY_DB_DIR = _resolve_path(_env("RIN_MEMORY_DB_DIR", default="memory_db").strip() or "memory_db")
# Memory backend selector. Only "sqlite" is wired today — the JSONL backend
# was retired (see ``memory/__init__.py`` REF-6). The setting is kept as a
# harmless toggle so old `.env` files don't break startup; values other
# than "sqlite" log a warning and fall back to SQLite.
MEMORY_BACKEND = _env("RIN_MEMORY_BACKEND", default="sqlite").strip().lower()
# Resolved relative to the project root (like MEMORY_DB_DIR) so the DB
# lands in the same place regardless of the process working directory.
MEMORY_SQLITE_PATH = _resolve_path(_env("RIN_MEMORY_SQLITE_PATH", default="memory_db/rin_memory.db").strip())

# Memory decider model choice:
# - "same_as_reply" (default): decider uses same brain as reply
# - "always_local"
# - "always_cloud"
MEMORY_DECIDER_MODE = _env("RIN_MEMORY_DECIDER_MODE", default="same_as_reply").strip().lower()

# Separate toggles (user/privacy)
MEMORY_READ_ENABLED = _env("RIN_MEMORY_READ_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
MEMORY_WRITE_ENABLED = _env("RIN_MEMORY_WRITE_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}

# Heuristic triggers gate whether to call the LLM decider (saves latency/cost)
MEMORY_TRIGGERS_ENABLED = _env("RIN_MEMORY_TRIGGERS_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}

# How many memories to inject into runtime context
MEMORY_MAX_CONTEXT_ITEMS = int(_env("RIN_MEMORY_MAX_CONTEXT_ITEMS", default="10"))

# Provisional memories (facts Rin inferred rather than was told) are kept out
# of prompts until confirmed. They now auto-confirm after this many days unless
# rejected, instead of silently expiring. 0 keeps them provisional.
MEMORY_PROVISIONAL_PROMOTE_DAYS = float(_env("RIN_MEMORY_PROVISIONAL_PROMOTE_DAYS", default="3"))

# Recent conversation is saved to the memory DB so a restart doesn't wipe it;
# turns newer than SESSION_RESUME_HOURS are restored when a user is next seen.
SESSION_PERSIST = _env("RIN_SESSION_PERSIST", default="1").strip().lower() in {"1", "true", "yes"}
SESSION_RESUME_HOURS = float(_env("RIN_SESSION_RESUME_HOURS", default="12"))
SESSION_HISTORY_PAIRS = max(12, int(_env("RIN_SESSION_HISTORY_PAIRS", default="32")))
CHAT_HISTORY_PAIRS = max(1, min(SESSION_HISTORY_PAIRS, int(_env("RIN_CHAT_HISTORY_PAIRS", default="32"))))

# Whether to store assistant "commitments" (usually risky; default off)
MEMORY_STORE_ASSISTANT_COMMITMENTS = _env("RIN_MEMORY_STORE_ASSISTANT_COMMITMENTS", default="0").strip().lower() in {"1", "true", "yes"}

# Memory listing/search
MEMORY_SEARCH_MAX_RESULTS = int(_env("RIN_MEMORY_SEARCH_MAX_RESULTS", default="5"))

# Fuzzy delete thresholds
MEMORY_DELETE_MIN_SCORE = float(_env("RIN_MEMORY_DELETE_MIN_SCORE", default="0.30"))
MEMORY_DELETE_CONFIRM_THRESHOLD = float(_env("RIN_MEMORY_DELETE_CONFIRM_THRESHOLD", default="0.45"))

# Multi-user routing (set in env): RIN_USER_ID="nathan" etc.
DEFAULT_USER_ID = _env("RIN_USER_ID", default="default").strip() or "default"


# =========================
# Tools (auditable tool router)
# =========================
TOOLS_ENABLED = _env("RIN_TOOLS_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
# Trusted local Python extensions, e.g. my_rin_tools:register_tools. Empty by default.
TOOL_PLUGINS = _env_list("RIN_TOOL_PLUGINS", default="")
# Named, locally configured background programs. Phone commands are admin DM-only.
AUTOMATION_ENABLED = _env("RIN_AUTOMATION_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
# "Rin, apply to this job": search / apply / status tools. On whenever tools are on, in voice
# and Discord alike; they only queue work, and the applier itself asks before anything it
# is not allowed to decide alone. Set RIN_JOB_TOOLS_ENABLED=0 to remove them from chat.
JOB_TOOLS_ENABLED = _env("RIN_JOB_TOOLS_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
# "Rin, how are your videos doing?" / "make a video about ...": status and request tools for her
# video studio. Requesting only queues; filming stays inside the Studio page's daily budget and
# posting still waits for approval there. Set RIN_STUDIO_TOOLS_ENABLED=0 to remove them from chat.
STUDIO_TOOLS_ENABLED = _env("RIN_STUDIO_TOOLS_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
# Larger planning budget only for explicit computer/job tasks with these tools enabled.
AUTOMATION_AGENT_MAX_STEPS = max(1, min(12, int(_env("RIN_AUTOMATION_AGENT_MAX_STEPS", default="8"))))
TOOLS_AUDIT_DIR = _env("RIN_TOOLS_AUDIT_DIR", default="logs").strip() or "logs"
TOOLS_ALLOW_DELETE = _env("RIN_TOOLS_ALLOW_DELETE", default="0").strip().lower() in {"1", "true", "yes"}
# File tools may only write/delete inside this folder (relative to the project root).
TOOLS_WORKSPACE_DIR = _env("RIN_TOOLS_WORKSPACE_DIR", default="rin_workspace").strip() or "rin_workspace"
TOOLS_RATE_LIMIT_PER_MIN = int(_env("RIN_TOOLS_RATE_LIMIT_PER_MIN", default="0"))
TOOLS_MIN_VOICE_SCORE = float(_env("RIN_TOOLS_MIN_VOICE_SCORE", default="0.80"))
TOOLS_CONFIRM_OPEN_URL = _env("RIN_TOOLS_CONFIRM_OPEN_URL", default="1").strip().lower() in {"1", "true", "yes"}
TOOLS_LLM_FALLBACK = _env("RIN_TOOLS_LLM_FALLBACK", default="1").strip().lower() in {"1", "true", "yes"}
# Multi-turn chat with native tool calling (runtime/text_turn/_agent.py).
# Set to 0 to fall back to the legacy single-prompt ACTION:TOOL protocol.
NATIVE_TOOLS_ENABLED = _env("RIN_NATIVE_TOOLS", default="1").strip().lower() in {"1", "true", "yes"}
# Model calls per turn, including the final answer (so up to N-1 tool rounds).
AGENT_MAX_STEPS = int(_env("RIN_AGENT_MAX_STEPS", default="4"))

# Escalation (ask_expert tool): the local model hands hard questions to a
# stronger model. "auto" tries the cloud model and falls back to the local
# model with thinking on; "cloud" or "local" pins one; "off" removes the tool.
EXPERT_BACKEND = _env("RIN_EXPERT_BACKEND", default="auto").strip().lower()
EXPERT_MODEL = _env("RIN_EXPERT_MODEL", default="gpt-5.5").strip()
# Reasoning effort for the cloud expert ("" = model default). Low keeps voice replies quick.
EXPERT_REASONING_EFFORT = _env("RIN_EXPERT_REASONING_EFFORT", default="low").strip().lower()
EXPERT_MAX_PER_HOUR = int(_env("RIN_EXPERT_MAX_PER_HOUR", default="30"))

# Post-turn memory extraction and the rolling session summary run in the
# background, batched across turns, once Rin has been idle for
# BACKGROUND_IDLE_SEC — or sooner when BACKGROUND_BATCH_TURNS turns have piled
# up or the oldest has waited BACKGROUND_MAX_DELAY_SEC (never mid-turn).
BACKGROUND_IDLE_SEC = float(_env("RIN_BACKGROUND_IDLE_SEC", default="6"))
BACKGROUND_BATCH_TURNS = int(_env("RIN_BACKGROUND_BATCH_TURNS", default="3"))
BACKGROUND_MAX_DELAY_SEC = float(_env("RIN_BACKGROUND_MAX_DELAY_SEC", default="90"))
# Voice-ID hysteresis: after a confident match we keep the user "verified"
# for this many seconds even if a follow-up frame dips below threshold.
# Stops tool access (and therefore the spoken reply) from flickering on
# borderline frames (e.g. brief mic dropouts or background noise).
# 120s: turns with TTS routinely take 30-60s end to end, so a 20s window
# expired between consecutive turns and a single weak frame demoted a
# just-verified user (observed in CLI session audit).
VOICE_MATCH_STICKY_SECONDS = float(_env("RIN_VOICE_MATCH_STICKY_SECONDS", default="120.0"))

# =========================
# Memory RAG
# =========================
RAG_ENABLED = _env("RIN_RAG_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
RAG_TOP_K = int(_env("RIN_RAG_TOP_K", default="6"))
RAG_MIN_SCORE = float(_env("RIN_RAG_MIN_SCORE", default="0.25"))
RAG_CHROMA_DIR = _env("RIN_RAG_CHROMA_DIR", default="memory_chroma").strip() or "memory_chroma"
RAG_EMBED_MODEL = _env("RIN_RAG_EMBED_MODEL", default="all-MiniLM-L6-v2").strip()
RAG_DEBUG = _env("RIN_RAG_DEBUG", default="0").strip().lower() in {"1", "true", "yes"}
RAG_RECENCY_WEIGHT = float(_env("RIN_RAG_RECENCY_WEIGHT", default="0.15"))
RAG_RECENCY_DAYS = int(_env("RIN_RAG_RECENCY_DAYS", default="30"))
RAG_ASYNC_UPSERT = _env("RIN_RAG_ASYNC_UPSERT", default="1").strip().lower() in {"1", "true", "yes"}
# When RAG is enabled, render_context_block previously merged the semantic
# hits with up to ``MEMORY_MAX_CONTEXT_ITEMS * 3`` "recently touched" memories.
# That caused unrelated facts (e.g. ``dog_name``) to leak into the prompt for
# every turn whenever they had been referenced recently, since recency alone
# pinned them at the top of the recent list. Default off: when RAG is on we
# trust the semantic ranker and skip the recent backfill. Set to "1" to
# restore the legacy behavior if you find Rin missing context.
RAG_RECENT_FALLBACK = _env("RIN_RAG_RECENT_FALLBACK", default="0").strip().lower() in {"1", "true", "yes"}

# =========================
# Web search provider
# =========================
WEB_SEARCH_PROVIDER = _env("RIN_WEB_SEARCH_PROVIDER", default="duckduckgo").strip().lower()
BING_SEARCH_ENDPOINT = _env(
    "RIN_BING_SEARCH_ENDPOINT",
    default="https://api.bing.microsoft.com/v7.0/search",
).strip()
BING_SEARCH_KEY = _env("RIN_BING_SEARCH_KEY", default="").strip()
BING_SEARCH_MARKET = _env("RIN_BING_SEARCH_MARKET", default="en-US").strip()
SERPER_SEARCH_ENDPOINT = _env(
    "RIN_SERPER_SEARCH_ENDPOINT",
    default="https://google.serper.dev/search",
).strip()
SERPER_SEARCH_KEY = _env("RIN_SERPER_SEARCH_KEY", default="").strip()

# =========================
# Vision / Image generation
# =========================
# "local" uses the Ollama multimodal model, "openai" uses the OpenAI vision API
VISION_BACKEND = _env("RIN_VISION_BACKEND", default="local").strip().lower()
VISION_MODEL = _env("RIN_VISION_MODEL", default="gpt-4o-mini").strip()
# Vision model for local image analysis -- MUST be a multimodal model (e.g. qwen3-vl:8b).
# Does NOT fall back to LOCAL_MODEL_NAME because the text model may not support images.
LOCAL_VISION_MODEL = _env("RIN_LOCAL_VISION_MODEL", default="qwen3-vl:8b").strip()
# Without an explicit context Ollama loads qwen3-vl:8b with 32k tokens (10 GB of
# VRAM vs 6.5 GB at 8k). Screenshots are downscaled to fit: a raw 4K capture is
# ~8k image tokens on its own.
OLLAMA_VISION_NUM_CTX = int(_env("RIN_OLLAMA_VISION_NUM_CTX", default="8192"))
# Release the vision model after idle time so it does not pin VRAM indefinitely.
OLLAMA_VISION_KEEP_ALIVE = _env("RIN_OLLAMA_VISION_KEEP_ALIVE", default="5m").strip()
VISION_MAX_IMAGE_SIDE = int(_env("RIN_VISION_MAX_IMAGE_SIDE", default="1920"))
IMAGE_GEN_MODEL = _env("RIN_IMAGE_GEN_MODEL", default="gpt-image-1").strip()
SCREENSHOT_DIR = _env("RIN_SCREENSHOT_DIR", default="screenshots").strip() or "screenshots"
IMAGE_OUTPUT_DIR = _env("RIN_IMAGE_OUTPUT_DIR", default="generated_images").strip() or "generated_images"


# =========================
# Voice identification
# =========================
VOICE_ID_ENABLED = _env("RIN_VOICE_ID_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
VOICE_DB_DIR = _env("RIN_VOICE_DB_DIR", default="voice_db").strip() or "voice_db"
VOICE_MATCH_THRESHOLD = float(_env("RIN_VOICE_MATCH_THRESHOLD", default="0.80"))
VOICE_MATCH_THRESHOLD_ECAPA = float(_env("RIN_VOICE_MATCH_THRESHOLD_ECAPA", default="0.65"))
VOICE_MATCH_THRESHOLD_MAX = float(_env("RIN_VOICE_MATCH_THRESHOLD_MAX", default="0.85"))
VOICE_MATCH_THRESHOLD_MAX_ECAPA = float(_env("RIN_VOICE_MATCH_THRESHOLD_MAX_ECAPA", default="0.72"))
VOICE_MATCH_THRESHOLD_GUARD = float(_env("RIN_VOICE_MATCH_THRESHOLD_GUARD", default="0.75"))
VOICE_MATCH_THRESHOLD_GUARD_ECAPA = float(_env("RIN_VOICE_MATCH_THRESHOLD_GUARD_ECAPA", default="0.60"))
VOICE_MIN_SECONDS = float(_env("RIN_VOICE_MIN_SECONDS", default="2.0"))
VOICE_ENROLL_MIN_SECONDS = float(_env("RIN_VOICE_ENROLL_MIN_SECONDS", default="2.5"))
# Verification (re-identifying an existing user) only needs a single
# embedding from a single utterance, so it can use a shorter floor than
# enrollment. Default 1.5s lets phrases like "this is me" or "yes it's
# Nathan" succeed instead of trapping the user in a retry loop.
VOICE_VERIFY_MIN_SECONDS = float(_env("RIN_VOICE_VERIFY_MIN_SECONDS", default="1.5"))
# After this many "please speak a little longer" or mismatch retries during
# verify_existing, fall through to a graceful exit instead of locking the
# user out forever. They can re-attempt by saying "hey rin" again.
VOICE_VERIFY_MAX_RETRIES = int(_env("RIN_VOICE_VERIFY_MAX_RETRIES", default="4"))
VOICE_ENROLL_PHRASES = int(_env("RIN_VOICE_ENROLL_PHRASES", default="3"))
VOICE_CALIB_SIGMA = float(_env("RIN_VOICE_CALIB_SIGMA", default="2.0"))
# Unused by the CLI barge-in path. The old 0.85 bar sat above the ECAPA
# scores this mic actually produces (~0.65–0.73), so interruption never
# armed. CLI barge-in now uses the same verified-voice check as tools.
BARGE_IN_MIN_VOICE_SCORE = float(_env("RIN_BARGE_IN_MIN_VOICE_SCORE", default="0.85"))
VOICE_EMB_HISTORY = int(_env("RIN_VOICE_EMB_HISTORY", default="5"))
VOICE_EMB_UPDATE_MIN_SCORE = float(_env("RIN_VOICE_EMB_UPDATE_MIN_SCORE", default="0.85"))
# 3 consecutive unknowns before the "what's your name?" dialog — at 2 a
# single borderline frame plus one noisy turn dragged a known user into
# the enrollment flow mid-conversation.
VOICE_UNKNOWN_CONFIRM_COUNT = int(_env("RIN_VOICE_UNKNOWN_CONFIRM_COUNT", default="3"))
VOICE_EMBED_BACKEND = _env("RIN_VOICE_EMBED_BACKEND", default="ecapa").strip().lower()
VOICE_EMBED_MODEL = _env("RIN_VOICE_EMBED_MODEL", default="speechbrain/spkrec-ecapa-voxceleb").strip()
VOICE_EMBED_DEVICE = _env("RIN_VOICE_EMBED_DEVICE", default="auto").strip().lower()
VOICE_DB_CLEAR_ON_START = _env("RIN_VOICE_DB_CLEAR_ON_START", default="0").strip().lower() in {"1", "true", "yes"}
TOOLS_MIN_VOICE_SCORE_ECAPA = float(_env("RIN_TOOLS_MIN_VOICE_SCORE_ECAPA", default="0.70"))


# =========================
# Log retention / maintenance
# =========================
LOG_RETENTION_DAYS = int(_env("RIN_LOG_RETENTION_DAYS", default="30"))
LOG_MAX_FILES = int(_env("RIN_LOG_MAX_FILES", default="500"))
MEMORY_VACUUM_ON_START = _env("RIN_MEMORY_VACUUM_ON_START", default="0").strip().lower() in {"1", "true", "yes"}
VOICE_VACUUM_ON_START = _env("RIN_VOICE_VACUUM_ON_START", default="0").strip().lower() in {"1", "true", "yes"}
LOG_ARCHIVE_ENABLED = _env("RIN_LOG_ARCHIVE_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
LOG_ARCHIVE_DIR = _env("RIN_LOG_ARCHIVE_DIR", default="log_archive").strip() or "log_archive"
# Auto-delete archived logs older than this many days (0 = keep forever).
# Default ~6 months: long enough to recover deleted history, short enough to
# stop log_archive/ from growing without bound.
LOG_ARCHIVE_RETENTION_DAYS = int(_env("RIN_LOG_ARCHIVE_RETENTION_DAYS", default="180"))
# Screenshots captured by runtime/screen_awareness.py auto-delete after this
# many days. Count cap (SCREENSHOT_DIR_MAX_FILES) is a secondary guard for
# bursty capture sessions.
SCREENSHOT_RETENTION_DAYS = int(_env("RIN_SCREENSHOT_RETENTION_DAYS", default="7"))
SCREENSHOT_DIR_MAX_FILES = int(_env("RIN_SCREENSHOT_DIR_MAX_FILES", default="20"))
# Conversation snapshots in training_data/conversations/ auto-delete after this
# many days. DPO pairs, feedback, style references, and style_chroma/ are
# preserved indefinitely (they're explicitly curated training signal, not
# raw history).
TRAINING_CONVERSATIONS_RETENTION_DAYS = int(_env("RIN_TRAINING_CONVERSATIONS_RETENTION_DAYS", default="30"))
# How often the background retention sweep runs after the initial startup pass.
RETENTION_SWEEP_INTERVAL_HOURS = int(_env("RIN_RETENTION_SWEEP_INTERVAL_HOURS", default="24"))

# TTS (Discord) file retention
DISCORD_TTS_KEEP_FILES = _env("RIN_DISCORD_TTS_KEEP_FILES", default="0").strip().lower() in {"1", "true", "yes"}
EPISODIC_DAILY_ENABLED = _env("RIN_EPISODIC_DAILY_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
EPISODIC_WEEKLY_ENABLED = _env("RIN_EPISODIC_WEEKLY_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
EPISODIC_TTL_DAYS = int(_env("RIN_EPISODIC_TTL_DAYS", default="3650"))
TOOL_COOLDOWN_HEAVY_SECONDS = int(_env("RIN_TOOL_COOLDOWN_HEAVY_SECONDS", default="5"))
AGC_ENABLED = _env("RIN_AGC_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
AGC_TARGET_RMS = int(_env("RIN_AGC_TARGET_RMS", default="120"))
AGC_ADAPT_RATE = float(_env("RIN_AGC_ADAPT_RATE", default="0.15"))
VAD_ADAPTIVE_ENABLED = _env("RIN_VAD_ADAPTIVE_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
VAD_BG_WINDOW = int(_env("RIN_VAD_BG_WINDOW", default="50"))
VAD_BG_MULTIPLIER = float(_env("RIN_VAD_BG_MULTIPLIER", default="1.5"))
# Hard ceiling on the adaptive background RMS estimate. Without this cap the
# adaptive VAD treated TTS speaker bleed-through as legitimate background
# (raising bg_rms to 700+ in one observed session), which in turn pushed
# start_thresh past 1000 — at that point the user has to *shout* to be
# heard. The cap lets the adaptive logic still grow into a noisier room
# but refuses to let one noisy listening window run away. Set to 0 to
# disable the cap.
VAD_BG_RMS_MAX = int(_env("RIN_VAD_BG_RMS_MAX", default="250"))


# =========================
# Discord bot
# =========================
IDENTITY_MAP_PATH = _resolve_path(_env("RIN_IDENTITY_MAP_PATH", default="identity_map.json").strip() or "identity_map.json")
SESSION_SUMMARY_MAX_CHARS = int(_env("RIN_SESSION_SUMMARY_MAX_CHARS", default="2000"))
IDENTITY_PROTECTED_IDS = _env_list("RIN_IDENTITY_PROTECTED_IDS", default="nathan")
# Canonical ID of Rin's owner/creator. Defaults to the first protected
# identity. Drives the creator-awareness line in the prompt (Rin knows who
# her admin is and prioritizes their say) and owner-only daily briefings
# on Discord.
OWNER_CANONICAL_ID = (
    _env("RIN_OWNER_CANONICAL_ID", default="").strip().lower()
    or (str(IDENTITY_PROTECTED_IDS[0]).strip().lower() if IDENTITY_PROTECTED_IDS else "")
)
DISCORD_BOT_TOKEN = _env("RIN_DISCORD_BOT_TOKEN", default="").strip()
DISCORD_COMMAND_PREFIX = _env("RIN_DISCORD_COMMAND_PREFIX", default="!").strip() or "!"
DISCORD_ALLOWED_CHANNELS = _env_list("RIN_DISCORD_ALLOWED_CHANNELS", default="")
DISCORD_ALLOWED_GUILDS = _env_list("RIN_DISCORD_ALLOWED_GUILDS", default="")
DISCORD_ADMIN_USER_IDS = _env_list("RIN_DISCORD_ADMIN_USER_IDS", default="")
DISCORD_USE_VOICE_ID = _env("RIN_DISCORD_USE_VOICE_ID", default="1").strip().lower() in {"1", "true", "yes"}
DISCORD_SINGLE_TURN_MODE = _env("RIN_DISCORD_SINGLE_TURN_MODE", default="0").strip().lower() in {"1", "true", "yes"}
DISCORD_VOICE_SAMPLE_RATE = int(_env("RIN_DISCORD_VOICE_SAMPLE_RATE", default="48000"))
DISCORD_VOICE_MIN_SECONDS = float(_env("RIN_DISCORD_VOICE_MIN_SECONDS", default="0.7"))
DISCORD_VOICE_RMS_THRESHOLD = float(_env("RIN_DISCORD_VOICE_RMS_THRESHOLD", default="80"))
# Discord barge-in during TTS: stop Rin when user speaks above threshold for this long
DISCORD_BARGE_RMS_THRESHOLD = float(_env("RIN_DISCORD_BARGE_RMS", default="100"))
DISCORD_BARGE_HOLD_WRITES = int(_env("RIN_DISCORD_BARGE_HOLD_WRITES", default="6"))  # ~120–200ms depending on packet rate
# Discord EOT: end turn after this many consecutive low-RMS writes (while in_speech)
# Default increased from 10 to 22 (~440ms) to avoid chopping mid-sentence pauses
DISCORD_EOT_SILENCE_WRITES = int(_env("RIN_DISCORD_EOT_SILENCE_WRITES", default="22"))
# Discord STT: optional larger/better Whisper model and beam size for accuracy (slower)
DISCORD_WHISPER_MODEL = _env("RIN_DISCORD_WHISPER_MODEL", default="").strip() or None  # None = use LOCAL_WHISPER_MODEL_SIZE
DISCORD_WHISPER_BEAM_SIZE = int(_env("RIN_DISCORD_WHISPER_BEAM_SIZE", default="5"))
DISCORD_WHISPER_HOTWORDS = _env("RIN_DISCORD_WHISPER_HOTWORDS", default=LOCAL_WHISPER_HOTWORDS).strip()
DISCORD_WHISPER_CONDITION_ON_PREV = _env("RIN_DISCORD_WHISPER_CONDITION_ON_PREV", default="1").strip().lower() in {"1", "true", "yes"}

# Discord initial prompt for Whisper (domain vocabulary helps accuracy)
DISCORD_WHISPER_INITIAL_PROMPT = _env(
    "RIN_DISCORD_WHISPER_INITIAL_PROMPT",
    default="Rin, Discord voice chat with friends. Gaming, casual conversation.",
).strip()

# Discord audio preprocessing
DISCORD_AUDIO_HIGH_PASS = _env("RIN_DISCORD_AUDIO_HIGH_PASS", default="1").strip().lower() in {"1", "true", "yes"}
DISCORD_AUDIO_NOISE_GATE = _env("RIN_DISCORD_AUDIO_NOISE_GATE", default="1").strip().lower() in {"1", "true", "yes"}
DISCORD_AUDIO_NORMALIZE = _env("RIN_DISCORD_AUDIO_NORMALIZE", default="1").strip().lower() in {"1", "true", "yes"}
DISCORD_AUDIO_NOISE_GATE_THRESHOLD = float(_env("RIN_DISCORD_AUDIO_NOISE_GATE_THRESHOLD", default="30.0"))
DISCORD_AUDIO_HIGH_PASS_CUTOFF = float(_env("RIN_DISCORD_AUDIO_HIGH_PASS_CUTOFF", default="80.0"))

# =========================
# Group voice call settings
# =========================
# Number of distinct speakers in the last 60s to trigger group conversation mode
DISCORD_GROUP_MODE_THRESHOLD = int(_env("RIN_DISCORD_GROUP_MODE_THRESHOLD", default="2"))
# Seconds of group silence before Rin may interject on her own
DISCORD_GROUP_SILENCE_BEFORE_INTERJECT = float(_env("RIN_DISCORD_GROUP_SILENCE_BEFORE_INTERJECT", default="4.0"))
# Keywords (comma-separated) that count as addressing Rin directly
DISCORD_ADDRESS_KEYWORDS = [
    k.strip().lower()
    for k in _env("RIN_DISCORD_ADDRESS_KEYWORDS", default="rin,hey rin,yo rin,ok rin,okay rin").split(",")
    if k.strip()
]
# Window (seconds) for counting active speakers
DISCORD_GROUP_SPEAKER_WINDOW = float(_env("RIN_DISCORD_GROUP_SPEAKER_WINDOW", default="60.0"))
# Max utterances from different users in N seconds before Rin stays quiet
DISCORD_GROUP_BUSY_UTTERANCES = int(_env("RIN_DISCORD_GROUP_BUSY_UTTERANCES", default="2"))
DISCORD_GROUP_BUSY_WINDOW = float(_env("RIN_DISCORD_GROUP_BUSY_WINDOW", default="3.0"))

# Speech effects (filler words, self-interruptions)
ENABLE_SPEECH_EFFECTS = _env("RIN_ENABLE_SPEECH_EFFECTS", default="1").strip().lower() in {"1", "true", "yes"}

# =========================
# Presence: speaking up unasked
# =========================
# How readily Rin talks on her own during a lull in a local voice session:
# "quiet" (only when spoken to), "normal", or "chatty". The app sets this from
# Voice & audio; RIN_CLI_SPONTANEOUS=0/1, when present, still forces it off/on.
CHATTINESS = _env("RIN_CHATTINESS", default="normal").strip().lower()
if CHATTINESS not in {"quiet", "normal", "chatty"}:
    raise ValueError("RIN_CHATTINESS must be quiet, normal, or chatty")
# Spoken heads-up for a hot GPU, low battery, full disk or memory, and job
# application news (runtime/sentinel.py). Set to 0 to keep her from volunteering them.
SENTINEL_ENABLED = _env("RIN_SENTINEL_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}

# Hold the opening line until it is at least this long (or the reply ends).
# A 30-character setup ("What do you call a fake noodle?") plus its punchline
# should be one clip, not two Azure trips with a gap between them.
TTS_CHUNK_MODE = _env("RIN_TTS_CHUNK_MODE", default="grouped").strip().lower()
if TTS_CHUNK_MODE not in {"grouped", "sentence", "full"}:
    raise ValueError("RIN_TTS_CHUNK_MODE must be grouped, sentence, or full")
TTS_FIRST_SENTENCE_MIN_CHARS = int(_env("RIN_TTS_FIRST_SENTENCE_MIN_CHARS", default="120"))
# After the first clip, keep merging sentences under this length. 0 disables.
TTS_SENTENCE_MIN_CHARS = int(_env("RIN_TTS_SENTENCE_MIN_CHARS", default="280"))

# Pause left after Azure's padding is trimmed. Natural speech is ~80-150 ms;
# 250 ms plus any leftover synth delay sounded like Rin was hesitating.
TTS_SENTENCE_PAUSE_MS = int(_env("RIN_TTS_SENTENCE_PAUSE_MS", default="250"))

# =========================
# Robot / embodiment scaffold
# =========================
# When ROBOT_ENABLED is false (the default), the `robot/` package is still
# importable but its actuator tools are NOT registered into the tool
# registry and the system prompt does NOT advertise them. Turn this on only
# once the transport + safety monitor are wired to real hardware (or a
# simulator you trust).
ROBOT_ENABLED = _env("RIN_ROBOT_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
# Battery percentage below which the safety monitor refuses arm / move.
ROBOT_MIN_BATTERY_PCT = float(_env("RIN_ROBOT_MIN_BATTERY_PCT", default="20"))
# Hard ceiling on z-axis target (meters). Commands above this are rejected.
ROBOT_MAX_ALTITUDE_M = float(_env("RIN_ROBOT_MAX_ALTITUDE_M", default="30"))

# =========================
# Training / Learning pipeline
# =========================
TRAINING_DATA_ENABLED = _env("RIN_TRAINING_DATA_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
# Note: TRAINING_DATA_DIR is owned by training/data_collector.py (it reads the same
# RIN_TRAINING_DATA_DIR env var); all other training modules import from there.
TRAINING_FEW_SHOT_ENABLED = _env("RIN_TRAINING_FEW_SHOT_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
TRAINING_FEW_SHOT_COUNT = int(_env("RIN_TRAINING_FEW_SHOT_COUNT", default="3"))
TRAINING_PROMPT_AB_ENABLED = _env("RIN_TRAINING_PROMPT_AB_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
# Global kill-switch for user feedback collection (!good / !bad / !regen, reaction
# listeners, DPO pair writes). When 0, FeedbackManager.record_turn and save_dpo_pair
# become no-ops so no feedback is persisted. Default on.
TRAINING_FEEDBACK_ENABLED = _env("RIN_TRAINING_FEEDBACK_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}

# =========================
# Screen Awareness
# =========================
SCREEN_AWARENESS_ENABLED = _env("RIN_SCREEN_AWARENESS_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
SCREEN_CAPTURE_INTERVAL_SEC = float(_env("RIN_SCREEN_CAPTURE_INTERVAL_SEC", default="20.0"))
SCREEN_VISION_MODEL = _env("RIN_SCREEN_VISION_MODEL", default="").strip() or LOCAL_VISION_MODEL
SCREEN_CHANGE_THRESHOLD = int(_env("RIN_SCREEN_CHANGE_THRESHOLD", default="12"))
SCREEN_AWARENESS_IN_DISCORD = _env("RIN_SCREEN_AWARENESS_IN_DISCORD", default="0").strip().lower() in {"1", "true", "yes"}
# Backend for screen awareness vision: "local" (Ollama) or "openai" (fast,
# no GPU impact). Defaults to "openai" so the chat model isn't fighting the
# vision model for VRAM during passive screen polling -- the most common
# cause of mid-conversation latency spikes and "[SCREEN] local vision error:
# timed out" messages. If OPENAI_API_KEY is unset the runtime falls back to
# whatever VISION_BACKEND resolves to. Set RIN_SCREEN_VISION_BACKEND=local
# to force local screen analysis (and accept the GPU contention).
_screen_vision_backend_raw = _env("RIN_SCREEN_VISION_BACKEND", default="").strip().lower()
if _screen_vision_backend_raw:
    SCREEN_VISION_BACKEND = _screen_vision_backend_raw
elif os.environ.get("OPENAI_API_KEY"):
    SCREEN_VISION_BACKEND = "openai"
else:
    SCREEN_VISION_BACKEND = VISION_BACKEND

# Game mode: higher capture frequency + forced cloud vision for gaming sessions
SCREEN_GAME_MODE = _env("RIN_SCREEN_GAME_MODE", default="0").strip().lower() in {"1", "true", "yes"}
SCREEN_GAME_CAPTURE_SEC = float(_env("RIN_SCREEN_GAME_CAPTURE_SEC", default="5.0"))
SCREEN_GAME_VISION_BACKEND = _env("RIN_SCREEN_GAME_VISION_BACKEND", default="openai").strip().lower() or "openai"

# Hard floor on game-mode capture interval (audit §5). Game mode captures
# screenshots and sends them to the cloud vision API every
# ``SCREEN_GAME_CAPTURE_SEC`` seconds; if accidentally left running for hours
# this can rack up a large bill. The floor is enforced at the call site so
# misconfigurations (e.g. RIN_SCREEN_GAME_CAPTURE_SEC=0) can't degenerate
# into a tight loop. Override with RIN_SCREEN_GAME_CAPTURE_MIN_SEC.
SCREEN_GAME_CAPTURE_MIN_SEC = float(_env("RIN_SCREEN_GAME_CAPTURE_MIN_SEC", default="2.0"))

# Cloud vision model name (used when backend is "openai", e.g. during game mode)
SCREEN_VISION_MODEL_CLOUD = _env("RIN_SCREEN_VISION_MODEL_CLOUD", default="").strip() or VISION_MODEL
