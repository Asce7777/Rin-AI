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

START_SPEECH_FRAMES = int(_env("RIN_VAD_START_FRAMES", default="3"))
START_RMS_THRESHOLD = int(_env("RIN_VAD_START_RMS", default="90"))

# Treat very low energy as silence even if VAD says "speech"
END_RMS_SILENCE = int(_env("RIN_VAD_END_RMS", default="80"))

END_SILENCE_FRAMES = int(_env("RIN_VAD_END_SILENCE_FRAMES", default="27"))  # 27 * 30ms ≈ 810ms (hard max)
MIN_TURN_FRAMES = int(_env("RIN_VAD_MIN_TURN_FRAMES", default="10"))         # 10 * 30ms = 300ms
MAX_TURN_SECONDS = float(_env("RIN_VAD_MAX_TURN_SECONDS", default="15"))

# EOT (end-of-turn) probability style: end when eot_score > threshold for N consecutive frames
EOT_SCORE_THRESHOLD = float(_env("RIN_EOT_SCORE_THRESHOLD", default="0.75"))
EOT_CONSECUTIVE_FRAMES = int(_env("RIN_EOT_CONSECUTIVE_FRAMES", default="3"))
EOT_MIN_SILENCE_FRAMES = int(_env("RIN_EOT_MIN_SILENCE_FRAMES", default="5"))  # min silence before eot_score counts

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

# =========================
# Conversation manager (Neuro-style)
# =========================
CONVERSATION_NUDGE_SILENCE_SEC = float(_env("RIN_CONV_NUDGE_SILENCE_SEC", default="3.0"))
CONVERSATION_CONTINUE_SILENCE_SEC = float(_env("RIN_CONV_CONTINUE_SILENCE_SEC", default="10.0"))
CONVERSATION_NUDGE_COOLDOWN_SEC = float(_env("RIN_CONV_NUDGE_COOLDOWN_SEC", default="45.0"))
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
OLLAMA_HOST = _env("RIN_OLLAMA_HOST", "RIN_OLLAMA_URL", default="http://localhost:11434").strip()
OLLAMA_AUTO_START = _env("RIN_OLLAMA_AUTO_START", default="1").strip().lower() in {"1", "true", "yes"}
OLLAMA_AUTO_PULL = _env("RIN_OLLAMA_AUTO_PULL", default="0").strip().lower() in {"1", "true", "yes"}
OLLAMA_WARMUP = _env("RIN_OLLAMA_WARMUP", default="0").strip().lower() in {"1", "true", "yes"}
OLLAMA_IDLE_UNLOAD_SECONDS = int(_env("RIN_OLLAMA_IDLE_UNLOAD_SECONDS", default="0"))
OLLAMA_KEEP_ALIVE = _env("RIN_OLLAMA_KEEP_ALIVE", default="").strip()
OLLAMA_NUM_CTX = int(_env("RIN_OLLAMA_NUM_CTX", default="0"))  # 0 = use model default
OLLAMA_TEMPERATURE = float(_env("RIN_OLLAMA_TEMPERATURE", default="0.85"))
OLLAMA_REPEAT_PENALTY = float(_env("RIN_OLLAMA_REPEAT_PENALTY", default="1.15"))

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
MEMORY_BACKEND = _env("RIN_MEMORY_BACKEND", default="sqlite").strip().lower()  # "sqlite" or "jsonl"
MEMORY_SQLITE_PATH = _env("RIN_MEMORY_SQLITE_PATH", default="memory_db/rin_memory.db").strip()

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
TOOLS_AUDIT_DIR = _env("RIN_TOOLS_AUDIT_DIR", default="logs").strip() or "logs"
TOOLS_ALLOW_DELETE = _env("RIN_TOOLS_ALLOW_DELETE", default="0").strip().lower() in {"1", "true", "yes"}
TOOLS_RATE_LIMIT_PER_MIN = int(_env("RIN_TOOLS_RATE_LIMIT_PER_MIN", default="0"))
TOOLS_MIN_VOICE_SCORE = float(_env("RIN_TOOLS_MIN_VOICE_SCORE", default="0.80"))
TOOLS_CONFIRM_OPEN_URL = _env("RIN_TOOLS_CONFIRM_OPEN_URL", default="1").strip().lower() in {"1", "true", "yes"}
TOOLS_LLM_FALLBACK = _env("RIN_TOOLS_LLM_FALLBACK", default="1").strip().lower() in {"1", "true", "yes"}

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
VOICE_ENROLL_PHRASES = int(_env("RIN_VOICE_ENROLL_PHRASES", default="3"))
VOICE_CALIB_SIGMA = float(_env("RIN_VOICE_CALIB_SIGMA", default="2.0"))
BARGE_IN_MIN_VOICE_SCORE = float(_env("RIN_BARGE_IN_MIN_VOICE_SCORE", default="0.85"))
VOICE_EMB_HISTORY = int(_env("RIN_VOICE_EMB_HISTORY", default="5"))
VOICE_EMB_UPDATE_MIN_SCORE = float(_env("RIN_VOICE_EMB_UPDATE_MIN_SCORE", default="0.85"))
VOICE_UNKNOWN_CONFIRM_COUNT = int(_env("RIN_VOICE_UNKNOWN_CONFIRM_COUNT", default="2"))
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


# =========================
# Discord bot
# =========================
IDENTITY_MAP_PATH = _resolve_path(_env("RIN_IDENTITY_MAP_PATH", default="identity_map.json").strip() or "identity_map.json")
SESSION_SUMMARY_MAX_CHARS = int(_env("RIN_SESSION_SUMMARY_MAX_CHARS", default="2000"))
IDENTITY_PROTECTED_IDS = _env_list("RIN_IDENTITY_PROTECTED_IDS", default="nathan")
DISCORD_BOT_TOKEN = _env("RIN_DISCORD_BOT_TOKEN", default="").strip()
DISCORD_COMMAND_PREFIX = _env("RIN_DISCORD_COMMAND_PREFIX", default="!").strip() or "!"
DISCORD_ALLOWED_CHANNELS = _env_list("RIN_DISCORD_ALLOWED_CHANNELS", default="")
DISCORD_ALLOWED_GUILDS = _env_list("RIN_DISCORD_ALLOWED_GUILDS", default="")
DISCORD_ADMIN_USER_IDS = _env_list("RIN_DISCORD_ADMIN_USER_IDS", default="")
DISCORD_USE_VOICE_ID = _env("RIN_DISCORD_USE_VOICE_ID", default="1").strip().lower() in {"1", "true", "yes"}
DISCORD_SINGLE_TURN_MODE = _env("RIN_DISCORD_SINGLE_TURN_MODE", default="0").strip().lower() in {"1", "true", "yes"}
DISCORD_VOICE_SAMPLE_RATE = int(_env("RIN_DISCORD_VOICE_SAMPLE_RATE", default="48000"))
DISCORD_VOICE_FRAME_MS = int(_env("RIN_DISCORD_VOICE_FRAME_MS", default="20"))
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
# Training / Learning pipeline
# =========================
TRAINING_DATA_ENABLED = _env("RIN_TRAINING_DATA_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
TRAINING_DATA_DIR = _env("RIN_TRAINING_DATA_DIR", default="training_data").strip() or "training_data"
TRAINING_FEEDBACK_ENABLED = _env("RIN_TRAINING_FEEDBACK_ENABLED", default="1").strip().lower() in {"1", "true", "yes"}
TRAINING_FEW_SHOT_ENABLED = _env("RIN_TRAINING_FEW_SHOT_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
TRAINING_FEW_SHOT_COUNT = int(_env("RIN_TRAINING_FEW_SHOT_COUNT", default="3"))
TRAINING_PROMPT_AB_ENABLED = _env("RIN_TRAINING_PROMPT_AB_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}

# =========================
# Screen Awareness
# =========================
SCREEN_AWARENESS_ENABLED = _env("RIN_SCREEN_AWARENESS_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
SCREEN_CAPTURE_INTERVAL_SEC = float(_env("RIN_SCREEN_CAPTURE_INTERVAL_SEC", default="20.0"))
SCREEN_VISION_MODEL = _env("RIN_SCREEN_VISION_MODEL", default="").strip() or LOCAL_VISION_MODEL
SCREEN_CHANGE_THRESHOLD = int(_env("RIN_SCREEN_CHANGE_THRESHOLD", default="12"))
SCREEN_AWARENESS_IN_DISCORD = _env("RIN_SCREEN_AWARENESS_IN_DISCORD", default="0").strip().lower() in {"1", "true", "yes"}
# Backend for screen awareness vision: "local" (Ollama) or "openai" (fast, no GPU impact)
SCREEN_VISION_BACKEND = _env("RIN_SCREEN_VISION_BACKEND", default="").strip().lower() or VISION_BACKEND

# Game mode: higher capture frequency + forced cloud vision for gaming sessions
SCREEN_GAME_MODE = _env("RIN_SCREEN_GAME_MODE", default="0").strip().lower() in {"1", "true", "yes"}
SCREEN_GAME_CAPTURE_SEC = float(_env("RIN_SCREEN_GAME_CAPTURE_SEC", default="5.0"))
SCREEN_GAME_VISION_BACKEND = _env("RIN_SCREEN_GAME_VISION_BACKEND", default="openai").strip().lower() or "openai"

# Cloud vision model name (used when backend is "openai", e.g. during game mode)
SCREEN_VISION_MODEL_CLOUD = _env("RIN_SCREEN_VISION_MODEL_CLOUD", default="").strip() or VISION_MODEL

# =========================
# RVC (Retrieval-based Voice Conversion)
# =========================
RVC_ENABLED = _env("RIN_RVC_ENABLED", default="0").strip().lower() in {"1", "true", "yes"}
RVC_MODEL_PATH = _env("RIN_RVC_MODEL_PATH", default="").strip()
RVC_INDEX_PATH = _env("RIN_RVC_INDEX_PATH", default="").strip()
RVC_F0_METHOD = _env("RIN_RVC_F0_METHOD", default="rmvpe").strip()
RVC_DEVICE = _env("RIN_RVC_DEVICE", default="cpu").strip()
RVC_F0_UP_KEY = int(_env("RIN_RVC_F0_UP_KEY", default="0"))
RVC_FILTER_RADIUS = int(_env("RIN_RVC_FILTER_RADIUS", default="3"))
RVC_RESAMPLE_SR = int(_env("RIN_RVC_RESAMPLE_SR", default="0"))
RVC_RMS_MIX_RATE = float(_env("RIN_RVC_RMS_MIX_RATE", default="0.25"))
RVC_PROTECT = float(_env("RIN_RVC_PROTECT", default="0.33"))
