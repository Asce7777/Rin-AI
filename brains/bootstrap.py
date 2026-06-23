"""Shared `BrainKnobs` construction from `config.py`.

Every entry point (CLI, Discord, and eventually the drone runtime) needs
the same `BrainKnobs` instance — the same Ollama host / model / keep-alive
/ temperature, the same OpenAI model, etc. This module is the single
builder they all use.
"""
from __future__ import annotations

from brains.orchestrator import BrainKnobs
from config import (
    BRAIN_FALLBACK_TO_CLOUD,
    LOCAL_MODEL_NAME,
    LOCAL_VISION_MODEL,
    OLLAMA_AUTO_PULL,
    OLLAMA_AUTO_START,
    OLLAMA_HOST,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    OLLAMA_REPEAT_PENALTY,
    OLLAMA_TEMPERATURE,
    OPENAI_CHAT_MODEL,
    OPENAI_STORE,
    PRINT_ROUTER_DEBUG,
    ROUTER_FORCE_OPENAI_WORDS,
    ROUTER_LOCAL_MAX_CHARS,
)


def build_brain_knobs_from_config() -> BrainKnobs:
    """Assemble a `BrainKnobs` from the current process's config values."""
    return BrainKnobs(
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
