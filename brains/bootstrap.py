"""Shared `BrainKnobs` construction from `config.py`.

Every entry point (CLI, Discord, and eventually the drone runtime) needs
the same `BrainKnobs` instance — the same Ollama host / model / keep-alive
/ temperature, the same OpenAI model, etc. This module is the single
builder they all use.
"""
from __future__ import annotations

from brains.local_brain import OllamaConfig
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
    OLLAMA_THINK,
    OLLAMA_TOP_K,
    OLLAMA_TOP_P,
    OLLAMA_VISION_KEEP_ALIVE,
    OLLAMA_VISION_NUM_CTX,
    OPENAI_CHAT_MODEL,
    OPENAI_STORE,
    PRINT_ROUTER_DEBUG,
    ROUTER_FORCE_OPENAI_WORDS,
    ROUTER_LOCAL_MAX_CHARS,
    VISION_MAX_IMAGE_SIDE,
)


def vision_ollama_config(*, host: str = "", model: str = "") -> OllamaConfig:
    """The one Ollama config every vision call uses (screen awareness, screenshot tools).

    Call sites asking for different contexts made Ollama reload the model, and
    leaving the context unset loaded it at 32k tokens.
    """
    resolved_model = model or LOCAL_VISION_MODEL
    shares_chat_model = resolved_model == LOCAL_MODEL_NAME
    return OllamaConfig(
        host=host or OLLAMA_HOST,
        model=resolved_model,
        auto_start=OLLAMA_AUTO_START,
        keep_alive=(OLLAMA_KEEP_ALIVE if shares_chat_model else OLLAMA_VISION_KEEP_ALIVE) or None,
        num_ctx=OLLAMA_NUM_CTX if shares_chat_model else OLLAMA_VISION_NUM_CTX,
        max_image_side=VISION_MAX_IMAGE_SIDE,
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
        ollama_top_p=OLLAMA_TOP_P,
        ollama_top_k=OLLAMA_TOP_K,
        ollama_think=OLLAMA_THINK,
        openai_chat_model=OPENAI_CHAT_MODEL,
        openai_store=OPENAI_STORE,
        local_vision_model=LOCAL_VISION_MODEL,
        fallback_to_cloud=BRAIN_FALLBACK_TO_CLOUD,
        print_router_debug=PRINT_ROUTER_DEBUG,
    )
