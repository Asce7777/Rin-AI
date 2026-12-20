# brains/orchestrator.py
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Sequence, Dict, Any, Optional, Tuple
import time

from contracts import Transcript, IntentResult, ResponseDraft, RuntimeState
from brains.chat import ChatCallers, ChatResult
from brains.expert import EXPERT_SYSTEM_PROMPT, ExpertCaller
from brains.prompts import rin_system_prompt
from brains.router import decide_route
from brains.local_brain import OllamaConfig, ensure_server_running, ensure_model_pulled, chat as ollama_chat, chat_stream as ollama_chat_stream, chat_messages as ollama_chat_messages, vision_chat as ollama_vision_chat
from brains.ollama_http import OllamaRequestCancelled
from brains.openai_brain import OpenAIChatConfig, is_ready as openai_ready, is_configured as openai_configured, unavailable_reason as openai_unavailable_reason, ask as openai_ask, chat as openai_chat, chat_stream as openai_chat_stream, chat_messages as openai_chat_messages


@dataclass(frozen=True)
class BrainKnobs:
    # Router knobs (injected)
    force_openai_words: Sequence[str]
    local_max_chars: int

    # Local (Ollama)
    ollama_host: str
    local_model_name: str
    ollama_auto_start: bool
    ollama_auto_pull: bool
    ollama_keep_alive: Optional[str]

    # OpenAI
    openai_chat_model: str
    openai_store: bool

    # Vision (local multimodal)
    local_vision_model: str = ""

    # Context limit
    ollama_num_ctx: int = 0

    # Sampling
    ollama_temperature: float = 0.0
    ollama_repeat_penalty: float = 0.0
    ollama_top_p: float = 0.0
    ollama_top_k: int = 0
    ollama_think: bool = False

    # Behavior
    fallback_to_cloud: bool = True
    print_router_debug: bool = False

def _ollama_chat_config(knobs: BrainKnobs) -> OllamaConfig:
    return OllamaConfig(
        host=knobs.ollama_host,
        model=knobs.local_model_name,
        auto_start=knobs.ollama_auto_start,
        auto_pull=knobs.ollama_auto_pull,
        keep_alive=knobs.ollama_keep_alive,
        num_ctx=knobs.ollama_num_ctx,
        temperature=knobs.ollama_temperature,
        repeat_penalty=knobs.ollama_repeat_penalty,
        top_p=knobs.ollama_top_p,
        top_k=knobs.ollama_top_k,
        think=knobs.ollama_think,
    )


def _openai_chat_config(knobs: BrainKnobs) -> OpenAIChatConfig:
    return OpenAIChatConfig(model=knobs.openai_chat_model, store=knobs.openai_store)


def build_expert_caller(*, knobs: BrainKnobs) -> Optional[ExpertCaller]:
    """The ``ask_expert`` backend from config, or None when escalation is off."""
    from config import EXPERT_BACKEND, EXPERT_MAX_PER_HOUR, EXPERT_MODEL, EXPERT_REASONING_EFFORT

    if EXPERT_BACKEND == "off":
        return None
    # Qwen's recommended sampling for thinking mode.
    local_cfg = replace(_ollama_chat_config(knobs), think=True, temperature=0.6, top_p=0.95)

    def local_ask(prompt: str) -> str:
        ensure_server_running(local_cfg)
        result = ollama_chat_messages(
            local_cfg,
            [{"role": "system", "content": EXPERT_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
            timeout_s=180.0,
        )
        return result.content

    cloud_ask = None
    if EXPERT_MODEL and openai_configured():
        def cloud_ask(prompt: str) -> str:
            return openai_ask(
                EXPERT_MODEL, EXPERT_SYSTEM_PROMPT, prompt,
                reasoning_effort=EXPERT_REASONING_EFFORT, timeout_s=60.0,
            )

    return ExpertCaller(
        backend=EXPERT_BACKEND,
        cloud_ask=cloud_ask,
        cloud_label=EXPERT_MODEL,
        local_ask=local_ask,
        local_label=f"{knobs.local_model_name} (thinking)",
        max_per_hour=EXPERT_MAX_PER_HOUR,
    )


def build_chat_callers(*, knobs: BrainKnobs) -> ChatCallers:
    """Multi-turn, tool-capable chat callers (see ``brains.chat``)."""
    ollama_cfg = _ollama_chat_config(knobs)
    openai_cfg = _openai_chat_config(knobs)

    def local(messages, *, tools=None, on_sentence=None, first_sentence_min_chars=0, meta=None) -> ChatResult:
        t0 = time.perf_counter()
        ensure_server_running(ollama_cfg)
        ensure_model_pulled(ollama_cfg)
        out = ollama_chat_messages(
            ollama_cfg, messages, tools=tools,
            on_sentence=on_sentence, first_sentence_min_chars=first_sentence_min_chars,
        )
        if meta is not None:
            meta["local_s"] = meta.get("local_s", 0.0) + (time.perf_counter() - t0)
        return out

    def openai(messages, *, tools=None, on_sentence=None, first_sentence_min_chars=0, meta=None) -> ChatResult:
        t0 = time.perf_counter()
        if not openai_ready():
            raise RuntimeError(openai_unavailable_reason() or "OpenAI is unavailable.")
        out = openai_chat_messages(
            openai_cfg, messages, tools=tools,
            on_sentence=on_sentence, first_sentence_min_chars=first_sentence_min_chars,
        )
        if meta is not None:
            meta["openai_s"] = meta.get("openai_s", 0.0) + (time.perf_counter() - t0)
        return out

    return ChatCallers(local=local, openai=openai, expert=build_expert_caller(knobs=knobs))


def build_brain_callers(*, knobs: BrainKnobs):
    """
    Returns call_local(user_text, system_prompt, meta) and call_openai(...)
    so you can reuse the exact same brain plumbing for other tasks (e.g., memory decider).
    """
    ollama_cfg = _ollama_chat_config(knobs)
    openai_cfg = _openai_chat_config(knobs)

    def call_local(user_text: str, system_prompt: str, meta: Dict[str, Any]) -> str:
        t0 = time.perf_counter()
        cancel_event = meta.get("cancel_event")

        def check_cancelled() -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise OllamaRequestCancelled("Ollama request cancelled.")

        check_cancelled()
        ensure_server_running(ollama_cfg)
        check_cancelled()
        ensure_model_pulled(ollama_cfg)
        check_cancelled()
        request_kwargs = {"cancel_event": cancel_event} if cancel_event is not None else {}
        out = ollama_chat(ollama_cfg, user_text, system_prompt, **request_kwargs)
        meta["local_s"] = time.perf_counter() - t0
        return out

    def call_local_stream(
        user_text: str,
        system_prompt: str,
        meta: Dict[str, Any],
        *,
        on_sentence: Optional[Callable[[str], None]] = None,
        first_sentence_min_chars: int = 0,
    ) -> str:
        """Stream from Ollama, calling *on_sentence* for each completed sentence."""
        t0 = time.perf_counter()
        ensure_server_running(ollama_cfg)
        ensure_model_pulled(ollama_cfg)
        out = ollama_chat_stream(
            ollama_cfg,
            user_text,
            system_prompt,
            on_sentence=on_sentence,
            first_sentence_min_chars=first_sentence_min_chars,
        )
        meta["local_s"] = time.perf_counter() - t0
        return out

    def call_openai(user_text: str, system_prompt: str, meta: Dict[str, Any]) -> str:
        t0 = time.perf_counter()
        if not openai_ready():
            raise RuntimeError(openai_unavailable_reason() or "OpenAI is unavailable.")
        out = openai_chat(openai_cfg, user_text, system_prompt)
        meta["openai_s"] = time.perf_counter() - t0
        return out

    def call_openai_stream(
        user_text: str,
        system_prompt: str,
        meta: Dict[str, Any],
        *,
        on_sentence: Optional[Callable[[str], None]] = None,
        first_sentence_min_chars: int = 0,
    ) -> str:
        """Stream from OpenAI, calling *on_sentence* for each completed sentence."""
        t0 = time.perf_counter()
        if not openai_ready():
            raise RuntimeError(openai_unavailable_reason() or "OpenAI is unavailable.")
        out = openai_chat_stream(
            openai_cfg,
            user_text,
            system_prompt,
            on_sentence=on_sentence,
            first_sentence_min_chars=first_sentence_min_chars,
        )
        meta["openai_s"] = time.perf_counter() - t0
        return out

    vision_model = knobs.local_vision_model
    if not vision_model:
        print("[BRAIN] WARNING: local_vision_model not set — falling back to local_model_name "
              f"({knobs.local_model_name}). This will fail if the model doesn't support images.")
        vision_model = knobs.local_model_name
    from brains.bootstrap import vision_ollama_config
    vision_cfg = vision_ollama_config(host=knobs.ollama_host, model=vision_model)

    def call_local_vision(image_path: str, prompt: str, meta: Dict[str, Any]) -> str:
        """Analyze an image using the local Ollama multimodal model."""
        t0 = time.perf_counter()
        ensure_server_running(vision_cfg)
        out = ollama_vision_chat(vision_cfg, image_path, prompt)
        meta["vision_s"] = time.perf_counter() - t0
        return out

    return call_local, call_openai, call_local_stream, call_openai_stream, call_local_vision

def style_extras(user_text: str) -> Tuple[str, str]:
    """Few-shot style examples and the A/B prompt variant (both off by default)."""
    few_shot = ""
    variant = ""
    try:
        from config import TRAINING_FEW_SHOT_ENABLED, TRAINING_FEW_SHOT_COUNT, TRAINING_PROMPT_AB_ENABLED
        if TRAINING_FEW_SHOT_ENABLED:
            from training.style_db import get_style_db
            few_shot = get_style_db().get_few_shot_examples(user_text, n=TRAINING_FEW_SHOT_COUNT)
        if TRAINING_PROMPT_AB_ENABLED:
            from training.prompt_ab import get_current_variant
            variant = get_current_variant()
    except ImportError:
        pass  # training deps not installed — expected in production
    except Exception as e:
        print(f"[TRAINING] few-shot/AB injection error: {e}")
    return few_shot, variant


def run_brain(
    transcript: Transcript,
    intent: IntentResult,
    *,
    knobs: BrainKnobs,
    state: RuntimeState,
    runtime_context: str = "",
    callers=None,
    on_sentence: Optional[Callable[[str], None]] = None,
) -> ResponseDraft:
    """Brain entry point.

    When *on_sentence* is provided, the LLM response is streamed and each
    completed sentence is passed to the callback as it arrives.  This enables
    overlapped TTS synthesis so the user hears the first sentence while the
    LLM is still generating the rest.
    """
    _few_shot, _variant = style_extras(transcript.normalized_text)

    sys_prompt = rin_system_prompt(
        runtime_context=runtime_context,
        few_shot_examples=_few_shot,
        prompt_variant=_variant,
        response_mode=state.response_mode,
    )

    decision = decide_route(
        transcript,
        intent,
        force_openai_words=knobs.force_openai_words,
        local_max_chars=knobs.local_max_chars,
        state=state,
    )

    if knobs.print_router_debug:
        print(f"[ROUTER] trace={decision.trace_id} route={decision.route} why={decision.why} meta={decision.meta}")

    meta: Dict[str, Any] = {
        "decision": {"route": decision.route, "why": decision.why, "meta": decision.meta}
    }
    errors: Dict[str, str] = {}

    if callers is None:
        call_local, call_openai, call_local_strm, call_openai_strm, _call_local_vision = build_brain_callers(knobs=knobs)
    else:
        call_local = callers[0]
        call_openai = callers[1]
        call_local_strm = callers[2] if len(callers) > 2 else None
        call_openai_strm = callers[3] if len(callers) > 3 else None

    # Read the first-sentence-gating threshold from config so every caller
    # gets the same behavior. Callers can still pass on_sentence without any
    # extra wiring; 0 disables the gate (default).
    try:
        from config import TTS_FIRST_SENTENCE_MIN_CHARS as _FIRST_MIN_CHARS
    except Exception:
        _FIRST_MIN_CHARS = 0

    def call_local_reply() -> str:
        if on_sentence and call_local_strm:
            return call_local_strm(
                transcript.normalized_text, sys_prompt, meta,
                on_sentence=on_sentence,
                first_sentence_min_chars=_FIRST_MIN_CHARS,
            )
        return call_local(transcript.normalized_text, sys_prompt, meta)

    def call_openai_reply() -> str:
        if on_sentence and call_openai_strm:
            return call_openai_strm(
                transcript.normalized_text, sys_prompt, meta,
                on_sentence=on_sentence,
                first_sentence_min_chars=_FIRST_MIN_CHARS,
            )
        return call_openai(transcript.normalized_text, sys_prompt, meta)

    # --- Route: OPENAI first ---
    if decision.route == "OPENAI":
        try:
            txt = call_openai_reply()
            return ResponseDraft(
                trace_id=transcript.trace_id,
                text=txt or "I didn’t catch that — can you repeat?",
                source="openai",
                uncertainty=0.0,
                meta=meta,
            )
        except Exception as e:
            errors["openai"] = str(e)
            meta["fallback"] = "OPENAI->LOCAL"
            # fall back to local
            try:
                txt = call_local_reply()
                meta["errors"] = errors
                return ResponseDraft(
                    trace_id=transcript.trace_id,
                    text=txt or "I didn’t catch that — can you repeat?",
                    source="local",
                    uncertainty=0.2,
                    meta=meta,
                )
            except Exception as e2:
                errors["local"] = str(e2)
                meta["errors"] = errors
                return ResponseDraft(
                    trace_id=transcript.trace_id,
                    text="My brains are having trouble right now. Try again in a moment.",
                    source="mixed",
                    uncertainty=1.0,
                    meta=meta,
                )

    # --- Default: LOCAL first ---
    try:
        txt = call_local_reply()
        return ResponseDraft(
            trace_id=transcript.trace_id,
            text=txt or "I didn’t catch that — can you repeat?",
            source="local",
            uncertainty=0.0,
            meta=meta,
        )
    except Exception as e:
        errors["local"] = str(e)

        if knobs.fallback_to_cloud:
            meta["fallback"] = "LOCAL->OPENAI"
            try:
                txt = call_openai_reply()
                meta["errors"] = errors
                return ResponseDraft(
                    trace_id=transcript.trace_id,
                    text=txt or "I didn’t catch that — can you repeat?",
                    source="openai",
                    uncertainty=0.2,
                    meta=meta,
                )
            except Exception as e2:
                errors["openai"] = str(e2)

    meta["errors"] = errors
    return ResponseDraft(
        trace_id=transcript.trace_id,
        text="My brains are having trouble right now. Try again in a moment.",
        source="mixed",
        uncertainty=1.0,
        meta=meta,
    )
