"""Post-brain helpers for ``process_text_turn`` (audit REF-2).

After ``run_brain`` returns the assistant's draft, ``process_text_turn``
needs to:

1. Build the runtime/memory/history/tone context block (``build_brain_context``).
2. Optionally re-run the brain to consume tool results (``handle_brain_tool_calls``).
3. Sanitize / normalize the reply, kick off background memory writes, log
   the session turn (``finalize_turn``).

Each of these used to live inline in the orchestrator; pulling them out
shrinks ``_core.process_text_turn`` to its decision flow.
"""
from __future__ import annotations

import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import (
    EPISODIC_DAILY_ENABLED,
    EPISODIC_TTL_DAYS,
    EPISODIC_WEEKLY_ENABLED,
    MEMORY_DECIDER_MODE,
    MEMORY_ENABLED,
    MEMORY_MAX_CONTEXT_ITEMS,
    MEMORY_STORE_ASSISTANT_COMMITMENTS,
    MEMORY_TRIGGERS_ENABLED,
    RAG_ENABLED,
    RAG_MIN_SCORE,
    RAG_TOP_K,
)
from contracts import IntentResult, ResponseDraft, RuntimeState, Transcript
from memory import MemoryStore
from memory.decider import decide_and_write_memory
from runtime.memory_format import (
    clean_session_highlights_text as _clean_session_highlights_text,
    is_memory_meta_request as _is_memory_meta_request,
    memory_trigger_should_run,
)
from runtime.session import update_session_summary
from runtime.session_log import log_session_turn
from runtime.summarizers import get_user_label as _get_user_label
from runtime.text_utils import (
    is_affirmation as _is_affirmation,
    is_negation as _is_negation,
    reply_claims_tool_use as _reply_claims_tool_use,
    sanitize_model_reply as _sanitize_model_reply,
)
from tools import parse_tool_calls, render_tool_results_block

from ._episodic import write_daily_and_weekly_episodic


CallFn = Callable[[str, str, Dict[str, Any]], str]


# Tools whose ToolResult.data is forwarded on the actions_executed entry so
# the calling surface can act on it (Discord queues play_music's resolved
# audio path on its music queue).
_RESULT_DATA_PASSTHROUGH_TOOLS = frozenset({
    "play_music",
})


# Tools whose result is self-explanatory and we can convert directly to a
# spoken reply without another LLM round-trip. Skipping the 2nd brain call
# on these cuts ~500ms-1.5s off the end-to-end tool turn on qwen3:14b.
_SIMPLE_TOOL_RESULT_REPLY = frozenset({
    "open_url",
    "delete_file",
    "write_file",
    "write_file_chunk",
    "play_music",
    "generate_image",
})


def build_brain_context(
    *,
    state: RuntimeState,
    text_for_brain: str,
    mem_store: MemoryStore,
    mem_block_future: Any,
    runtime_context_str: str,
    render_history_block: Callable[[], str],
    render_summary_block: Callable[[], str],
) -> str:
    """Assemble the ``runtime + memory + history + summary + tone`` block
    that feeds the brain call."""
    mem_block = ""
    if MEMORY_ENABLED and getattr(state, "memory_read_enabled", True):
        # Prefer the prefetched future kicked off before nlu_parse_fn.
        # Fall back to a synchronous call if no future was scheduled
        # (e.g. the prefetch raised at submit time, or was disabled).
        if mem_block_future is not None:
            try:
                mem_block = mem_block_future.result()
            except Exception:
                mem_block = ""
        else:
            semantic_items: List[Dict[str, Any]] = []
            if RAG_ENABLED and text_for_brain:
                try:
                    semantic_items = mem_store.query_semantic(
                        state.user_id,
                        text_for_brain,
                        top_k=RAG_TOP_K,
                        min_score=RAG_MIN_SCORE,
                    )
                except Exception:
                    semantic_items = []
            try:
                mem_block = mem_store.render_context_block(
                    state.user_id,
                    max_items=MEMORY_MAX_CONTEXT_ITEMS,
                    semantic_items=semantic_items,
                )
            except Exception:
                mem_block = ""

    hist_block = render_history_block()
    sum_block = render_summary_block()

    ctx_parts = [runtime_context_str]
    if mem_block.strip():
        ctx_parts.append(mem_block)
    if sum_block.strip():
        ctx_parts.append(sum_block)
    if hist_block.strip():
        ctx_parts.append(hist_block)

    # Inject emotional tone instruction if available. Prefer the
    # caller-cached tone on ``state.current_tone`` (set in main.py /
    # discord_bot.py before this call) so we don't re-run the regex
    # detector — see audit LAT-2.
    try:
        from runtime.conversation_manager import (
            EmotionalTone,
            detect_emotional_tone,
            tone_instruction,
        )
        cached_tone_name = getattr(state, "current_tone", None)
        tone: Optional[EmotionalTone] = None
        if cached_tone_name:
            try:
                tone = EmotionalTone[cached_tone_name]
            except KeyError:
                tone = None
        if tone is None:
            tone = detect_emotional_tone(text_for_brain)
        hint = tone_instruction(tone)
        if hint:
            ctx_parts.append(f"TONE HINT: {hint}")
    except Exception:
        pass

    return "\n\n".join(ctx_parts)


def handle_brain_tool_calls(
    *,
    draft: ResponseDraft,
    transcript: Transcript,
    intent_result: IntentResult,
    state: RuntimeState,
    text_for_brain: str,
    trace_id: Optional[str],
    full_context: str,
    brain_knobs: Any,
    callers: Tuple[Any, Any, Any, Any],
    on_sentence: Optional[Callable[[str], None]],
    tool_executor: Any,
    actions_executed: List[Dict[str, Any]],
    allow_tools_for_user: Callable[[str], bool],
    run_brain_fn: Callable[..., ResponseDraft],
) -> Tuple[ResponseDraft, str]:
    """Parse tool calls out of the brain draft, execute them, and either
    short-circuit to a fast-path reply or re-run the brain with results.

    Returns the (possibly replaced) draft + ``cleaned_text`` (draft text
    with tool-call markers stripped).
    """
    tool_calls, tool_cleaned, tool_errors = parse_tool_calls(draft.text)
    if tool_errors:
        print(f"[TOOLS] parse_errors={tool_errors}")

    if not tool_calls or not tool_executor:
        if tool_calls and not tool_executor:
            print("[TOOLS] tool calls ignored (tools disabled)")
        return draft, tool_cleaned

    if not allow_tools_for_user(state.user_id):
        print(f"[TOOLS] tool calls blocked for user_id={state.user_id}")
        return draft, tool_cleaned

    tool_results = []
    for call in tool_calls:
        res = tool_executor.execute(
            call.name,
            call.args,
            user_prompt=text_for_brain,
            confirmed=call.confirmed,
            trace_id=trace_id,
            user_id=state.user_id,
        )
        tool_results.append(res)
        entry: Dict[str, Any] = {
            "type": "TOOL_CALL",
            "payload": {"name": call.name, "args": call.args},
            "success": res.success,
            "error": res.error,
        }
        # Surface result data for tools whose output the caller must act
        # on (e.g. Discord queues the resolved music file). Kept to a
        # whitelist so large payloads (file contents) don't ride along.
        if call.name in _RESULT_DATA_PASSTHROUGH_TOOLS and isinstance(res.data, dict):
            entry["data"] = res.data
        actions_executed.append(entry)

    if not tool_results:
        return draft, tool_cleaned

    # Fast path: all tool calls are "simple-result" tools whose
    # summary is sufficient as a spoken reply. Build the reply
    # directly from ToolResult.summary and skip the follow-up
    # LLM call.
    all_simple = all(
        res.tool_name in _SIMPLE_TOOL_RESULT_REPLY for res in tool_results
    )
    if all_simple:
        reply_parts: List[str] = []
        for res in tool_results:
            if res.success:
                summary = (res.summary or "").strip() or "Done."
                reply_parts.append(summary)
            else:
                reply_parts.append(f"Tool failed: {res.error or 'unknown_error'}")
        synthesized = " ".join(reply_parts).strip() or "Done."
        new_draft = ResponseDraft(
            trace_id=draft.trace_id,
            text=synthesized,
            source=draft.source,
            uncertainty=draft.uncertainty,
            meta={**draft.meta, "tool_fast_path": True},
        )
        print("[TOOLS] fast-path reply (no second brain call)")
        # Emit to streaming TTS immediately so audio starts now.
        if on_sentence and synthesized:
            try:
                on_sentence(synthesized)
            except Exception as _e:
                print(f"[TOOLS] on_sentence fast-path error: {_e}")
        return new_draft, synthesized

    # Slow path: feed results back to the brain for synthesis.
    tool_block = render_tool_results_block(tool_results)
    tool_context = (
        full_context
        + "\n\n"
        + tool_block
        + "\n\nTOOLS: Results above are authoritative. Do not call tools again this turn."
    )
    tool_draft = run_brain_fn(
        transcript,
        intent_result,
        knobs=brain_knobs,
        state=state,
        runtime_context=tool_context,
        callers=callers,
        on_sentence=on_sentence,
    )
    tool_calls_followup, tool_cleaned2, tool_errors2 = parse_tool_calls(tool_draft.text)
    if tool_errors2:
        print(f"[TOOLS] followup_parse_errors={tool_errors2}")
    if tool_calls_followup:
        print("[TOOLS] followup tool calls ignored")
    return tool_draft, tool_cleaned2


def schedule_session_summary_async(
    *,
    state: RuntimeState,
    mem_store: MemoryStore,
    text: str,
    reply: str,
    text_for_brain: str,
    draft_source: str,
    call_local: CallFn,
    call_openai: CallFn,
    render_history_block: Callable[[], str],
    get_session_summary: Callable[[], str],
    set_session_summary: Callable[[str], None],
    try_acquire_summary_update_lock: Callable[[], bool],
    release_summary_update_lock: Callable[[], None],
    allow_memory_this_turn: bool,
) -> None:
    """Kick off the session-summary update in a daemon thread.

    Skips the work entirely for private turns or memory-meta requests.
    """
    def _run():
        try:
            if not try_acquire_summary_update_lock():
                return
            summarizer_kind = "openai" if draft_source == "openai" else "local"

            def summarizer_call(convo_text: str, sys_prompt: str) -> str:
                meta2: Dict[str, Any] = {}
                if summarizer_kind == "openai":
                    return call_openai(convo_text, sys_prompt, meta2)
                return call_local(convo_text, sys_prompt, meta2)

            prev = get_session_summary()
            updated = update_session_summary(
                decider_call=summarizer_call,
                previous_summary=prev,
                user_text=text,
                assistant_text=reply,
                recent_history=render_history_block(),
                user_label=_get_user_label(state),
                assistant_label="Rin",
            )
            set_session_summary(updated)
            if MEMORY_ENABLED and state.memory_write_enabled and updated:
                cleaned_bullets = _clean_session_highlights_text(
                    text=updated,
                    user_label=_get_user_label(state),
                    assistant_label="Rin",
                )
                cleaned_summary = "\n".join(f"- {b}" for b in cleaned_bullets).strip()
                if not cleaned_summary:
                    cleaned_summary = updated.strip()

                write_daily_and_weekly_episodic(
                    mem_store,
                    user_id=state.user_id,
                    cleaned_summary=cleaned_summary,
                    now_dt=datetime.now(),
                    ttl_days=EPISODIC_TTL_DAYS,
                    daily_enabled=EPISODIC_DAILY_ENABLED,
                    weekly_enabled=EPISODIC_WEEKLY_ENABLED,
                )
        except Exception as e:
            print(f"\n[SESSION SUMMARY ERROR] {e}")
        finally:
            release_summary_update_lock()

    if not allow_memory_this_turn:
        print("[SESSION SUMMARY] skipped (private turn)")
        return
    if _is_memory_meta_request(text_for_brain):
        print("[SESSION SUMMARY] skipped (meta request)")
        return
    threading.Thread(target=_run, daemon=True).start()


# Action types that block memory writes (hard control / list-style commands).
_MEMORY_WRITE_BLOCKING_ACTIONS = frozenset({
    "SET_STT", "SET_CHAT", "VOICE_ENROLL", "MEMORY_TOGGLE", "MEMORY_DELETE",
    "MEMORY_DELETE_FUZZY", "MEMORY_LIST", "MEMORY_SEARCH", "MEMORY_RAG_DEBUG",
    "MEMORY_INDEX_STATE", "MEMORY_INDEX_STATE_USER", "MEMORY_RAG_REBUILD",
    "MEMORY_LIST_PROVISIONAL", "MEMORY_APPROVE", "MEMORY_REJECT",
    "MEMORY_APPROVE_ALL", "MEMORY_REJECT_ALL", "MEMORY_APPROVE_LIST",
    "MEMORY_REJECT_LIST", "MEMORY_APPROVE_REJECT_LIST", "MEMORY_VACUUM",
    "SYSTEM_STATUS", "SLEEP", "EXIT",
})


def schedule_memory_write_async(
    *,
    state: RuntimeState,
    mem_store: MemoryStore,
    text: str,
    reply: str,
    text_for_brain: str,
    draft_source: str,
    call_local: CallFn,
    call_openai: CallFn,
    nlu_actions: List[Any],
    actions_executed: List[Dict[str, Any]],
    pending_before_turn: bool,
    allow_memory_this_turn: bool,
) -> None:
    """Kick off the auto-memory decider in a daemon thread.

    Skips writes for hard-control turns, confirm responses, and memory-meta
    requests. Honors ``MEMORY_TRIGGERS_ENABLED`` as a coarse rate-limiter.
    """
    if not allow_memory_this_turn:
        return

    def _run():
        try:
            if not MEMORY_ENABLED:
                return
            if not getattr(state, "memory_write_enabled", True):
                return
            if not allow_memory_this_turn:
                return
            if pending_before_turn and (_is_affirmation(text) or _is_negation(text)):
                print("[MEMORY] skipped (confirm response)")
                return
            if _is_memory_meta_request(text_for_brain):
                print("[MEMORY] skipped (meta request)")
                return
            if any(a.type in _MEMORY_WRITE_BLOCKING_ACTIONS for a in nlu_actions):
                print(f"[MEMORY] skipped (hard control)")
                return
            if MEMORY_TRIGGERS_ENABLED and not memory_trigger_should_run(text_for_brain):
                return

            if MEMORY_DECIDER_MODE == "always_cloud":
                decider_kind = "openai"
            elif MEMORY_DECIDER_MODE == "always_local":
                decider_kind = "local"
            else:
                decider_kind = "openai" if draft_source == "openai" else "local"

            def decider_call(convo_text: str, sys_prompt: str) -> str:
                meta2: Dict[str, Any] = {}
                if decider_kind == "openai":
                    return call_openai(convo_text, sys_prompt, meta2)
                return call_local(convo_text, sys_prompt, meta2)

            meta = decide_and_write_memory(
                store=mem_store,
                user_id=state.user_id,
                user_text=text,
                assistant_text=reply,
                decider_call=decider_call,
                decider_source=decider_kind,
                allow_store_assistant_commitments=MEMORY_STORE_ASSISTANT_COMMITMENTS,
                actions_executed=actions_executed,
                user_display_name=state.user_id,
            )
            if meta.get("wrote", 0) > 0:
                print(f"\n[MEMORY] wrote={meta.get('wrote')} items={meta.get('written')}")
        except Exception as e:
            print(f"\n[MEMORY WRITE ERROR] {e}")

    threading.Thread(target=_run, daemon=True).start()


__all__ = (
    "build_brain_context",
    "handle_brain_tool_calls",
    "schedule_session_summary_async",
    "schedule_memory_write_async",
)
