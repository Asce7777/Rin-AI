from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Callable
import json
import re
import threading
import time
import urllib.parse

from config import (
    MEMORY_ENABLED,
    MEMORY_MAX_CONTEXT_ITEMS,
    MEMORY_SEARCH_MAX_RESULTS,
    MEMORY_DELETE_MIN_SCORE,
    MEMORY_DELETE_CONFIRM_THRESHOLD,
    MEMORY_TRIGGERS_ENABLED,
    MEMORY_DECIDER_MODE,
    MEMORY_STORE_ASSISTANT_COMMITMENTS,
    RAG_ENABLED,
    RAG_TOP_K,
    RAG_MIN_SCORE,
    EPISODIC_DAILY_ENABLED,
    EPISODIC_WEEKLY_ENABLED,
    EPISODIC_TTL_DAYS,
    VOICE_ID_ENABLED,
    VOICE_ENROLL_PHRASES,
    VOICE_ENROLL_MIN_SECONDS,
    VOICE_UNKNOWN_CONFIRM_COUNT,
    LOCAL_WHISPER_MODEL_SIZE,
    LOCAL_WHISPER_DEVICE,
    LOCAL_WHISPER_COMPUTE_TYPE,
    OPENAI_REALTIME_STT_MODEL,
    LOCAL_MODEL_NAME,
    OPENAI_CHAT_MODEL,
    OLLAMA_HOST,
    TOOLS_CONFIRM_OPEN_URL,
    TOOLS_LLM_FALLBACK,
)

from contracts import Transcript, IntentResult, RuntimeState, ActionType, new_trace_id
from brains.orchestrator import BrainKnobs, run_brain
from memory import MemoryStore
from memory.schemas import MemoryItem
from memory.decider import decide_and_write_memory
from tools import ToolCall, ToolExecutor, parse_tool_calls, render_tool_results_block
from voice import VoiceRecognizer, VoiceProfileStore

from runtime.session import (
    add_turn_to_history as _add_turn_to_history,
    render_history_block as _render_history_block,
    render_summary_block as _render_summary_block,
    update_session_summary,
    get_session_summary as _get_session_summary,
    set_session_summary as _set_session_summary,
    try_acquire_summary_update_lock as _try_acquire_summary_update_lock,
    release_summary_update_lock as _release_summary_update_lock,
)
from runtime.session_log import log_session_turn

# Decomposed helper modules (extracted from this file)
from runtime.text_utils import (
    normalize_text,
    stt_mode_label as _stt_mode_label,
    clean_path_text as _clean_path_text,
    clean_content_text as _clean_content_text,
    clean_url_text as _clean_url_text,
    strip_leading_filler as _strip_leading_filler,
    normalize_summary_sentence as _normalize_summary_sentence,
    dedupe_key as _dedupe_key,
    normalize_delete_query as _normalize_delete_query,
    sanitize_model_reply as _sanitize_model_reply,
    safe_json_loads as _safe_json_loads,
    is_affirmation as _is_affirmation,
    is_negation as _is_negation,
    reply_claims_tool_use as _reply_claims_tool_use,
    handle_runtime_query as _handle_runtime_query,
)
from runtime.tool_dispatch import (
    is_common_tld as _is_common_tld,
    build_site_search_url as _build_site_search_url,
    looks_like_internet_request as _looks_like_internet_request,
    looks_like_tool_request as _looks_like_tool_request,
    is_source_request as _is_source_request,
    format_last_search_sources as _format_last_search_sources,
    infer_tool_action_with_llm as _infer_tool_action_with_llm,
    parse_natural_tool_request as _parse_natural_tool_request,
    format_tool_preview as _format_tool_preview,
    tool_restricted_message as _tool_restricted_message,
)
from runtime.memory_format import (
    memory_trigger_should_run,
    filter_visible_memories as _filter_visible_memories,
    format_memory_items as _format_memory_items,
    format_today_items as _format_today_items,
    ensure_bullets as _ensure_bullets,
    format_today_detailed as _format_today_detailed,
    is_summary_noise as _is_summary_noise,
    clean_session_highlights_text as _clean_session_highlights_text,
    build_session_highlights_from_daily as _build_session_highlights_from_daily,
    is_memory_meta_request as _is_memory_meta_request,
    format_system_status as _format_system_status,
)
from runtime.file_resolve import (
    workspace_root as _workspace_root,
    normalize_folder_name as _normalize_folder_name,
    suggest_folders_for_file as _suggest_folders_for_file,
    suggest_fuzzy_paths as _suggest_fuzzy_paths,
    resolve_read_path as _resolve_read_path,
)
from runtime.summarizers import (
    get_user_label as _get_user_label,
    summarize_web_results_with_brain as _summarize_web_results_with_brain,
    summarize_daily_highlights as _summarize_daily_highlights,
)



# ActionType is imported from contracts (single source of truth)


@dataclass
class ParsedActions:
    actions: List[Tuple[ActionType, Dict[str, Any]]]
    cleaned_text: str


@dataclass
class TurnResult:
    reply: str
    should_sleep: bool = False
    should_exit: bool = False
    actions_executed: List[Dict[str, Any]] = field(default_factory=list)


_timer_lock = threading.Lock()
_active_timer: Optional[threading.Timer] = None


def _timer_fired():
    print("\n⏰ TIMER DONE!\n")


def set_timer(seconds: int) -> str:
    global _active_timer
    seconds = max(1, int(seconds))
    with _timer_lock:
        if _active_timer is not None:
            _active_timer.cancel()
            _active_timer = None
        t = threading.Timer(seconds, _timer_fired)
        t.daemon = True
        _active_timer = t
        t.start()
    return f"Timer set for {seconds} seconds."


def runtime_context(state: RuntimeState) -> str:
    stt_label = _stt_mode_label(state.stt_mode)
    local_stt_desc = (
        f"Local STT: faster-whisper model_size={LOCAL_WHISPER_MODEL_SIZE}, "
        f"device={LOCAL_WHISPER_DEVICE}, compute={LOCAL_WHISPER_COMPUTE_TYPE}"
    )
    cloud_stt_desc = f"Cloud STT: OpenAI Realtime model={OPENAI_REALTIME_STT_MODEL}"

    if state.chat_mode == "auto":
        chat_mode_desc = "auto (routes simple queries to local Ollama, complex queries to OpenAI)"
    elif state.chat_mode == "local":
        chat_mode_desc = "local (forced to Ollama)"
    else:
        chat_mode_desc = "cloud (forced to OpenAI)"

    return (
        "=== AUTHORITATIVE RUNTIME STATE ===\n"
        f"- user_id: {state.user_id}\n"
        f"- Current STT backend: {stt_label}\n"
        f"- Chat mode: {chat_mode_desc}\n"
        f"- {local_stt_desc}\n"
        f"- {cloud_stt_desc}\n"
        f"- Local chat brain: Ollama model={LOCAL_MODEL_NAME} host={OLLAMA_HOST}\n"
        f"- Cloud chat brain: OpenAI model={OPENAI_CHAT_MODEL}\n"
        f"- Memory write enabled: {state.memory_write_enabled}\n"
        f"- Memory read enabled: {state.memory_read_enabled}\n"
        "\n"
        "RULES FOR STATE QUESTIONS:\n"
        f"- 'What STT?' → Answer: '{stt_label}'\n"
        "- 'What chat brain?' → Answer based on Chat mode above.\n"
        "- NEVER contradict these values.\n"
        + (f"\n{state.group_mode_hint}\n" if getattr(state, "group_mode_hint", None) else "")
        + (f"\n{state.mood_hint}\n" if getattr(state, "mood_hint", None) else "")
        + (f"\nACTIVITY CONTEXT: {state.activity_context}\n" if getattr(state, "activity_context", None) else "")
        + (f"\n{state.relationship_hint}\n" if getattr(state, "relationship_hint", None) else "")
        + (f"\nSCREEN CONTEXT: {state.screen_context}\n" if getattr(state, "screen_context", None) else "")
        + "=== END RUNTIME STATE ===\n"
    )



# Helper functions extracted to: text_utils, tool_dispatch, memory_format, file_resolve, summarizers



def parse_actions(model_text: str) -> ParsedActions:
    lines = (model_text or "").splitlines()
    actions: List[Tuple[ActionType, Dict[str, Any]]] = []
    cleaned: List[str] = []

    for line in lines:
        s = line.strip()

        m = re.match(r"^ACTION:SET_TIMER\s+seconds\s*=\s*(\d+)\b", s, re.IGNORECASE)
        if m:
            actions.append(("SET_TIMER", {"seconds": int(m.group(1))}))
            tail = re.sub(r"^ACTION:SET_TIMER\s+seconds\s*=\s*\d+\b", "", s, flags=re.IGNORECASE).strip()
            if tail:
                cleaned.append(tail)
            continue

        if re.match(r"^ACTION:SLEEP\b", s, re.IGNORECASE):
            actions.append(("SLEEP", {}))
            tail = re.sub(r"^ACTION:SLEEP\b", "", s, flags=re.IGNORECASE).strip()
            if tail:
                cleaned.append(tail)
            continue

        if re.match(r"^ACTION:EXIT\b", s, re.IGNORECASE):
            actions.append(("EXIT", {}))
            tail = re.sub(r"^ACTION:EXIT\b", "", s, flags=re.IGNORECASE).strip()
            if tail:
                cleaned.append(tail)
            continue

        m = re.match(r"^ACTION:SET_STT\s+mode\s*=\s*(local|cloud)\b", s, re.IGNORECASE)
        if m:
            actions.append(("SET_STT", {"mode": m.group(1).lower()}))
            tail = re.sub(r"^ACTION:SET_STT\s+mode\s*=\s*(local|cloud)\b", "", s, flags=re.IGNORECASE).strip()
            if tail:
                cleaned.append(tail)
            continue

        m = re.match(r"^ACTION:SET_CHAT\s+mode\s*=\s*(local|cloud|auto)\b", s, re.IGNORECASE)
        if m:
            actions.append(("SET_CHAT", {"mode": m.group(1).lower()}))
            tail = re.sub(r"^ACTION:SET_CHAT\s+mode\s*=\s*(local|cloud|auto)\b", "", s, flags=re.IGNORECASE).strip()
            if tail:
                cleaned.append(tail)
            continue

        m = re.match(r"^ACTION:MEMORY_TURN\s+allow\s*=\s*(true|false|1|0|yes|no)\b", s, re.IGNORECASE)
        if m:
            v = m.group(1).lower()
            allow = v in {"true", "1", "yes"}
            actions.append(("MEMORY_TURN", {"allow": allow}))
            tail = re.sub(
                r"^ACTION:MEMORY_TURN\s+allow\s*=\s*(true|false|1|0|yes|no)\b", "", s, flags=re.IGNORECASE
            ).strip()
            if tail:
                cleaned.append(tail)
            continue

        cleaned.append(line)

    return ParsedActions(actions=actions, cleaned_text="\n".join(cleaned).strip())


def process_text_turn(
    *,
    text: str,
    state: RuntimeState,
    mem_store: MemoryStore,
    tool_executor: Optional[ToolExecutor],
    voice_store: Optional[VoiceProfileStore],
    voice_recognizer: Optional[VoiceRecognizer],
    brain_knobs: BrainKnobs,
    call_local,
    call_openai,
    call_local_stream=None,
    call_openai_stream=None,
    stt: Optional[Any],
    tts: Optional[Any],
    allow_tools_for_user: Callable[[str], bool],
    set_stt_callback: Optional[Callable[[Optional[Any], str], Any]] = None,
    allow_voice_enroll: bool = True,
    nlu_parse_fn: Optional[Callable[..., Any]] = None,
    on_sentence: Optional[Callable[[str], None]] = None,
) -> TurnResult:
    trace_id = None
    if nlu_parse_fn is None:
        raise RuntimeError("process_text_turn requires nlu_parse_fn")

    def add_turn_to_history(user_text: str, assistant_text: str, *, max_pairs: int = 12) -> None:
        _add_turn_to_history(state.user_id, user_text, assistant_text, max_pairs=max_pairs)

    def render_history_block(max_lines: int = 48) -> str:
        return _render_history_block(state.user_id, max_lines=max_lines)

    def render_summary_block() -> str:
        return _render_summary_block(state.user_id)

    def get_session_summary() -> str:
        return _get_session_summary(state.user_id)

    def set_session_summary(value: str) -> None:
        _set_session_summary(state.user_id, value)

    def try_acquire_summary_update_lock() -> bool:
        return _try_acquire_summary_update_lock(state.user_id)

    def release_summary_update_lock() -> None:
        _release_summary_update_lock(state.user_id)

    def _summarize_file_contents(path: str, content: str) -> str:
        if not content:
            return "I couldn't summarize the file because it was empty."
        sys_prompt = (
            "You summarize file contents for the user.\n"
            "Use complete sentences and do not call tools.\n"
            "Do not truncate your output."
        )
        convo = f"FILE PATH: {path}\n\nFILE CONTENTS:\n{content}"
        meta2: Dict[str, Any] = {}
        draft = ""
        try:
            draft = call_local(convo, sys_prompt, meta2)
        except Exception:
            try:
                meta2 = {}
                draft = call_openai(convo, sys_prompt, meta2)
            except Exception:
                draft = ""
        cleaned, _ = _sanitize_model_reply(draft)
        cleaned = cleaned.strip()
        return cleaned or "I couldn't summarize the file."

    text_for_brain = (text or "").strip()
    allow_memory_this_turn = True
    private_ack: Optional[str] = None

    pending_before_turn = state.pending_memory_delete is not None

    if state.pending_memory_delete:
        pending = state.pending_memory_delete
        if _is_affirmation(text):
            ok = mem_store.mark_deleted(
                state.user_id,
                pending.get("mtype", ""),
                pending.get("key", ""),
                reason="user_confirmed",
            )
            reply = "Got it — I deleted that memory." if ok else "I couldn't delete that memory."
            state.pending_memory_delete = None
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_delete_confirm")
            return TurnResult(reply=reply)
        if _is_negation(text):
            reply = "Okay, I won't delete it."
            state.pending_memory_delete = None
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_delete_cancel")
            return TurnResult(reply=reply)
        state.pending_memory_delete = None

    if state.pending_tool_call is not None:
        pending_tool = state.pending_tool_call
        if _is_affirmation(text):
            state.pending_tool_call = None
            if not tool_executor:
                reply = "Tools are disabled right now."
            else:
                actions_executed: List[Dict[str, Any]] = []
                score_ok = False
                pending_score = pending_tool.get("voice_score")
                pending_threshold = pending_tool.get("voice_threshold")
                pending_user = (pending_tool.get("user_id") or "").strip().lower()
                if isinstance(pending_score, (int, float)) and pending_threshold is not None:
                    if pending_score >= float(pending_threshold):
                        score_ok = (pending_user == "nathan")
                allow_tools = allow_tools_for_user(state.user_id) or score_ok
                if not allow_tools:
                    reply = _tool_restricted_message(voice_store)
                else:
                    call = ToolCall(
                        name=pending_tool["name"],
                        args=pending_tool["args"],
                        confirmed=True,
                        raw=pending_tool.get("raw", ""),
                    )
                    res = tool_executor.execute(
                        call.name,
                        call.args,
                        user_prompt=text_for_brain,
                        confirmed=True,
                        trace_id=trace_id or "",
                    )
                    actions_executed.append(
                        {
                            "type": "TOOL_CALL",
                            "payload": {"name": call.name, "args": call.args},
                            "success": res.success,
                            "error": res.error,
                        }
                    )
                    if res.success and call.name in {"read_file", "read_file_full"}:
                        data = res.data or {}
                        content = data.get("content", "") if isinstance(data, dict) else ""
                        path = data.get("path", "") if isinstance(data, dict) else ""
                        over_limit = bool(data.get("over_limit")) if isinstance(data, dict) else False
                        if call.name == "read_file_full" or not over_limit:
                            reply = f"Here is {path}:\n{content}" if content else f"I couldn't read {path}."
                        else:
                            summary = _summarize_file_contents(path, content)
                            if allow_tools_for_user(state.user_id):
                                state.pending_tool_call = {
                                    "name": "read_file_full",
                                    "args": {"path": path},
                                    "raw": pending_tool.get("raw", ""),
                                    "voice_score": state.recognized_voice_score,
                                    "voice_threshold": state.recognized_voice_threshold,
                                    "user_id": state.user_id,
                                }
                                reply = (
                                    f"Summary of {path}:\n{summary}\n\n"
                                    "Would you like me to read the full file?"
                                )
                            else:
                                reply = f"Summary of {path}:\n{summary}\n\nFull file reading is restricted."
                    elif res.success and call.name == "web_search":
                        data = res.data or {}
                        if isinstance(data, dict):
                            state.last_web_search_results = data.get("results") or []
                            state.last_web_search_query = data.get("query") or ""
                        reply = _summarize_web_results_with_brain(
                            query=state.last_web_search_query or "",
                            results=state.last_web_search_results or [],
                            call_local=call_local,
                            call_openai=call_openai,
                        )
                    elif res.success and call.name in {"analyze_screenshot", "analyze_image"}:
                        reply = res.summary or (res.data or {}).get("analysis", "") or "Analysis complete."
                    elif res.success and call.name == "generate_image":
                        data = res.data or {}
                        path = data.get("path", "") if isinstance(data, dict) else ""
                        reply = f"Generated image at {path}." if path else "Image generated."
                    elif res.success:
                        reply = "Done."
                    else:
                        reply = f"Tool failed: {res.error or 'unknown_error'}"
            add_turn_to_history(text, reply)
            print("\n[TOOLS] natural_tool_confirmed")
            return TurnResult(reply=reply, actions_executed=actions_executed if "actions_executed" in locals() else [])
        if _is_negation(text):
            state.pending_tool_call = None
            reply = "Okay, cancelled."
            add_turn_to_history(text, reply)
            print("\n[TOOLS] natural_tool_cancelled")
            return TurnResult(reply=reply)
        reply = "Please say yes or no to confirm that tool action."
        add_turn_to_history(text, reply)
        print("\n[TOOLS] natural_tool_pending")
        return TurnResult(reply=reply)

    if state.pending_rag_rebuild is not None:
        pending = state.pending_rag_rebuild
        if _is_affirmation(text):
            state.pending_rag_rebuild = None
            if state.user_id != "nathan":
                reply = "That command is restricted."
            elif not RAG_ENABLED:
                reply = "RAG is disabled right now."
            else:
                user_id = pending.get("user_id") or state.user_id
                ok, count = mem_store.rebuild_rag_index(str(user_id))
                reply = f"Rebuilt RAG index for {user_id} ({count} memories)." if ok else "Rebuild failed."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_rag_rebuild_confirm")
            return TurnResult(reply=reply)
        if _is_negation(text):
            state.pending_rag_rebuild = None
            reply = "Okay, cancelled."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_rag_rebuild_cancel")
            return TurnResult(reply=reply)
        reply = "Please say yes or no to confirm the rebuild."
        add_turn_to_history(text, reply)
        print("\n[NLU] name=memory_rag_rebuild_pending")
        return TurnResult(reply=reply)

    trace_id = new_trace_id()
    nlu = nlu_parse_fn(text, trace_id=trace_id)

    # Fast path: answer simple runtime state questions without hitting the LLM
    if not nlu.actions:
        runtime_answer = _handle_runtime_query(text_for_brain, state)
        if runtime_answer is not None:
            _add_turn_to_history(state.user_id, text, runtime_answer)
            print(f"\n[RUNTIME_QUERY] fast-path answer")
            return TurnResult(reply=runtime_answer)

    actions_executed: List[Dict[str, Any]] = []
    has_text_for_brain = bool(text_for_brain)

    nlu_action_types = [a.type for a in nlu.actions]
    has_control = len(nlu_action_types) > 0
    if nlu.actions:
        print(f"\n[NLU] actions={nlu_action_types} conf={nlu.confidence:.2f}")

    brain_action_request = has_control and (not has_text_for_brain)

    should_sleep = False
    should_exit = False
    should_sleep_nlu = False
    should_exit_nlu = False

    handled_turn_early = False

    if _is_source_request(text_for_brain):
        reply = _format_last_search_sources(
            query=state.last_web_search_query or "",
            results=state.last_web_search_results or [],
        )
        add_turn_to_history(text, reply)
        print("\n[NLU] name=web_source_request")
        return TurnResult(reply=reply)

    # Skip tool processing if NLU already detected hard control actions (SLEEP, EXIT)
    _has_hard_control = any(a.type in {"SLEEP", "EXIT"} for a in nlu.actions)

    natural_tool = None if _has_hard_control else _parse_natural_tool_request(text_for_brain)
    if (
        not natural_tool
        and not _has_hard_control
        and TOOLS_LLM_FALLBACK
        and allow_tools_for_user(state.user_id)
        and _looks_like_tool_request(text_for_brain)
    ):
        natural_tool = _infer_tool_action_with_llm(text_for_brain, call_local)
    if (
        not natural_tool
        and not _has_hard_control
        and _looks_like_internet_request(text_for_brain)
        and allow_tools_for_user(state.user_id)
        and tool_executor
    ):
        reply = "I can search the web. Say 'search the web for ...' or 'open <site>' and I'll run it."
        add_turn_to_history(text, reply)
        print("\n[TOOLS] natural_tool_request")
        return TurnResult(reply=reply)
    if natural_tool:
        if not tool_executor:
            reply = "Tools are disabled right now."
        elif not allow_tools_for_user(state.user_id):
            reply = _tool_restricted_message(voice_store)
        else:
            if natural_tool["name"] == "open_search_result":
                results = state.last_web_search_results or []
                idx = int(natural_tool["args"].get("index", 0))
                if idx < 0 or idx >= len(results):
                    reply = "I don't have that search result. Ask me to search the web first."
                    add_turn_to_history(text, reply)
                    print("\n[TOOLS] natural_tool_request")
                    return TurnResult(reply=reply)
                entry = results[idx] or {}
                url = (entry.get("url") or "").strip()
                if not url:
                    reply = "That result doesn't have a URL I can open."
                    add_turn_to_history(text, reply)
                    print("\n[TOOLS] natural_tool_request")
                    return TurnResult(reply=reply)
                title = (entry.get("title") or "").strip()
                natural_tool = {
                    "name": "open_url",
                    "args": {"url": url},
                    "needs_confirm": True,
                    "confirm_prompt": f"Open result {idx + 1}: {title or url}",
                    "raw": natural_tool.get("raw", ""),
                }

            needs_confirm = bool(natural_tool.get("needs_confirm"))
            if natural_tool["name"] == "open_url" and not TOOLS_CONFIRM_OPEN_URL:
                needs_confirm = False

            if needs_confirm:
                if not allow_tools_for_user(state.user_id):
                    reply = _tool_restricted_message(voice_store)
                    add_turn_to_history(text, reply)
                    print("\n[TOOLS] natural_tool_request")
                    return TurnResult(reply=reply)
                state.pending_tool_call = {
                    "name": natural_tool["name"],
                    "args": natural_tool["args"],
                    "raw": natural_tool.get("raw", ""),
                    "voice_score": state.recognized_voice_score,
                    "voice_threshold": state.recognized_voice_threshold,
                    "user_id": state.user_id,
                }
                preview = _format_tool_preview(natural_tool["name"], natural_tool["args"])
                confirm_text = natural_tool.get("confirm_prompt", "Do you want me to proceed?")
                if preview and re.match(r"^(write|append|delete|open)\b", confirm_text, re.IGNORECASE):
                    confirm_text = "Proceed"
                if preview:
                    reply = f"I can do that. {preview} {confirm_text}?"
                else:
                    reply = f"I can do that. {confirm_text}?"
            else:
                actions_executed = []
                if natural_tool["name"] == "read_file":
                    resolved_path, suggestions, fuzzy = _resolve_read_path(natural_tool["args"].get("path", ""))
                    if resolved_path is None and fuzzy:
                        suggestion = fuzzy[0]
                        state.pending_tool_call = {
                            "name": natural_tool["name"],
                            "args": {"path": suggestion},
                            "raw": natural_tool.get("raw", ""),
                            "voice_score": state.recognized_voice_score,
                            "voice_threshold": state.recognized_voice_threshold,
                            "user_id": state.user_id,
                        }
                        reply = f"Did you mean {suggestion}? Please say yes or no."
                        add_turn_to_history(text, reply)
                        print("\n[TOOLS] natural_tool_request")
                        return TurnResult(reply=reply)
                    if resolved_path is None and suggestions:
                        reply = f"Which folder? I see {', '.join(suggestions)}"
                        add_turn_to_history(text, reply)
                        print("\n[TOOLS] natural_tool_request")
                        return TurnResult(reply=reply)
                    if resolved_path is not None:
                        natural_tool["args"]["path"] = resolved_path

                confirmed_flag = not needs_confirm
                call = ToolCall(
                    name=natural_tool["name"],
                    args=natural_tool["args"],
                    confirmed=confirmed_flag,
                    raw=natural_tool.get("raw", ""),
                )
                res = tool_executor.execute(
                    call.name,
                    call.args,
                    user_prompt=text_for_brain,
                    confirmed=call.confirmed,
                    trace_id=trace_id,
                )
                actions_executed.append(
                    {
                        "type": "TOOL_CALL",
                        "payload": {"name": call.name, "args": call.args},
                        "success": res.success,
                        "error": res.error,
                    }
                )
                if res.success and call.name in {"read_file", "read_file_full"}:
                    data = res.data or {}
                    content = data.get("content", "") if isinstance(data, dict) else ""
                    path = data.get("path", "") if isinstance(data, dict) else ""
                    over_limit = bool(data.get("over_limit")) if isinstance(data, dict) else False
                    if call.name == "read_file_full" or not over_limit:
                        reply = f"Here is {path}:\n{content}" if content else f"I couldn't read {path}."
                    else:
                        summary = _summarize_file_contents(path, content)
                        if allow_tools_for_user(state.user_id):
                            state.pending_tool_call = {
                                "name": "read_file_full",
                                "args": {"path": path},
                                "raw": natural_tool.get("raw", ""),
                                "voice_score": state.recognized_voice_score,
                                "voice_threshold": state.recognized_voice_threshold,
                                "user_id": state.user_id,
                            }
                            reply = (
                                f"Summary of {path}:\n{summary}\n\n"
                                "Would you like me to read the full file?"
                            )
                        else:
                            reply = f"Summary of {path}:\n{summary}\n\nFull file reading is restricted."
                elif res.success and call.name == "web_search":
                    data = res.data or {}
                    if isinstance(data, dict):
                        state.last_web_search_results = data.get("results") or []
                        state.last_web_search_query = data.get("query") or ""
                    reply = _summarize_web_results_with_brain(
                        query=state.last_web_search_query or "",
                        results=state.last_web_search_results or [],
                        call_local=call_local,
                        call_openai=call_openai,
                    )
                elif res.success and call.name in {"analyze_screenshot", "analyze_image"}:
                    reply = res.summary or (res.data or {}).get("analysis", "") or "Analysis complete."
                elif res.success and call.name == "generate_image":
                    data = res.data or {}
                    path = data.get("path", "") if isinstance(data, dict) else ""
                    reply = f"Generated image at {path}." if path else "Image generated."
                elif res.success:
                    reply = "Done."
                else:
                    reply = f"Tool failed: {res.error or 'unknown_error'}"

        add_turn_to_history(text, reply)
        print("\n[TOOLS] natural_tool_request")
        return TurnResult(reply=reply, actions_executed=actions_executed if "actions_executed" in locals() else [])

    for a in nlu.actions:
        actions_executed.append({"type": a.type, "payload": a.payload, "source": a.source, "confidence": a.confidence})

        if a.type == "MEMORY_TURN":
            allow_memory_this_turn = bool(a.payload.get("allow", True))
            if not allow_memory_this_turn:
                private_ack = "Got it — I won't save anything from this turn."
                text_for_brain = normalize_text(text_for_brain)

        elif a.type == "VOICE_ENROLL":
            if not allow_voice_enroll:
                reply = "Voice enrollment isn't available in this mode."
            elif not (VOICE_ID_ENABLED and voice_store and voice_recognizer and voice_recognizer.is_ready()):
                err = voice_recognizer.load_error() if voice_recognizer else None
                msg = f" (reason: {err})" if err else ""
                reply = f"Voice enrollment is not available right now. I couldn't load the voice model{msg}."
            else:
                state.pending_voice_enroll = {
                    "embeddings": [],
                    "prompted_at": time.time(),
                    "stage": "ask_name",
                }
                reply = "Let's enroll your voice. Please say your name."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=voice_enroll")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_TOGGLE":
            state.memory_write_enabled = bool(a.payload.get("enabled", True))

        elif a.type == "MEMORY_DELETE":
            mt = a.payload.get("mtype", "")
            k = a.payload.get("key", "")
            if isinstance(mt, str) and isinstance(k, str) and mt and k:
                ok = mem_store.mark_deleted(state.user_id, mt, k, reason="voice_command")
                actions_executed.append({"type": "MEMORY_DELETE_RESULT", "payload": {"mtype": mt, "key": k}, "success": ok})
                reply = f"Got it — I deleted that memory ({mt}: {k})." if ok else f"I couldn't find a memory matching ({mt}: {k})."
                add_turn_to_history(text, reply)
                print("\n[NLU] name=memory_delete")
                handled_turn_early = True
                break

        elif a.type == "MEMORY_DELETE_FUZZY":
            query = a.payload.get("query", "")
            if isinstance(query, str) and query.strip():
                query = _normalize_delete_query(query)
                if not state.memory_read_enabled:
                    reply = "Memory search is disabled, so I can't look up what to delete. Try an exact delete with type and key."
                    success = False
                    pending = False
                else:
                    matches = mem_store.find_matches(
                        state.user_id,
                        query.strip(),
                        max_results=1,
                        include_deleted=False,
                    )
                    success = False
                    pending = False
                    confirm_threshold = max(MEMORY_DELETE_CONFIRM_THRESHOLD, MEMORY_DELETE_MIN_SCORE)
                    if not matches:
                        reply = f"I couldn't find a memory matching '{query}'."
                    else:
                        score, mtype, key, item = matches[0]
                        if score < MEMORY_DELETE_MIN_SCORE:
                            reply = f"I couldn't find a memory matching '{query}'."
                        elif score < confirm_threshold:
                            state.pending_memory_delete = {
                                "mtype": mtype,
                                "key": key,
                                "value": item.get("value", ""),
                                "score": score,
                                "query": query.strip(),
                            }
                            pending = True
                            value = item.get("value", "")
                            reply = (
                                f"I found a possible match: [{mtype}] {key}: {value}. "
                                "Should I delete it?"
                            )
                        else:
                            success = mem_store.mark_deleted(state.user_id, mtype, key, reason="model_action")
                            reply = (
                                f"Got it — I forgot the memory about '{key}'."
                                if success else
                                f"I couldn't delete the memory matching '{query}'."
                            )
                actions_executed.append({
                    "type": "MEMORY_DELETE_FUZZY_RESULT",
                    "payload": {"query": query.strip()},
                    "success": success,
                    "pending": pending,
                })
                add_turn_to_history(text, reply)
                print(f"\n[NLU] name=memory_delete_fuzzy query='{query}'")
                handled_turn_early = True
                break

        elif a.type == "MEMORY_LIST":
            if not state.memory_read_enabled:
                reply = "Memory read is disabled right now."
            else:
                max_items = min(MEMORY_MAX_CONTEXT_ITEMS, 10)
                items = mem_store.query_recent(state.user_id, max_items=max_items * 3)
                reply = _format_memory_items(items, max_items=max_items)
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_list")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_SEARCH":
            query = a.payload.get("query", "")
            if not isinstance(query, str) or not query.strip():
                reply = "What should I search your memory for?"
            elif not state.memory_read_enabled:
                reply = "Memory search is disabled right now."
            else:
                q_norm = normalize_text(query).lower()
                if re.search(r"\btoday\b", q_norm):
                    wants_detail = bool(re.search(r"\b(detailed|detail|full|summary|digest|report)\b", q_norm))
                    if wants_detail:
                        today_items = mem_store.list_today(state.user_id, max_items=10)
                        provisional_items = mem_store.list_today_provisional(state.user_id, max_items=10)
                        user_label = _get_user_label(state)
                        day = datetime.now().strftime("%Y-%m-%d")
                        daily_entries = mem_store.list_daily_summaries(state.user_id, day=day)
                        daily_values = [str(e.get("value", "")).strip() for e in daily_entries if e.get("value")]
                        if len(daily_values) > 3:
                            daily_values = daily_values[-3:]
                        session_summary = _summarize_daily_highlights(
                            summaries=daily_values,
                            user_label=user_label,
                            assistant_label="Rin",
                            call_local=call_local,
                            call_openai=call_openai,
                        )
                        if not session_summary:
                            session_summary = _build_session_highlights_from_daily(
                                summaries=daily_values,
                                user_label=user_label,
                                assistant_label="Rin",
                            )
                        reply = _format_today_detailed(
                            confirmed=today_items,
                            provisional=provisional_items,
                            session_summary=session_summary if session_summary else None,
                            max_items=10,
                            user_label=user_label,
                            assistant_label="Rin",
                        )
                    else:
                        today_items = mem_store.list_today(state.user_id, max_items=10)
                        reply = _format_today_items(today_items, max_items=10)
                else:
                    matches = mem_store.find_matches(
                        state.user_id,
                        query.strip(),
                        max_results=MEMORY_SEARCH_MAX_RESULTS,
                        include_deleted=False,
                    )
                    if not matches:
                        reply = f"I couldn't find any memories about '{query.strip()}'."
                    else:
                        lines = [f"Here is what I remember about '{query.strip()}':"]
                        for score, mtype, key, item in matches:
                            lines.append(f"- [{mtype}] {key}: {item.get('value','')}")
                        reply = "\n".join(lines)
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_search")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_RAG_DEBUG":
            query = a.payload.get("query", "")
            if not isinstance(query, str) or not query.strip():
                reply = "What should I inspect for RAG matches?"
            elif not state.memory_read_enabled:
                reply = "Memory read is disabled right now."
            elif not RAG_ENABLED:
                reply = "RAG is disabled right now."
            else:
                hits = mem_store.query_semantic(
                    state.user_id,
                    query.strip(),
                    top_k=RAG_TOP_K,
                    min_score=0.0,
                )
                if not hits:
                    reply = f"No semantic matches for '{query.strip()}'."
                else:
                    lines = [f"RAG hits for '{query.strip()}':"]
                    for i, it in enumerate(hits, start=1):
                        score = float(it.get("rag_score_boosted", it.get("rag_score", 0.0)))
                        lines.append(
                            f"{i}. [{it.get('mtype','note')}] {it.get('key','')}: {it.get('value','')} (score={score:.3f})"
                        )
                    reply = "\n".join(lines)
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_rag_debug")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_INDEX_STATE":
            if not state.memory_read_enabled:
                reply = "Memory read is disabled right now."
            elif not RAG_ENABLED:
                reply = "RAG is disabled right now."
            else:
                info = mem_store.get_rag_index_state(state.user_id)
                reply = info.get("summary", "Index state unavailable.")
                detail = info.get("detail", "")
                if detail:
                    print(f"[RAG_INDEX_STATE] {detail}")
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_index_state")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_INDEX_STATE_USER":
            if state.user_id != "nathan":
                reply = "That command is restricted."
            elif not state.memory_read_enabled:
                reply = "Memory read is disabled right now."
            elif not RAG_ENABLED:
                reply = "RAG is disabled right now."
            else:
                user_id = a.payload.get("user_id", "")
                info = mem_store.get_rag_index_state(str(user_id))
                reply = info.get("summary", "Index state unavailable.")
                detail = info.get("detail", "")
                if detail:
                    print(f"[RAG_INDEX_STATE] {detail}")
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_index_state_user")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_RAG_REBUILD":
            if state.user_id != "nathan":
                reply = "That command is restricted."
            elif not RAG_ENABLED:
                reply = "RAG is disabled right now."
            else:
                user_id = a.payload.get("user_id") or state.user_id
                state.pending_rag_rebuild = {"user_id": user_id}
                reply = f"This will rebuild the RAG index for {user_id}. Proceed?"
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_rag_rebuild")
            handled_turn_early = True
            break

        elif a.type == "SYSTEM_STATUS":
            reply = _format_system_status(
                state=state,
                stt=stt,
                tts=tts,
                tool_executor=tool_executor,
                mem_store=mem_store,
                voice_store=voice_store,
            )
            add_turn_to_history(text, reply)
            print("\n[NLU] name=system_status")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_LIST_PROVISIONAL":
            if not state.memory_read_enabled:
                reply = "Memory read is disabled right now."
                items = []
            else:
                items = mem_store.list_provisional(state.user_id, max_items=10)
                state.pending_provisional_list = items if items else []
                if not items:
                    reply = "You have no provisional memories right now."
                else:
                    lines = ["Here are your provisional memories:"]
                    for i, it in enumerate(items, start=1):
                        lines.append(f"{i}. [{it.get('mtype','note')}] {it.get('key','')}: {it.get('value','')}")
                    lines.append("Say 'approve memory #<number>' or 'reject memory #<number>'.")
                    reply = "\n".join(lines)
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_list_provisional")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_APPROVE":
            idx = int(a.payload.get("index", 0))
            items = state.pending_provisional_list or []
            if idx <= 0 or idx > len(items):
                reply = "I couldn't find that provisional memory. Say 'list provisional memories' first."
            else:
                it = items[idx - 1]
                ok = mem_store.set_status(state.user_id, it.get("mtype", ""), it.get("key", ""), status="confirmed", reason="user_approved")
                reply = "Approved." if ok else "I couldn't approve that memory."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_approve")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_REJECT":
            idx = int(a.payload.get("index", 0))
            items = state.pending_provisional_list or []
            if idx <= 0 or idx > len(items):
                reply = "I couldn't find that provisional memory. Say 'list provisional memories' first."
            else:
                it = items[idx - 1]
                ok = mem_store.mark_deleted(state.user_id, it.get("mtype", ""), it.get("key", ""), reason="provisional_rejected")
                reply = "Rejected." if ok else "I couldn't reject that memory."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_reject")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_APPROVE_ALL":
            items = state.pending_provisional_list or []
            if not items:
                reply = "I don't have any provisional memories loaded. Say 'list provisional memories' first."
            else:
                ok_count = 0
                for it in items:
                    ok = mem_store.set_status(state.user_id, it.get("mtype", ""), it.get("key", ""), status="confirmed", reason="user_approved_all")
                    if ok:
                        ok_count += 1
                reply = f"Approved {ok_count} provisional memories."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_approve_all")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_REJECT_ALL":
            items = state.pending_provisional_list or []
            if not items:
                reply = "I don't have any provisional memories loaded. Say 'list provisional memories' first."
            else:
                ok_count = 0
                for it in items:
                    ok = mem_store.mark_deleted(state.user_id, it.get("mtype", ""), it.get("key", ""), reason="provisional_rejected_all")
                    if ok:
                        ok_count += 1
                reply = f"Rejected {ok_count} provisional memories."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_reject_all")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_APPROVE_LIST":
            indices = a.payload.get("indices", []) or []
            items = state.pending_provisional_list or []
            if not items:
                reply = "I don't have any provisional memories loaded. Say 'list provisional memories' first."
            else:
                ok_count = 0
                for idx in indices:
                    if idx <= 0 or idx > len(items):
                        continue
                    it = items[idx - 1]
                    ok = mem_store.set_status(state.user_id, it.get("mtype", ""), it.get("key", ""), status="confirmed", reason="user_approved_list")
                    if ok:
                        ok_count += 1
                reply = f"Approved {ok_count} provisional memories."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_approve_list")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_REJECT_LIST":
            indices = a.payload.get("indices", []) or []
            items = state.pending_provisional_list or []
            if not items:
                reply = "I don't have any provisional memories loaded. Say 'list provisional memories' first."
            else:
                ok_count = 0
                for idx in indices:
                    if idx <= 0 or idx > len(items):
                        continue
                    it = items[idx - 1]
                    ok = mem_store.mark_deleted(state.user_id, it.get("mtype", ""), it.get("key", ""), reason="provisional_rejected_list")
                    if ok:
                        ok_count += 1
                reply = f"Rejected {ok_count} provisional memories."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_reject_list")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_APPROVE_REJECT_LIST":
            approve = a.payload.get("approve", []) or []
            reject = a.payload.get("reject", []) or []
            items = state.pending_provisional_list or []
            if not items:
                reply = "I don't have any provisional memories loaded. Say 'list provisional memories' first."
            else:
                approved = 0
                rejected = 0
                for idx in approve:
                    if idx <= 0 or idx > len(items):
                        continue
                    it = items[idx - 1]
                    ok = mem_store.set_status(state.user_id, it.get("mtype", ""), it.get("key", ""), status="confirmed", reason="user_approved_mixed")
                    if ok:
                        approved += 1
                for idx in reject:
                    if idx <= 0 or idx > len(items):
                        continue
                    it = items[idx - 1]
                    ok = mem_store.mark_deleted(state.user_id, it.get("mtype", ""), it.get("key", ""), reason="provisional_rejected_mixed")
                    if ok:
                        rejected += 1
                reply = f"Approved {approved}, rejected {rejected} provisional memories."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_approve_reject_list")
            handled_turn_early = True
            break

        elif a.type == "MEMORY_VACUUM":
            kept = mem_store.vacuum_user(state.user_id, keep_deleted=False, keep_provisional=True)
            reply = f"Memory storage compacted. Kept {kept} items."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_vacuum")
            handled_turn_early = True
            break

        elif a.type == "SET_CHAT":
            mode = a.payload.get("mode")
            if mode in {"local", "cloud", "auto"}:
                state.chat_mode = mode

        elif a.type == "SET_STT":
            mode = a.payload.get("mode")
            if mode in {"local", "cloud"} and mode != state.stt_mode:
                if set_stt_callback is not None:
                    stt = set_stt_callback(stt, mode)
                state.stt_mode = mode

        elif a.type == "SLEEP":
            should_sleep_nlu = True

        elif a.type == "EXIT":
            should_exit_nlu = True

    if handled_turn_early:
        return TurnResult(reply=reply, should_sleep=should_sleep_nlu, should_exit=should_exit_nlu, actions_executed=actions_executed)

    has_text_for_brain = bool(text_for_brain.strip())

    transcript = Transcript(
        trace_id=trace_id,
        raw_text=text_for_brain,
        normalized_text=text_for_brain,
        confidence=0.0,
        language="en",
    )

    intent_result = IntentResult(
        trace_id=trace_id,
        exit=any(a.type == "EXIT" for a in nlu.actions),
        override=False,
        action_request=brain_action_request,
        name="chat",
        slots={},
        confidence=float(nlu.confidence),
    )

    mem_block = ""
    if MEMORY_ENABLED and getattr(state, "memory_read_enabled", True):
        semantic_items: List[Dict[str, Any]] = []
        if RAG_ENABLED and text_for_brain:
            semantic_items = mem_store.query_semantic(
                state.user_id,
                text_for_brain,
                top_k=RAG_TOP_K,
                min_score=RAG_MIN_SCORE,
            )
        mem_block = mem_store.render_context_block(
            state.user_id,
            max_items=MEMORY_MAX_CONTEXT_ITEMS,
            semantic_items=semantic_items,
        )

    hist_block = render_history_block()
    sum_block = render_summary_block()

    ctx_parts = [runtime_context(state)]
    if mem_block.strip():
        ctx_parts.append(mem_block)
    if sum_block.strip():
        ctx_parts.append(sum_block)
    if hist_block.strip():
        ctx_parts.append(hist_block)

    # Inject emotional tone instruction if available
    try:
        from runtime.conversation_manager import detect_emotional_tone, tone_instruction, EmotionalTone
        tone = detect_emotional_tone(text_for_brain)
        hint = tone_instruction(tone)
        if hint:
            ctx_parts.append(f"TONE HINT: {hint}")
    except Exception:
        pass

    full_context = "\n\n".join(ctx_parts)

    _callers = (call_local, call_openai, call_local_stream, call_openai_stream)
    draft = run_brain(
        transcript,
        intent_result,
        knobs=brain_knobs,
        state=state,
        runtime_context=full_context,
        callers=_callers,
        on_sentence=on_sentence,
    )
    print(f"[ROUTER_DECISION] {draft.meta.get('decision')}")

    tool_calls, tool_cleaned, tool_errors = parse_tool_calls(draft.text)
    if tool_errors:
        print(f"[TOOLS] parse_errors={tool_errors}")

    if tool_calls and tool_executor:
        if not allow_tools_for_user(state.user_id):
            print(f"[TOOLS] tool calls blocked for user_id={state.user_id}")
            tool_calls = []
        else:
            tool_results = []
            for call in tool_calls:
                res = tool_executor.execute(
                    call.name,
                    call.args,
                    user_prompt=text_for_brain,
                    confirmed=call.confirmed,
                    trace_id=trace_id,
                )
                tool_results.append(res)
                actions_executed.append(
                    {
                        "type": "TOOL_CALL",
                        "payload": {"name": call.name, "args": call.args},
                        "success": res.success,
                        "error": res.error,
                    }
                )

            if tool_results:
                tool_block = render_tool_results_block(tool_results)
                tool_context = (
                    full_context
                    + "\n\n"
                    + tool_block
                    + "\n\nTOOLS: Results above are authoritative. Do not call tools again this turn."
                )
                tool_draft = run_brain(
                    transcript,
                    intent_result,
                    knobs=brain_knobs,
                    state=state,
                    runtime_context=tool_context,
                    callers=_callers,
                )
                tool_calls_followup, tool_cleaned, tool_errors2 = parse_tool_calls(tool_draft.text)
                if tool_errors2:
                    print(f"[TOOLS] followup_parse_errors={tool_errors2}")
                if tool_calls_followup:
                    print("[TOOLS] followup tool calls ignored")
                draft = tool_draft
    elif tool_calls and not tool_executor:
        print("[TOOLS] tool calls ignored (tools disabled)")

    parsed = parse_actions(tool_cleaned)
    brain_reply = parsed.cleaned_text or "I didn't catch that — can you repeat?"
    brain_reply, removed_lines = _sanitize_model_reply(brain_reply)
    if removed_lines:
        print(f"[MODEL_ARTIFACTS] removed={removed_lines}")
    if not brain_reply:
        brain_reply = "I didn't catch that — can you repeat?"

    for atype, payload in parsed.actions:
        if atype == "MEMORY_TURN":
            allow_memory_this_turn = bool(payload.get("allow", True))
            if not allow_memory_this_turn:
                if private_ack is None:
                    private_ack = "Got it — I won't save anything from this turn."

    reply = (private_ack + "\n\n" + brain_reply).strip() if private_ack else brain_reply
    if _reply_claims_tool_use(reply):
        tool_success = any(
            a.get("type") == "TOOL_CALL" and a.get("success") for a in actions_executed
        )
        if not tool_success:
            reply = (
                "I can do that, but I didn't run a web tool yet. "
                "Say 'search the web for ...' or 'open <site>' and I'll run it."
            )

    if allow_memory_this_turn:
        add_turn_to_history(text, reply)

    def maybe_update_summary_async():
        try:
            if not try_acquire_summary_update_lock():
                return
            summarizer_kind = "openai" if draft.source == "openai" else "local"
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
                now_dt = datetime.now()

                def store_period(period: str, key: str, value: str) -> None:
                    existing = mem_store.peek(state.user_id, "episodic_summary", key)
                    if existing and str(existing.get("value", "")) == value:
                        return
                    item = MemoryItem.new(
                        user_id=state.user_id,
                        mtype="episodic_summary",
                        key=key,
                        value=value,
                        confidence=1.0,
                        evidence="Session summary",
                        ttl_days=EPISODIC_TTL_DAYS,
                        source="system",
                        meta={"period": period},
                    )
                    mem_store.upsert(item)

                cleaned_bullets = _clean_session_highlights_text(
                    text=updated,
                    user_label=_get_user_label(state),
                    assistant_label="Rin",
                )
                cleaned_summary = "\n".join(f"- {b}" for b in cleaned_bullets).strip()
                if not cleaned_summary:
                    cleaned_summary = updated.strip()

                if EPISODIC_DAILY_ENABLED and cleaned_summary:
                    key = f"daily_{now_dt.strftime('%Y-%m-%d')}"
                    store_period("daily", key, cleaned_summary)
                if EPISODIC_WEEKLY_ENABLED and cleaned_summary:
                    iso_year, iso_week, _ = now_dt.isocalendar()
                    key = f"weekly_{iso_year}-W{iso_week:02d}"
                    existing_weekly = mem_store.peek(state.user_id, "episodic_summary", key)
                    today = now_dt.strftime("%Y-%m-%d")
                    if existing_weekly and (existing_weekly.get("meta") or {}).get("last_rollup_date") == today:
                        return
                    daily_summaries = []
                    for i in range(7):
                        day = (now_dt - timedelta(days=i)).strftime("%Y-%m-%d")
                        dkey = f"daily_{day}"
                        dobj = mem_store.peek(state.user_id, "episodic_summary", dkey)
                        if dobj and dobj.get("value"):
                            daily_summaries.append(f"{day}: {dobj.get('value')}")
                    if daily_summaries:
                        weekly_value = "Weekly rollup:\n- " + "\n- ".join(reversed(daily_summaries))
                        item = MemoryItem.new(
                            user_id=state.user_id,
                            mtype="episodic_summary",
                            key=key,
                            value=weekly_value,
                            confidence=1.0,
                            evidence="Weekly rollup from daily summaries",
                            ttl_days=EPISODIC_TTL_DAYS,
                            source="system",
                            meta={"period": "weekly", "rollup_from": "daily", "last_rollup_date": today},
                        )
                        mem_store.upsert(item)
        except Exception as e:
            print(f"\n[SESSION SUMMARY ERROR] {e}")
        finally:
            release_summary_update_lock()

    if allow_memory_this_turn:
        if _is_memory_meta_request(text_for_brain):
            print("[SESSION SUMMARY] skipped (meta request)")
        else:
            threading.Thread(target=maybe_update_summary_async, daemon=True).start()
    else:
        print("[SESSION SUMMARY] skipped (private turn)")

    for atype, payload in parsed.actions:
        if atype == "SET_TIMER":
            _ = set_timer(int(payload["seconds"]))
            actions_executed.append({"type": "SET_TIMER", "payload": payload, "source": "model", "executed": True})
            print(f"[MODEL:SET_TIMER] seconds={payload['seconds']}")
        elif atype == "MEMORY_TURN":
            allow_memory_this_turn = bool(payload.get("allow", True))
            actions_executed.append({"type": "MEMORY_TURN", "payload": payload, "source": "model", "executed": True})
            print(f"[MODEL:MEMORY_TURN] allow={allow_memory_this_turn}")
        else:
            actions_executed.append({"type": atype, "payload": payload, "source": "model", "executed": False})
            print(f"[MODEL:{atype}] ignored (NLU is authority)")

    print(f"[STATE] stt={state.stt_mode} chat={state.chat_mode} mem_write={state.memory_write_enabled}")

    if allow_memory_this_turn:
        log_session_turn(
            trace_id=trace_id,
            stt_mode=state.stt_mode,
            user_id=state.user_id,
            memory_write_enabled=state.memory_write_enabled,
            memory_read_enabled=state.memory_read_enabled,
            user_text=text,
            assistant_text=reply,
            brain_source=draft.source,
            intent={"route": "command" if nlu.actions else "chat", "name": "nlu_actions:" + ",".join([a.type for a in nlu.actions]) if nlu.actions else "chat", "confidence": float(nlu.confidence), "slots": {}},
            actions_executed=actions_executed,
        )
    else:
        print("[SESSION LOG] skipped (private turn)")

    print(f"\n[NLU] actions={[a.type for a in nlu.actions]} conf={nlu.confidence:.2f}")
    print(f"\nRIN ({draft.source.upper()}): {reply}")

    def maybe_memory_write_async():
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
            if any(a.type in {"SET_STT","SET_CHAT","VOICE_ENROLL","MEMORY_TOGGLE","MEMORY_DELETE","MEMORY_DELETE_FUZZY","MEMORY_LIST","MEMORY_SEARCH","MEMORY_RAG_DEBUG","MEMORY_INDEX_STATE","MEMORY_INDEX_STATE_USER","MEMORY_RAG_REBUILD","MEMORY_LIST_PROVISIONAL","MEMORY_APPROVE","MEMORY_REJECT","MEMORY_APPROVE_ALL","MEMORY_REJECT_ALL","MEMORY_APPROVE_LIST","MEMORY_REJECT_LIST","MEMORY_APPROVE_REJECT_LIST","MEMORY_VACUUM","SYSTEM_STATUS","SLEEP","EXIT"} for a in nlu.actions):
                print(f"[MEMORY] skipped (hard control)")
                return
            if MEMORY_TRIGGERS_ENABLED and not memory_trigger_should_run(text_for_brain):
                return

            if MEMORY_DECIDER_MODE == "always_cloud":
                decider_kind = "openai"
            elif MEMORY_DECIDER_MODE == "always_local":
                decider_kind = "local"
            else:
                decider_kind = "openai" if draft.source == "openai" else "local"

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

    if allow_memory_this_turn:
        threading.Thread(target=maybe_memory_write_async, daemon=True).start()

    should_sleep = should_sleep or should_sleep_nlu
    should_exit = should_exit or should_exit_nlu

    return TurnResult(
        reply=reply,
        should_sleep=should_sleep,
        should_exit=should_exit,
        actions_executed=actions_executed,
    )
