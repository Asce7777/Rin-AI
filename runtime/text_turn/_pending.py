"""Pending-confirm handlers for ``process_text_turn``.

Each handler corresponds to one of the "waiting for yes/no" sticky states
that ``RuntimeState`` can hold between turns:

* ``pending_memory_delete`` — user was shown a memory and asked if we should
  delete it.
* ``pending_tool_call`` — user was shown a preview of a tool action and asked
  to confirm it.
* ``pending_rag_rebuild`` — admin was asked to confirm an expensive RAG
  index rebuild.

Handlers return a :class:`TurnResult` if they fully handled the turn (the
caller should immediately return it), or ``None`` to let the normal turn
pipeline continue. This keeps ``_core.process_text_turn`` linear: it calls
each handler in order and short-circuits on the first non-None result.

The handlers are deliberately dependency-injected (no imports from ``_core``
to avoid circular imports) and stay as pure as possible so each block can be
unit-tested in isolation.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from contracts import RuntimeState
from brains.chat import ChatCallers
from brains.orchestrator import BrainKnobs
from memory import MemoryStore
from runtime.identity import is_protected_user
from tools import ToolCall, ToolExecutor
from voice import VoiceProfileStore

from runtime.text_utils import (
    is_affirmation as _is_affirmation,
    is_negation as _is_negation,
    sanitize_model_reply as _sanitize_model_reply,
)
from runtime.tool_dispatch import (
    tool_restricted_message as _tool_restricted_message,
)
from runtime.summarizers import (
    summarize_vision_for_reply as _summarize_vision_for_reply,
    summarize_web_results_with_brain as _summarize_web_results_with_brain,
)

try:
    from config import MEMORY_ENABLED, RAG_ENABLED
except Exception:
    RAG_ENABLED = False
    MEMORY_ENABLED = False

from ._natural_tool import SPOKEN_FILE_MAX_CHARS, friendly_tool_error
from ._types import TurnResult


CallFn = Callable[[str, str, Dict[str, Any]], str]
AddTurnFn = Callable[[str, str], None]


def summarize_file_contents(
    path: str,
    content: str,
    *,
    call_local: CallFn,
    call_openai: CallFn,
) -> str:
    """Summarize file contents using the local brain, with OpenAI fallback."""
    if not content:
        return "I couldn't summarize the file because it was empty."
    sys_prompt = (
        "You summarize file contents for the user.\n"
        "Use complete sentences and do not call tools.\n"
        "Do not truncate your output."
    )
    convo = f"FILE PATH: {path}\n\nFILE CONTENTS:\n{content}"
    meta: Dict[str, Any] = {}
    draft = ""
    try:
        draft = call_local(convo, sys_prompt, meta)
    except Exception:
        try:
            meta = {}
            draft = call_openai(convo, sys_prompt, meta)
        except Exception:
            draft = ""
    cleaned, _ = _sanitize_model_reply(draft)
    cleaned = cleaned.strip()
    return cleaned or "I couldn't summarize the file."


# How long a staged "shall I go ahead?" stays answerable. After this a bare "yes" belongs to
# whatever was said since (Rin also speaks unprompted), not to an old file deletion.
PENDING_CONFIRMATION_SECONDS = 180.0


def try_pending_memory_delete(
    *,
    text: str,
    state: RuntimeState,
    mem_store: MemoryStore,
    add_turn_to_history: AddTurnFn,
) -> Optional[TurnResult]:
    """Handle a pending ``pending_memory_delete`` yes/no turn."""
    if not state.pending_memory_delete:
        return None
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
    # Unrecognized response: clear the pending flag and let the normal
    # pipeline handle it (matches the pre-extraction behavior).
    state.pending_memory_delete = None
    return None


def try_pending_tool_call(
    *,
    text: str,
    text_for_brain: str,
    trace_id: Optional[str],
    state: RuntimeState,
    mem_store: MemoryStore,
    voice_store: Optional[VoiceProfileStore],
    tool_executor: Optional[ToolExecutor],
    allow_tools_for_user: Callable[[str], bool],
    call_local: CallFn,
    call_openai: CallFn,
    add_turn_to_history: AddTurnFn,
    spoken: bool = False,
    chat_callers: Optional[ChatCallers] = None,
    brain_knobs: Optional[BrainKnobs] = None,
) -> Optional[TurnResult]:
    """Handle a pending ``pending_tool_call`` yes/no turn."""
    if state.pending_tool_call is None:
        return None

    pending_tool = state.pending_tool_call
    staged_at = pending_tool.get("staged_at")
    if isinstance(staged_at, (int, float)) and time.time() - staged_at > PENDING_CONFIRMATION_SECONDS:
        # Asked long ago: a "yes" now is about something else, never about this.
        state.pending_tool_call = None
        print("\n[TOOLS] natural_tool_pending_expired")
        return None
    private = bool(getattr(state, "turn_private", False) or pending_tool.get("private") or (pending_tool.get("native_continuation") or {}).get("private"))
    audit_private = bool(private or pending_tool.get("audit_private") or not MEMORY_ENABLED or not state.memory_write_enabled)
    if private:
        add_turn_to_history = lambda *_args: None
    elif audit_private:
        from runtime.session import add_turn_to_history as add_session_turn

        def add_turn_to_history(user_text: str, assistant_text: str) -> None:
            add_session_turn(state.user_id, user_text, assistant_text, persist=False)

    def finish(result: TurnResult) -> TurnResult:
        result.allow_persistence = not audit_private
        return result

    if _is_affirmation(text):
        state.pending_tool_call = None
        pending_user = str(pending_tool.get("user_id") or "").strip().lower()
        if pending_user and pending_user != state.user_id.strip().lower():
            reply = "That action was requested by someone else. Please ask me to do it again."
            add_turn_to_history(text, reply)
            return finish(TurnResult(reply=reply))
        pending_surface = pending_tool.get("surface", getattr(state, "reminder_surface", "local"))
        if pending_surface != getattr(state, "reminder_surface", "local"):
            reply = "Please confirm that action in the same conversation where you requested it."
            state.pending_tool_call = pending_tool
            add_turn_to_history(text, reply)
            return finish(TurnResult(reply=reply))
        if not tool_executor:
            reply = "Tools are disabled right now."
            add_turn_to_history(text, reply)
            print("\n[TOOLS] natural_tool_confirmed")
            return finish(TurnResult(reply=reply))

        actions_executed: List[Dict[str, Any]] = []
        score_ok = False
        pending_score = pending_tool.get("voice_score")
        pending_threshold = pending_tool.get("voice_threshold")
        if isinstance(pending_score, (int, float)) and pending_threshold is not None:
            if pending_score >= float(pending_threshold):
                score_ok = is_protected_user(pending_user)
        allow_tools = allow_tools_for_user(state.user_id) or score_ok
        if not allow_tools:
            reply = _tool_restricted_message(voice_store)
            add_turn_to_history(text, reply)
            print("\n[TOOLS] natural_tool_confirmed")
            return finish(TurnResult(reply=reply, actions_executed=actions_executed))

        call = ToolCall(
            name=pending_tool["name"],
            args=pending_tool["args"],
            confirmed=True,
            raw=pending_tool.get("raw", ""),
        )
        res = tool_executor.execute(
            call.name,
            call.args,
            user_prompt=pending_tool.get("raw") or text_for_brain,
            confirmed=True,
            trace_id=trace_id or "",
            user_id=state.user_id,
            surface=pending_surface,
            private=audit_private,
        )
        actions_executed.append(
            {
                "type": "TOOL_CALL",
                "payload": {"name": call.name, "args": call.args},
                "success": res.success,
                "error": res.error,
            }
        )

        continuation = pending_tool.get("native_continuation")
        if continuation is not None and chat_callers is not None and brain_knobs is not None:
            from contracts import IntentResult, Transcript
            from ._agent import run_native_turn
            from ._post_brain import _RESULT_DATA_PASSTHROUGH_TOOLS

            if call.name in _RESULT_DATA_PASSTHROUGH_TOOLS and isinstance(res.data, dict):
                actions_executed[-1]["data"] = res.data
            original_text = continuation["text_for_brain"]
            continuation = {**continuation, "audit_private": audit_private or continuation.get("audit_private", False)}
            draft, reply = run_native_turn(
                chat_callers=chat_callers,
                transcript=Transcript(trace_id=trace_id or "", raw_text=original_text, normalized_text=original_text),
                intent_result=IntentResult(trace_id=trace_id or ""),
                brain_knobs=brain_knobs, state=state, context="", text_for_brain=original_text,
                trace_id=trace_id, tool_executor=tool_executor, allow_tools=allow_tools,
                on_sentence=None, speak=None, actions_executed=actions_executed,
                continuation=continuation, confirmed_result=res,
            )
            add_turn_to_history(text, reply)
            return finish(TurnResult(reply=reply, actions_executed=actions_executed, brain_source=draft.source))

        reply: str = ""
        if res.success and call.name in {"read_file", "read_file_full"}:
            data = res.data or {}
            content = data.get("content", "") if isinstance(data, dict) else ""
            path = data.get("path", "") if isinstance(data, dict) else ""
            over_limit = bool(data.get("over_limit")) if isinstance(data, dict) else False
            if call.name == "read_file" and spoken and len(content) > SPOKEN_FILE_MAX_CHARS:
                summary = summarize_file_contents(
                    path, content, call_local=call_local, call_openai=call_openai
                )
                reply = f"Here's the gist of {path}: {summary}"
            elif call.name == "read_file_full" or not over_limit:
                reply = f"Here is {path}:\n{content}" if content else f"I couldn't read {path}."
            else:
                summary = summarize_file_contents(
                    path, content, call_local=call_local, call_openai=call_openai
                )
                if allow_tools_for_user(state.user_id):
                    state.pending_tool_call = {
                        "staged_at": time.time(),
                        "name": "read_file_full",
                        "args": {"path": path},
                        "raw": pending_tool.get("raw", ""),
                        "voice_score": state.recognized_voice_score,
                        "voice_threshold": state.recognized_voice_threshold,
                        "user_id": state.user_id,
                        "surface": pending_surface,
                        "private": private,
                        "audit_private": audit_private,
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
                state.last_web_search_at = time.time()
            reply = _summarize_web_results_with_brain(
                query=state.last_web_search_query or "",
                results=state.last_web_search_results or [],
                call_local=call_local,
                call_openai=call_openai,
            )
        elif res.success and call.name in {"analyze_screenshot", "analyze_image"}:
            reply = _summarize_vision_for_reply(
                question=str(call.args.get("question") or ""),
                analysis=(res.data or {}).get("analysis", "") or res.summary,
                call_local=call_local,
                call_openai=call_openai,
            )
        elif res.success and call.name == "generate_image":
            data = res.data or {}
            path = data.get("path", "") if isinstance(data, dict) else ""
            reply = f"Generated image at {path}." if path else "Image generated."
        elif res.success:
            reply = res.summary.strip() or "Done."
        else:
            reply = friendly_tool_error(call.name, res.error)

        add_turn_to_history(text, reply)
        print("\n[TOOLS] natural_tool_confirmed")
        return finish(TurnResult(reply=reply, actions_executed=actions_executed))

    if _is_negation(text):
        state.pending_tool_call = None
        reply = "Okay, cancelled."
        add_turn_to_history(text, reply)
        print("\n[TOOLS] natural_tool_cancelled")
        return finish(TurnResult(reply=reply))

    # Neither a go-ahead nor a refusal: the user moved on, or asked something first. Drop the
    # staged action and answer what they said; if they still want it, asking again stages it
    # again. Insisting on "yes or no" here used to trap every later turn.
    state.pending_tool_call = None
    print("\n[TOOLS] natural_tool_pending_dropped")
    return None


def try_pending_rag_rebuild(
    *,
    text: str,
    state: RuntimeState,
    mem_store: MemoryStore,
    add_turn_to_history: AddTurnFn,
) -> Optional[TurnResult]:
    """Handle a pending ``pending_rag_rebuild`` yes/no turn (admin-only)."""
    if state.pending_rag_rebuild is None:
        return None

    pending = state.pending_rag_rebuild
    if _is_affirmation(text):
        state.pending_rag_rebuild = None
        if not is_protected_user(state.user_id):
            reply = "That command is restricted."
        elif not RAG_ENABLED:
            reply = "RAG is disabled right now."
        else:
            user_id = pending.get("user_id") or state.user_id
            ok, count = mem_store.rebuild_rag_index(str(user_id))
            reply = (
                f"Rebuilt RAG index for {user_id} ({count} memories)."
                if ok else "Rebuild failed."
            )
        add_turn_to_history(text, reply)
        print("\n[NLU] name=memory_rag_rebuild_confirm")
        return TurnResult(reply=reply)
    if _is_negation(text):
        state.pending_rag_rebuild = None
        reply = "Okay, cancelled."
        add_turn_to_history(text, reply)
        print("\n[NLU] name=memory_rag_rebuild_cancel")
        return TurnResult(reply=reply)

    state.pending_rag_rebuild = None          # the user moved on; the rebuild is simply not done
    print("\n[NLU] name=memory_rag_rebuild_dropped")
    return None


__all__ = [
    "summarize_file_contents",
    "try_pending_memory_delete",
    "try_pending_tool_call",
    "try_pending_rag_rebuild",
]
