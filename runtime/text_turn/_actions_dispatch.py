"""NLU-action dispatch loop extracted from ``_core.process_text_turn``
(audit REF-2).

The function ``dispatch_nlu_actions`` runs the long ``for a in nlu.actions``
chain that ``process_text_turn`` used to inline. Each branch either
mutates ``state`` and lets the turn fall through to the LLM (e.g.
``MEMORY_TOGGLE``, ``SET_CHAT``, ``SET_STT``, ``MEMORY_TURN``) or fully
handles the turn and short-circuits with a confirmation reply (e.g.
``MEMORY_DELETE``, ``SYSTEM_STATUS``, ``MEMORY_VACUUM``).

The dispatcher returns a :class:`NLUDispatchResult` capturing all the
side-effects the caller needs:

* ``handled_turn_early`` — caller should return a TurnResult immediately.
* ``reply`` — message to speak when ``handled_turn_early``.
* ``text_for_brain`` / ``allow_memory_this_turn`` / ``private_ack`` —
  carry-over state for the chat fall-through path.
* ``stt`` — possibly re-bound STT instance after a SET_STT swap.
* ``should_sleep_nlu`` / ``should_exit_nlu`` — sticky control flags.

State mutations (chat_mode, stt_mode, memory_write_enabled,
pending_voice_enroll, pending_memory_delete, pending_provisional_list,
pending_rag_rebuild) happen in place on ``state``.
``actions_executed`` is appended in place.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from config import (
    MEMORY_DELETE_CONFIRM_THRESHOLD,
    MEMORY_DELETE_MIN_SCORE,
    MEMORY_MAX_CONTEXT_ITEMS,
    MEMORY_SEARCH_MAX_RESULTS,
    RAG_ENABLED,
    RAG_TOP_K,
    VOICE_ID_ENABLED,
)
from contracts import RuntimeState
from memory import MemoryStore
from runtime.identity import is_protected_user
from runtime.timers import set_timer
from runtime.memory_format import (
    build_session_highlights_from_daily as _build_session_highlights_from_daily,
    format_memory_items as _format_memory_items,
    format_system_status as _format_system_status,
    format_today_detailed as _format_today_detailed,
    format_today_items as _format_today_items,
)
from runtime.summarizers import (
    get_user_label as _get_user_label,
    summarize_daily_highlights as _summarize_daily_highlights,
)
from runtime.text_utils import (
    normalize_delete_query as _normalize_delete_query,
    normalize_text,
)
from voice import VoiceProfileStore, VoiceRecognizer

from ._nlu_actions import (
    PROVISIONAL_MEMORY_ACTION_TYPES,
    handle_provisional_memory_action,
)


CallFn = Callable[[str, str, Dict[str, Any]], str]
AddTurnFn = Callable[[str, str], None]


@dataclass
class NLUDispatchResult:
    """Side-effect carrier returned by :func:`dispatch_nlu_actions`."""

    handled_turn_early: bool = False
    reply: str = ""
    should_sleep_nlu: bool = False
    should_exit_nlu: bool = False
    text_for_brain: str = ""
    allow_memory_this_turn: bool = True
    private_ack: Optional[str] = None
    stt: Any = None


def dispatch_nlu_actions(
    *,
    nlu: Any,
    text: str,
    text_for_brain: str,
    state: RuntimeState,
    mem_store: MemoryStore,
    voice_store: Optional[VoiceProfileStore],
    voice_recognizer: Optional[VoiceRecognizer],
    tool_executor: Any,
    stt: Optional[Any],
    tts: Optional[Any],
    actions_executed: List[Dict[str, Any]],
    add_turn_to_history: AddTurnFn,
    set_stt_callback: Optional[Callable[[Optional[Any], str], Any]],
    allow_voice_enroll: bool,
    allow_timer: bool = True,
    call_local: CallFn,
    call_openai: CallFn,
) -> NLUDispatchResult:
    """Run the long elif chain over ``nlu.actions``.

    Returns a :class:`NLUDispatchResult` describing what happened. The
    chat fall-through case sets ``handled_turn_early=False`` and forwards
    any updated locals (``text_for_brain``, ``allow_memory_this_turn``,
    ``stt``, ``private_ack``).
    """
    out = NLUDispatchResult(
        handled_turn_early=False,
        reply="",
        should_sleep_nlu=False,
        should_exit_nlu=False,
        text_for_brain=text_for_brain,
        allow_memory_this_turn=True,
        private_ack=None,
        stt=stt,
    )

    reply: str = ""

    for a in nlu.actions:
        actions_executed.append({
            "type": a.type,
            "payload": a.payload,
            "source": a.source,
            "confidence": a.confidence,
        })

        if a.type == "SET_TIMER":
            try:
                if not allow_timer:
                    raise PermissionError("Timer actions aren't enabled for this user.")
                reply = set_timer(
                    a.payload.get("seconds", 0), user_id=state.user_id,
                    surface=state.reminder_surface,
                )
                actions_executed[-1]["executed"] = True
            except (ValueError, TypeError, PermissionError) as error:
                reply = str(error)
                actions_executed[-1]["executed"] = False
            except Exception as error:
                reply = "I couldn't save that timer. Please try again."
                actions_executed[-1]["executed"] = False
                print(f"[TIMER] scheduling failed: {error}")
            add_turn_to_history(text, reply)
            out.handled_turn_early = True
            break

        elif a.type == "MEMORY_TURN":
            out.allow_memory_this_turn = bool(a.payload.get("allow", True))
            if not out.allow_memory_this_turn:
                out.private_ack = "Got it — I won't save anything from this turn."
                out.text_for_brain = normalize_text(out.text_for_brain)

        elif a.type == "VOICE_ENROLL":
            if not allow_voice_enroll:
                reply = "Voice enrollment isn't available in this mode."
            elif not (
                VOICE_ID_ENABLED
                and voice_store
                and voice_recognizer
                and voice_recognizer.is_ready()
            ):
                err = voice_recognizer.load_error() if voice_recognizer else None
                msg = f" (reason: {err})" if err else ""
                reply = (
                    "Voice enrollment is not available right now. "
                    f"I couldn't load the voice model{msg}."
                )
            else:
                state.pending_voice_enroll = {
                    "embeddings": [],
                    "prompted_at": time.time(),
                    "stage": "ask_name",
                }
                reply = "Let's enroll your voice. Please say your name."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=voice_enroll")
            out.handled_turn_early = True
            break

        elif a.type == "MEMORY_TOGGLE":
            state.memory_write_enabled = bool(a.payload.get("enabled", True))

        elif a.type == "MEMORY_DELETE":
            mt = a.payload.get("mtype", "")
            k = a.payload.get("key", "")
            if isinstance(mt, str) and isinstance(k, str) and mt and k:
                ok = mem_store.mark_deleted(state.user_id, mt, k, reason="voice_command")
                actions_executed.append({
                    "type": "MEMORY_DELETE_RESULT",
                    "payload": {"mtype": mt, "key": k},
                    "success": ok,
                })
                reply = (
                    f"Got it — I deleted that memory ({mt}: {k})."
                    if ok else
                    f"I couldn't find a memory matching ({mt}: {k})."
                )
                add_turn_to_history(text, reply)
                print("\n[NLU] name=memory_delete")
                out.handled_turn_early = True
                break

        elif a.type == "MEMORY_DELETE_FUZZY":
            query = a.payload.get("query", "")
            if isinstance(query, str) and query.strip():
                query = _normalize_delete_query(query)
                if not state.memory_read_enabled:
                    reply = (
                        "Memory search is disabled, so I can't look up what to delete. "
                        "Try an exact delete with type and key."
                    )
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
                    confirm_threshold = max(
                        MEMORY_DELETE_CONFIRM_THRESHOLD,
                        MEMORY_DELETE_MIN_SCORE,
                    )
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
                            success = mem_store.mark_deleted(
                                state.user_id, mtype, key, reason="model_action",
                            )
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
                out.handled_turn_early = True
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
            out.handled_turn_early = True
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
                    wants_detail = bool(re.search(
                        r"\b(detailed|detail|full|summary|digest|report)\b", q_norm,
                    ))
                    if wants_detail:
                        today_items = mem_store.list_today(state.user_id, max_items=10)
                        provisional_items = mem_store.list_today_provisional(
                            state.user_id, max_items=10,
                        )
                        user_label = _get_user_label(state)
                        day = datetime.now().strftime("%Y-%m-%d")
                        daily_entries = mem_store.list_daily_summaries(state.user_id, day=day)
                        daily_values = [
                            str(e.get("value", "")).strip()
                            for e in daily_entries if e.get("value")
                        ]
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
            out.handled_turn_early = True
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
                            f"{i}. [{it.get('mtype','note')}] {it.get('key','')}: "
                            f"{it.get('value','')} (score={score:.3f})"
                        )
                    reply = "\n".join(lines)
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_rag_debug")
            out.handled_turn_early = True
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
            out.handled_turn_early = True
            break

        elif a.type == "MEMORY_INDEX_STATE_USER":
            if not is_protected_user(state.user_id):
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
            out.handled_turn_early = True
            break

        elif a.type == "MEMORY_RAG_REBUILD":
            if not is_protected_user(state.user_id):
                reply = "That command is restricted."
            elif not RAG_ENABLED:
                reply = "RAG is disabled right now."
            else:
                user_id = a.payload.get("user_id") or state.user_id
                state.pending_rag_rebuild = {"user_id": user_id}
                reply = f"This will rebuild the RAG index for {user_id}. Proceed?"
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_rag_rebuild")
            out.handled_turn_early = True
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
            out.handled_turn_early = True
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
                        lines.append(
                            f"{i}. [{it.get('mtype','note')}] "
                            f"{it.get('key','')}: {it.get('value','')}"
                        )
                    lines.append("Say 'approve memory #<number>' or 'reject memory #<number>'.")
                    reply = "\n".join(lines)
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_list_provisional")
            out.handled_turn_early = True
            break

        elif a.type in PROVISIONAL_MEMORY_ACTION_TYPES:
            # Delegated to runtime/text_turn/_nlu_actions.py — all seven
            # MEMORY_APPROVE* / MEMORY_REJECT* variants share identical
            # surrounding code (lookup + status flip + history + log).
            prov_reply = handle_provisional_memory_action(
                a,
                text=text,
                state=state,
                mem_store=mem_store,
                add_turn_to_history=add_turn_to_history,
            )
            if prov_reply is not None:
                reply = prov_reply
                out.handled_turn_early = True
                break

        elif a.type == "MEMORY_VACUUM":
            kept = mem_store.vacuum_user(
                state.user_id, keep_deleted=False, keep_provisional=True,
            )
            reply = f"Memory storage compacted. Kept {kept} items."
            add_turn_to_history(text, reply)
            print("\n[NLU] name=memory_vacuum")
            out.handled_turn_early = True
            break

        elif a.type == "SET_CHAT":
            mode = a.payload.get("mode")
            if mode in {"local", "cloud", "auto"}:
                state.chat_mode = mode

        elif a.type == "SET_STT":
            mode = a.payload.get("mode")
            if mode in {"local", "cloud"} and mode != state.stt_mode:
                if set_stt_callback is not None:
                    out.stt = set_stt_callback(out.stt, mode)
                state.stt_mode = mode

        elif a.type == "SLEEP":
            out.should_sleep_nlu = True

        elif a.type == "EXIT":
            out.should_exit_nlu = True

    out.reply = reply
    return out


__all__ = ["dispatch_nlu_actions", "NLUDispatchResult"]
