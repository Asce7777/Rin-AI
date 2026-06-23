"""NLU action dispatch submodule.

Currently this module owns the provisional-memory management actions (the
repetitive ``MEMORY_APPROVE*`` / ``MEMORY_REJECT*`` family). These all share
the same shape: look up items in ``state.pending_provisional_list``, flip
their status via :class:`MemoryStore`, build a reply string, append to
history, and log an NLU trace line.

Pulling them out of ``_core.process_text_turn`` shrinks the giant
``for a in nlu.actions:`` loop and gives us a single dispatch table to
unit-test.

Non-provisional action handlers (``SET_CHAT``, ``SET_STT``, ``SLEEP``,
``EXIT``, ``MEMORY_DELETE_FUZZY``, ``VOICE_ENROLL``, ``MEMORY_TOGGLE``, ...)
remain inline for now because they mutate a lot of closure-scoped state in
``_core`` (stt handle, audio callbacks, voice enrollment buffers, etc.)
that isn't easy to pass through without a larger refactor.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from contracts import RuntimeState
from memory import MemoryStore


PROVISIONAL_MEMORY_ACTION_TYPES = frozenset(
    {
        "MEMORY_APPROVE",
        "MEMORY_REJECT",
        "MEMORY_APPROVE_ALL",
        "MEMORY_REJECT_ALL",
        "MEMORY_APPROVE_LIST",
        "MEMORY_REJECT_LIST",
        "MEMORY_APPROVE_REJECT_LIST",
    }
)

AddTurnFn = Callable[[str, str], None]


def _not_loaded_reply() -> str:
    return (
        "I don't have any provisional memories loaded. "
        "Say 'list provisional memories' first."
    )


def _index_missing_reply() -> str:
    return (
        "I couldn't find that provisional memory. "
        "Say 'list provisional memories' first."
    )


def handle_provisional_memory_action(
    action: Any,
    *,
    text: str,
    state: RuntimeState,
    mem_store: MemoryStore,
    add_turn_to_history: AddTurnFn,
) -> Optional[str]:
    """Dispatch a provisional-memory action.

    Returns the user-facing reply string if ``action.type`` is one of the
    provisional-memory action types, otherwise returns ``None`` so the
    caller can fall through to the rest of its dispatch chain.

    Side effects:
    * Mutates ``mem_store`` (set_status / mark_deleted).
    * Calls ``add_turn_to_history(text, reply)``.
    * Prints the matching ``[NLU] name=...`` trace line (for parity with
      the pre-extraction inline handlers).
    """
    a_type = action.type
    if a_type not in PROVISIONAL_MEMORY_ACTION_TYPES:
        return None

    payload = getattr(action, "payload", {}) or {}
    items = state.pending_provisional_list or []

    reply = ""
    log_name = ""

    if a_type == "MEMORY_APPROVE":
        idx = int(payload.get("index", 0))
        if idx <= 0 or idx > len(items):
            reply = _index_missing_reply()
        else:
            it = items[idx - 1]
            ok = mem_store.set_status(
                state.user_id,
                it.get("mtype", ""),
                it.get("key", ""),
                status="confirmed",
                reason="user_approved",
            )
            reply = "Approved." if ok else "I couldn't approve that memory."
        log_name = "memory_approve"

    elif a_type == "MEMORY_REJECT":
        idx = int(payload.get("index", 0))
        if idx <= 0 or idx > len(items):
            reply = _index_missing_reply()
        else:
            it = items[idx - 1]
            ok = mem_store.mark_deleted(
                state.user_id,
                it.get("mtype", ""),
                it.get("key", ""),
                reason="provisional_rejected",
            )
            reply = "Rejected." if ok else "I couldn't reject that memory."
        log_name = "memory_reject"

    elif a_type == "MEMORY_APPROVE_ALL":
        if not items:
            reply = _not_loaded_reply()
        else:
            ok_count = 0
            for it in items:
                ok = mem_store.set_status(
                    state.user_id,
                    it.get("mtype", ""),
                    it.get("key", ""),
                    status="confirmed",
                    reason="user_approved_all",
                )
                if ok:
                    ok_count += 1
            reply = f"Approved {ok_count} provisional memories."
        log_name = "memory_approve_all"

    elif a_type == "MEMORY_REJECT_ALL":
        if not items:
            reply = _not_loaded_reply()
        else:
            ok_count = 0
            for it in items:
                ok = mem_store.mark_deleted(
                    state.user_id,
                    it.get("mtype", ""),
                    it.get("key", ""),
                    reason="provisional_rejected_all",
                )
                if ok:
                    ok_count += 1
            reply = f"Rejected {ok_count} provisional memories."
        log_name = "memory_reject_all"

    elif a_type == "MEMORY_APPROVE_LIST":
        indices = payload.get("indices", []) or []
        if not items:
            reply = _not_loaded_reply()
        else:
            ok_count = 0
            for idx in indices:
                if idx <= 0 or idx > len(items):
                    continue
                it = items[idx - 1]
                ok = mem_store.set_status(
                    state.user_id,
                    it.get("mtype", ""),
                    it.get("key", ""),
                    status="confirmed",
                    reason="user_approved_list",
                )
                if ok:
                    ok_count += 1
            reply = f"Approved {ok_count} provisional memories."
        log_name = "memory_approve_list"

    elif a_type == "MEMORY_REJECT_LIST":
        indices = payload.get("indices", []) or []
        if not items:
            reply = _not_loaded_reply()
        else:
            ok_count = 0
            for idx in indices:
                if idx <= 0 or idx > len(items):
                    continue
                it = items[idx - 1]
                ok = mem_store.mark_deleted(
                    state.user_id,
                    it.get("mtype", ""),
                    it.get("key", ""),
                    reason="provisional_rejected_list",
                )
                if ok:
                    ok_count += 1
            reply = f"Rejected {ok_count} provisional memories."
        log_name = "memory_reject_list"

    elif a_type == "MEMORY_APPROVE_REJECT_LIST":
        approve = payload.get("approve", []) or []
        reject = payload.get("reject", []) or []
        if not items:
            reply = _not_loaded_reply()
        else:
            approved = 0
            rejected = 0
            for idx in approve:
                if idx <= 0 or idx > len(items):
                    continue
                it = items[idx - 1]
                ok = mem_store.set_status(
                    state.user_id,
                    it.get("mtype", ""),
                    it.get("key", ""),
                    status="confirmed",
                    reason="user_approved_mixed",
                )
                if ok:
                    approved += 1
            for idx in reject:
                if idx <= 0 or idx > len(items):
                    continue
                it = items[idx - 1]
                ok = mem_store.mark_deleted(
                    state.user_id,
                    it.get("mtype", ""),
                    it.get("key", ""),
                    reason="provisional_rejected_mixed",
                )
                if ok:
                    rejected += 1
            reply = f"Approved {approved}, rejected {rejected} provisional memories."
        log_name = "memory_approve_reject_list"

    add_turn_to_history(text, reply)
    print(f"\n[NLU] name={log_name}")
    return reply


__all__ = [
    "PROVISIONAL_MEMORY_ACTION_TYPES",
    "handle_provisional_memory_action",
]
