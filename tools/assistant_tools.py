# tools/assistant_tools.py
"""Reminder tools (set / list / cancel) backed by the persistent agenda store.

These give the LLM real follow-through: a reminder set here survives
restarts and is announced out loud by the agenda loop (`runtime/agenda.py`)
when it comes due — unlike the old in-process ``set_timer`` which evaporated
on exit.
"""
from __future__ import annotations

from typing import Any, Dict, List

from tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolSchema


def _store():
    from runtime.agenda import get_reminder_store
    return get_reminder_store()


def _user_id(ctx: ToolContext) -> str:
    return getattr(ctx, "user_id", None) or "default"


def _set_reminder(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    from runtime.agenda import compute_due_ts, format_due
    text = str(args.get("text", "")).strip()
    if not text:
        raise ValueError("reminder text is required")
    due_ts = compute_due_ts(
        in_minutes=args.get("in_minutes"),
        at=str(args.get("at", "")),
    )
    rem = _store().add_reminder(user_id=_user_id(ctx), text=text, due_ts=due_ts)
    rem["due_human"] = format_due(due_ts)
    return rem


def _list_reminders(args: Dict[str, Any], ctx: ToolContext) -> List[Dict[str, Any]]:
    from runtime.agenda import format_due
    rows = _store().list_pending(user_id=_user_id(ctx))
    return [
        {"id": r["id"], "text": r["text"], "due": format_due(r["due_ts"])}
        for r in rows
    ]


def _summarize_list(data: List[Dict[str, Any]]) -> str:
    if not data:
        return "no pending reminders"
    return "; ".join(f"{r['text']} ({r['due']})" for r in data[:5])


def _cancel_reminder(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    n = _store().cancel(
        reminder_id=str(args.get("id", "")),
        match_text=str(args.get("text", "")),
        user_id=_user_id(ctx),
    )
    if n == 0:
        raise ValueError("no matching pending reminder found")
    return {"cancelled": n}


def register_assistant_tools(registry: ToolRegistry) -> None:
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="set_reminder",
            description="Set a persistent reminder that Rin announces out loud when due. Give in_minutes OR at ('HH:MM' 24h).",
            args_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "What to remind the user about."},
                    "in_minutes": {"type": "number", "description": "Minutes from now."},
                    "at": {"type": "string", "description": "Local time as HH:MM (24h)."},
                },
                "required": ["text"],
            },
            requires_confirmation=False,
            side_effects=True,
        ),
        handler=_set_reminder,
        summarize=lambda d: f"reminder set: \"{d['text']}\" {d['due_human']}",
    ))
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="list_reminders",
            description="List the user's pending reminders.",
            args_schema={"type": "object", "properties": {}},
            requires_confirmation=False,
            side_effects=False,
        ),
        handler=_list_reminders,
        summarize=_summarize_list,
    ))
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="cancel_reminder",
            description="Cancel a pending reminder by id or by matching its text.",
            args_schema={
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "text": {"type": "string"},
                },
            },
            requires_confirmation=False,
            side_effects=True,
        ),
        handler=_cancel_reminder,
        summarize=lambda d: f"cancelled {d['cancelled']} reminder(s)",
    ))
