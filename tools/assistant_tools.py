# tools/assistant_tools.py
"""Reminder tools (set / list / cancel) backed by the persistent agenda store.

Reminders survive restarts and use the originating delivery surface:
local reminders are spoken, while Discord reminders arrive by private DM.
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
        in_seconds=args.get("in_seconds"),
        at=str(args.get("at", "")),
    )
    rem = _store().add_reminder(user_id=_user_id(ctx), text=text, due_ts=due_ts,
                              surface=getattr(ctx, "surface", "local"))
    rem["due_human"] = format_due(due_ts)
    return rem


def _list_reminders(args: Dict[str, Any], ctx: ToolContext) -> List[Dict[str, Any]]:
    from runtime.agenda import format_due
    rows = _store().list_pending(user_id=_user_id(ctx), surface=getattr(ctx, "surface", "local"))
    return [
        {"id": r["id"], "text": r["text"], "due": format_due(r["due_ts"])}
        for r in rows
    ]


def _summarize_list(data: List[Dict[str, Any]]) -> str:
    if not data:
        return "no pending reminders"
    return "; ".join(f"{r['text']} ({r['due']})" for r in data[:5])


def _summarize_set(data: Dict[str, Any]) -> str:
    destination = " I'll send you a private DM." if data.get("surface", "").startswith("discord:") else " I'll remind you then."
    return f"Reminder set: \"{data['text']}\" {data['due_human']}.{destination}"


def _cancel_reminder(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    n = _store().cancel(
        reminder_id=str(args.get("id", "")),
        match_text=str(args.get("text", "")),
        user_id=_user_id(ctx),
        surface=getattr(ctx, "surface", "local"),
    )
    if n == 0:
        raise ValueError("no matching pending reminder found")
    return {"cancelled": n}


def _daily_briefing(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    from runtime.briefing import briefing_for_tool
    from tools.transport_context import tool_owner
    # Job-application details are only for the owner in private: this computer or their own DM.
    try:
        tool_owner(ctx)
        private = True
    except PermissionError:
        private = False
    return {"briefing": briefing_for_tool(_user_id(ctx), private=private)}


def register_assistant_tools(registry: ToolRegistry) -> None:
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="daily_briefing",
            description=(
                "The user's briefing right now: time, weather at home, today's reminders, open tasks, and "
                "where their job applications stand. Use for \"brief me\", \"what's my day look like\", or "
                "\"anything I should know\". Relay every fact it returns; don't add ones it doesn't."
            ),
            args_schema={"type": "object", "additionalProperties": False, "properties": {}, "required": []},
        ),
        handler=_daily_briefing,
        summarize=lambda data: data["briefing"],
    ))
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="set_reminder",
            description="Set a persistent reminder: spoken locally or sent by private DM for Discord. Give exactly one of in_minutes, in_seconds, or at (HH:MM or an ISO datetime).",
            args_schema={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "What to remind the user about."},
                    "in_minutes": {"type": "number", "description": "Minutes from now."},
                    "in_seconds": {"type": "number", "description": "Seconds from now (for short timers)."},
                    "at": {"type": "string", "description": "Local HH:MM for the next occurrence, or ISO date/time such as 2026-10-20T14:30. An explicit UTC offset is supported."},
                },
                "required": ["text"],
            },
            requires_confirmation=False,
            side_effects=True,
        ),
        handler=_set_reminder,
        summarize=_summarize_set,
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
