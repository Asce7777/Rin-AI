"""Explicit personal organization tools; ownership comes from the runtime."""
from tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolSchema
from runtime.organizer import get_organizer_store


def _required(args: dict, name: str) -> str:
    value = str(args.get(name) or "").strip()
    if not value:
        raise ValueError(f"{name} is required for this action.")
    return value


def _manage(kind: str, args: dict, ctx: ToolContext) -> dict:
    store, user_id = get_organizer_store(), ctx.user_id or ""
    action = args.get("action")
    if action in {"save", "add"}:
        row = store.save(user_id=user_id, kind=kind, title=_required(args, "title"),
                         text=args.get("text"), item_id=str(args.get("id") or ""))
        return {"action": "saved", "item": {key: value for key, value in row.items() if key != "body"}}
    if action == "read":
        row = store.get(user_id=user_id, kind=kind, item_id=_required(args, "id"))
        offset, max_chars = args.get("offset", 0), args.get("max_chars", 2000)
        total = len(row["body"])
        if offset > total:
            raise ValueError("Read offset exceeds the saved text length.")
        end = min(offset + max_chars, total)
        return {"action": "read", "item": {**row, "body": row["body"][offset:end]},
                "offset": offset, "total_chars": total, "truncated": end < total,
                "next_offset": end if end < total else None}
    if action == "list":
        limit, page = args.get("limit", 10), args.get("page", 1)
        rows = store.find(user_id=user_id, kind=kind, query=str(args.get("query") or ""),
                          status=str(args.get("status", "open" if kind == "task" else "all")),
                          limit=limit, offset=(page - 1) * limit)
        return {"action": "list", "items": [
            {"id": row["id"], "title": row["title"], "preview": row["body"][:240], "status": row["status"]}
            for row in rows[:limit]
        ], "truncated": len(rows) > limit, "page": page, "next_page": page + 1 if len(rows) > limit else None}
    if kind == "task" and action in {"complete", "reopen"}:
        row = store.set_task_status(
            user_id=user_id, item_id=_required(args, "id"), status="completed" if action == "complete" else "open",
        )
        return {"action": action, "item": {key: value for key, value in row.items() if key != "body"}}
    raise ValueError("Unsupported organizer action.")


def _summary(data: dict) -> str:
    if data["action"] == "list":
        return "; ".join(f"{row['title']} ({row['status']})" for row in data["items"]) or "No matching items."
    row = data["item"]
    if data["action"] == "read":
        more = f" (continued at offset {data['next_offset']})" if data["truncated"] else ""
        return f"{row['title']}{more}: {row['body']}"
    return f"{data['action'].capitalize()}: {row['title']}."


def _delete(args: dict, ctx: ToolContext) -> dict:
    get_organizer_store().delete(user_id=ctx.user_id or "", kind=_required(args, "kind"), item_id=_required(args, "id"))
    return {"deleted": True, "id": args["id"]}


def register_productivity_tools(registry: ToolRegistry) -> None:
    registry.register(ToolDefinition(
        schema=ToolSchema(name="save_note", side_effects=True,
            description="Save a personal note when the user requests it. Supply title/text; optionally id to update a note found by query_saved_items. Do not silently save conversation.",
            args_schema={"type": "object", "additionalProperties": False, "properties": {
                "title": {"type": "string", "maxLength": 200},
                "text": {"type": "string", "maxLength": 8000}, "id": {"type": "string"},
            }, "required": ["title", "text"]}),
        handler=lambda args, ctx: _manage("note", {**args, "action": "save"}, ctx), summarize=_summary,
    ))
    registry.register(ToolDefinition(
        schema=ToolSchema(name="manage_tasks", side_effects=True,
            description="Change the user's persistent to-do list. Add requires title (text optional); optional id updates a task. Updates preserve existing details when text is omitted; explicit text='' clears them. Complete/reopen require an id from query_saved_items. Tasks do not notify; use set_reminder for alarms.",
            args_schema={
                "type": "object", "additionalProperties": False,
                "properties": {
                    "action": {"type": "string", "enum": ["add", "complete", "reopen"]},
                    "id": {"type": "string"}, "title": {"type": "string", "maxLength": 200},
                    "text": {"type": "string", "maxLength": 8000},
                }, "required": ["action"],
            }),
        handler=lambda args, ctx: _manage("task", args, ctx), summarize=_summary,
    ))
    registry.register(ToolDefinition(
        schema=ToolSchema(name="query_saved_items",
            description="Find the user's notes or tasks. Set kind=note/task; optional literal query filters title/text. Tasks default to open; status=all includes completed. Lists accept limit and page (default 1); follow next_page with the same query/limit. Supply an exact id to read text in pages: offset defaults to 0, max_chars to 2000 (max 2500); follow next_offset until null. Results provide ids for updates/deletion.",
            args_schema={"type": "object", "additionalProperties": False, "properties": {
                "kind": {"type": "string", "enum": ["note", "task"]}, "id": {"type": "string"},
                "query": {"type": "string", "maxLength": 200},
                "status": {"type": "string", "enum": ["open", "completed", "all"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                "page": {"type": "integer", "minimum": 1, "maximum": 1000000},
                "offset": {"type": "integer", "minimum": 0, "maximum": 8000},
                "max_chars": {"type": "integer", "minimum": 1, "maximum": 2500},
            }, "required": ["kind"]}),
        handler=lambda args, ctx: _manage(args["kind"], {**args, "action": "read" if args.get("id") else "list"}, ctx),
        summarize=_summary,
    ))
    registry.register(ToolDefinition(
        schema=ToolSchema(name="delete_saved_item", requires_confirmation=True, side_effects=True,
            description="Delete one of the user's saved notes or tasks by its exact id, after confirmation.",
            args_schema={"type": "object", "additionalProperties": False, "properties": {
                "kind": {"type": "string", "enum": ["note", "task"]}, "id": {"type": "string"},
            }, "required": ["kind", "id"]}),
        handler=_delete, summarize=lambda _: "Deleted that saved item.",
    ))
