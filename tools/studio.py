"""Rin's video studio in conversation: how her videos are doing, and asking for a new one.

Two owner-only tools over ``studio``. Like the job tools they need a known local
user or a private Discord message from an authorized account. Asking for a video
only queues it: filming stays inside the daily budget set on the Studio page, and
nothing is posted without the approval that page asks for.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolSchema
from tools.transport_context import tool_owner

MAX_ROWS = 8
RESULT_BUDGET = 3400
PAGE_HINT = "Open Rin's Studio page."


def _row(episode: dict) -> dict:
    item = {"title": str(episode.get("title") or episode.get("premise") or "not written yet")[:120],
            "state": episode["state"], "detail": str(episode.get("detail") or "")[:260]}
    if episode.get("score") is not None:
        item["first_day_score"] = round(float(episode["score"]), 2)
    return item


def studio_status(root) -> dict:
    """Counts, today's spending, what waits for the user, and the most recent videos."""
    from studio import settings, youtube
    from studio.store import StudioStore, day_start
    store, chosen = StudioStore(root), settings.load(root)
    channel = youtube.connected(root)
    counts = store.counts()
    result = {"in_the_works": counts["works"], "needs_you": counts["needs_you"], "posted": counts["live"],
              "spent_today_usd": round(store.spent(since=day_start()), 2), "daily_budget_usd": chosen["daily_budget_usd"],
              "cost_per_video_usd": settings.video_cost(chosen), "makes_videos_on_her_own": chosen["auto"],
              "asks_before_posting": chosen["ask_before_posting"], "youtube_channel": (channel or {}).get("title"),
              "missing_setup": [item["key"] for item in settings.setup(root, youtube_connected=channel is not None)],
              "recent": [_row(episode) for episode in store.list(limit=MAX_ROWS)]}
    if counts["needs_you"] or result["missing_setup"]:
        result["next_step"] = PAGE_HINT
    while len(json.dumps(result, ensure_ascii=False)) > RESULT_BUDGET and result["recent"]:
        result["recent"].pop()
    return result


def make_video(root, premise: str = "") -> dict:
    """Queue one video and start the studio worker. Filming is still bound by the daily budget."""
    from studio import launch, settings
    from studio.store import StudioStore, day_start
    store, chosen = StudioStore(root), settings.load(root)
    from studio.pipeline import next_kind
    episode_id = store.request(premise, requested_by="you", kind=next_kind(store, chosen))
    try:
        worker = "started" if launch.ensure_worker(root) else "already_running"
    except Exception:
        worker = "not_started"          # the request is saved; the Studio page starts the worker
    left = max(0.0, chosen["daily_budget_usd"] - store.spent(since=day_start()))
    return {"queued_video": episode_id, "cost_estimate_usd": settings.video_cost(chosen),
            "budget_left_today_usd": round(left, 2), "worker": worker,
            "posting": "waits for the user's approval on the Studio page" if chosen["ask_before_posting"]
            else "posted automatically when finished",
            "missing_setup": [item["key"] for item in settings.setup(root)]}


def _status_summary(data: dict) -> str:
    return f"{data['in_the_works']} in the works, {data['needs_you']} need the user, {data['posted']} posted."


def _make_summary(data: dict) -> str:
    text = f"Video {data['queued_video']} queued (about ${data['cost_estimate_usd']:.2f}); queued is not posted."
    if data["missing_setup"]:
        text += " Setup is incomplete; see Rin's Studio page."
    return text


def register_studio_tools(registry: ToolRegistry, *, root=None, enabled: bool | None = None) -> None:
    import config
    if enabled is None:
        enabled = config.STUDIO_TOOLS_ENABLED
    if not enabled:
        return
    project = Path(root) if root is not None else Path(__file__).resolve().parent.parent

    def invoke(operation: str, args: dict[str, Any], ctx: ToolContext):
        tool_owner(ctx)
        try:
            if operation == "make":
                return make_video(project, str(args.get("premise") or ""))
            return studio_status(project)
        except Exception:
            # Storage errors can include local paths.
            raise RuntimeError("Rin's video studio is unavailable on this computer right now.") from None

    def definition(name, operation, description, properties, summarize):
        return ToolDefinition(
            schema=ToolSchema(name=name, description=description,
                              args_schema={"type": "object", "properties": properties, "required": [],
                                           "additionalProperties": False},
                              side_effects=operation == "make"),
            handler=lambda args, ctx: invoke(operation, args, ctx), summarize=summarize)

    registry.register_many([
        definition("video_studio_status", "status",
                   "Rin's story-video studio: videos in the works, waiting for the user, posted, their first-day "
                   "scores, and today's spending against the budget.", {}, _status_summary),
        definition("make_video", "make",
                   "Queue one short story video in Rin's studio. Filming costs money within the user's daily budget. "
                   "Use only when the user explicitly asked for a video to be made. Queued is not posted.",
                   {"premise": {"type": "string", "maxLength": 600, "default": ""}}, _make_summary),
    ], plugin=True)
