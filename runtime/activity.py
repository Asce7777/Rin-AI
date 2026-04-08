"""Discord Rich Presence / activity awareness for Rin.

Reads what games users are playing, what they're listening to, etc.
from Discord's activity API and formats it for LLM context injection.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    import discord
except ImportError:
    discord = None  # type: ignore


def get_user_activity(member) -> Optional[Dict[str, Any]]:
    """Extract game/activity info from a Discord Member's Rich Presence.

    Returns a dict like {"type": "playing", "name": "Elden Ring", "details": "..."} or None.
    """
    if not hasattr(member, "activities"):
        return None
    for activity in member.activities:
        if activity.type == discord.ActivityType.playing:
            return {
                "type": "playing",
                "name": activity.name,
                "details": getattr(activity, "details", None),
                "state": getattr(activity, "state", None),
            }
        if activity.type == discord.ActivityType.streaming:
            return {
                "type": "streaming",
                "name": activity.name,
                "details": getattr(activity, "details", None),
            }
        if activity.type == discord.ActivityType.listening:
            return {
                "type": "listening",
                "name": activity.name,
            }
        if activity.type == discord.ActivityType.watching:
            return {
                "type": "watching",
                "name": activity.name,
            }
    return None


def get_channel_activities(voice_client) -> Dict[str, Dict[str, Any]]:
    """Get activities for all members in the voice channel.

    Returns {display_name: activity_dict} for members with activities.
    """
    activities: Dict[str, Dict[str, Any]] = {}
    try:
        channel = voice_client.channel
        if channel is None:
            return activities
        for member in channel.members:
            if member.bot:
                continue
            activity = get_user_activity(member)
            if activity:
                name = member.display_name or member.name
                activities[name] = activity
    except Exception:
        pass
    return activities


def format_activity_context(activities: Dict[str, Dict[str, Any]]) -> str:
    """Format all users' activities into a string for LLM context."""
    if not activities:
        return ""
    lines = []
    for user, act in activities.items():
        atype = act.get("type", "")
        name = act.get("name", "")
        details = act.get("details", "")
        if atype == "playing":
            line = f"{user} is currently playing {name}"
            if details:
                line += f" ({details})"
        elif atype == "streaming":
            line = f"{user} is streaming {name}"
        elif atype == "listening":
            line = f"{user} is listening to {name}"
        elif atype == "watching":
            line = f"{user} is watching {name}"
        else:
            continue
        lines.append(line)
    return "; ".join(lines) if lines else ""
