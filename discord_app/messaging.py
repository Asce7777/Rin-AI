"""Message-chunking + send helpers for Discord.

Extracted from `discord_bot.py` so any future submodule (commands, voice,
memory admin, ...) can import the send helpers without pulling the whole
bot module. The functions here never touch global state; they only know
how to chunk a long string and push it to a given channel.
"""
from __future__ import annotations

from typing import List

import discord


def split_discord_message(text: str, limit: int = 2000) -> List[str]:
    """Split *text* into chunks that fit inside a single Discord message.

    Prefers breaking on paragraph boundaries, then newlines, then spaces,
    falling back to a hard cut when none of the above are present in the
    current window.
    """
    s = (text or "").strip()
    if not s:
        return []
    if len(s) <= limit:
        return [s]
    parts: List[str] = []
    remaining = s
    while remaining:
        if len(remaining) <= limit:
            parts.append(remaining)
            break
        cut = remaining.rfind("\n\n", 0, limit)
        if cut == -1:
            cut = remaining.rfind("\n", 0, limit)
        if cut == -1:
            cut = remaining.rfind(" ", 0, limit)
        if cut == -1:
            cut = limit
        chunk = remaining[:cut].rstrip()
        parts.append(chunk)
        remaining = remaining[cut:].lstrip()
    return parts


async def send_discord_message(channel: "discord.abc.Messageable", text: str) -> None:
    """Send *text* to *channel*, splitting on 2000-char Discord limit."""
    for part in split_discord_message(text):
        await channel.send(part)
