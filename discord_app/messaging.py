"""Message-chunking + send helpers for Discord.

Extracted from `discord_bot.py` so any future submodule (commands, voice,
memory admin, ...) can import the send helpers without pulling the whole
bot module. The functions here never touch global state; they only know
how to chunk a long string and push it to a given channel.
"""
from __future__ import annotations

import re
from typing import Any, List, Optional

import discord


def addressed_text(message: Any, bot_user: Any, command_prefix: str = "!") -> Optional[str]:
    """Return a chat request addressed to Rin, or None for commands/ambient chat."""
    text = (message.content or "").strip()
    if not text or bot_user is None or message.author.bot:
        return None
    if command_prefix and text.startswith(command_prefix):
        return None
    reference = getattr(message, "reference", None)
    replied_author = getattr(getattr(reference, "resolved", None), "author", None)
    addressed = (
        message.guild is None
        or any(getattr(user, "id", None) == bot_user.id for user in message.mentions)
        or getattr(replied_author, "id", None) == bot_user.id
    )
    display = getattr(bot_user, "display_name", None) or bot_user.name
    if display:
        display_pattern = rf"^@{re.escape(display)}(?=\s|[,:!?]|$)[\s,:]*"
        if re.match(display_pattern, text, re.IGNORECASE):
            addressed = True
            text = re.sub(display_pattern, "", text, flags=re.IGNORECASE).strip()
        for role in message.role_mentions:
            if role and str(role.name).strip().casefold() == str(display).strip().casefold():
                addressed = True
                text = re.sub(rf"<@&{role.id}>", "", text).strip()
    if not addressed:
        return None
    text = re.sub(rf"<@!?{bot_user.id}>", "", text).strip()
    return text or None


def split_discord_message(text: str, limit: int = 2000) -> List[str]:
    """Split *text* into chunks that fit inside a single Discord message.

    Long fenced blocks are closed and reopened with their language intact.
    Code whitespace is never stripped; long lines are hard-split only when
    necessary. Outside code, prefer paragraphs, newlines, then word boundaries.
    Whitespace-only exterior chunks are omitted because Discord rejects them.

    A positive integer limit is required. If a fence header and even one
    content character cannot fit with a closing fence, raise ValueError.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("Discord message limit must be a positive integer")
    s = text or ""
    if not s.strip():
        return []
    if len(s) <= limit:
        return [s]

    parts: List[str] = []

    def add_prose(prose: str) -> None:
        while prose:
            cut = min(len(prose), limit)
            if len(prose) > limit:
                window = prose[:limit]
                for separator in ("\n\n", "\n", " "):
                    boundary = window.rfind(separator)
                    if boundary >= 0:
                        cut = boundary + len(separator)
                        break
            chunk, prose = prose[:cut], prose[cut:]
            if chunk.strip():
                parts.append(chunk)

    def add_code(header: str, fence: str, body: str) -> None:
        if not header.endswith("\n"):
            header += "\n"
        available = limit - len(header) - len(fence)
        if available < 0 or (body and available < 1):
            raise ValueError("Discord message limit is too small for this code fence")
        if not body:
            parts.append(header + fence)
            return
        while body:
            # A closing fence must start on its own line. A newline already
            # present in the payload counts toward the budget only once.
            window = body[:available]
            boundary = window.rfind("\n")
            cut = boundary + 1 if boundary >= 0 else min(len(body), available - 1)
            if cut <= 0:
                raise ValueError("Discord message limit is too small for this code fence")
            chunk, body = body[:cut], body[cut:]
            separator = "" if chunk.endswith("\n") else "\n"
            parts.append(header + chunk + separator + fence)

    # Only line-oriented fences count; backticks inside a code string or an
    # inline span must not accidentally close/reopen the surrounding block.
    opener = re.compile(r"(?m)^[ \t]{0,3}(`{3,}|~{3,})([^\r\n`]*)(?:\r?\n|$)")
    position = 0
    while opening := opener.search(s, position):
        add_prose(s[position:opening.start()])
        fence = opening.group(1)
        closer = re.compile(
            rf"(?m)^[ \t]{{0,3}}{re.escape(fence[0])}{{{len(fence)},}}[ \t]*(?:\r?\n|$)"
        ).search(s, opening.end())
        end = closer.start() if closer else len(s)
        add_code(opening.group(0), fence, s[opening.end():end])
        position = closer.end() if closer else len(s)
    add_prose(s[position:])
    return parts


async def send_discord_message(channel: "discord.abc.Messageable", text: str) -> None:
    """Send *text* to *channel*, splitting on 2000-char Discord limit."""
    for part in split_discord_message(text):
        await channel.send(part, allowed_mentions=discord.AllowedMentions.none())
