"""Channel/admin/tool permission checks for the Discord bot (audit REF-1).

The CLI assistant trusts whoever's at the keyboard; the Discord bot can't.
These helpers gate which guilds/channels are allowed to see the bot at all
(``allow_discord_context``), which Discord users can run privileged tool
calls (``allow_tools_for_discord*``), and what the canonical-ID protected
list looks like (``is_protected_canonical``).

Identity-link state (the ``link_voice`` confirmation flow) lives in
``discord_app.identity_link``; this module only does pure read-only checks.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from config import (
    DISCORD_ADMIN_USER_IDS,
    DISCORD_ALLOWED_CHANNELS,
    DISCORD_ALLOWED_GUILDS,
    DISCORD_USE_VOICE_ID,
    IDENTITY_PROTECTED_IDS,
)

if TYPE_CHECKING:
    import discord  # type: ignore
    from contracts import RuntimeState
    from runtime.identity import IdentityMap


def parse_id_list(values: list[str]) -> set[str]:
    """Strip and deduplicate a list of stringly-typed IDs from config."""
    return {v.strip() for v in values if str(v).strip()}


# Resolved once at import time — these are config snapshots.
ALLOWED_CHANNELS: set[str] = parse_id_list(DISCORD_ALLOWED_CHANNELS)
ALLOWED_GUILDS: set[str] = parse_id_list(DISCORD_ALLOWED_GUILDS)
ADMIN_USER_IDS: set[str] = parse_id_list(DISCORD_ADMIN_USER_IDS)
PROTECTED_IDS: set[str] = {
    str(v).strip().lower()
    for v in IDENTITY_PROTECTED_IDS
    if str(v).strip()
}


def is_protected_canonical(canonical_id: str) -> bool:
    """True if ``canonical_id`` is in the protected list (case-insensitive)."""
    return (canonical_id or "").strip().lower() in PROTECTED_IDS


def allow_discord_context(message: "discord.Message") -> bool:
    """Gate every interaction to the configured guild/channel allowlists.

    Empty allowlist = "no restriction" so dev environments still work
    when nothing's configured.
    """
    if message.guild and ALLOWED_GUILDS:
        if str(message.guild.id) not in ALLOWED_GUILDS:
            return False
    if message.channel and ALLOWED_CHANNELS:
        if str(message.channel.id) not in ALLOWED_CHANNELS:
            return False
    return True


def allow_tools_for_discord(
    state: "RuntimeState",
    discord_user_id: str,
    *,
    identity: "IdentityMap",
) -> bool:
    """Allow privileged tools only for verified-voice admins.

    When ``DISCORD_USE_VOICE_ID`` is on we additionally require the live
    voice match to be above threshold *and* resolved to the same canonical
    ID as the discord-side resolver — this prevents spoofing by typing in
    someone else's voice channel.
    """
    if str(discord_user_id) not in ADMIN_USER_IDS:
        return False
    if not DISCORD_USE_VOICE_ID:
        return True
    score = state.recognized_voice_score
    threshold = state.recognized_voice_threshold
    canonical = identity.resolve(transport="discord", discord_user_id=str(discord_user_id))
    return (
        score is not None
        and threshold is not None
        and score >= threshold
        and state.user_id == canonical
    )


def allow_tools_for_discord_text(state: "RuntimeState", discord_user_id: str) -> bool:
    """Text-only commands cannot verify voice; allow admin-only tools here."""
    return str(discord_user_id) in ADMIN_USER_IDS


__all__ = (
    "ADMIN_USER_IDS",
    "ALLOWED_CHANNELS",
    "ALLOWED_GUILDS",
    "PROTECTED_IDS",
    "allow_discord_context",
    "allow_tools_for_discord",
    "allow_tools_for_discord_text",
    "is_protected_canonical",
    "parse_id_list",
)
