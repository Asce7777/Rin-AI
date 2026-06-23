"""Identity-link helpers for the Discord bot (audit REF-1).

The ``link_voice`` / ``link_user`` family of commands needs a tiny
two-step "did you mean it?" handshake: the first call stages a pending
canonical-id link with a TTL, the second confirms it. This module owns
the state for that handshake plus the small string-normalization helpers
used across linking commands.

Kept off the bot module so the link-command module can be extracted
without dragging the whole bot file along.
"""
from __future__ import annotations

import re
import time
from typing import Dict, Tuple

import discord


# discord_user_id -> (target_canonical_id, expires_at_epoch).
# Module-level dict so multiple link-command handlers share state.
_pending_link_confirm: Dict[str, Tuple[str, float]] = {}


def normalize_canonical_id(raw: str) -> str:
    """Canonical user id sanitizer.

    Strips control chars, collapses whitespace, and trims. Doesn't
    lowercase — canonical IDs preserve case for display purposes.
    """
    s = (raw or "").strip()
    s = re.sub(r"[\x00-\x1F\x7F]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def normalize_discord_id(raw: str) -> str:
    """Pull the digits out of an arbitrary "discord:<id>" / "<id>" string."""
    s = (raw or "").strip()
    s = re.sub(r"^discord\s*:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\D", "", s)
    return s


def discord_user_label(user: "discord.abc.User") -> str:
    """Best-effort human label for a discord user.

    Falls back through ``display_name -> global_name -> name -> id``.
    """
    for attr in ("display_name", "global_name", "name"):
        val = getattr(user, attr, None)
        if val:
            return str(val)
    return str(getattr(user, "id", ""))


def check_link_confirm(discord_user_id: str, target_canonical: str) -> bool:
    """True if there's a still-fresh pending confirmation matching the
    given target canonical id.

    Expired entries are evicted on read so the dict can't grow forever.
    """
    key = str(discord_user_id)
    pending = _pending_link_confirm.get(key)
    if not pending:
        return False
    canon, exp = pending
    if time.time() > exp:
        _pending_link_confirm.pop(key, None)
        return False
    return canon == target_canonical


def set_link_confirm(
    discord_user_id: str,
    target_canonical: str,
    ttl_s: float = 60.0,
) -> None:
    """Stage a pending link confirmation for the next ``ttl_s`` seconds."""
    _pending_link_confirm[str(discord_user_id)] = (
        target_canonical,
        time.time() + ttl_s,
    )


def clear_link_confirm(discord_user_id: str) -> None:
    """Drop any pending confirmation for ``discord_user_id``."""
    _pending_link_confirm.pop(str(discord_user_id), None)


__all__ = (
    "check_link_confirm",
    "clear_link_confirm",
    "discord_user_label",
    "normalize_canonical_id",
    "normalize_discord_id",
    "set_link_confirm",
)
