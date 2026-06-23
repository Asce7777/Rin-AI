"""Mutable, process-wide flags for the Discord bot (audit REF-1).

Two simple booleans — ``sleep_log_enabled`` and ``game_mode_active`` —
get read/written from multiple places (the voice router, the screen
awareness thread, and several `!`-commands). They used to live as
top-level ``global`` variables in ``discord_bot.py``, but extracting the
commands into sibling modules required a shared container so each side
could mutate the same value.

Wrap them in attributes on a single ``BotFlags`` instance so callers
read ``FLAGS.sleep_log_enabled`` / write ``FLAGS.game_mode_active = True``.
That keeps the underlying object identity stable across imports — the
``from foo import bar`` rebinding pitfall doesn't apply since callers
mutate attributes, not the binding itself.
"""
from __future__ import annotations

from dataclasses import dataclass

from config import DISCORD_SLEEP_LOG, SCREEN_GAME_MODE


@dataclass
class BotFlags:
    """Mutable container for runtime toggles shared across modules."""

    sleep_log_enabled: bool = bool(DISCORD_SLEEP_LOG)
    game_mode_active: bool = bool(SCREEN_GAME_MODE)


# Singleton — every consumer imports this exact instance.
FLAGS: BotFlags = BotFlags()


__all__ = ("BotFlags", "FLAGS")
