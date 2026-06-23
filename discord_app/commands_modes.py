"""Bot mode-toggle commands (audit REF-1).

``sleep_log_on``, ``sleep_log_off``, ``gamemode``. All three flip the
shared ``BotFlags`` singleton in ``discord_app.runtime_flags`` so the
voice router and screen-awareness thread see the change without needing
a re-import.
"""
from __future__ import annotations

from discord.ext import commands

from config import (
    SCREEN_CAPTURE_INTERVAL_SEC,
    SCREEN_GAME_CAPTURE_SEC,
    SCREEN_GAME_VISION_BACKEND,
    SCREEN_VISION_BACKEND,
)
from discord_app.permissions import ADMIN_USER_IDS
from discord_app.runtime_flags import FLAGS


def register_mode_commands(bot: commands.Bot) -> None:
    """Attach mode-toggle commands to ``bot``."""

    @bot.command(name="sleep_log_on")
    async def sleep_log_on(ctx: commands.Context):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        FLAGS.sleep_log_enabled = True
        await ctx.send("Sleep-mode transcript logging enabled.")

    @bot.command(name="sleep_log_off")
    async def sleep_log_off(ctx: commands.Context):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        FLAGS.sleep_log_enabled = False
        await ctx.send("Sleep-mode transcript logging disabled.")

    @bot.command(name="gamemode")
    async def gamemode_toggle(ctx: commands.Context, state: str = ""):
        """Toggle game mode for screen awareness (faster capture, cloud vision)."""
        s = state.lower()
        if s in ("on", "1", "true", "yes"):
            FLAGS.game_mode_active = True
        elif s in ("off", "0", "false", "no"):
            FLAGS.game_mode_active = False
        else:
            FLAGS.game_mode_active = not FLAGS.game_mode_active
        status = "ON" if FLAGS.game_mode_active else "OFF"
        if FLAGS.game_mode_active:
            detail = (
                f"capture every {SCREEN_GAME_CAPTURE_SEC}s, "
                f"backend={SCREEN_GAME_VISION_BACKEND}"
            )
        else:
            detail = (
                f"capture every {SCREEN_CAPTURE_INTERVAL_SEC}s, "
                f"backend={SCREEN_VISION_BACKEND}"
            )
        await ctx.send(f"Game mode: **{status}** ({detail})")


__all__ = ("register_mode_commands",)
