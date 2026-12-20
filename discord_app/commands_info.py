"""User-facing info commands (audit REF-1).

``whoami`` reports the canonical id the identity map resolves the user
to; ``help`` prints a fixed cheatsheet. Neither is admin-gated.
"""
from __future__ import annotations

from typing import Awaitable, Callable

import discord
from discord.ext import commands

from discord_app.state import IDENTITY


HELP_TEXT = "\n".join(
    [
        "Rin commands:",
        "Voice: !join, !join_sleep, !leave, !voice_enroll, !voice_cancel",
        "Music: !play <query>, !stop",
        "(Sleep/exit happen via voice NLU: say 'go to sleep' or 'exit'.)",
        "Screen: !gamemode [on/off] (toggle game mode: faster capture + cloud vision)",
        "Training: !good (rate last response +1), !bad (rate -1), !regen (regenerate & create DPO pair)",
        "Identity: !whoami, !link_name <name>, !unlink_me",
        "Admin link: !link_user_name @user <name>, !link_user_id <id> <name>",
        "Admin confirm: !link_confirm, !link_user_confirm @user, !link_user_confirm_id <id>",
        "Admin relabel: !relabel_canonical <old> <new>",
        "Admin summaries: !today_summaries_all",
        "Computer workflows (admin DMs): !work help",
        "Job applications (admin DMs): !jobs search <lockheed|northrop> <words>, !jobs apply <link>, !jobs status",
        "Sleep log: !sleep_log_on, !sleep_log_off",
    ]
)


def register_info_commands(
    bot: commands.Bot,
    *,
    send_long_message: Callable[[discord.abc.Messageable, str], Awaitable[None]],
) -> None:
    """Attach the info commands to ``bot``."""

    @bot.command(name="whoami")
    async def whoami(ctx: commands.Context):
        canonical = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
        await ctx.send(f"Canonical ID: {canonical}")

    @bot.command(name="help")
    async def help_cmd(ctx: commands.Context):
        await send_long_message(ctx.channel, HELP_TEXT)


__all__ = ("HELP_TEXT", "register_info_commands")
