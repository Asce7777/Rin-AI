"""Memory + summary admin commands (audit REF-1).

Owns ``split_memfile``, ``inspect_memfile``, ``cleanup_memdb`` and
``today_summaries_all``. All four are admin-only and operate purely on
the ``MemoryStore`` so the registration helper takes only ``mem_store``
plus a ``send_long_message`` callable for ``today_summaries_all`` (which
can blow past Discord's 2 000-char limit).
"""
from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Awaitable, Callable

import discord
from discord.ext import commands

from discord_app.permissions import ADMIN_USER_IDS

if TYPE_CHECKING:
    from memory import MemoryStore


def register_admin_commands(
    bot: commands.Bot,
    *,
    mem_store: "MemoryStore",
    send_long_message: Callable[[discord.abc.Messageable, str], Awaitable[None]],
) -> None:
    """Attach memory- and summary-admin commands to ``bot``."""

    @bot.command(name="split_memfile")
    async def split_memfile(ctx: commands.Context, filename: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        result = mem_store.split_mixed_file(filename)
        if not result.get("ok"):
            await ctx.send(f"Split failed: {result.get('reason')}")
            return
        targets = ", ".join(result.get("targets", []))
        msg = (
            f"Split complete. Targets: {targets}. "
            f"Backup: {result.get('backup')}. "
            f"Parse errors: {result.get('parse_errors')}."
        )
        await ctx.send(msg)

    @bot.command(name="inspect_memfile")
    async def inspect_memfile(ctx: commands.Context, filename: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        result = mem_store.inspect_file_user_ids(filename)
        if not result.get("ok"):
            await ctx.send(f"Inspect failed: {result.get('reason')}")
            return
        items = result.get("items", [])
        lines = [f"Found {len(items)} user_id(s) in `{filename}`:"]
        for item in items[:5]:
            lines.append(
                f"- user_id={item['user_id']} "
                f"normalized={item.get('normalized','')} "
                f"count={item['count']} expected=`{item['expected']}`"
            )
        await ctx.send("\n".join(lines))

    @bot.command(name="cleanup_memdb")
    async def cleanup_memdb(ctx: commands.Context):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        result = mem_store.cleanup_legacy_files()
        moved = result.get("moved", [])
        archive = result.get("archive", "")
        await ctx.send(f"Cleanup complete. Moved {len(moved)} file(s) to `{archive}`.")

    @bot.command(name="today_summaries_all")
    async def today_summaries_all(ctx: commands.Context):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        day = datetime.now().strftime("%Y-%m-%d")
        all_items = mem_store.list_daily_summaries_all(day=day)
        if not all_items:
            await ctx.send("No daily summaries found for today.")
            return
        lines = [f"Daily summaries for {day}:"]
        for user_id, items in all_items.items():
            values = [str(it.get("value", "")).strip() for it in items if it.get("value")]
            if not values:
                continue
            lines.append(f"\n{user_id}:")
            for v in values[:3]:
                lines.append(f"- {v}")
        await send_long_message(ctx.channel, "\n".join(lines))


__all__ = ("register_admin_commands",)
