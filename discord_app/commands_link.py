"""Identity-link bot commands extracted from ``discord_bot.py`` (audit REF-1).

Every ``link_*``, ``unlink_me``, ``merge_memfiles*`` and ``relabel_canonical``
command lives here. They all share the same dependencies (the ``IDENTITY``
map + ``mem_store`` + the ``voice_store``) so they were grouped together.

Usage from ``discord_bot.main``::

    register_link_commands(
        bot,
        mem_store=mem_store,
        voice_store=voice_store,
    )

The deps are passed in (rather than imported from ``discord_bot``) to
avoid a circular import — ``discord_bot.py`` imports this module at
top-level.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

import discord
from discord.ext import commands

from discord_app.identity_link import (
    check_link_confirm as _check_link_confirm,
    normalize_canonical_id as _normalize_canonical_id,
    normalize_discord_id as _normalize_discord_id,
    set_link_confirm as _set_link_confirm,
    _pending_link_confirm,
)
from discord_app.permissions import (
    ADMIN_USER_IDS,
    is_protected_canonical as _is_protected_canonical,
)
from discord_app.state import IDENTITY

if TYPE_CHECKING:
    from memory import MemoryStore
    from voice import VoiceProfileStore


def register_link_commands(
    bot: commands.Bot,
    *,
    mem_store: "MemoryStore",
    voice_store: "Optional[VoiceProfileStore]",
) -> None:
    """Attach every link-/identity-related command to ``bot``."""

    @bot.command(name="link_voice")
    async def link_voice(ctx: commands.Context, source: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        if not voice_store:
            await ctx.send("Voice store not available.")
            return
        source_id = source.strip()
        prof = voice_store.get_profile(source_id)
        if not prof:
            prof = voice_store.find_by_name(source_id)
        if not prof:
            await ctx.send("I couldn't find that voice profile.")
            return
        if _is_protected_canonical(prof.user_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That profile is protected.")
            return
        existing = IDENTITY.get_alias(f"discord:{ctx.author.id}")
        if existing and existing != prof.user_id and not _check_link_confirm(
            str(ctx.author.id), prof.user_id,
        ):
            _set_link_confirm(str(ctx.author.id), prof.user_id)
            await ctx.send(
                f"Your Discord ID is already linked to '{existing}'. "
                "Run !link_confirm to replace it."
            )
            return
        try:
            IDENTITY.link_discord_to_canonical(str(ctx.author.id), prof.user_id)
            IDENTITY.link_local_to_canonical(prof.user_id, prof.user_id)
            await ctx.send(f"Linked your Discord ID to voice profile '{prof.user_id}'.")
        except Exception as e:
            await ctx.send(f"Link failed: {e}")

    @bot.command(name="link_me")
    async def link_me(ctx: commands.Context, source: str):
        if not voice_store:
            await ctx.send("Voice store not available.")
            return
        source_id = source.strip()
        prof = voice_store.get_profile(source_id)
        if not prof:
            prof = voice_store.find_by_name(source_id)
        if not prof:
            await ctx.send("I couldn't find that voice profile.")
            return
        if _is_protected_canonical(prof.user_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That profile is protected.")
            return
        existing = IDENTITY.get_alias(f"discord:{ctx.author.id}")
        if existing and existing != prof.user_id and not _check_link_confirm(
            str(ctx.author.id), prof.user_id,
        ):
            _set_link_confirm(str(ctx.author.id), prof.user_id)
            await ctx.send(
                f"Your Discord ID is already linked to '{existing}'. "
                "Run !link_confirm to replace it."
            )
            return
        IDENTITY.link_discord_to_canonical(str(ctx.author.id), prof.user_id)
        IDENTITY.link_local_to_canonical(prof.user_id, prof.user_id)
        await ctx.send(f"Linked your Discord ID to voice profile '{prof.user_id}'.")

    @bot.command(name="link_user")
    async def link_user(ctx: commands.Context, member: discord.Member, source: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        if not voice_store:
            await ctx.send("Voice store not available.")
            return
        source_id = source.strip()
        prof = voice_store.get_profile(source_id)
        if not prof:
            prof = voice_store.find_by_name(source_id)
        if not prof:
            await ctx.send("I couldn't find that voice profile.")
            return
        if _is_protected_canonical(prof.user_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That profile is protected.")
            return
        existing = IDENTITY.get_alias(f"discord:{member.id}")
        if existing and existing != prof.user_id and not _check_link_confirm(
            str(ctx.author.id), f"{member.id}:{prof.user_id}",
        ):
            _set_link_confirm(str(ctx.author.id), f"{member.id}:{prof.user_id}")
            await ctx.send(
                f"{member.display_name} is already linked to '{existing}'. "
                f"Run !link_user_confirm @{member.display_name} to replace it."
            )
            return
        IDENTITY.link_discord_to_canonical(str(member.id), prof.user_id)
        IDENTITY.link_local_to_canonical(prof.user_id, prof.user_id)
        await ctx.send(f"Linked {member.display_name} to voice profile '{prof.user_id}'.")

    @bot.command(name="link_name")
    async def link_name(ctx: commands.Context, *, canonical: str):
        canonical_id = _normalize_canonical_id(canonical)
        if not canonical_id:
            await ctx.send("Provide a canonical name, e.g. !link_name alice")
            return
        if _is_protected_canonical(canonical_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That profile is protected.")
            return
        existing = IDENTITY.get_alias(f"discord:{ctx.author.id}")
        if existing and existing == canonical_id:
            source_id = f"discord:{ctx.author.id}"
            merged = mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
            msg = f"You're already linked to '{canonical_id}'."
            if merged:
                msg += " Merged existing Discord memory into canonical."
            await ctx.send(msg)
            return
        if existing and existing != canonical_id and not _check_link_confirm(
            str(ctx.author.id), canonical_id,
        ):
            _set_link_confirm(str(ctx.author.id), canonical_id)
            await ctx.send(
                f"You're already linked to '{existing}'. "
                "Run !link_confirm to replace it."
            )
            return
        prev = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
        IDENTITY.link_discord_to_canonical(str(ctx.author.id), canonical_id)
        if prev and prev != canonical_id:
            mem_store.merge_user_files(prev, canonical_id, keep_source=True)
        await ctx.send(f"Linked your Discord ID to '{canonical_id}'.")

    @bot.command(name="link_user_name")
    async def link_user_name(
        ctx: commands.Context,
        member: discord.Member,
        *,
        canonical: str,
    ):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        canonical_id = _normalize_canonical_id(canonical)
        if not canonical_id:
            await ctx.send("Provide a canonical name, e.g. !link_user_name @member alice")
            return
        if _is_protected_canonical(canonical_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That profile is protected.")
            return
        existing = IDENTITY.get_alias(f"discord:{member.id}")
        if existing and existing == canonical_id:
            source_id = f"discord:{member.id}"
            merged = mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
            msg = f"{member.display_name} is already linked to '{canonical_id}'."
            if merged:
                msg += " Merged existing Discord memory into canonical."
            await ctx.send(msg)
            return
        if existing and existing != canonical_id and not _check_link_confirm(
            str(ctx.author.id), f"{member.id}:{canonical_id}",
        ):
            _set_link_confirm(str(ctx.author.id), f"{member.id}:{canonical_id}")
            await ctx.send(
                f"{member.display_name} is already linked to '{existing}'. "
                f"Run !link_user_confirm @{member.display_name} to replace it."
            )
            return
        prev = IDENTITY.resolve(transport="discord", discord_user_id=str(member.id))
        IDENTITY.link_discord_to_canonical(str(member.id), canonical_id)
        source_id = f"discord:{member.id}"
        if source_id != canonical_id:
            mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
        elif prev and prev != canonical_id:
            mem_store.merge_user_files(prev, canonical_id, keep_source=True)
        await ctx.send(f"Linked {member.display_name} to '{canonical_id}'.")

    @bot.command(name="link_user_id")
    async def link_user_id(ctx: commands.Context, discord_id: str, *, canonical: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        raw_id = (discord_id or "").strip()
        if not raw_id.isdigit():
            await ctx.send("Provide a numeric Discord user ID, e.g. !link_user_id 1234567890 alice")
            return
        canonical_id = _normalize_canonical_id(canonical)
        if not canonical_id:
            await ctx.send("Provide a canonical name, e.g. !link_user_id 1234567890 alice")
            return
        if _is_protected_canonical(canonical_id) and str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That profile is protected.")
            return
        existing = IDENTITY.get_alias(f"discord:{raw_id}")
        if existing and existing == canonical_id:
            source_id = f"discord:{raw_id}"
            merged = mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
            msg = f"discord:{raw_id} is already linked to '{canonical_id}'."
            if merged:
                msg += " Merged existing Discord memory into canonical."
            await ctx.send(msg)
            return
        if existing and existing != canonical_id and not _check_link_confirm(
            str(ctx.author.id), f"{raw_id}:{canonical_id}",
        ):
            _set_link_confirm(str(ctx.author.id), f"{raw_id}:{canonical_id}")
            await ctx.send(
                f"That Discord ID is already linked to '{existing}'. "
                f"Run !link_user_confirm_id {raw_id} to replace it."
            )
            return
        prev = IDENTITY.resolve(transport="discord", discord_user_id=str(raw_id))
        IDENTITY.link_discord_to_canonical(str(raw_id), canonical_id)
        source_id = f"discord:{raw_id}"
        if source_id != canonical_id:
            mem_store.merge_user_files(source_id, canonical_id, keep_source=True)
        elif prev and prev != canonical_id:
            mem_store.merge_user_files(prev, canonical_id, keep_source=True)
        await ctx.send(f"Linked discord:{raw_id} to '{canonical_id}'.")

    @bot.command(name="link_confirm")
    async def link_confirm(ctx: commands.Context):
        pending = _pending_link_confirm.get(str(ctx.author.id))
        if not pending:
            await ctx.send("No pending link to confirm.")
            return
        canon, exp = pending
        if time.time() > exp:
            _pending_link_confirm.pop(str(ctx.author.id), None)
            await ctx.send("Link confirmation expired. Run link again.")
            return
        target = _normalize_canonical_id(canon)
        prev = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
        IDENTITY.link_discord_to_canonical(str(ctx.author.id), target)
        source_id = f"discord:{ctx.author.id}"
        if source_id != target:
            mem_store.merge_user_files(source_id, target, keep_source=True)
        elif prev and prev != target:
            mem_store.merge_user_files(prev, target, keep_source=True)
        await ctx.send(f"Link updated to '{target}'.")

    @bot.command(name="link_user_confirm")
    async def link_user_confirm(ctx: commands.Context, member: discord.Member):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        token = f"{member.id}:"
        pending = _pending_link_confirm.get(str(ctx.author.id))
        if not pending:
            await ctx.send("No pending link to confirm.")
            return
        canon, exp = pending
        if time.time() > exp:
            _pending_link_confirm.pop(str(ctx.author.id), None)
            await ctx.send("Link confirmation expired. Run link again.")
            return
        if not canon.startswith(token):
            await ctx.send("Pending link does not match that user.")
            return
        target = _normalize_canonical_id(canon.split(":", 1)[1])
        prev = IDENTITY.resolve(transport="discord", discord_user_id=str(member.id))
        IDENTITY.link_discord_to_canonical(str(member.id), target)
        source_id = f"discord:{member.id}"
        if source_id != target:
            mem_store.merge_user_files(source_id, target, keep_source=True)
        elif prev and prev != target:
            mem_store.merge_user_files(prev, target, keep_source=True)
        await ctx.send(f"Link updated for {member.display_name} to '{target}'.")

    @bot.command(name="link_user_confirm_id")
    async def link_user_confirm_id(ctx: commands.Context, discord_id: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        raw_id = (discord_id or "").strip()
        if not raw_id.isdigit():
            await ctx.send("Provide a numeric Discord user ID, e.g. !link_user_confirm_id 1234567890")
            return
        token = f"{raw_id}:"
        pending = _pending_link_confirm.get(str(ctx.author.id))
        if not pending:
            await ctx.send("No pending link to confirm.")
            return
        canon, exp = pending
        if time.time() > exp:
            _pending_link_confirm.pop(str(ctx.author.id), None)
            await ctx.send("Link confirmation expired. Run link again.")
            return
        if not canon.startswith(token):
            await ctx.send("Pending link does not match that user.")
            return
        target = canon.split(":", 1)[1]
        target = _normalize_canonical_id(target)
        prev = IDENTITY.resolve(transport="discord", discord_user_id=str(raw_id))
        IDENTITY.link_discord_to_canonical(str(raw_id), target)
        source_id = f"discord:{raw_id}"
        if source_id != target:
            mem_store.merge_user_files(source_id, target, keep_source=True)
        elif prev and prev != target:
            mem_store.merge_user_files(prev, target, keep_source=True)
        await ctx.send(f"Link updated for discord:{raw_id} to '{target}'.")

    @bot.command(name="merge_memfiles")
    async def merge_memfiles(ctx: commands.Context, from_user: str, to_user: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        raw_from = _normalize_discord_id(from_user)
        from_id = f"discord:{raw_from}" if raw_from else _normalize_canonical_id(from_user)
        to_id = _normalize_canonical_id(to_user)
        if not from_id or not to_id:
            await ctx.send("Usage: !merge_memfiles <from_user_id> <to_user_id>")
            return
        ok = mem_store.merge_user_files(from_id, to_id, keep_source=True)
        if ok:
            await ctx.send(f"Merged memories from '{from_id}' into '{to_id}'.")
        else:
            await ctx.send("Merge failed (source file missing or same target).")

    @bot.command(name="merge_memfiles_purge")
    async def merge_memfiles_purge(ctx: commands.Context, from_user: str, to_user: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        raw_from = _normalize_discord_id(from_user)
        from_id = f"discord:{raw_from}" if raw_from else _normalize_canonical_id(from_user)
        to_id = _normalize_canonical_id(to_user)
        if not from_id or not to_id:
            await ctx.send("Usage: !merge_memfiles_purge <from_user_id> <to_user_id>")
            return
        ok = mem_store.merge_user_files(from_id, to_id, keep_source=False)
        if ok:
            await ctx.send(f"Merged and removed source: '{from_id}' → '{to_id}'.")
        else:
            await ctx.send("Merge failed (source file missing or same target).")

    @bot.command(name="relabel_canonical")
    async def relabel_canonical(ctx: commands.Context, old_id: str, new_id: str):
        if str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That command is restricted.")
            return
        old_canon = _normalize_canonical_id(old_id)
        new_canon = _normalize_canonical_id(new_id)
        if not old_canon or not new_canon:
            await ctx.send("Usage: !relabel_canonical <old_id> <new_id>")
            return
        if _is_protected_canonical(old_canon) and str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That profile is protected.")
            return
        if _is_protected_canonical(new_canon) and str(ctx.author.id) not in ADMIN_USER_IDS:
            await ctx.send("That profile is protected.")
            return
        changed = IDENTITY.rename_canonical(old_canon, new_canon)
        mem_store.merge_user_files(old_canon, new_canon, keep_source=True)
        await ctx.send(
            f"Relabeled canonical '{old_canon}' → '{new_canon}'. "
            f"Aliases updated: {changed}."
        )

    @bot.command(name="unlink_me")
    async def unlink_me(ctx: commands.Context):
        IDENTITY.unlink_discord(str(ctx.author.id))
        await ctx.send("Your Discord ID has been unlinked.")


__all__ = ("register_link_commands",)
