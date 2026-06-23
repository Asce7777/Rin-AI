"""Voice-enrollment commands for the Discord bot (audit REF-1).

The enrollment *capture* itself runs inside the voice router (see
``DiscordVoiceRouter._handle_segment``); these commands only stage and
clear the ``pending_voice_enroll`` state on the user's ``RuntimeState``.

Lives in its own module both for parity with the CLI enrollment helper
in ``runtime/voice_enroll`` and so the planned CLI/Discord-shared state
machine has a single place to swap into.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from discord.ext import commands

from config import VOICE_ENROLL_PHRASES
from discord_app.state import IDENTITY, get_state_for_canonical
from runtime.voice_enroll import start_capture

if TYPE_CHECKING:
    from voice import VoiceProfileStore, VoiceRecognizer


def register_voice_enroll_commands(
    bot: commands.Bot,
    *,
    voice_store: "VoiceProfileStore | None",
    voice_recognizer: "VoiceRecognizer | None",
) -> None:
    """Attach ``!voice_enroll`` and ``!voice_cancel`` to ``bot``."""

    @bot.command(name="voice_enroll")
    async def voice_enroll(ctx: commands.Context):
        if not (voice_store and voice_recognizer and voice_recognizer.is_ready()):
            await ctx.send("Voice enrollment isn't available right now.")
            return
        if not ctx.voice_client:
            await ctx.send("I need to be in a voice channel first. Use !join.")
            return
        if not ctx.author.voice or not ctx.author.voice.channel:
            await ctx.send("Join a voice channel first.")
            return
        canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
        state = get_state_for_canonical(canonical_id)
        state.pending_voice_enroll = start_capture(
            name=ctx.author.display_name or str(ctx.author.id),
            max_phrases=VOICE_ENROLL_PHRASES,
        )
        await ctx.send(f"Voice enrollment started. Please say {VOICE_ENROLL_PHRASES} phrases.")

    @bot.command(name="voice_cancel")
    async def voice_cancel(ctx: commands.Context):
        canonical_id = IDENTITY.resolve(transport="discord", discord_user_id=str(ctx.author.id))
        state = get_state_for_canonical(canonical_id)
        state.pending_voice_enroll = None
        await ctx.send("Voice enrollment cancelled.")


__all__ = ("register_voice_enroll_commands",)
