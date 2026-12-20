"""Private, admin-only phone commands for durable computer workflows."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Callable

import discord
from discord.ext import commands

from discord_app import permissions
from tools.automation import default_service, public_job


HELP = (
    "Computer workflows (private DMs only):\n"
    "{prefix}work recipes — list configured workflows\n"
    "{prefix}work run <name> — queue a workflow\n"
    "{prefix}work list — recent job states\n"
    "{prefix}work status <id> — state and recent output\n"
    "{prefix}work cancel <id> — request cancellation\n"
    "The computer and workflow worker must be running."
)


def format_job(job: dict, *, output: bool = False) -> str:
    data = public_job(job, output=output)
    text = f"Job {data.get('id', '')} · {data.get('recipe', '')}: {data.get('state', 'unknown')}"
    if data.get("exit_code") is not None:
        text += f" (exit {data['exit_code']})"
    if data.get("detail"):
        text += "\n" + data["detail"]
    if data.get("cancel_requested") and data.get("state") == "running":
        text += "\nCancellation requested; waiting for the worker to stop the process."
    if output and data.get("output"):
        text += "\nRecent program output (untrusted text):\n" + data["output"][-1400:]
    if data.get("state") == "queued":
        text += "\nQueued for the computer's workflow worker; it has not completed yet."
    return text[:1900]


def register_work_commands(
    bot: commands.Bot,
    *,
    root: Path | None = None,
    enabled: bool | None = None,
    service_factory: Callable = default_service,
) -> None:
    project = root or Path(__file__).resolve().parent.parent

    @bot.command(name="work")
    async def work(ctx: commands.Context, action: str = "help", *, value: str = ""):
        async def reply(text):
            await ctx.send(text, allowed_mentions=discord.AllowedMentions.none(), suppress_embeds=True)

        if (getattr(ctx.author, "bot", False)
                or str(ctx.author.id) not in permissions.ADMIN_USER_IDS
                or not permissions.allow_discord_context(ctx.message)):
            await reply("That command is restricted.")
            return
        if ctx.guild is not None:
            await reply("Use a private DM to Rin for computer workflows.")
            return
        import config
        active = config.AUTOMATION_ENABLED if enabled is None else enabled
        if not active or not config.TOOLS_ENABLED:
            await reply("Computer workflows are disabled. Enable tools and automation on the computer first.")
            return
        action, value = action.strip().lower(), value.strip()
        prefix = getattr(ctx, "prefix", None) or config.DISCORD_COMMAND_PREFIX
        if action == "help":
            await reply(HELP.format(prefix=prefix))
            return
        if (action not in {"recipes", "run", "list", "status", "cancel"}
                or (action in {"run", "status", "cancel"} and (not value or len(value) > 64))
                or (action in {"recipes", "list"} and value)):
            await reply(HELP.format(prefix=prefix))
            return

        owner = f"discord:{ctx.author.id}"

        def execute():
            service = service_factory(project)
            if action == "recipes":
                rows = service.recipes()
                text = "Configured workflows:\n" + "\n".join(
                    f"{row['name']} — {row.get('description', '')}" for row in rows[:20])
                return text[:1900] if rows else "No workflows configured on the computer."
            if action == "list":
                rows = service.list_jobs(owner, limit=10)
                return ("\n".join(format_job(row).split("\n")[0] for row in rows)[:1900]
                        if rows else "You have no workflow jobs yet.")
            if action == "run":
                # Retries of the same incoming Discord message refer to the
                # same job, even if the reply was lost after submission.
                message_id = str(ctx.message.id)
                if not message_id.isascii() or not message_id.isdecimal():
                    raise ValueError("Missing immutable message ID")
                return format_job(service.submit(value, owner, request_key=f"discord:{message_id}"))
            if action == "status":
                return format_job(service.get(value, owner), output=True)
            return format_job(service.cancel(value, owner))

        try:
            text = await asyncio.to_thread(execute)
        except Exception:
            text = "Workflow unavailable. Check the workflow name or your job ID and the computer's automation setup."
        await reply(text)
