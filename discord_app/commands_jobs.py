"""Private, admin-only phone commands for job search and applications.

Thin wrapper over ``tools.jobs`` / ``autonomy.eightfold``: search an employer,
queue the links you send, and see how the queue is doing. Sign-in, new
questions and certification text are handled on Rin's Jobs page, never in chat.
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import discord
from discord.ext import commands

from autonomy.eightfold.tenants import TENANTS
from discord_app import permissions
from tools import jobs


HELP = (
    "Job applications (private DMs only):\n"
    "{prefix}jobs search <{employers}> <words> - up to 10 newest matching jobs\n"
    "{prefix}jobs apply <link> [link ...] - queue those jobs and start applying\n"
    "{prefix}jobs status - counts and your 10 most recent applications\n"
    "Sign-in, new questions and certification text are handled on Rin's Jobs page on the computer."
)
MESSAGE_LIMIT = 1900
MAX_MESSAGES = 4


def _chunks(text: str) -> list[str]:
    """Split on line boundaries so links are never cut; bounded message count."""
    parts, current = [], ""
    for line in text.split("\n"):
        line = line[:MESSAGE_LIMIT]
        if current and len(current) + 1 + len(line) > MESSAGE_LIMIT:
            parts.append(current)
            current = line
        else:
            current = f"{current}\n{line}" if current else line
    if current:
        parts.append(current)
    return parts[:MAX_MESSAGES] or [""]


def _label(row: dict) -> str:
    name = row.get("title") or f"job {row.get('job_id', '')}"
    return f"{row.get('employer', '')} - {name[:90]}"


def format_search(result: dict) -> str:
    if not result["jobs"]:
        return f"No open {result['employer']} jobs match that search."
    lines = [f"{result['employer']}: {result['total']} open jobs match; {len(result['jobs'])} newest:"]
    for index, job in enumerate(result["jobs"], 1):
        place = f" | {job['location'][:70]}" if job.get("location") else ""
        lines.append(f"{index}. {job['title'][:90]}{place} | {job.get('level') or 'open'}\n   <{job['link']}>")
    return "\n".join(lines)


def format_apply(result: dict, prefix: str) -> str:
    lines = []
    if result["queued"]:
        started = {"started": "Rin is starting on them now.", "already_running": "Rin is already working through the queue.",
                   "not_started": "The apply worker did not start; open Rin's Jobs page on the computer."}
        lines.append(f"Queued {len(result['queued'])} application(s). {started.get(result['worker'], '')}".rstrip())
        lines += [f"- {_label(row)}\n   <{row['link']}>" for row in result["queued"]]
    if result["not_queued"]:
        lines.append("Not queued:")
        lines += [f"- {_label(row)}: {row['state']} - {row['detail']}" for row in result["not_queued"]]
    if result["rejected"]:
        lines.append("Could not use:")
        lines += [f"- <{row['link']}>: {row['reason']}" for row in result["rejected"]]
    if result["queued"]:
        lines.append(f"Queued is not sent yet. Check {prefix}jobs status.")
    return "\n".join(lines) or "Nothing to queue."


def format_status(result: dict) -> str:
    worker = "running" if result["worker_running"] else "idle"
    lines = [f"Applications: {result['in_progress']} in progress, {result['needs_you']} need you, "
             f"{result['sent']} sent. Apply worker: {worker}."]
    if result["ready"]:
        lines.append(f"Practice runs filled but not sent: {result['ready']}.")
    for row in result["recent"]:
        line = f"- {_label(row)}: {row['state']}"
        if row.get("detail"):
            line += f" - {row['detail']}"
        if row.get("fix"):
            line += f" {row['fix']}"
        lines.append(line)
    if not result["recent"]:
        lines.append("No applications yet.")
    return "\n".join(lines)


def register_job_commands(bot: commands.Bot, *, root=None, enabled: bool | None = None) -> None:
    project = Path(root) if root is not None else Path(__file__).resolve().parent.parent

    @bot.command(name="jobs")
    async def jobs_command(ctx: commands.Context, action: str = "help", *, value: str = ""):
        async def reply(text):
            for chunk in _chunks(text):
                await ctx.send(chunk, allowed_mentions=discord.AllowedMentions.none(), suppress_embeds=True)

        if (getattr(ctx.author, "bot", False)
                or str(ctx.author.id) not in permissions.ADMIN_USER_IDS
                or not permissions.allow_discord_context(ctx.message)):
            await reply("That command is restricted.")
            return
        if ctx.guild is not None:
            await reply("Use a private DM to Rin for job applications.")
            return
        import config
        active = config.JOB_TOOLS_ENABLED if enabled is None else enabled
        if not active or not config.TOOLS_ENABLED:
            await reply("Job applications are disabled. Enable Rin's tools on the computer first.")
            return
        action, parts = action.strip().lower(), value.strip().split()
        prefix = getattr(ctx, "prefix", None) or config.DISCORD_COMMAND_PREFIX
        valid = ((action == "status" and not parts)
                 or (action == "search" and len(parts) >= 2 and parts[0].lower() in TENANTS
                     and len(" ".join(parts[1:])) <= 200)
                 or (action == "apply" and 1 <= len(parts) <= jobs.MAX_LINKS and all(len(part) <= 2000 for part in parts)))
        if not valid:
            await reply(HELP.format(prefix=prefix, employers="|".join(sorted(TENANTS))))
            return

        def execute():
            if action == "search":
                return format_search(jobs.search_jobs(parts[0].lower(), " ".join(parts[1:])))
            if action == "apply":
                return format_apply(jobs.apply_to_jobs(project, parts), prefix)
            return format_status(jobs.job_application_status(project))

        try:
            # Network search and the queue database stay off the event loop.
            text = await asyncio.to_thread(execute)
        except Exception:
            text = ("The careers site could not be reached. Try again shortly." if action == "search" else
                    "Job applications are unavailable right now. Check that Rin is set up on the computer.")
        await reply(text)
