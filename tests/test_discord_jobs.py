"""Private Discord job commands with fakes only: no network, browser or worker process."""
import asyncio
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

import config
from autonomy.eightfold import api, launch
from autonomy.eightfold.store import ApplyStore
from discord_app import commands_jobs, permissions


LM = "https://lockheedmartin.eightfold.ai/careers/job/617505000001"
NG = "https://jobs.northropgrumman.com/careers/job/1340060000002"
ACTIONS = [("help", ""), ("search", "lockheed systems"), ("apply", LM), ("status", "")]


class Bot:
    def command(self, *, name):
        def register(callback):
            setattr(self, name, callback)
            return callback
        return register


class Context:
    def __init__(self, author=1, *, guild=None, channel=42):
        self.author = SimpleNamespace(id=author, bot=False)
        self.guild = guild
        self.message = SimpleNamespace(id=123, guild=guild, channel=SimpleNamespace(id=channel))
        self.prefix = "?"
        self.sent = []

    async def send(self, text, **kwargs):
        self.sent.append((text, kwargs))


def posting(tenant, number, title=None):
    job_id = str(700000000000 + number)
    return {"tenant": tenant.key, "employer": tenant.employer, "job_id": job_id,
            "title": title or f"Systems Engineer {number}", "location": "El Segundo, CA",
            "posted_ts": 1794000000 - number * 86400, "level": "entry" if number % 2 else "open",
            "job_url": tenant.job_url(job_id), "us": True}


@pytest.fixture
def integration(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOOLS_ENABLED", True)
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", {"1"})
    monkeypatch.setattr(permissions, "ALLOWED_CHANNELS", set())
    monkeypatch.setattr(permissions, "ALLOWED_GUILDS", set())
    state = SimpleNamespace(root=tmp_path, searches=[], starts=[], threads=[], worker=True, count=12)

    def search(tenant, query="", location="", *, start=0, pages=1, fetch=None):
        state.searches.append((tenant.key, query, location, pages))
        state.threads.append(threading.get_ident())
        return {"total": 57, "jobs": [posting(tenant, number) for number in range(state.count)], "next_start": 10}

    def ensure_worker(root):
        state.starts.append(Path(root))
        state.threads.append(threading.get_ident())
        return state.worker

    def no_process(*_args, **_kwargs):
        raise AssertionError("Tests must never spawn the apply worker")

    monkeypatch.setattr(api, "search", search)
    monkeypatch.setattr(launch, "ensure_worker", ensure_worker)
    monkeypatch.setattr(launch.subprocess, "Popen", no_process)
    bot = Bot()
    commands_jobs.register_job_commands(bot, root=tmp_path, enabled=True)
    return bot, state


def run(bot, ctx, action="help", value=""):
    asyncio.run(bot.jobs(ctx, action, value=value))
    return "\n".join(text for text, _ in ctx.sent)


def untouched(state):
    return not state.searches and not state.starts and not (state.root / ".rin").exists()


@pytest.mark.parametrize("action,value", ACTIONS)
def test_every_action_rejects_non_admins_and_bots_before_any_work(integration, action, value):
    bot, state = integration
    assert "restricted" in run(bot, Context(author=99), action, value)
    robot = Context()
    robot.author.bot = True
    assert "restricted" in run(bot, robot, action, value)
    assert untouched(state)


@pytest.mark.parametrize("action,value", ACTIONS)
def test_every_action_requires_private_dm(integration, action, value):
    bot, state = integration
    assert "private DM" in run(bot, Context(guild=SimpleNamespace(id=9)), action, value)
    assert untouched(state)


def test_context_allowlist_and_disabled_automation_are_enforced(integration, monkeypatch, tmp_path):
    bot, state = integration
    monkeypatch.setattr(permissions, "ALLOWED_CHANNELS", {"88"})
    assert "restricted" in run(bot, Context(), "status")
    monkeypatch.setattr(permissions, "ALLOWED_CHANNELS", set())
    monkeypatch.setattr(config, "TOOLS_ENABLED", False)
    assert "disabled" in run(bot, Context(), "status")
    monkeypatch.setattr(config, "TOOLS_ENABLED", True)
    off = Bot()
    commands_jobs.register_job_commands(off, root=tmp_path, enabled=False)
    assert "disabled" in run(off, Context(), "apply", LM)
    assert untouched(state)


@pytest.mark.parametrize("action,value", [("help", ""), ("unknown", ""), ("search", ""), ("search", "lockheed"),
                                          ("search", "indeed test engineer"), ("apply", ""), ("status", "extra"),
                                          ("apply", " ".join([LM] * 11)), ("search", "lockheed " + "x" * 201)])
def test_help_is_shown_for_missing_or_unsupported_requests(integration, action, value):
    bot, state = integration
    text = run(bot, Context(), action, value)
    assert "?jobs search <lockheed|northrop> <words>" in text
    assert "?jobs apply <link> [link ...]" in text and "?jobs status" in text
    assert "Jobs page" in text
    assert untouched(state)


def test_search_lists_ten_newest_with_title_location_level_and_link(integration):
    bot, state = integration
    ctx = Context()
    text = run(bot, ctx, "search", "Northrop systems engineer")
    assert state.searches == [("northrop", "systems engineer", "", 1)]
    assert "Northrop Grumman: 57 open jobs match; 10 newest:" in text
    assert "1. Systems Engineer 0 | El Segundo, CA | open" in text
    assert "2. Systems Engineer 1 | El Segundo, CA | entry" in text
    assert "<https://jobs.northropgrumman.com/careers/job/700000000009>" in text
    assert "Systems Engineer 10" not in text and "700000000010" not in text
    assert all(len(message) <= 1900 for message, _ in ctx.sent)
    for _, options in ctx.sent:
        assert options["suppress_embeds"] is True
        assert not options["allowed_mentions"].everyone and not options["allowed_mentions"].users
    # The network call ran on a worker thread, not the event loop's thread.
    assert state.threads and threading.get_ident() not in state.threads
    assert not state.starts and not (state.root / ".rin").exists()


def test_long_search_results_are_split_on_line_boundaries_without_cutting_links(integration, monkeypatch):
    bot, state = integration

    def long_titles(tenant, query="", location="", **_options):
        return {"total": 10, "next_start": None,
                "jobs": [dict(posting(tenant, number, "T" * 300), location="L" * 300) for number in range(10)]}
    monkeypatch.setattr(api, "search", long_titles)
    ctx = Context()
    text = run(bot, ctx, "search", "lockheed @everyone test")
    assert 1 < len(ctx.sent) <= commands_jobs.MAX_MESSAGES
    assert all(len(message) <= 1900 for message, _ in ctx.sent)
    assert text.count("<https://lockheedmartin.eightfold.ai/careers/job/7000000000") == 10


def test_search_without_matches_and_search_failure_are_plain(integration, monkeypatch):
    bot, state = integration
    state.count = 0
    assert run(bot, Context(), "search", "lockheed underwater basket weaving") == (
        "No open Lockheed Martin jobs match that search.")

    def unreachable(*_args, **_kwargs):
        raise OSError("PRIVATE proxy details")
    monkeypatch.setattr(api, "search", unreachable)
    text = run(bot, Context(), "search", "lockheed test")
    assert text == "The careers site could not be reached. Try again shortly."


def test_apply_queues_links_starts_worker_and_explains_rejected_links(integration):
    bot, state = integration
    unsupported = "https://www.indeed.com/viewjob?jk=abc"
    text = run(bot, Context(), "apply", f"{LM} <{NG}> {unsupported}")
    assert "Queued 2 application(s). Rin is starting on them now." in text
    assert "- Lockheed Martin - job 617505000001" in text and f"<{LM}>" in text
    assert "- Northrop Grumman - job 1340060000002" in text and f"<{NG}>" in text
    assert f"- <{unsupported}>: That link is not a Lockheed Martin or Northrop Grumman careers job" in text
    assert "Queued is not sent yet. Check ?jobs status." in text
    assert state.starts == [state.root]
    assert threading.get_ident() not in state.threads
    stored = ApplyStore(state.root).list()
    assert sorted((row["tenant"], row["job_id"], row["state"]) for row in stored) == [
        ("lockheed", "617505000001", "queued"), ("northrop", "1340060000002", "queued")]


def test_apply_reports_already_sent_jobs_and_a_running_worker(integration):
    bot, state = integration
    store = ApplyStore(state.root)
    store.request([{"job_url": LM}])
    store.finish("lockheed", "617505000001", "submitted", "Sent. The site confirmed your application.",
                 title="Systems Engineer")
    text = run(bot, Context(), "apply", LM)
    assert text == ("Not queued:\n- Lockheed Martin - Systems Engineer: submitted - "
                    "Sent. The site confirmed your application.")
    assert not state.starts
    state.worker = False
    text = run(bot, Context(), "apply", NG)
    assert "Queued 1 application(s). Rin is already working through the queue." in text
    assert state.starts == [state.root]


def test_apply_with_only_unusable_links_queues_nothing(integration):
    bot, state = integration
    text = run(bot, Context(), "apply", "https://example.invalid/job/1")
    assert text.startswith("Could not use:\n- <https://example.invalid/job/1>: That link is not a Lockheed Martin")
    assert untouched(state)


def test_status_shows_counts_recent_rows_and_points_blocked_jobs_to_the_jobs_page(integration, monkeypatch):
    bot, state = integration
    clock = [1000.0]
    store = ApplyStore(state.root, clock=lambda: clock[0])
    for number in range(12):
        clock[0] += 1
        store.request([{"tenant": "northrop", "job_id": str(1340060000100 + number), "title": f"Role {number}"}])
    clock[0] += 1
    store.finish("northrop", "1340060000100", "needs_answers", "2 questions need your answer",
                 questions=[{"label": "PRIVATE QUESTION", "options": []}])
    clock[0] += 1
    store.finish("northrop", "1340060000101", "submitted", "Sent.")
    monkeypatch.setattr(launch, "worker_running", lambda root: False)
    ctx = Context()
    text = run(bot, ctx, "status")
    lines = text.split("\n")
    assert lines[0] == "Applications: 10 in progress, 1 need you, 1 sent. Apply worker: idle."
    assert lines[1] == "- Northrop Grumman - Role 1: submitted - Sent."
    assert lines[2] == ("- Northrop Grumman - Role 0: needs_answers - 2 questions need your answer "
                        "Open Rin's Jobs page to fix it.")
    assert len(lines) == 11 and all("Jobs page" not in line for line in lines[3:])
    assert "PRIVATE" not in text
    assert all(len(message) <= 1900 for message, _ in ctx.sent)
    assert not state.starts


def test_empty_status_and_storage_failure_are_plain(integration, monkeypatch):
    bot, state = integration
    text = run(bot, Context(), "status")
    assert text == "Applications: 0 in progress, 0 need you, 0 sent. Apply worker: idle.\nNo applications yet."

    def broken(root):
        raise OSError("C:/PRIVATE/apply.sqlite3")
    monkeypatch.setattr(commands_jobs.jobs, "ApplyStore", broken)
    for action, value in (("status", ""), ("apply", LM)):
        text = run(bot, Context(), action, value)
        assert text.startswith("Job applications are unavailable right now.") and "PRIVATE" not in text
    assert not state.starts


def test_bot_registers_jobs_and_none_of_the_removed_command_modules():
    project = Path(__file__).resolve().parents[1]
    source = (project / "discord_bot.py").read_text(encoding="utf-8")
    assert "from discord_app.commands_jobs import register_job_commands" in source
    assert "register_job_commands(bot)" in source
    for removed in ("commands_applications", "commands_auto_apply", "commands_lm_campaign", "commands_indeed",
                    "phone_access"):
        assert removed not in source
    from discord_app.commands_info import HELP_TEXT
    assert "!jobs search" in HELP_TEXT and "!jobs apply" in HELP_TEXT and "!jobs status" in HELP_TEXT
    for removed in ("!lm ", "!autoapply", "!indeed", "!application"):
        assert removed not in HELP_TEXT
