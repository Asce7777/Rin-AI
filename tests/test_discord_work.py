import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

import config
from discord_app import commands_work, permissions


class Bot:
    def command(self, *, name):
        def register(callback):
            setattr(self, name, callback)
            return callback
        return register


class Context:
    def __init__(self, author=1, *, guild=None, channel=42, message_id=123):
        self.author = SimpleNamespace(id=author, bot=False)
        self.guild = guild
        self.message = SimpleNamespace(id=message_id, guild=guild, channel=SimpleNamespace(id=channel))
        self.prefix = "?"
        self.sent = []

    async def send(self, text, **kwargs):
        self.sent.append((text, kwargs))


class Service:
    def __init__(self):
        self.jobs = {}
        self.requests = {}
        self.calls = []

    def recipes(self):
        self.calls.append(("recipes",))
        return [{"name": "tests", "description": "Run the tests"}]

    def submit(self, recipe, owner, request_key=None):
        self.calls.append(("submit", recipe, owner, request_key))
        if recipe != "tests":
            raise ValueError("private config details")
        key = (owner, request_key)
        if key not in self.requests:
            job_id = f"job{len(self.jobs) + 1}"
            self.jobs[job_id] = {"id": job_id, "owner": owner, "recipe": recipe, "state": "queued",
                                 "output": "@everyone private output", "exit_code": None,
                                 "argv": ["secret"]}
            self.requests[key] = job_id
        return self.jobs[self.requests[key]]

    def list_jobs(self, owner, limit=10):
        self.calls.append(("list", owner, limit))
        return [row for row in self.jobs.values() if row["owner"] == owner][:limit]

    def get(self, job_id, owner):
        self.calls.append(("get", job_id, owner))
        job = self.jobs[job_id]
        if job["owner"] != owner:
            raise ValueError("private owner and database path")
        return job

    def cancel(self, job_id, owner):
        job = self.get(job_id, owner)
        job["state"] = "cancelled"
        return job


@pytest.fixture
def integration(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TOOLS_ENABLED", True)
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", {"1", "2"})
    monkeypatch.setattr(permissions, "ALLOWED_CHANNELS", set())
    monkeypatch.setattr(permissions, "ALLOWED_GUILDS", set())
    bot, service, created = Bot(), Service(), []

    def factory(root):
        created.append(root)
        return service

    commands_work.register_work_commands(bot, root=tmp_path, enabled=True, service_factory=factory)
    return bot, service, created


def run(bot, ctx, action="help", value=""):
    asyncio.run(bot.work(ctx, action, value=value))
    return ctx.sent[-1][0]


@pytest.mark.parametrize("action", ["help", "recipes", "run", "list", "status", "cancel"])
def test_every_action_rejects_non_admins_before_service_access(integration, action):
    bot, service, created = integration
    assert "restricted" in run(bot, Context(author=99), action, "tests")
    assert not created and not service.calls


@pytest.mark.parametrize("action", ["help", "recipes", "run", "list", "status", "cancel"])
def test_every_action_requires_private_dm(integration, action):
    bot, service, created = integration
    text = run(bot, Context(guild=SimpleNamespace(id=9)), action, "tests")
    assert "private DM" in text
    assert not created


def test_context_allowlist_and_disabled_tools_are_enforced(integration, monkeypatch):
    bot, service, created = integration
    monkeypatch.setattr(permissions, "ALLOWED_CHANNELS", {"88"})
    assert "restricted" in run(bot, Context(), "recipes")
    monkeypatch.setattr(permissions, "ALLOWED_CHANNELS", set())
    monkeypatch.setattr(config, "TOOLS_ENABLED", False)
    assert "disabled" in run(bot, Context(), "recipes")
    assert not created


def test_submission_is_deduplicated_by_message_id_and_account(integration):
    bot, service, _ = integration
    ctx = Context()
    first = run(bot, ctx, "run", "tests")
    second = run(bot, ctx, "run", "tests")
    assert first == second
    assert "queued" in first and "not completed" in first
    assert len(service.jobs) == 1
    assert service.calls == [("submit", "tests", "discord:1", "discord:123")] * 2
    run(bot, Context(author=2), "run", "tests")
    assert len(service.jobs) == 2


def test_status_and_cancellation_use_immutable_account_not_canonical_alias(integration):
    bot, service, _ = integration
    run(bot, Context(), "run", "tests")
    attacker = Context(author=2)
    attacker.canonical_id = "alice"  # Any user-chosen alias is irrelevant.
    text = run(bot, attacker, "status", "job1")
    assert "unavailable" in text
    assert "private" not in text and "owner" not in text
    assert "unavailable" in run(bot, attacker, "cancel", "job1")
    assert service.jobs["job1"]["state"] == "queued"
    assert "no workflow jobs" in run(bot, attacker, "list")


def test_logs_only_in_status_and_mentions_are_disabled(integration):
    bot, service, _ = integration
    ctx = Context()
    assert "private output" not in run(bot, ctx, "run", "tests")
    assert "private output" not in run(bot, ctx, "list")
    status = run(bot, ctx, "status", "job1")
    assert "private output" in status and "untrusted" in status
    assert "secret" not in status
    for _, kwargs in ctx.sent:
        assert kwargs["allowed_mentions"].everyone is False
        assert kwargs["allowed_mentions"].users is False
        assert kwargs["allowed_mentions"].roles is False
        assert kwargs["suppress_embeds"] is True


def test_work_help_uses_actual_prefix_and_no_service(integration):
    bot, _, created = integration
    assert "?work run" in run(bot, Context())
    assert not created


def test_invalid_requests_do_not_expose_errors_or_execute_commands(integration):
    bot, service, _ = integration
    assert "unavailable" in run(bot, Context(), "run", "tests; calc.exe")
    assert not service.jobs
    assert "?work run" in run(bot, Context(), "run", "")
    assert "?work run" in run(bot, Context(), "recipes", "extra")


def test_disabled_automation_and_bot_authors_never_open_service(monkeypatch):
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", {"1"})
    monkeypatch.setattr(permissions, "ALLOWED_CHANNELS", set())
    monkeypatch.setattr(config, "TOOLS_ENABLED", True)
    bot = Bot()
    commands_work.register_work_commands(bot, enabled=False,
                                         service_factory=lambda root: pytest.fail("must stay disabled"))
    assert "disabled" in run(bot, Context(), "recipes")
    ctx = Context()
    ctx.author.bot = True
    assert "restricted" in run(bot, ctx, "recipes")


def test_phone_command_to_real_worker_and_result(integration, tmp_path):
    from autonomy import JobService
    directory = tmp_path / ".rin"
    directory.mkdir()
    (directory / "automation.json").write_text(json.dumps({"version": 1, "recipes": {"check": {
        "description": "Integration check", "argv": [sys.executable, "-c", "print('phone integration passed')"],
        "cwd": str(tmp_path), "timeout_seconds": 10,
    }}}), encoding="utf-8")
    bot = Bot()
    commands_work.register_work_commands(bot, root=tmp_path, enabled=True)
    ctx = Context()
    first = run(bot, ctx, "run", "check")
    assert "queued" in first
    assert run(bot, ctx, "run", "check") == first
    service = JobService(tmp_path)
    jobs = service.list_jobs("discord:1")
    assert len(jobs) == 1
    with service.worker():
        assert service.run_once()
    text = run(bot, ctx, "status", jobs[0]["id"])
    assert "succeeded" in text and "phone integration passed" in text

    # Natural conversation in this same private account can inspect the job
    # made by !work; aliases never change its transport owner.
    from tools.automation import register_automation_tools
    from tools.executor import ToolExecutor
    from tools.permissions import ToolPermissions
    from tools.registry import ToolRegistry
    from tools.transport_context import private_discord_turn
    registry = ToolRegistry()
    register_automation_tools(registry, root=tmp_path, enabled=True)
    executor = ToolExecutor(registry=registry, permissions=ToolPermissions(
        allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path / "workspace"}))
    with private_discord_turn("1"):
        native_status = executor.execute("get_workflow_job", {"id": jobs[0]["id"]}, user_prompt="Did my test finish?",
                                         user_id="arbitrary-canonical-alias", surface="discord:1")
        native_submission = executor.execute("start_workflow", {"recipe": "check"}, user_prompt="Run the check again",
                                             user_id="arbitrary-canonical-alias", surface="discord:1")
    assert native_status.success and "phone integration passed" in native_status.data["output"]
    assert native_submission.success and native_submission.data["state"] == "queued"
    with service.worker():
        assert service.run_once()
    assert "succeeded" in run(bot, ctx, "status", native_submission.data["id"])
