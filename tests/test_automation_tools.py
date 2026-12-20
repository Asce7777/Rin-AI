import json
import sys

import pytest

from tools.automation import register_automation_tools
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions
from tools.registry import ToolRegistry
from tools.transport_context import private_discord_turn


class Service:
    def __init__(self):
        self.calls = []
        self.job = {"id": "job1", "owner": "local:alice", "recipe": "tests",
                    "state": "queued", "output": "private output", "argv": ["secret"],
                    "exit_code": None, "error": "private implementation details"}

    def recipes(self):
        self.calls.append(("recipes",))
        return [{"name": "tests", "description": "Run tests", "argv": ["secret"]}]

    def submit(self, recipe, owner, request_key=None):
        self.calls.append(("submit", recipe, owner, request_key))
        return dict(self.job, owner=owner)

    def list_jobs(self, owner, limit=10):
        self.calls.append(("list", owner, limit))
        return [self.job]

    def get(self, job_id, owner):
        self.calls.append(("get", job_id, owner))
        if owner != self.job["owner"]:
            raise ValueError("database path and secret details")
        return self.job

    def cancel(self, job_id, owner):
        self.calls.append(("cancel", job_id, owner))
        return dict(self.job, state="cancelled")


def executor(tmp_path, *, enabled=True):
    service = Service()
    registry = ToolRegistry()
    creations = []

    def factory(root, **kwargs):
        creations.append(root)
        return service

    register_automation_tools(registry, root=tmp_path, enabled=enabled, service_factory=factory)
    perms = ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path})
    return ToolExecutor(registry=registry, permissions=perms), registry, service, creations


def call(tool_executor, name, args=None, **context):
    return tool_executor.execute(name, args or {}, user_prompt="Run my configured workflow",
                                 **{"user_id": "alice", "surface": "local", **context})


def test_disabled_tools_do_not_open_service_or_advertise_workflows(tmp_path):
    tool_executor, registry, service, creations = executor(tmp_path, enabled=False)
    assert not registry.list()
    assert not creations
    assert not tool_executor.available_tool_names(())


def test_enabled_tools_are_available_without_starting_worker(tmp_path):
    tool_executor, registry, service, creations = executor(tmp_path)
    assert "start_workflow" in tool_executor.available_tool_names(())
    assert not creations
    result = call(tool_executor, "start_workflow", {"recipe": "tests"}, trace_id="turn1")
    assert result.success
    assert result.data["state"] == "queued"
    assert "queued" in result.summary
    assert "owner" not in result.data and "argv" not in result.data and "output" not in result.data
    assert service.calls == [("submit", "tests", "local:alice", "tool:turn1:tests")]
    assert tool_executor.has_side_effects("start_workflow")
    assert not tool_executor.requires_confirmation("start_workflow")


@pytest.mark.parametrize("tool,args", [
    ("list_workflows", {}), ("start_workflow", {"recipe": "tests"}),
    ("list_workflow_jobs", {}), ("get_workflow_job", {"id": "job1"}),
    ("cancel_workflow_job", {"id": "job1"}),
])
@pytest.mark.parametrize("context", [
    {"surface": "discord:1"}, {"surface": "discord:999"}, {"surface": "phone"},
    {"surface": "local", "user_id": None}, {"surface": "local", "user_id": ""},
])
def test_no_service_access_for_remote_or_unidentified_tool_context(tmp_path, tool, args, context):
    tool_executor, _, service, creations = executor(tmp_path)
    result = call(tool_executor, tool, args, **context)
    assert not result.success
    assert not creations and not service.calls


@pytest.mark.parametrize("injected", [{"argv": ["cmd.exe"]}, {"cwd": "C:/"}, {"owner": "bob"}, {"env": {"TOKEN": "x"}}])
def test_model_cannot_supply_execution_settings(tmp_path, injected):
    tool_executor, _, service, creations = executor(tmp_path)
    result = call(tool_executor, "start_workflow", {"recipe": "tests", **injected})
    assert not result.success
    assert result.error.startswith("unknown_argument:")
    assert not creations


def test_output_only_on_explicit_job_lookup_and_is_bounded(tmp_path):
    tool_executor, _, service, _ = executor(tmp_path)
    service.job["output"] = "x" * 9000
    rows = call(tool_executor, "list_workflow_jobs").data
    assert "output" not in rows[0]
    result = call(tool_executor, "get_workflow_job", {"id": "job1"})
    assert result.success
    assert len(result.data["output"]) < 3000
    assert result.data["output_truncated"] is True
    assert result.data["output_is_untrusted"] is True
    assert "argv" not in result.data and "owner" not in result.data and "error" not in result.data
    denied = call(tool_executor, "get_workflow_job", {"id": "job1"}, user_id="bob")
    assert not denied.success
    assert "secret" not in denied.error


def test_recipes_do_not_disclose_command_definitions(tmp_path):
    tool_executor, _, _, _ = executor(tmp_path)
    assert call(tool_executor, "list_workflows").data == [{"name": "tests", "description": "Run tests"}]


@pytest.mark.parametrize("filler", ["x", "\x01", "\n"])
def test_model_receives_untrusted_marker_and_newest_output_within_budget(tmp_path, filler):
    from runtime.text_turn._agent import format_tool_result
    tool_executor, _, service, _ = executor(tmp_path)
    service.job["output"] = filler * 10000 + "\n142 tests passed"
    service.job["state"] = "succeeded"
    result = call(tool_executor, "get_workflow_job", {"id": "job1"})
    text = format_tool_result(result)
    assert len(text) < 4000
    assert "output_is_untrusted" in text
    assert "142 tests passed" in text
    assert "[Result shortened" not in text


def test_native_tool_to_real_worker_and_result(tmp_path):
    from autonomy import JobService
    directory = tmp_path / ".rin"
    directory.mkdir()
    (directory / "automation.json").write_text(json.dumps({"version": 1, "recipes": {"check": {
        "description": "Integration check", "argv": [sys.executable, "-c", "print('native integration passed')"],
        "cwd": str(tmp_path), "timeout_seconds": 10,
    }}}), encoding="utf-8")
    registry = ToolRegistry()
    register_automation_tools(registry, root=tmp_path, enabled=True)
    permissions = ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path / "workspace"})
    tool_executor = ToolExecutor(registry=registry, permissions=permissions)
    submission = call(tool_executor, "start_workflow", {"recipe": "check"}, trace_id="integration")
    assert submission.success and submission.data["state"] == "queued"
    job_id = submission.data["id"]
    service = JobService(tmp_path)
    with service.worker():
        assert service.run_once()
    status = call(tool_executor, "get_workflow_job", {"id": job_id})
    assert status.success and status.data["state"] == "succeeded"
    assert "native integration passed" in status.data["output"]


def test_native_tool_cannot_execute_from_custom_model_writable_root(tmp_path):
    directory = tmp_path / ".rin"
    directory.mkdir()
    model_dir = tmp_path / "custom-model-files"
    model_dir.mkdir()
    script = model_dir / "program.py"
    script.write_text("print('must not run')", encoding="utf-8")
    (directory / "automation.json").write_text(json.dumps({"version": 1, "recipes": {"check": {
        "description": "Unsafe source", "argv": [sys.executable, str(script)],
        "cwd": str(tmp_path), "timeout_seconds": 10,
    }}}), encoding="utf-8")
    registry = ToolRegistry()
    register_automation_tools(registry, root=tmp_path, enabled=True)
    permissions = ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={model_dir})
    tool_executor = ToolExecutor(registry=registry, permissions=permissions)
    assert not call(tool_executor, "start_workflow", {"recipe": "check"}).success


@pytest.mark.parametrize("tool,args", [
    ("list_workflows", {}), ("start_workflow", {"recipe": "tests"}),
    ("list_workflow_jobs", {}), ("get_workflow_job", {"id": "job1"}),
    ("cancel_workflow_job", {"id": "job1"}),
])
@pytest.mark.parametrize("scope,admins", [(None, {"1"}), ("2", {"1", "2"}), ("1", {"2"})])
def test_private_workflow_tools_require_matching_authorized_transport(tmp_path, monkeypatch, tool, args, scope, admins):
    from discord_app import permissions
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", admins)
    tool_executor, _, service, creations = executor(tmp_path)
    with private_discord_turn(scope):
        result = call(tool_executor, tool, args, surface="discord:1", user_id="claimed-owner")
    assert not result.success
    assert not creations and not service.calls


def test_private_workflow_job_owner_uses_discord_id_not_alias(tmp_path, monkeypatch):
    from discord_app import permissions
    monkeypatch.setattr(permissions, "ADMIN_USER_IDS", {"1"})
    tool_executor, _, service, _ = executor(tmp_path)
    with private_discord_turn("1"):
        submission = call(tool_executor, "start_workflow", {"recipe": "tests"},
                          surface="discord:1", user_id="shared-alias")
    assert submission.success
    assert service.calls[0] == ("submit", "tests", "discord:1", None)
