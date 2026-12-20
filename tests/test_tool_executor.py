from pathlib import Path

import pytest

from tools.builtins import build_default_registry
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions
from tools.registry import ToolDefinition, ToolRegistry, ToolSchema


def test_tool_executor_requires_confirmation(tmp_path: Path):
    registry = build_default_registry()
    perms = ToolPermissions(
        allowed_read_roots={tmp_path},
        allowed_write_roots={tmp_path},
        allow_delete=False,
        max_total_arg_bytes=20000,
    )
    executor = ToolExecutor(registry=registry, permissions=perms)
    res = executor.execute(
        "write_file",
        {"path": str(tmp_path / "x.txt"), "content": "hi"},
        user_prompt="test",
        confirmed=False,
    )
    assert not res.success
    assert res.error == "confirmation_required"


def test_tool_executor_write_file_success(tmp_path: Path):
    registry = build_default_registry()
    perms = ToolPermissions(
        allowed_read_roots={tmp_path},
        allowed_write_roots={tmp_path},
        allow_delete=False,
        max_total_arg_bytes=20000,
    )
    executor = ToolExecutor(registry=registry, permissions=perms)
    res = executor.execute(
        "write_file",
        {"path": str(tmp_path / "x.txt"), "content": "hello"},
        user_prompt="test",
        confirmed=True,
    )
    assert res.success
    assert (tmp_path / "x.txt").read_text(encoding="utf-8") == "hello"


def test_tool_executor_rate_limit(tmp_path: Path):
    registry = build_default_registry()
    perms = ToolPermissions(
        allowed_read_roots={tmp_path},
        allowed_write_roots={tmp_path},
        allow_delete=False,
        max_total_arg_bytes=20000,
    )
    executor = ToolExecutor(registry=registry, permissions=perms, rate_limit_per_minute=1)
    res1 = executor.execute(
        "write_file",
        {"path": str(tmp_path / "x.txt"), "content": "hello"},
        user_prompt="test",
        confirmed=True,
    )
    res2 = executor.execute(
        "write_file",
        {"path": str(tmp_path / "y.txt"), "content": "world"},
        user_prompt="test",
        confirmed=True,
    )
    assert res1.success
    assert not res2.success
    assert res2.error == "rate_limited"


def test_cooldown_rejections_do_not_consume_the_global_budget(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr("tools.executor.time.monotonic", lambda: now[0])
    executor = ToolExecutor(
        registry=build_default_registry(),
        permissions=ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}),
        rate_limit_per_minute=2,
        cooldowns={"write_file": 10.0},
    )
    args = {"path": str(tmp_path / "note.txt"), "content": "hello"}
    assert executor.execute("write_file", args, user_prompt="write", confirmed=True).success
    for _ in range(3):
        res = executor.execute("write_file", args, user_prompt="write", confirmed=True)
        assert res.error == "cooldown_active"
    now[0] += 10.0
    assert executor.execute("write_file", args, user_prompt="write", confirmed=True).success
    assert executor.execute("write_file", args, user_prompt="write", confirmed=True).error == "rate_limited"
    now[0] += 60.0
    assert executor.execute("write_file", args, user_prompt="write", confirmed=True).success


def test_formatter_and_audit_failures_do_not_undo_successful_actions(tmp_path):
    calls = []

    def handler(args, ctx):
        calls.append(args)
        return {"completed": True}

    def broken_summary(data):
        raise RuntimeError("formatter failed")

    class BrokenAudit:
        def log(self, entry):
            raise OSError("disk full")

    registry = ToolRegistry()
    registry.register(ToolDefinition(
        schema=ToolSchema(name="act", description="", args_schema={"type": "object"}),
        handler=handler,
        summarize=broken_summary,
    ))
    executor = ToolExecutor(
        registry=registry,
        permissions=ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}),
        audit_logger=BrokenAudit(),
    )
    result = executor.execute("act", {}, user_prompt="do it")
    assert result.success
    assert result.data == {"completed": True}
    assert result.summary == "act completed."
    assert result.meta["summary_error"] == "formatter failed"
    assert result.meta["audit_error"] == "disk full"
    assert len(calls) == 1


def _recording_executor(tmp_path, schema):
    seen = []
    registry = ToolRegistry()
    registry.register(ToolDefinition(
        schema=ToolSchema(name="act", description="", args_schema=schema),
        handler=lambda args, ctx: seen.append(args) or "ok",
    ))
    permissions = ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path})
    return ToolExecutor(registry=registry, permissions=permissions), seen


_LOOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string"},
        "level": {"type": "integer", "minimum": 0, "maximum": 100},
        "steps": {"type": "integer"},
        "ratio": {"type": "number"},
        "note": {"type": ["string", "null"]},
    },
    "required": ["action"],
}


def test_harmless_argument_slips_are_repaired_before_validation(tmp_path):
    executor, seen = _recording_executor(tmp_path, _LOOSE_SCHEMA)
    sent = {"action": "set", "level": 30.0, "steps": None, "ratio": "0.5", "note": None}
    assert executor.execute("act", sent, user_prompt="x").success
    assert seen == [{"action": "set", "level": 30, "ratio": 0.5, "note": None}]
    assert type(seen[0]["level"]) is int
    # The caller's own arguments are not rewritten.
    assert sent == {"action": "set", "level": 30.0, "steps": None, "ratio": "0.5", "note": None}
    for level in ("30", " 30 ", "30.0"):
        assert executor.execute("act", {"action": "set", "level": level}, user_prompt="x").success
        assert seen[-1]["level"] == 30 and type(seen[-1]["level"]) is int


@pytest.mark.parametrize("args,error", [
    ({"action": "set", "level": 30.5}, "invalid_type:level"),
    ({"action": "set", "level": "thirty"}, "invalid_type:level"),
    ({"action": "set", "level": "1e3"}, "invalid_type:level"),
    ({"action": "set", "level": True}, "invalid_type:level"),
    ({"action": "set", "level": "140"}, "out_of_range:level"),
    ({"action": "set", "ratio": "nan"}, "invalid_type:ratio"),
    ({"action": None}, "invalid_type:action"),
    ({"action": 5}, "invalid_type:action"),
    ({"level": 3}, "missing_required:action"),
])
def test_real_argument_mistakes_are_still_rejected(tmp_path, args, error):
    executor, seen = _recording_executor(tmp_path, _LOOSE_SCHEMA)
    result = executor.execute("act", args, user_prompt="x")
    assert not result.success and result.error == error
    assert seen == []


def test_volume_call_with_float_level_and_null_steps_runs(tmp_path, monkeypatch):
    from tools import system_control

    levels = []
    monkeypatch.setattr(system_control, "set_volume", lambda level: levels.append(level) or {"level": level, "muted": False})
    executor = ToolExecutor(
        registry=build_default_registry(),
        permissions=ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}),
    )
    result = executor.execute("system_volume", {"action": "set", "level": 30.0, "steps": None}, user_prompt="x")
    assert result.success and levels == [30]


def test_delete_is_only_offered_to_the_model_when_deleting_is_allowed(tmp_path):
    registry = build_default_registry()
    off = ToolExecutor(registry=registry, permissions=ToolPermissions(
        allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}, allow_delete=False))
    on = ToolExecutor(registry=registry, permissions=ToolPermissions(
        allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}, allow_delete=True))
    offered = ("read_file", "write_file", "delete_file")
    assert off.available_tool_names(offered) == ("read_file", "write_file")
    assert [spec["function"]["name"] for spec in off.tool_specs(offered)] == ["read_file", "write_file"]
    assert on.available_tool_names(offered) == offered
    assert [spec["function"]["name"] for spec in on.tool_specs(offered)] == list(offered)


def test_concurrent_calls_share_one_atomic_rate_limit(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    registry = ToolRegistry()
    registry.register(ToolDefinition(
        schema=ToolSchema(name="act", description="", args_schema={"type": "object"}),
        handler=lambda args, ctx: "ok",
    ))
    executor = ToolExecutor(
        registry=registry,
        permissions=ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}),
        rate_limit_per_minute=1,
    )
    barrier = Barrier(8)

    def run(_):
        barrier.wait(timeout=5)
        return executor.execute("act", {}, user_prompt="do it")

    with ThreadPoolExecutor(max_workers=8) as workers:
        results = list(workers.map(run, range(8)))
    assert sum(r.success for r in results) == 1
    assert sum(r.error == "rate_limited" for r in results) == 7
