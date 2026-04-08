from pathlib import Path

from tools.builtins import build_default_registry
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions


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
