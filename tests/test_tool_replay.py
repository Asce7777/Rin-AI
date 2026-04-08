from pathlib import Path

from tools.builtins import build_default_registry
from tools.executor import ToolExecutor
from tools.parser import parse_tool_calls
from tools.permissions import ToolPermissions


def test_tool_call_replay_writes_file(tmp_path: Path):
    registry = build_default_registry()
    perms = ToolPermissions(
        allowed_read_roots={tmp_path},
        allowed_write_roots={tmp_path},
        allow_delete=False,
        max_total_arg_bytes=20000,
    )
    executor = ToolExecutor(registry=registry, permissions=perms)
    target = tmp_path / "out.txt"
    actions = [
        f'ACTION:TOOL name=write_file_chunk confirm=true args={{"path":"{target}","content":"hello","offset":0,"chunk_index":1}}',
        f'ACTION:TOOL name=write_file_chunk confirm=true args={{"path":"{target}","content":" world","offset":5,"chunk_index":2}}',
    ]
    for line in actions:
        calls, _, errors = parse_tool_calls(line)
        assert errors == []
        assert len(calls) == 1
        res = executor.execute(
            calls[0].name,
            calls[0].args,
            user_prompt="test",
            confirmed=calls[0].confirmed,
        )
        assert res.success
    assert target.read_text(encoding="utf-8") == "hello world"
