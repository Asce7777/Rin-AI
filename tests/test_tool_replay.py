import json
from pathlib import Path

from tools.builtins import build_default_registry
from tools.executor import ToolExecutor
from tools.parser import parse_tool_calls
from tools.permissions import ToolPermissions


def _build_action(target: Path, content: str, offset: int, chunk_index: int) -> str:
    """Build an ACTION:TOOL line with JSON-safe args.

    Using json.dumps avoids the audit BUG-10 issue where naive f-string
    interpolation of a Windows path (which contains backslashes) produced
    invalid JSON like ``"path":"C:\\Users\\..."`` -> ``\\U`` escape error.
    """
    args = {
        "path": str(target),
        "content": content,
        "offset": offset,
        "chunk_index": chunk_index,
    }
    return f"ACTION:TOOL name=write_file_chunk confirm=true args={json.dumps(args)}"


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
        _build_action(target, "hello", offset=0, chunk_index=1),
        _build_action(target, " world", offset=5, chunk_index=2),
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
