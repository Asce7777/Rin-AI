from pathlib import Path

from contracts import IntentResult, ResponseDraft, RuntimeState, Transcript
from runtime.text_turn._post_brain import handle_brain_tool_calls
from tools.builtins import build_default_registry
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions, is_path_allowed


def _executor(tmp_path: Path) -> ToolExecutor:
    ws = tmp_path / "rin_workspace"
    ws.mkdir()
    perms = ToolPermissions(
        allowed_read_roots={tmp_path},
        allowed_write_roots={ws},
        allow_delete=True,
        workspace_dir=ws,
    )
    return ToolExecutor(registry=build_default_registry(), permissions=perms)


def test_secrets_and_databases_are_denied(tmp_path):
    assert not is_path_allowed(tmp_path / ".env", {tmp_path})
    assert not is_path_allowed(tmp_path / "memory_db" / "rin_memory.db", {tmp_path})
    assert is_path_allowed(tmp_path / "notes.txt", {tmp_path})


def test_relative_writes_land_in_workspace(tmp_path):
    ex = _executor(tmp_path)
    res = ex.execute("write_file", {"path": "notes.txt", "content": "hi"}, user_prompt="t", confirmed=True)
    assert res.success
    assert (tmp_path / "rin_workspace" / "notes.txt").read_text(encoding="utf-8") == "hi"


def test_writes_outside_workspace_and_secret_reads_are_refused(tmp_path):
    ex = _executor(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=x", encoding="utf-8")
    res = ex.execute("write_file", {"path": str(tmp_path / "main.py"), "content": "x"}, user_prompt="t", confirmed=True)
    assert not res.success and res.error == "path_not_allowed"
    res = ex.execute("read_file", {"path": str(tmp_path / ".env")}, user_prompt="t")
    assert not res.success and res.error == "path_not_allowed"


def test_audit_and_session_logs_are_not_readable_or_listed(tmp_path):
    ex = _executor(tmp_path)
    for folder in ("logs", "log_archive"):
        log = tmp_path / folder / "tool_calls_2026-12-01.jsonl"
        log.parent.mkdir()
        log.write_text('{"tool": "clipboard", "summary": "copied secret"}', encoding="utf-8")
        assert not is_path_allowed(log, {tmp_path})
        res = ex.execute("read_file", {"path": str(log)}, user_prompt="t")
        assert not res.success and res.error == "path_not_allowed"
    (tmp_path / "changelog.txt").write_text("notes", encoding="utf-8")
    listed = ex.execute("list_files", {"path": str(tmp_path), "recursive": True}, user_prompt="t")
    names = {entry["name"] for entry in listed.data["entries"]}
    assert "changelog.txt" in names and not any(name.startswith(("logs", "log_archive")) for name in names)


def test_read_file_honours_a_requested_limit_and_never_reads_without_bound(tmp_path, monkeypatch):
    from tools import builtins

    ex = _executor(tmp_path)
    big = tmp_path / "big.txt"
    big.write_text("".join(f"line {i}\n" for i in range(1000)), encoding="utf-8")
    total = len(big.read_text(encoding="utf-8"))

    capped = ex.execute("read_file", {"path": str(big), "max_chars": 300}, user_prompt="t").data
    assert capped["content"] == big.read_text(encoding="utf-8")[:300]
    assert capped["over_limit"] is True and capped["max_chars"] == 300

    # Without a requested limit the callers still get the text they search and summarise.
    default = ex.execute("read_file", {"path": str(big)}, user_prompt="t").data
    assert len(default["content"]) == total and default["over_limit"] is True

    small = tmp_path / "small.txt"
    small.write_text("short", encoding="utf-8")
    fits = ex.execute("read_file", {"path": str(small), "max_chars": 300}, user_prompt="t").data
    assert fits["content"] == "short" and fits["over_limit"] is False

    monkeypatch.setattr(builtins, "_READ_FILE_CEILING_CHARS", 500)
    bounded = ex.execute("read_file", {"path": str(big)}, user_prompt="t").data
    assert len(bounded["content"]) == 500 and bounded["over_limit"] is True
    found = ex.execute("read_file", {"path": str(big), "find": "line 7"}, user_prompt="t").data
    assert found["content"].startswith("8: line 7") and "line 700" not in found["content"]


def test_model_cannot_self_confirm_writes(tmp_path):
    ex = _executor(tmp_path)
    state = RuntimeState(user_id="nathan", stt_mode="local")
    draft = ResponseDraft(
        trace_id="t",
        text='ACTION:TOOL name=write_file confirm=true args={"path": "x.txt", "content": "hi"}\nDone!',
        source="local",
    )
    spoken = []

    def _no_second_pass(*_a, **_k):
        raise AssertionError("the brain must not be re-run while waiting for the user")

    _, cleaned = handle_brain_tool_calls(
        draft=draft,
        transcript=Transcript(trace_id="t", raw_text="write x", normalized_text="write x"),
        intent_result=IntentResult(trace_id="t"),
        state=state,
        text_for_brain="write x",
        trace_id="t",
        full_context="",
        brain_knobs=None,
        callers=(None, None, None, None),
        on_sentence=spoken.append,
        tool_executor=ex,
        actions_executed=[],
        allow_tools_for_user=lambda _uid: True,
        run_brain_fn=_no_second_pass,
    )
    assert not (tmp_path / "rin_workspace" / "x.txt").exists()
    assert state.pending_tool_call["name"] == "write_file"
    assert "go ahead" in cleaned
    assert spoken == [cleaned]
