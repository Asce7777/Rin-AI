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
