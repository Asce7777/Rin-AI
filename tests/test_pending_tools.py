from types import SimpleNamespace

from contracts import RuntimeState
from runtime.text_turn._pending import try_pending_tool_call
from tools.executor import ToolResult


def _confirm(state, executor, allow_tools):
    return try_pending_tool_call(
        text="yes", text_for_brain="yes", trace_id="test", state=state,
        mem_store=None, voice_store=None, tool_executor=executor,
        allow_tools_for_user=lambda uid: allow_tools,
        call_local=lambda *a: "", call_openai=lambda *a: "",
        add_turn_to_history=lambda *a: None,
    )


def test_another_speaker_cannot_confirm_with_the_requesters_stored_voice_score(monkeypatch):
    monkeypatch.setattr("runtime.text_turn._pending.is_protected_user", lambda uid: uid == "owner")
    state = RuntimeState(user_id="visitor", stt_mode="local", pending_tool_call={
        "name": "write_file", "args": {"path": "x.txt", "content": "hello"},
        "user_id": "owner", "voice_score": 0.95, "voice_threshold": 0.8,
    })

    def execute(*a, **k):
        raise AssertionError("a different speaker must not execute the pending action")

    result = _confirm(state, SimpleNamespace(execute=execute), allow_tools=False)
    assert "someone else" in result.reply
    assert state.pending_tool_call is None


def test_same_speaker_can_confirm_a_short_voice_reply_and_hear_the_result(monkeypatch):
    monkeypatch.setattr("runtime.text_turn._pending.is_protected_user", lambda uid: uid == "owner")
    state = RuntimeState(user_id="owner", stt_mode="local", pending_tool_call={
        "name": "open_url", "args": {"url": "https://example.com"},
        "user_id": "owner", "voice_score": 0.95, "voice_threshold": 0.8,
    })
    calls = []

    def execute(*a, **k):
        calls.append((a, k))
        return ToolResult(tool_name="open_url", success=True, summary="Opened example.com.")

    result = _confirm(state, SimpleNamespace(execute=execute), allow_tools=False)
    assert result.reply == "Opened example.com."
    assert len(calls) == 1
    assert calls[0][1]["confirmed"] is True
    assert state.pending_tool_call is None


def test_confirmation_from_another_surface_keeps_action_pending():
    pending = {"name": "write_file", "args": {"path": "one.txt", "content": "note"}, "user_id": "owner", "surface": "local"}
    state = RuntimeState(user_id="owner", stt_mode="local", reminder_surface="discord:1", pending_tool_call=pending)

    def execute(*a, **k):
        raise AssertionError("confirmation came from a different conversation")

    result = _confirm(state, SimpleNamespace(execute=execute), allow_tools=True)
    assert "same conversation" in result.reply
    assert state.pending_tool_call is pending


def _natural(text, state, executor):
    from runtime.text_turn._natural_tool import try_natural_tool

    return try_natural_tool(
        text=text, text_for_brain=text, trace_id="test", state=state,
        nlu=SimpleNamespace(actions=[]), tool_executor=executor, voice_store=None,
        allow_tools_for_user=lambda uid: True,
        call_local=lambda *a: "", call_openai=lambda *a: "",
        add_turn_to_history=lambda *a: None,
        summarize_file_contents=lambda *a: "File summary.",
    )


def test_natural_memory_off_confirmation_redacts_audit_and_keeps_history_in_ram(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from tools.builtins import build_default_registry
    from tools.executor import ToolExecutor
    from tools.permissions import ToolPermissions

    history = Mock()
    monkeypatch.setattr("runtime.session.add_turn_to_history", history)
    audit = Mock()
    executor = ToolExecutor(
        registry=build_default_registry(), audit_logger=audit,
        permissions=ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}, workspace_dir=tmp_path),
    )
    state = RuntimeState(user_id="owner", stt_mode="local", memory_write_enabled=False, reminder_surface="discord:8")
    _natural("create file named note.txt with content private note", state, executor)
    assert state.pending_tool_call["audit_private"] is True
    assert state.pending_tool_call["surface"] == "discord:8"
    state.memory_write_enabled = True
    result = _confirm(state, executor, allow_tools=True)
    assert not result.allow_persistence
    assert (tmp_path / "note.txt").read_text() == "private note"
    assert history.call_args.kwargs["persist"] is False
    entry = audit.log.call_args.args[0]
    assert entry["private"] is True
    assert not {"args", "user_prompt", "summary", "error"} & entry.keys()


def test_natural_full_file_confirmation_retains_privacy_and_surface(monkeypatch):
    monkeypatch.setattr("runtime.text_turn._natural_tool._resolve_read_path", lambda path: (path, [], False))
    state = RuntimeState(user_id="owner", stt_mode="local", memory_write_enabled=False, turn_private=True, reminder_surface="discord:8")
    executor = SimpleNamespace(execute=lambda *a, **k: ToolResult(
        tool_name="read_file", success=True,
        data={"path": "notes.txt", "content": "x" * 2500, "over_limit": True},
    ))
    result = _natural("read file notes.txt", state, executor)
    assert "full file" in result.reply
    assert state.pending_tool_call["name"] == "read_file_full"
    assert state.pending_tool_call["surface"] == "discord:8"
    assert state.pending_tool_call["private"] is True
    assert state.pending_tool_call["audit_private"] is True
