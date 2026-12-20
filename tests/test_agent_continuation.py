import json

from brains.chat import ChatResult, ToolCallRequest
from brains.context_budget import SYNTHETIC_USER_KEY
from test_agent_turn import FakeBrain, _executor, _turn


def test_nudge_keeps_its_turn_marker_across_confirmation_serialization(tmp_path):
    executor = _executor(tmp_path)
    brain = FakeBrain(
        ChatResult(content="Let me check that."),
        ChatResult(content="", tool_calls=[ToolCallRequest("write", "write_file", {"path": "note.txt", "content": "saved"})]),
        ChatResult(content="Your note is saved."),
    )
    request = "Write my note"
    _, state, _ = _turn(tmp_path, text=request, brain=brain, tool_executor=executor, allow_tools=True,
                         user_id="u-agent-nudge-confirm")
    # Exercise the same plain-data persistence/rehydration used by confirmations.
    state.pending_tool_call = json.loads(json.dumps(state.pending_tool_call))
    packed = state.pending_tool_call["native_continuation"]["messages"]
    assert sum(bool(m.get(SYNTHETIC_USER_KEY)) for m in packed) == 1
    result, state, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor,
                             allow_tools=True, state=state)
    resumed = brain.calls[-1]["messages"]
    assert sum(bool(m.get(SYNTHETIC_USER_KEY)) for m in resumed) == 1
    assert any(m["role"] == "user" and request in m["content"] and not m.get(SYNTHETIC_USER_KEY)
               for m in resumed)
    assert resumed[-1]["role"] == "tool" and resumed[-1]["tool_call_id"] == "write"
    assert result.reply == "Your note is saved."
    assert (tmp_path / "rin_workspace" / "note.txt").read_text() == "saved"
    assert state.pending_tool_call is None


def test_simple_action_does_not_drop_the_following_read(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.builtins.webbrowser.open", lambda *a, **k: True)
    monkeypatch.setattr("runtime.text_turn._post_brain.TOOLS_CONFIRM_OPEN_URL", False)
    executor = _executor(tmp_path)
    (tmp_path / "rin_workspace" / "note.txt").write_text("buy milk", encoding="utf-8")
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("open", "open_url", {"url": "https://example.com"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("read", "read_file", {"path": "note.txt"})]),
        ChatResult(content="Opened the site. Your note says buy milk."),
    )
    result, _, _ = _turn(tmp_path, text="Open the site then read my note", brain=brain,
                         tool_executor=executor, allow_tools=True)
    assert [a["payload"]["name"] for a in result.actions_executed if a["type"] == "TOOL_CALL"] == ["open_url", "read_file"]
    assert "buy milk" in result.reply


def test_confirmation_retains_multiple_actions_and_does_not_repeat_them(tmp_path):
    executor = _executor(tmp_path)
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[
            ToolCallRequest("first", "write_file", {"path": "one.txt", "content": "one", "append": True}),
            ToolCallRequest("second", "write_file", {"path": "two.txt", "content": "two", "append": True}),
        ]),
        ChatResult(content="Both notes are saved."),
    )
    result, state, _ = _turn(tmp_path, text="Create both notes", brain=brain, tool_executor=executor, allow_tools=True)
    assert state.pending_tool_call["args"]["path"] == "one.txt"
    json.dumps(state.pending_tool_call)  # continuation is data, not a captured live callback
    first, state, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert (tmp_path / "rin_workspace" / "one.txt").read_text() == "one"
    assert not (tmp_path / "rin_workspace" / "two.txt").exists()
    assert state.pending_tool_call["args"]["path"] == "two.txt"
    second, state, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert second.reply == "Both notes are saved."
    assert (tmp_path / "rin_workspace" / "two.txt").read_text() == "two"
    assert (tmp_path / "rin_workspace" / "one.txt").read_text() == "one"
    assert state.pending_tool_call is None
    assert len(brain.calls) == 2
    tools = [m for m in brain.calls[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tools] == ["first", "second"]


def test_cancel_discards_the_remaining_task(tmp_path):
    executor = _executor(tmp_path)
    brain = FakeBrain(ChatResult(content="", tool_calls=[
        ToolCallRequest("first", "write_file", {"path": "one.txt", "content": "one"}),
        ToolCallRequest("second", "write_file", {"path": "two.txt", "content": "two"}),
    ]))
    _, state, _ = _turn(tmp_path, text="Create both notes", brain=brain, tool_executor=executor, allow_tools=True)
    result, state, _ = _turn(tmp_path, text="cancel", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert "cancelled" in result.reply
    assert state.pending_tool_call is None
    assert not list((tmp_path / "rin_workspace").iterdir())
    assert len(brain.calls) == 1


def test_repeated_successful_side_effect_is_replayed_without_execution(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("tools.builtins.webbrowser.open", lambda url, **k: opened.append(url) or True)
    monkeypatch.setattr("runtime.text_turn._post_brain.TOOLS_CONFIRM_OPEN_URL", False)
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("first", "open_url", {"url": "https://example.com"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("second", "open_url", {"url": "https://example.com"})]),
        ChatResult(content="The site is open."),
    )
    result, _, _ = _turn(tmp_path, text="Open my site", brain=brain, tool_executor=_executor(tmp_path), allow_tools=True)
    assert opened == ["https://example.com"]
    assert len([a for a in result.actions_executed if a["type"] == "TOOL_CALL"]) == 1
    assert "Already completed" in brain.calls[2]["messages"][-1]["content"]


def test_repeated_key_presses_and_volume_steps_run_every_time(tmp_path, monkeypatch):
    pressed, levels = [], []
    monkeypatch.setattr("tools.system_control._press_key", lambda vk, times=1: pressed.append((vk, times)))
    monkeypatch.setattr("tools.system_control.set_volume",
                        lambda level: levels.append(level) or {"level": level, "muted": False})
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[
            ToolCallRequest("n1", "media_control", {"action": "next"}),
            ToolCallRequest("n2", "media_control", {"action": "next"}),
            ToolCallRequest("u1", "system_volume", {"action": "up", "steps": 2}),
        ]),
        ChatResult(content="", tool_calls=[
            ToolCallRequest("u2", "system_volume", {"action": "up", "steps": 2}),
            ToolCallRequest("s1", "system_volume", {"action": "set", "level": 30}),
            ToolCallRequest("s2", "system_volume", {"action": "set", "level": 30}),
        ]),
        ChatResult(content="Two songs ahead, and louder."),
    )
    result, _, _ = _turn(tmp_path, text="Two songs ahead and louder twice", brain=brain,
                         tool_executor=_executor(tmp_path), allow_tools=True)
    assert pressed == [(0xB0, 1), (0xB0, 1), (0xAF, 2), (0xAF, 2)]
    # An exact setting is not a step: asking for it twice still runs it once.
    assert levels == [30]
    tools = {m["tool_call_id"]: m["content"] for m in brain.calls[-1]["messages"] if m["role"] == "tool"}
    assert [call for call, content in tools.items() if "Already completed" in content] == ["s2"]
    assert result.reply == "Two songs ahead, and louder."


def test_a_failed_call_skips_remaining_actions_until_the_model_replans(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr("tools.builtins.webbrowser.open", lambda url, **k: opened.append(url) and False)
    monkeypatch.setattr("runtime.text_turn._post_brain.TOOLS_CONFIRM_OPEN_URL", False)
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[
            ToolCallRequest("first", "open_url", {"url": "https://first.example.com"}),
            ToolCallRequest("second", "open_url", {"url": "https://second.example.com"}),
        ]),
        ChatResult(content="I couldn't open the first site, so I stopped."),
    )
    result, _, _ = _turn(tmp_path, text="Open both sites", brain=brain, tool_executor=_executor(tmp_path), allow_tools=True)
    assert opened == ["https://first.example.com"]
    assert "Not executed" in brain.calls[1]["messages"][-1]["content"]
    assert not result.actions_executed[-1]["success"]


def test_a_large_tool_batch_is_bounded(tmp_path, monkeypatch):
    from runtime.text_turn._agent import MAX_TOOL_CALLS

    opened = []
    monkeypatch.setattr("tools.builtins.webbrowser.open", lambda url, **k: opened.append(url) or True)
    monkeypatch.setattr("runtime.text_turn._post_brain.TOOLS_CONFIRM_OPEN_URL", False)
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest(str(i), "open_url", {"url": f"https://example.com/{i}"}) for i in range(MAX_TOOL_CALLS + 5)]),
        ChatResult(content="I opened the first batch and reached my task limit."),
    )
    _turn(tmp_path, text="Open the list of sites", brain=brain, tool_executor=_executor(tmp_path), allow_tools=True)
    assert len(opened) == MAX_TOOL_CALLS
    assert brain.calls[1]["tools"] is None
    assert "tool-call limit" in brain.calls[1]["messages"][-1]["content"]


def test_native_protocol_cleanup_preserves_code_examples():
    from runtime.text_turn._agent import _clean_tool_text

    code = '```xml\n<tool_call>{"name":"write_file"}</tool_call>\n```'
    assert _clean_tool_text(code + '\n<tool_call>{"name":"open_url"}</tool_call>') == code


def test_code_example_does_not_nudge_the_model_to_execute_an_action(tmp_path):
    from contracts import RuntimeState

    code = '```python\nprint("I will open the file.")\n```'
    brain = FakeBrain(ChatResult(content=code))
    state = RuntimeState(user_id="u-agent-code", stt_mode="local", response_mode="text")
    result, _, _ = _turn(tmp_path, text="Show a Python greeting example", brain=brain,
                         tool_executor=_executor(tmp_path), allow_tools=True, state=state)
    assert len(brain.calls) == 1
    assert result.reply == code


def test_reads_are_fresh_after_a_confirmed_write(tmp_path):
    executor = _executor(tmp_path)
    note = tmp_path / "rin_workspace" / "note.txt"
    note.write_text("before")
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("read1", "read_file", {"path": "note.txt"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("write", "write_file", {"path": "note.txt", "content": "after"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("read2", "read_file", {"path": "note.txt"})]),
        ChatResult(content="Verified the note now says after."),
    )
    _, state, _ = _turn(tmp_path, text="Update my note then verify it", brain=brain, tool_executor=executor, allow_tools=True)
    result, _, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert "after" in brain.calls[-1]["messages"][-1]["content"]
    assert [a["payload"]["name"] for a in result.actions_executed] == ["write_file", "read_file"]


def test_confirmed_action_is_not_repeated_or_reconfirmed(tmp_path):
    executor = _executor(tmp_path)
    args = {"path": "note.txt", "content": "once", "append": True}
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("write1", "write_file", args)]),
        ChatResult(content="", tool_calls=[ToolCallRequest("write2", "write_file", args)]),
        ChatResult(content="Saved your note."),
    )
    _, state, _ = _turn(tmp_path, text="Save my note", brain=brain, tool_executor=executor, allow_tools=True)
    result, state, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert (tmp_path / "rin_workspace" / "note.txt").read_text() == "once"
    assert state.pending_tool_call is None
    assert len(result.actions_executed) == 1


def test_private_task_stays_private_across_confirmation_and_continuation(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from contracts import ActionRequest

    history = Mock()
    monkeypatch.setattr("runtime.text_turn._core._add_turn_to_history", history)
    executor = _executor(tmp_path)
    audit = Mock()
    executor._audit = audit
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[
            ToolCallRequest("one", "write_file", {"path": "one.txt", "content": "private note"}),
            ToolCallRequest("two", "write_file", {"path": "two.txt", "content": "private note"}),
        ]),
        ChatResult(content="Your private notes are saved."),
    )
    first, state, _ = _turn(tmp_path, text="Privately save both notes", brain=brain, tool_executor=executor, allow_tools=True,
                            nlu_actions=[ActionRequest(type="MEMORY_TURN", payload={"allow": False})])
    assert not first.allow_persistence
    assert state.pending_tool_call["private"] is True
    second, state, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert not second.allow_persistence
    assert state.pending_tool_call["private"] is True
    third, _, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert not third.allow_persistence
    history.assert_not_called()
    assert len(audit.log.call_args_list) == 2
    for call in audit.log.call_args_list:
        entry = call.args[0]
        assert entry["private"] is True
        assert not {"args", "user_prompt", "summary", "error"} & entry.keys()


def test_memory_off_task_keeps_live_context_but_no_audit_content_after_confirmation(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from contracts import RuntimeState
    from runtime.session import get_recent_turns

    state = RuntimeState(user_id="u-agent-memory-off", stt_mode="local", memory_write_enabled=False)
    executor = _executor(tmp_path)
    audit = Mock()
    executor._audit = audit
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("write", "write_file", {"path": "note.txt", "content": "private note"})]),
        ChatResult(content="Your note is saved."),
    )
    _, state, _ = _turn(tmp_path, text="Save my note", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert state.pending_tool_call["private"] is False
    assert state.pending_tool_call["audit_private"] is True
    state.memory_write_enabled = True
    result, state, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert not result.allow_persistence
    assert get_recent_turns(state.user_id)[-1] == ("yes", "Your note is saved.")
    assert audit.log.call_args.args[0]["private"] is True
    assert "args" not in audit.log.call_args.args[0]
