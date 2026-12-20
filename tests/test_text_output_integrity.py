"""Written answers must preserve literal content and keep examples inert."""
from unittest.mock import Mock

import pytest

from brains.bootstrap import build_brain_knobs_from_config
from contracts import NLUResult, ResponseDraft, RuntimeState
from runtime.text_turn import _core
from runtime.text_utils import prose_only, sanitize_model_reply


def run_reply(monkeypatch, reply, *, response_mode="text", executor=None, emit=None):
    state = RuntimeState(user_id="output-test", stt_mode="local", chat_mode="local",
                         memory_read_enabled=False, memory_write_enabled=False)

    def brain(*args, **kwargs):
        if emit is not None:
            kwargs["on_sentence"](reply)
        return ResponseDraft(trace_id="output", text=reply, source="local")

    monkeypatch.setattr(_core, "run_brain", brain)
    return _core.process_text_turn(
        text="Show me an example.", state=state, mem_store=None,
        tool_executor=executor, voice_store=None, voice_recognizer=None,
        brain_knobs=build_brain_knobs_from_config(), call_local=Mock(return_value=""), call_openai=Mock(return_value=""),
        stt=None, tts=None, allow_tools_for_user=lambda _uid: executor is not None,
        nlu_result=NLUResult(trace_id="output", residual_text="Show me an example."),
        response_mode=response_mode, reminder_surface="discord:42", on_sentence=emit,
    )


@pytest.mark.parametrize("fence", ["```", "~~~~"])
def test_text_turn_preserves_protocol_examples_code_and_emoji(monkeypatch, fence):
    content = (
        "Example:\n\n" + fence + "text\n"
        "ACTION:SET_TIMER seconds=60\n"
        'ACTION:TOOL name=write_file args={"path":"example.txt","content":"hello"}\n'
        "USER: keep this label\n"
        "ASSISTANT: I'm opening the browser.\n"
        "    value = '🙂'\n" + fence
    )
    timer = Mock()
    monkeypatch.setattr(_core, "set_timer", timer)
    result = run_reply(monkeypatch, content)
    assert result.reply == content
    assert not result.actions_executed
    timer.assert_not_called()


def test_artifact_removal_only_affects_prose():
    text = "USER: unwanted\n```text\nUSER: required\n```\nA real answer."
    cleaned, removed = sanitize_model_reply(text)
    assert cleaned == "```text\nUSER: required\n```\nA real answer."
    assert removed == ["USER: unwanted"]
    assert prose_only(cleaned).strip() == "A real answer."


def test_nested_shorter_fences_do_not_close_a_longer_code_fence():
    text = "````markdown\n```python\nACTION:SET_TIMER seconds=60\n```\n````\nDone."
    assert _core.parse_actions(text).actions == []
    assert prose_only(text) == "Done."


def test_indented_markdown_examples_are_inert(monkeypatch):
    content = (
        "Protocol example:\n\n"
        "    ACTION:SET_TIMER seconds=60\n"
        '    ACTION:TOOL name=write_file args={"path":"demo.txt","content":"example"}\n'
        "    USER: literal label"
    )
    result = run_reply(monkeypatch, content)
    assert result.reply == content
    assert not result.actions_executed


def test_text_keeps_literal_unicode_while_voice_removes_emoji(monkeypatch):
    assert run_reply(monkeypatch, "Use the 🙂 button.").reply == "Use the 🙂 button."
    assert "🙂" not in run_reply(monkeypatch, "Use the 🙂 button.", response_mode="voice").reply


def test_model_timer_reports_actual_scheduling_failure_before_speaking(monkeypatch):
    timer = Mock(side_effect=OSError("test storage failure"))
    monkeypatch.setattr(_core, "set_timer", timer)
    spoken = []
    result = run_reply(monkeypatch, "ACTION:SET_TIMER seconds=60\nTimer set!",
                       executor=object(), emit=spoken.append)
    assert "couldn't save" in result.reply
    assert not result.actions_executed[-1]["executed"]
    assert spoken == [result.reply]
    timer.assert_called_once_with(60, user_id="output-test", surface="discord:42")


def test_model_timer_cannot_bypass_tool_access(monkeypatch):
    timer = Mock()
    monkeypatch.setattr(_core, "set_timer", timer)
    result = run_reply(monkeypatch, "ACTION:SET_TIMER seconds=60\nTimer set!")
    assert "aren't enabled" in result.reply
    assert not result.actions_executed[-1]["executed"]
    timer.assert_not_called()
