"""Native tool-calling turns (runtime/text_turn/_agent.py) with scripted fake brains."""
from __future__ import annotations

from typing import Any, Dict, List

import pytest

from brains.chat import ChatCallers, ChatResult, ToolCallRequest
from brains.stream_split import SentenceStreamer
from contracts import NLUResult, RuntimeState
from memory import MemoryStore
from runtime import session
from runtime.text_turn import process_text_turn
from runtime.text_turn._agent import format_tool_result
from tools.builtins import build_default_registry
from tools.executor import ToolExecutor, ToolResult
from tools.permissions import ToolPermissions


class FakeBrain:
    """Replays scripted ChatResults and records what each call received."""

    def __init__(self, *script: ChatResult) -> None:
        self.script = list(script)
        self.calls: List[Dict[str, Any]] = []

    def __call__(self, messages, *, tools=None, on_sentence=None, first_sentence_min_chars=0, meta=None):
        self.calls.append({"messages": list(messages), "tools": tools})
        result = self.script.pop(0)
        if on_sentence and result.content:
            splitter = SentenceStreamer(on_sentence)
            splitter.feed(result.content)
            splitter.flush()
        return result


def _unused_brain(*_a, **_k):
    raise AssertionError("this backend should not be called")


def test_early_runtime_reply_is_printed_once(tmp_path, capsys):
    result, _, _ = _turn(tmp_path, text="What's my STT mode?", brain=FakeBrain())
    output = capsys.readouterr().out
    assert result.reply in output
    assert output.count("RIN (") == 1


def test_desktop_avatar_is_not_advertised_to_a_discord_conversation(tmp_path, monkeypatch):
    monkeypatch.setenv("RIN_AVATAR_ENABLED", "1")
    brain = FakeBrain(ChatResult(content="Hello."))
    state = RuntimeState(user_id="u-agent-avatar-discord", stt_mode="local", chat_mode="local", reminder_surface="discord:123")
    _turn(tmp_path, text="Hello there", brain=brain, tool_executor=_executor(tmp_path), allow_tools=True, state=state)
    assert "avatar_control" not in {spec["function"]["name"] for spec in brain.calls[0]["tools"]}


@pytest.mark.parametrize("reason", ["length", "incomplete"])
def test_incomplete_generation_is_visible_without_executing_partial_tools(tmp_path, reason):
    brain = FakeBrain(ChatResult("I was explaining", [ToolCallRequest("c1", "open_url", {"url": "https://example.com"})],
                                 finish_reason=reason))
    result, _, spoken = _turn(tmp_path, text="Hello there", brain=brain)
    assert not result.actions_executed
    assert "cut short" in result.reply
    assert any("cut short" in piece for piece in spoken)


def _knobs(*, fallback_to_cloud: bool = False):
    from brains.orchestrator import BrainKnobs
    return BrainKnobs(
        force_openai_words=[],
        local_max_chars=10000,
        ollama_host="http://127.0.0.1:11434",
        local_model_name="rin-test",
        ollama_auto_start=False,
        ollama_auto_pull=False,
        ollama_keep_alive=None,
        openai_chat_model="gpt-test",
        openai_store=False,
        fallback_to_cloud=fallback_to_cloud,
    )


def _executor(tmp_path) -> ToolExecutor:
    ws = tmp_path / "rin_workspace"
    ws.mkdir(exist_ok=True)
    return ToolExecutor(
        registry=build_default_registry(),
        permissions=ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={ws}, workspace_dir=ws),
    )


class FakeExpert:
    def __init__(self, answer: str = "The ball costs five cents.") -> None:
        self.answer = answer
        self.calls: List[Dict[str, Any]] = []

    def available(self) -> bool:
        return True

    def ask(self, question, context="", *, local_only=False):
        self.calls.append({"question": question, "context": context, "local_only": local_only})
        return self.answer, "fake-expert"


def _turn(tmp_path, *, text, brain, user_id="u-agent", tool_executor=None, allow_tools=False,
          openai=_unused_brain, knobs=None, expert=None, chat_mode="local", state=None, nlu_actions=()):
    state = state or RuntimeState(user_id=user_id, stt_mode="local", chat_mode=chat_mode)
    spoken: List[str] = []
    actions: List[Dict[str, Any]] = []

    def _canned(*_a, **_k):
        return "ok"

    result = process_text_turn(
        text=text,
        state=state,
        mem_store=MemoryStore(str(tmp_path / "rin_memory.db")),
        tool_executor=tool_executor,
        voice_store=None,
        voice_recognizer=None,
        brain_knobs=knobs or _knobs(),
        call_local=_canned,
        call_openai=_canned,
        stt=None,
        tts=None,
        allow_tools_for_user=lambda _uid: allow_tools,
        allow_voice_enroll=False,
        nlu_result=NLUResult(trace_id="t", actions=list(nlu_actions), residual_text="", confidence=0.9),
        on_sentence=spoken.append,
        chat_callers=ChatCallers(local=brain, openai=openai, expert=expert),
    )
    actions.extend(result.actions_executed or [])
    return result, state, spoken


@pytest.fixture(autouse=True)
def _clean_history():
    yield
    for uid in [k for k in session._session_history if k.startswith("u-agent")]:
        session._session_history.pop(uid, None)


def test_history_is_sent_as_messages_with_context_on_the_latest_turn(tmp_path):
    session.add_turn_to_history("u-agent-hist", "my cat is named Miso", "Cute name!", persist=False)
    brain = FakeBrain(ChatResult(content="Miso, obviously."))

    result, _, spoken = _turn(tmp_path, text="what's my cat called?", brain=brain, user_id="u-agent-hist")

    assert result.reply == "Miso, obviously."
    assert spoken == ["Miso, obviously."]
    messages = brain.calls[0]["messages"]
    assert messages[0]["role"] == "system"
    assert "=== RUNTIME STATE ===" not in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "my cat is named Miso"}
    assert messages[2] == {"role": "assistant", "content": "Cute name!"}
    last = messages[-1]["content"]
    assert last.startswith("<context>") and "=== RUNTIME STATE ===" in last
    assert last.endswith("what's my cat called?")
    assert brain.calls[0]["tools"] is None


def test_tool_results_go_back_to_the_model_in_full(tmp_path):
    ex = _executor(tmp_path)
    lines = [f"line {i}" for i in range(1, 40)]
    lines[24] = "the secret word is pineapple"
    (tmp_path / "rin_workspace" / "note.txt").write_text("\n".join(lines), encoding="utf-8")
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("call_1", "read_file", {"path": "note.txt"})]),
        ChatResult(content="The secret word is pineapple."),
    )

    result, _, spoken = _turn(tmp_path, text="what's the secret word in my note?", brain=brain,
                              tool_executor=ex, allow_tools=True)

    assert result.reply == "The secret word is pineapple."
    assert spoken == ["The secret word is pineapple."]
    tool_names = {t["function"]["name"] for t in brain.calls[0]["tools"]}
    assert {"read_file", "web_search", "set_reminder"} <= tool_names
    followup = brain.calls[1]["messages"]
    assert followup[-2]["role"] == "assistant" and followup[-2]["tool_calls"][0].name == "read_file"
    assert followup[-1]["role"] == "tool" and "pineapple" in followup[-1]["content"]
    assert any(a.get("type") == "TOOL_CALL" and a.get("success") for a in result.actions_executed)


def test_writes_wait_for_the_user(tmp_path):
    ex = _executor(tmp_path)
    brain = FakeBrain(ChatResult(
        content="",
        tool_calls=[ToolCallRequest("call_1", "write_file", {"path": "todo.txt", "content": "milk"})],
    ))

    result, state, spoken = _turn(tmp_path, text="write milk to my todo file", brain=brain,
                                  tool_executor=ex, allow_tools=True)

    assert "Want me to go ahead" in result.reply
    assert spoken == [result.reply]
    assert state.pending_tool_call["name"] == "write_file"
    assert not (tmp_path / "rin_workspace" / "todo.txt").exists()
    assert len(brain.calls) == 1


def test_announcing_a_lookup_without_a_tool_call_gets_nudged(tmp_path):
    ex = _executor(tmp_path)
    (tmp_path / "rin_workspace" / "note.txt").write_text("pineapple", encoding="utf-8")
    brain = FakeBrain(
        ChatResult(content="Let me check that file."),
        ChatResult(content="", tool_calls=[ToolCallRequest("c", "read_file", {"path": "note.txt"})]),
        ChatResult(content="It says pineapple."),
    )

    result, _, spoken = _turn(tmp_path, text="what's in note.txt?", brain=brain, tool_executor=ex, allow_tools=True)

    assert result.reply == "It says pineapple."
    assert spoken == ["It says pineapple."]
    assert brain.calls[1]["messages"][-1]["content"].startswith("(Go ahead")


def test_refusing_to_read_a_named_project_file_gets_nudged(tmp_path):
    brain = FakeBrain(
        ChatResult(content="I don't have access to config.py, sorry."),
        ChatResult(content="", tool_calls=[ToolCallRequest("c", "read_file", {"path": "config.py"})]),
        ChatResult(content="It uses qwen3."),
    )

    result, _, spoken = _turn(tmp_path, text="what model does config.py use?", brain=brain,
                              tool_executor=_executor(tmp_path), allow_tools=True)

    assert 'read_file with path="config.py"' in brain.calls[1]["messages"][-1]["content"]
    assert result.reply == "It uses qwen3."
    assert spoken[-1] == "It uses qwen3."


def test_speakers_without_tool_access_get_no_tools(tmp_path):
    brain = FakeBrain(ChatResult(content="I can't do that for you yet."))

    _turn(tmp_path, text="open youtube", brain=brain, tool_executor=_executor(tmp_path), allow_tools=False)

    assert brain.calls[0]["tools"] is None
    assert "can't take actions for this speaker" in brain.calls[0]["messages"][-1]["content"]


def test_tool_rounds_are_capped_but_final_round_can_still_act(tmp_path):
    ex = _executor(tmp_path)
    (tmp_path / "rin_workspace" / "a.txt").write_text("a", encoding="utf-8")
    loop_call = ChatResult(content="", tool_calls=[ToolCallRequest("c", "read_file", {"path": "a.txt"})])
    brain = FakeBrain(loop_call, loop_call, loop_call, ChatResult(content="Here's what I found."))

    result, _, _ = _turn(tmp_path, text="dig through my files", brain=brain, tool_executor=ex, allow_tools=True)

    assert result.reply == "Here's what I found."
    assert len(brain.calls) == 4
    assert all(c["tools"] is not None for c in brain.calls)


def test_simple_tools_report_their_result_back_to_the_model(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.builtins.webbrowser.open", lambda *_a, **_k: True)
    monkeypatch.setattr("runtime.text_turn._post_brain.TOOLS_CONFIRM_OPEN_URL", False)
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("c", "open_url", {"url": "https://www.youtube.com"})]),
        ChatResult(content="Opened youtube.com."),
    )

    result, _, spoken = _turn(tmp_path, text="open youtube", brain=brain,
                              tool_executor=_executor(tmp_path), allow_tools=True)

    assert result.reply == "Opened youtube.com."
    assert spoken == ["Opened youtube.com."]
    assert len(brain.calls) == 2
    assert "Opened youtube.com" in brain.calls[1]["messages"][-1]["content"]


def test_simple_tool_preamble_is_followed_by_the_actual_result(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.builtins.webbrowser.open", lambda *_a, **_k: True)
    monkeypatch.setattr("runtime.text_turn._post_brain.TOOLS_CONFIRM_OPEN_URL", False)
    brain = FakeBrain(
        ChatResult(content="I'll open that for you.", tool_calls=[ToolCallRequest("c", "open_url", {"url": "https://www.youtube.com"})]),
        ChatResult(content="Opened youtube.com."),
    )
    result, _, spoken = _turn(tmp_path, text="open youtube", brain=brain,
                              tool_executor=_executor(tmp_path), allow_tools=True)
    assert result.reply == "Opened youtube.com."
    assert spoken[-1] == "Opened youtube.com."
    assert len(brain.calls) == 2


def test_an_empty_expert_answer_is_reported_as_unavailable(tmp_path):
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("c", "ask_expert", {"question": "q"})]),
        ChatResult(content="My expert couldn't answer that."),
    )
    result, _, _ = _turn(tmp_path, text="hard question", brain=brain, expert=FakeExpert(answer="  "))
    action = next(a for a in result.actions_executed if a.get("type") == "TOOL_CALL")
    assert not action["success"]
    assert action["error"] == "expert_unavailable"
    assert "ERROR:" in brain.calls[1]["messages"][-1]["content"]


def test_hard_questions_go_to_the_expert_and_come_back_in_rins_voice(tmp_path):
    from runtime.text_turn._agent import _SLOW_TOOL_FILLERS

    expert = FakeExpert()
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest(
            "c", "ask_expert", {"question": "Bat and ball cost $1.10, bat is $1 more. Ball price?"},
        )]),
        ChatResult(content="Five cents. The bat's a whole dollar more."),
    )

    result, _, spoken = _turn(tmp_path, text="riddle me this: bat and ball for 1.10...", brain=brain,
                              expert=expert, chat_mode="auto")

    assert [t["function"]["name"] for t in brain.calls[0]["tools"]] == ["ask_expert"]
    assert expert.calls[0]["question"].startswith("Bat and ball")
    assert "The user's latest message: riddle me this" in expert.calls[0]["context"]
    assert expert.calls[0]["local_only"] is False
    assert "EXPERT ANSWER" in brain.calls[1]["messages"][-1]["content"]
    assert spoken[0] in _SLOW_TOOL_FILLERS["ask_expert"]
    assert " ".join(spoken[1:]) == result.reply == "Five cents. The bat's a whole dollar more."


def test_local_chat_mode_keeps_the_expert_local(tmp_path):
    expert = FakeExpert()
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("c", "ask_expert", {"question": "q"})]),
        ChatResult(content="Done thinking."),
    )
    _turn(tmp_path, text="hard question", brain=brain, expert=expert, chat_mode="local")
    assert expert.calls[0]["local_only"] is True


def test_speakers_without_tool_access_cannot_run_actions_even_if_called(tmp_path):
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("c", "web_search", {"query": "x"})]),
        ChatResult(content="Sorry, I can't do that for you."),
    )

    _turn(tmp_path, text="search the web for x", brain=brain,
          tool_executor=_executor(tmp_path), allow_tools=False, expert=FakeExpert())

    assert [t["function"]["name"] for t in brain.calls[0]["tools"]] == ["ask_expert"]
    assert "limited to verified users" in brain.calls[1]["messages"][-1]["content"]


def test_keyword_routing_no_longer_sends_hard_questions_to_the_cloud(tmp_path):
    from brains.orchestrator import BrainKnobs
    knobs = BrainKnobs(
        force_openai_words=["explain"], local_max_chars=5,
        ollama_host="http://127.0.0.1:11434", local_model_name="rin-test",
        ollama_auto_start=False, ollama_auto_pull=False, ollama_keep_alive=None,
        openai_chat_model="gpt-test", openai_store=False,
    )
    brain = FakeBrain(ChatResult(content="Local answer."))

    result, _, _ = _turn(tmp_path, text="explain quantum entanglement in depth", brain=brain,
                         knobs=knobs, chat_mode="auto")

    assert result.reply == "Local answer."


def test_falls_back_to_cloud_when_local_fails(tmp_path):
    def _broken_local(*_a, **_k):
        raise RuntimeError("ollama down")

    cloud = FakeBrain(ChatResult(content="Cloud here."))
    result, _, _ = _turn(tmp_path, text="hi", brain=_broken_local, openai=cloud,
                         knobs=_knobs(fallback_to_cloud=True))

    assert result.reply == "Cloud here."
    assert len(cloud.calls) == 1


def test_big_files_lead_with_lines_relevant_to_the_question():
    lines = [f'SETTING_{i} = _env("RIN_SETTING_{i}", default="x")' for i in range(600)]
    lines[420] = 'LOCAL_MODEL_NAME = _env("RIN_LOCAL_LLM", default="qwen3:14b")'
    res = ToolResult(tool_name="read_file", success=True,
                     data={"path": "config.py", "content": "\n".join(lines)})
    text = format_tool_result(res, question="Check config.py: what's the default local model name?")
    assert "421: LOCAL_MODEL_NAME" in text
    assert text.index("421: LOCAL_MODEL_NAME") < text.index("Start of the file")


@pytest.mark.parametrize("error", ["invalid_type:level", "missing_required:rows[0].count"])
def test_argument_errors_reach_the_model_with_the_code_and_path(error):
    from runtime.text_turn._natural_tool import friendly_tool_error

    text = format_tool_result(ToolResult(tool_name="system_volume", success=False, error=error))
    assert text.startswith(f"ERROR: {error}")
    # What the user is told is unchanged: no codes read aloud.
    assert error not in friendly_tool_error("system_volume", error)
    other = format_tool_result(ToolResult(tool_name="read_file", success=False, error="not_found"))
    assert other == "ERROR: " + friendly_tool_error("read_file", "not_found")


def test_delete_is_neither_offered_nor_confirmed_while_deleting_is_off(tmp_path):
    ex = _executor(tmp_path)
    note = tmp_path / "rin_workspace" / "note.txt"
    note.write_text("keep me", encoding="utf-8")
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("d", "delete_file", {"path": "note.txt"})]),
        ChatResult(content="I can't delete files right now."),
    )
    result, state, _ = _turn(tmp_path, text="Tidy up that old note for me", brain=brain,
                             tool_executor=ex, allow_tools=True)
    assert "delete_file" not in {spec["function"]["name"] for spec in brain.calls[0]["tools"]}
    assert state.pending_tool_call is None
    assert result.reply == "I can't delete files right now."
    assert note.exists()


def test_web_results_keep_titles_snippets_and_urls():
    res = ToolResult(tool_name="web_search", success=True, data={"query": "q", "results": [
        {"title": "Weather Tokyo", "snippet": "Sunny, 24C", "url": "https://w.example/tokyo"},
        {"title": "Forecast", "snippet": "Rain tomorrow", "url": "https://f.example"},
    ]})
    text = format_tool_result(res)
    assert "Weather Tokyo" in text and "Sunny, 24C" in text and "https://w.example/tokyo" in text
    assert "Rain tomorrow" in text
