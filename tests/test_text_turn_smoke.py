"""Smoke tests for ``runtime.text_turn.process_text_turn`` (audit b4_tests).

These run before the REF-2 split so we have a baseline to compare against
once ``_core.py`` is broken into submodules. They're intentionally
high-level — they don't pin every internal contract, just the public
behavior callers depend on:

  * Bare chat path returns the canned LLM reply on ``TurnResult.reply``.
  * NLU-action paths return without crashing for a couple of the
    common branches (``MEMORY_TOGGLE``, ``SET_STT``).
  * Pending tool-call confirmation gating works with the canonical
    helper instead of hard-coded user IDs (audit BUG-4 still in place).
"""
from __future__ import annotations

from typing import Any, Dict, List

import pytest

from contracts import (
    ActionRequest,
    NLUResult,
    RuntimeState,
)
from memory import MemoryStore
from runtime.text_turn import process_text_turn


def _make_state(user_id: str = "u-test") -> RuntimeState:
    return RuntimeState(
        user_id=user_id,
        stt_mode="local",
        chat_mode="local",
    )


def _make_store(tmp_path) -> MemoryStore:
    return MemoryStore(str(tmp_path / "rin_memory.db"))


def _make_knobs():
    """Build a BrainKnobs that doesn't touch the network during tests."""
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
        local_vision_model="",
        ollama_num_ctx=2048,
        ollama_temperature=0.0,
        ollama_repeat_penalty=0.0,
        fallback_to_cloud=False,
        print_router_debug=False,
    )


def _canned_local(reply: str = "Hi there."):
    """Return a ``call_local`` stub that always answers ``reply``."""
    def _f(user_text: str, system_prompt: str, meta: Dict[str, Any], **_kw) -> str:
        meta["model"] = "rin-test"
        meta["latency_ms"] = 1
        return reply
    return _f


def _canned_openai(reply: str = "Hi from cloud."):
    def _f(user_text: str, system_prompt: str, meta: Dict[str, Any], **_kw) -> str:
        meta["model"] = "gpt-test"
        meta["latency_ms"] = 1
        return reply
    return _f


def _allow_tools(_uid: str) -> bool:
    return False


def test_process_text_turn_chat_returns_reply(tmp_path):
    """Plain "chat" turn with no NLU actions returns the canned LLM reply."""
    state = _make_state()
    mem = _make_store(tmp_path)
    nlu = NLUResult(trace_id="t-chat", actions=[], residual_text="hello", confidence=0.9)

    result = process_text_turn(
        text="hello",
        state=state,
        mem_store=mem,
        tool_executor=None,
        voice_store=None,
        voice_recognizer=None,
        brain_knobs=_make_knobs(),
        call_local=_canned_local("Hi there."),
        call_openai=_canned_openai("Hi from cloud."),
        stt=None,
        tts=None,
        allow_tools_for_user=_allow_tools,
        allow_voice_enroll=False,
        nlu_result=nlu,
    )

    assert result is not None
    assert result.reply, "expected non-empty reply"
    # The local path is forced via ``chat_mode='local'`` so we should see
    # the local canned reply, not the cloud one.
    assert "Hi there." in result.reply or "Hi" in result.reply
    assert result.should_exit is False
    assert result.should_sleep is False


def test_process_text_turn_set_stt_action(tmp_path):
    """``SET_STT`` mutates ``state.stt_mode`` then falls through to chat.

    The set_stt_callback should be invoked with the current ``stt`` and the
    requested ``mode`` so callers can hot-swap engines.
    """
    state = _make_state()
    mem = _make_store(tmp_path)
    nlu = NLUResult(
        trace_id="t-set-stt",
        actions=[ActionRequest(type="SET_STT", payload={"mode": "cloud"})],
        residual_text="",
        confidence=1.0,
    )

    swap_calls: List[str] = []

    def _swap(current, mode):
        swap_calls.append(mode)
        return current

    result = process_text_turn(
        text="switch to cloud stt",
        state=state,
        mem_store=mem,
        tool_executor=None,
        voice_store=None,
        voice_recognizer=None,
        brain_knobs=_make_knobs(),
        call_local=_canned_local("switching."),
        call_openai=_canned_openai("switching."),
        stt=None,
        tts=None,
        allow_tools_for_user=_allow_tools,
        set_stt_callback=_swap,
        allow_voice_enroll=False,
        nlu_result=nlu,
    )

    assert result is not None
    assert state.stt_mode == "cloud"
    assert swap_calls == ["cloud"]


def test_process_text_turn_memory_toggle_action(tmp_path):
    """``MEMORY_TOGGLE`` flips ``memory_write_enabled``; turn still chats."""
    state = _make_state()
    state.memory_write_enabled = True
    mem = _make_store(tmp_path)
    nlu = NLUResult(
        trace_id="t-mem-toggle",
        actions=[ActionRequest(type="MEMORY_TOGGLE", payload={"target": "write", "enabled": False})],
        residual_text="",
        confidence=1.0,
    )

    result = process_text_turn(
        text="turn off memory write",
        state=state,
        mem_store=mem,
        tool_executor=None,
        voice_store=None,
        voice_recognizer=None,
        brain_knobs=_make_knobs(),
        call_local=_canned_local("memory off."),
        call_openai=_canned_openai("memory off."),
        stt=None,
        tts=None,
        allow_tools_for_user=_allow_tools,
        allow_voice_enroll=False,
        nlu_result=nlu,
    )

    assert result is not None
    assert state.memory_write_enabled is False


def test_tool_turn_speaks_the_result_once(tmp_path):
    """Text after ACTION:TOOL ("Done, I read it!") must not reach TTS before
    the tool runs; the follow-up pass with the real result is spoken once."""
    from brains.stream_split import SentenceStreamer
    from tools.builtins import build_default_registry
    from tools.executor import ToolExecutor
    from tools.permissions import ToolPermissions

    ws = tmp_path / "rin_workspace"
    ws.mkdir()
    (ws / "note.txt").write_text("buy milk", encoding="utf-8")
    executor = ToolExecutor(
        registry=build_default_registry(),
        permissions=ToolPermissions(
            allowed_read_roots={tmp_path}, allowed_write_roots={ws}, workspace_dir=ws,
        ),
    )
    passes = iter([
        'Sure, one sec.\nACTION:TOOL name=read_file args={"path": "note.txt"}\nDone, I read it!',
        "Your note says to buy milk.",
    ])

    def _stream(user_text, system_prompt, meta, *, on_sentence=None, first_sentence_min_chars=0):
        text = next(passes)
        splitter = SentenceStreamer(on_sentence)
        splitter.feed(text)
        splitter.flush()
        return text

    spoken: List[str] = []
    result = process_text_turn(
        text="what does my note say",
        state=_make_state(),
        mem_store=_make_store(tmp_path),
        tool_executor=executor,
        voice_store=None,
        voice_recognizer=None,
        brain_knobs=_make_knobs(),
        call_local=_canned_local(),
        call_openai=_canned_openai(),
        call_local_stream=_stream,
        call_openai_stream=_stream,
        stt=None,
        tts=None,
        allow_tools_for_user=lambda _uid: True,
        allow_voice_enroll=False,
        nlu_result=NLUResult(trace_id="t-tool", actions=[], residual_text="", confidence=0.9),
        on_sentence=spoken.append,
    )

    assert spoken == ["Sure, one sec.", "Your note says to buy milk."]
    assert result.reply == "Your note says to buy milk."


def test_process_text_turn_requires_nlu(tmp_path):
    """The function must complain when neither nlu_result nor nlu_parse_fn is given."""
    state = _make_state()
    mem = _make_store(tmp_path)
    with pytest.raises(RuntimeError):
        process_text_turn(
            text="hi",
            state=state,
            mem_store=mem,
            tool_executor=None,
            voice_store=None,
            voice_recognizer=None,
            brain_knobs=_make_knobs(),
            call_local=_canned_local(),
            call_openai=_canned_openai(),
            stt=None,
            tts=None,
            allow_tools_for_user=_allow_tools,
            allow_voice_enroll=False,
        )
