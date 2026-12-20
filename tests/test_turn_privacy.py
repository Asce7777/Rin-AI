"""Privacy decisions must survive every return path and reach the surfaces."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from brains.bootstrap import build_brain_knobs_from_config
from contracts import ActionRequest, NLUResult, ResponseDraft, RuntimeState
from runtime import moments
from runtime.text_turn import _core, _post_brain


@pytest.fixture
def turn(monkeypatch):
    history = Mock()
    log = Mock()
    scheduler = Mock()
    monkeypatch.setattr(_core, "_add_turn_to_history", history)
    monkeypatch.setattr(_core, "log_session_turn", log)
    monkeypatch.setattr(_post_brain, "get_background_scheduler", lambda: scheduler)
    monkeypatch.setattr(_core, "MEMORY_ENABLED", True)
    monkeypatch.setattr(_post_brain, "MEMORY_ENABLED", True)
    monkeypatch.setattr(_core, "run_brain", lambda *a, **kw: ResponseDraft(
        trace_id="test", text="That sounds exciting.", source="local",
    ))

    def run(*, text="I adopted a cat today", actions=(), memory_write=True):
        state = RuntimeState(
            user_id="privacy-test", stt_mode="local", chat_mode="local",
            memory_write_enabled=memory_write,
        )
        result = _core.process_text_turn(
            text=text, state=state,
            mem_store=SimpleNamespace(render_context_block=lambda *a, **k: ""),
            tool_executor=None, voice_store=None, voice_recognizer=None,
            brain_knobs=build_brain_knobs_from_config(),
            call_local=lambda *a: "", call_openai=lambda *a: "",
            stt=None, tts=None, allow_tools_for_user=lambda uid: False,
            nlu_result=NLUResult(trace_id="test", actions=list(actions), confidence=1.0),
        )
        return result

    return run, history, log, scheduler


def test_private_chat_is_not_saved_or_queued_for_memory(turn):
    run, history, log, scheduler = turn
    result = run(actions=[ActionRequest(type="MEMORY_TURN", payload={"allow": False})])
    assert result.allow_persistence is False
    assert result.brain_source == "local"
    history.assert_not_called()
    log.assert_not_called()
    scheduler.submit.assert_not_called()


def test_model_cannot_override_explicit_private_turn(turn, monkeypatch):
    monkeypatch.setattr(_core, "run_brain", lambda *a, **kw: ResponseDraft(
        trace_id="test", text="ACTION:MEMORY_TURN allow=true\nI understand.", source="local",
    ))
    run, history, log, scheduler = turn
    result = run(actions=[ActionRequest(type="MEMORY_TURN", payload={"allow": False})])
    assert not result.allow_persistence
    history.assert_not_called()
    log.assert_not_called()
    scheduler.submit.assert_not_called()


def test_private_source_request_cannot_escape_via_early_return(turn):
    run, history, log, scheduler = turn
    result = run(
        text="what was the source for that?",
        actions=[ActionRequest(type="MEMORY_TURN", payload={"allow": False})],
    )
    assert not result.allow_persistence
    history.assert_not_called()
    log.assert_not_called()
    scheduler.submit.assert_not_called()


def test_memory_off_allows_live_context_but_no_persistent_writes(turn):
    run, history, log, scheduler = turn
    result = run(memory_write=False)
    assert not result.allow_persistence
    assert history.call_args.kwargs["persist"] is False
    log.assert_not_called()
    scheduler.submit.assert_not_called()


def test_runtime_fast_path_honors_memory_off(turn):
    run, history, log, scheduler = turn
    result = run(text="Which chat model are you using right now?", memory_write=False)
    assert "Ollama" in result.reply
    assert not result.allow_persistence
    assert history.call_args.kwargs["persist"] is False
    scheduler.submit.assert_not_called()


def test_memory_toggle_off_applies_to_same_turn(turn):
    run, history, log, scheduler = turn
    result = run(actions=[ActionRequest(type="MEMORY_TOGGLE", payload={"enabled": False})])
    assert not result.allow_persistence
    assert history.call_args.kwargs["persist"] is False
    log.assert_not_called()
    scheduler.submit.assert_not_called()


def test_public_chat_retains_persistence_and_source_metadata(turn):
    run, history, log, scheduler = turn
    result = run()
    assert result.allow_persistence
    assert result.brain_source == "local"
    assert history.call_args.kwargs["persist"] is True
    log.assert_called_once()
    assert scheduler.submit.called


def test_private_excited_turn_never_becomes_an_inside_joke(monkeypatch):
    store = Mock()
    monkeypatch.setattr(moments.random, "random", lambda: 0.0)
    assert not moments.maybe_capture_moment(
        store, user_id="u", user_text="hahaha secret story", reply_text="Good one.",
        tone_name="PLAYFUL", allow_persistence=False,
    )
    store.upsert.assert_not_called()
