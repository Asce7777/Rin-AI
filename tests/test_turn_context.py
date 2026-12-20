import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from contracts import RuntimeState
from runtime.turn_context import contextual_turn


def test_context_is_restored_after_failure_without_reverting_persistent_settings():
    state = RuntimeState(user_id="alice", stt_mode="local")

    @contextual_turn
    def turn(*, state):
        assert state.response_mode == "text"
        assert state.reminder_surface == "discord:123"
        state.turn_private = True
        state.chat_mode = "cloud"
        raise RuntimeError("model failed")

    with pytest.raises(RuntimeError, match="model failed"):
        turn(state=state, response_mode="text", reminder_surface="discord:123")
    assert state.response_mode == "voice"
    assert state.reminder_surface == "local"
    assert not state.turn_private
    assert state.chat_mode == "cloud"


def test_concurrent_turns_are_serialized_with_their_own_context():
    state = RuntimeState(user_id="alice", stt_mode="local")
    first_started, release_first, second_entered = threading.Event(), threading.Event(), threading.Event()
    events = []

    @contextual_turn
    def turn(*, state, label):
        events.append((label, "enter", state.response_mode, state.reminder_surface))
        if label == "first":
            first_started.set()
            assert release_first.wait(timeout=3)
        else:
            second_entered.set()
        events.append((label, "leave", state.response_mode, state.reminder_surface))

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(turn, state=state, label="first", response_mode="text", reminder_surface="discord:123")
        assert first_started.wait(timeout=3)
        second = pool.submit(turn, state=state, label="second", response_mode="voice", reminder_surface="local")
        try:
            assert not second_entered.wait(timeout=0.05)
        finally:
            release_first.set()
        first.result(timeout=3)
        second.result(timeout=3)
    assert events == [
        ("first", "enter", "text", "discord:123"), ("first", "leave", "text", "discord:123"),
        ("second", "enter", "voice", "local"), ("second", "leave", "voice", "local"),
    ]
    assert (state.response_mode, state.reminder_surface, state.turn_private) == ("voice", "local", False)


def test_nested_turn_restores_outer_context():
    state = RuntimeState(user_id="alice", stt_mode="local")

    @contextual_turn
    def inner(*, state):
        assert state.response_mode == "voice"
        assert state.reminder_surface == "local"
        state.turn_private = False

    @contextual_turn
    def outer(*, state):
        state.turn_private = True
        inner(state=state, response_mode="voice", reminder_surface="local")
        assert (state.response_mode, state.reminder_surface, state.turn_private) == ("text", "discord:123", True)

    outer(state=state, response_mode="text", reminder_surface="discord:123")
    assert (state.response_mode, state.reminder_surface, state.turn_private) == ("voice", "local", False)


@pytest.mark.parametrize("kwargs", [{"response_mode": "invalid"}, {"reminder_surface": "   "}])
def test_invalid_context_is_rejected_before_callback(kwargs):
    state = RuntimeState(user_id="alice", stt_mode="local")

    @contextual_turn
    def turn(*, state):
        pytest.fail("invalid context must not reach the callback")

    with pytest.raises(ValueError):
        turn(state=state, **kwargs)
    assert (state.response_mode, state.reminder_surface, state.turn_private) == ("voice", "local", False)


def test_each_surface_uses_its_utterance_tone_and_restores_outer_state():
    state = RuntimeState(user_id="alice", stt_mode="local", current_tone="FRUSTRATED")
    observed = []

    @contextual_turn
    def turn(*, state, text):
        from runtime.text_turn._post_brain import build_brain_context
        from types import SimpleNamespace
        observed.append((state.response_mode, state.current_tone))
        context = build_brain_context(
            state=state, text_for_brain=text, mem_store=SimpleNamespace(),
            mem_block_future=None, runtime_context_str="",
            render_history_block=lambda: "", render_summary_block=lambda: "",
        )
        assert "sounds frustrated" not in context
        if state.response_mode == "text":
            assert "playful" in context
        else:
            assert "seems down" in context
            raise RuntimeError("failed voice turn")

    turn(state=state, text="haha", response_mode="text")
    assert state.current_tone == "FRUSTRATED"
    with pytest.raises(RuntimeError, match="failed voice turn"):
        turn(state=state, text="I'm sad", response_mode="voice")
    assert state.current_tone == "FRUSTRATED"
    assert observed == [("text", "PLAYFUL"), ("voice", "SAD")]
