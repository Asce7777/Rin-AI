import math

import pytest

from contracts import RuntimeState
from nlu import nlu_parse
from nlu.timers import parse_timer_seconds
from runtime import agenda, timers
from runtime.text_turn import process_text_turn


@pytest.fixture
def timer_store(tmp_path, monkeypatch):
    path = str(tmp_path / "timers.db")
    store = agenda.ReminderStore(path)
    monkeypatch.setattr(agenda, "get_reminder_store", lambda: store)
    monkeypatch.setattr(timers.time, "time", lambda: 1000.0)
    yield store, path
    store._conn.close()


def test_multiple_timers_survive_restart_and_keep_user_surface(timer_store):
    store, path = timer_store
    assert timers.set_timer(60, user_id="alice") == "Timer set for 1 minute."
    assert timers.set_timer(120, user_id="alice") == "Timer set for 2 minutes."
    assert "DM" in timers.set_timer(30, user_id="alice", surface="discord:1")
    timers.set_timer(30, user_id="bob")

    reopened = agenda.ReminderStore(path)
    try:
        local = reopened.list_pending(user_id="alice", surface="local")
        assert [r["due_ts"] for r in local] == [1060.0, 1120.0]
        assert len({r["id"] for r in local}) == 2
        assert reopened.claim_due(user_id="alice", surface="local", now=1031) == []
        assert len(reopened.claim_due(user_id="alice", surface="discord:1", now=1031)) == 1
        assert len(reopened.claim_due(user_id="bob", surface="local", now=1031)) == 1
        assert len(reopened.claim_due(user_id="alice", surface="local", now=1121, limit=5)) == 2
    finally:
        reopened._conn.close()


@pytest.mark.parametrize("seconds", [0, -1, 0.5, 30 * 86400 + 1, math.inf, math.nan, True, None, "nope"])
def test_invalid_duration_does_not_create_timer(timer_store, seconds):
    store, _ = timer_store
    with pytest.raises(ValueError, match="one second and 30 days"):
        timers.set_timer(seconds, user_id="alice")
    assert store.list_pending() == []


@pytest.mark.parametrize(("text", "seconds"), [
    ("Set a timer for five minutes.", 300),
    ("start a 30-second timer", 30),
    ("Could you please set me a timer for half an hour?", 1800),
    ("Set a timer for 1 minute and 30 seconds, please.", 90),
    ("start a timer for 1.5 minutes", 90),
    ("set an hour timer", 3600),
    ("How do I set a timer for five minutes?", None),
    ("Don't set a timer for five minutes.", None),
    ("I already set a timer for five minutes.", None),
    ("Set a timer for five minutes and delete a file.", None),
    ("Set a timer for five minutes after my meeting.", None),
    ("Set a timer for -5 minutes", None),
    ("Set a timer for half a second", None),
])
def test_timer_nlu_accepts_only_complete_unambiguous_commands(text, seconds):
    assert parse_timer_seconds(text) == seconds


@pytest.mark.parametrize(("text", "allowed", "expected_count"), [
    ("set a timer for five minutes", True, 1),
    ("set a timer for five minutes", False, 0),
    ("set a timer for zero seconds", True, 0),
    ("set a timer for 0 seconds", True, 0),
    ("set a timer for 99999999 hours", True, 0),
])
def test_timer_nlu_dispatch_runs_without_model(timer_store, text, allowed, expected_count):
    store, _ = timer_store
    state = RuntimeState(user_id="alice", stt_mode="local", memory_read_enabled=False,
                         memory_write_enabled=False)

    def no_model(*args, **kwargs):
        pytest.fail("Unambiguous timer commands must not invoke a model")

    result = process_text_turn(
        text=text, state=state, mem_store=None, tool_executor=object(),
        voice_store=None, voice_recognizer=None, brain_knobs=None,
        call_local=no_model, call_openai=no_model, stt=None, tts=None,
        allow_tools_for_user=lambda _uid: allowed, nlu_parse_fn=nlu_parse,
        response_mode="text", reminder_surface="discord:123",
    )
    reminders = store.list_pending(user_id="alice", surface="discord:123")
    assert len(reminders) == expected_count
    assert state.response_mode == "voice" and state.reminder_surface == "local"
    action = next(a for a in result.actions_executed if a["type"] == "SET_TIMER")
    assert action["executed"] == bool(expected_count)
    if expected_count:
        assert "5 minutes" in result.reply and "DM" in result.reply
    elif not allowed:
        assert "aren't enabled" in result.reply
    else:
        assert "one second and 30 days" in result.reply
