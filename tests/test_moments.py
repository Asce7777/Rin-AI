"""Dark humor can become a shared memory without treating all distress as a joke."""
from unittest.mock import Mock

import pytest

from runtime import moments


@pytest.mark.parametrize("text,tone", [
    ("lol I'm depressed!!", "SAD"),
    ("haha this keeps crashing!!", "FRUSTRATED"),
    ("lmao please help me with this deadline!!", "SERIOUS"),
    ("lol I'm depressed!!", "PLAYFUL"),
    ("haha, rough morning", "SAD"),
])
def test_laughter_can_qualify_a_moment_even_with_a_serious_tone(monkeypatch, text, tone):
    monkeypatch.setattr(moments.random, "random", lambda: 0.0)
    store = Mock()
    assert moments.maybe_capture_moment(
        store, user_id="alice", user_text=text, reply_text="My debugging plan now involves a seance.", tone_name=tone,
    )
    item = store.upsert.call_args.args[0]
    assert item.meta["tone"] == tone
    assert text in item.value


@pytest.mark.parametrize("text,tone,private", [
    ("I'm having a rough time.", "SAD", False),
    ("This keeps crashing.", "FRUSTRATED", False),
    ("bro please help me with this deadline!!", "SERIOUS", False),
    ("lol this build is cursed", "PLAYFUL", True),
])
def test_capture_still_needs_a_playful_cue_and_permission(monkeypatch, text, tone, private):
    monkeypatch.setattr(moments.random, "random", lambda: 0.0)
    store = Mock()
    assert not moments.maybe_capture_moment(
        store, user_id="alice", user_text=text, reply_text="Some reply.",
        tone_name=tone, allow_persistence=not private,
    )
    store.upsert.assert_not_called()


def test_playful_exchange_can_still_become_a_callback(monkeypatch):
    monkeypatch.setattr(moments.random, "random", lambda: 0.0)
    store = Mock()
    assert moments.maybe_capture_moment(
        store, user_id="alice", user_text="lol the toaster build survived!",
        reply_text="A triumph for kitchen engineering.", tone_name="PLAYFUL",
    )
    item = store.upsert.call_args.args[0]
    assert item.user_id == "alice"
    assert item.mtype == "moment"
    assert "toaster" in item.value
