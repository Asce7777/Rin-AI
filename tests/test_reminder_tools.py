from types import SimpleNamespace

import pytest

from runtime import agenda
from tools import assistant_tools
from tools.registry import ToolRegistry


@pytest.fixture
def reminder_tools(tmp_path, monkeypatch):
    store = agenda.ReminderStore(str(tmp_path / "tools.db"))
    monkeypatch.setattr(assistant_tools, "_store", lambda: store)
    monkeypatch.setattr(agenda.time, "time", lambda: 1000.0)
    registry = ToolRegistry()
    assistant_tools.register_assistant_tools(registry)
    yield registry, store
    store._conn.close()


def test_set_list_cancel_tools_use_user_and_delivery_surface(reminder_tools):
    registry, store = reminder_tools
    local = SimpleNamespace(user_id="alice", surface="local")
    discord = SimpleNamespace(user_id="alice", surface="discord:123")
    other = SimpleNamespace(user_id="bob", surface="discord:123")
    set_reminder = registry.get("set_reminder")
    local_reminder = set_reminder.handler({"text": "stretch", "in_seconds": 30}, local)
    remote_reminder = set_reminder.handler({"text": "tea", "in_minutes": 5}, discord)

    assert local_reminder["due_ts"] == 1030.0
    assert local_reminder["due_human"] == "in 30 seconds"
    assert remote_reminder["due_ts"] == 1300.0
    assert remote_reminder["surface"] == "discord:123"
    assert "private DM" in set_reminder.summarize(remote_reminder)
    # The same tool runs in typed chat, where nothing is spoken: the promise must hold on every surface.
    assert "remind you then" in set_reminder.summarize(local_reminder)
    assert "out loud" not in set_reminder.summarize(local_reminder)
    assert registry.get("list_reminders").handler({}, local) == [
        {"id": local_reminder["id"], "text": "stretch", "due": "in 30 seconds"}
    ]
    assert registry.get("list_reminders").handler({}, other) == []
    with pytest.raises(ValueError, match="no matching"):
        registry.get("cancel_reminder").handler({"id": remote_reminder["id"]}, local)
    assert registry.get("cancel_reminder").handler({"id": remote_reminder["id"]}, discord) == {"cancelled": 1}
    assert len(store.list_pending(user_id="alice")) == 1


def test_invalid_time_request_does_not_create_reminder(reminder_tools):
    registry, store = reminder_tools
    ctx = SimpleNamespace(user_id="alice", surface="local")
    with pytest.raises(ValueError, match="exactly one"):
        registry.get("set_reminder").handler({"text": "tea", "in_seconds": 30, "in_minutes": 5}, ctx)
    assert store.list_pending() == []
