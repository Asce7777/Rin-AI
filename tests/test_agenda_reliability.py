import threading
import sqlite3
import time
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest

from runtime import agenda


@pytest.fixture
def store(tmp_path):
    instance = agenda.ReminderStore(str(tmp_path / "reminders.db"))
    yield instance
    instance._conn.close()


def test_cancel_by_id_respects_user_ownership(store):
    reminder = store.add_reminder(user_id="alice", text="take a break", due_ts=10)
    assert store.cancel(reminder_id=reminder["id"], user_id="bob") == 0
    assert len(store.list_pending(user_id="alice")) == 1
    assert store.cancel(reminder_id=reminder["id"], user_id="alice") == 1


def test_cancel_matches_literal_text_and_ignores_blank_input(store):
    for text in ("charge to 80%", "review chapter_one", "drink water"):
        store.add_reminder(user_id="alice", text=text, due_ts=10)
    assert store.cancel(match_text="   ", user_id="alice") == 0
    assert store.cancel(match_text="%", user_id="alice") == 1
    assert store.cancel(match_text="_", user_id="alice") == 1
    assert [r["text"] for r in store.list_pending()] == ["drink water"]


@pytest.mark.parametrize("delay", [float("nan"), float("inf"), -float("inf"), 0, -1])
def test_invalid_relative_reminder_time_is_rejected(delay):
    with pytest.raises(ValueError):
        agenda.compute_due_ts(in_minutes=delay)


def test_two_store_instances_claim_due_reminder_once(tmp_path):
    stores = [agenda.ReminderStore(str(tmp_path / "shared.db")) for _ in range(2)]
    stores[0].add_reminder(user_id="alice", text="tea", due_ts=10)
    barrier = threading.Barrier(2)

    def claim(instance):
        barrier.wait(timeout=3)
        return instance.claim_due(user_id="alice", now=11)

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(claim, stores))
        assert sum(map(len, results)) == 1
    finally:
        for instance in stores:
            instance._conn.close()


def test_failed_reminder_announcement_retries_on_next_tick(store, monkeypatch):
    store.add_reminder(user_id="alice", text="tea", due_ts=10)
    stop = threading.Event()
    spoken = []
    monkeypatch.setattr(agenda, "CHECK_INTERVAL_SEC", 0)

    def speak(text):
        spoken.append(text)
        if len(spoken) == 1:
            raise RuntimeError("temporary audio failure")
        stop.set()

    agenda.agenda_loop(
        reminder_store=store, speak_fn=speak, is_sleeping_fn=lambda: True,
        is_speaking_fn=lambda: False, stop_event=stop, get_user_id_fn=lambda: "alice",
    )
    assert spoken == ["Hey, reminder: tea", "Hey, reminder: tea"]
    assert store.list_pending() == []


def test_delivered_reminder_retries_acknowledgment_without_repeating_audio(store, monkeypatch):
    store.add_reminder(user_id="alice", text="tea", due_ts=10)
    stop = threading.Event()
    spoken = []
    original_ack = store.acknowledge
    calls = []

    def acknowledge(reminder_id, token):
        calls.append(reminder_id)
        if len(calls) == 1:
            raise sqlite3.OperationalError("temporary database failure")
        stop.set()
        return original_ack(reminder_id, token)

    monkeypatch.setattr(store, "acknowledge", acknowledge)
    monkeypatch.setattr(agenda, "ACK_RETRY_SEC", 0)
    timeout = threading.Timer(2.0, stop.set)
    timeout.start()
    try:
        agenda.agenda_loop(
            reminder_store=store, speak_fn=spoken.append, is_sleeping_fn=lambda: True,
            is_speaking_fn=lambda: False, stop_event=stop, get_user_id_fn=lambda: "alice",
            check_interval_sec=0,
        )
    finally:
        timeout.cancel()
    assert spoken == ["Hey, reminder: tea"]
    assert len(calls) == 2
    assert store.list_pending() == []


def test_declined_commitment_followup_is_not_marked_as_delivered(store, monkeypatch):
    monkeypatch.setattr(agenda.random, "random", lambda: 0.0)
    memory = SimpleNamespace(query_recent=lambda *_: [{
        "mtype": "commitment", "status": "confirmed", "created_at": time.time() - 86400,
        "memory_id": "test-commitment", "value": "finish a drawing",
    }])
    agenda._maybe_commitment_followup(
        reminder_store=store, mem_store=memory, user_id="alice", speak_fn=lambda _: False,
    )
    assert store.get_meta("commitment_fu_test-commitment") == ""
    assert store.get_meta("last_commitment_followup:alice") == ""


def test_claims_are_scoped_to_user_and_surface(store):
    for user_id, surface in (("alice", "local"), ("alice", "discord:1"), ("bob", "local")):
        store.add_reminder(user_id=user_id, text="tea", due_ts=10, surface=surface)
    claim = store.claim_due(user_id="alice", surface="discord:1", now=11)
    assert len(claim) == 1
    assert claim[0]["user_id"] == "alice"
    assert claim[0]["surface"] == "discord:1"
    assert store.claim_due(user_id="alice", surface="discord:1", now=12) == []
    assert store.claim_due(user_id="", now=12) == []
    assert len(store.claim_due(user_id="bob", now=12)) == 1
    assert len(store.claim_due(user_id="alice", surface="local", now=12)) == 1


def test_expired_claim_survives_restart_and_stale_worker_cannot_acknowledge(tmp_path):
    path = str(tmp_path / "restart.db")
    first_store = agenda.ReminderStore(path)
    first_store.add_reminder(user_id="alice", text="tea", due_ts=10)
    original = first_store.claim_due(user_id="alice", now=11, lease_seconds=5)[0]
    first_store._conn.close()

    reopened = agenda.ReminderStore(path)
    try:
        assert reopened.claim_due(user_id="alice", now=15) == []
        recovered = reopened.claim_due(user_id="alice", now=16)[0]
        assert recovered["id"] == original["id"]
        assert recovered["claim_token"] != original["claim_token"]
        assert not reopened.acknowledge(original["id"], original["claim_token"])
        assert not reopened.release(original["id"], original["claim_token"])
        assert reopened.acknowledge(recovered["id"], recovered["claim_token"])
        assert reopened.claim_due(user_id="alice", now=1000) == []
        assert reopened.list_pending(user_id="alice") == []
    finally:
        reopened._conn.close()


def test_cancel_claimed_reminder_invalidates_delivery_token(store):
    reminder = store.add_reminder(user_id="alice", text="tea", due_ts=10)
    claimed = store.claim_due(user_id="alice", now=11)[0]
    assert store.cancel(reminder_id=reminder["id"], user_id="alice", surface="local") == 1
    assert not store.acknowledge(reminder["id"], claimed["claim_token"])
    assert store.claim_due(user_id="alice", now=1000) == []


def test_migrating_old_database_preserves_pending_and_completed_reminders(tmp_path):
    path = str(tmp_path / "legacy.db")
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE reminders (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, text TEXT NOT NULL, "
            "due_ts REAL NOT NULL, created_ts REAL NOT NULL, status TEXT NOT NULL DEFAULT 'pending')"
        )
        conn.executemany("INSERT INTO reminders VALUES (?, 'alice', 'tea', 10, 1, ?)",
                         [("old_pending", "pending"), ("old_done", "announced")])
    migrated = agenda.ReminderStore(path)
    try:
        rows = migrated.claim_due(user_id="alice", surface="local", now=11)
        assert [r["id"] for r in rows] == ["old_pending"]
        assert migrated.acknowledge(rows[0]["id"], rows[0]["claim_token"])
        assert migrated.list_pending() == []
        assert migrated._conn.execute("SELECT COUNT(*) FROM reminders").fetchone()[0] == 2
    finally:
        migrated._conn.close()


def test_delivery_targets_find_only_due_or_expired_claims(store):
    store.add_reminder(user_id="alice", text="tea", due_ts=10, surface="discord:1")
    store.add_reminder(user_id="alice", text="tea again", due_ts=10, surface="discord:1")
    store.add_reminder(user_id="bob", text="coffee", due_ts=20, surface="discord:2")
    store.add_reminder(user_id="carol", text="water", due_ts=10)
    assert store.list_delivery_targets(surface_prefix="discord:", now=11) == [("alice", "discord:1")]
    store.claim_due(user_id="alice", surface="discord:1", now=11, lease_seconds=5, limit=2)
    assert store.list_delivery_targets(surface_prefix="discord:", now=12) == []
    assert store.list_delivery_targets(surface_prefix="discord:", now=16) == [("alice", "discord:1")]
    assert store.next_due_ts(user_id="alice", surface="discord:1") == 16
    assert store.next_due_ts(user_id="bob", surface="discord:2") == 20


def test_release_retries_failed_claim_and_next_due_ignores_acknowledged(store):
    store.add_reminder(user_id="alice", text="tea", due_ts=10)
    first = store.claim_due(user_id="alice", now=11)[0]
    assert store.release(first["id"], first["claim_token"])
    second = store.claim_due(user_id="alice", now=12)[0]
    assert first["claim_token"] != second["claim_token"]
    assert store.acknowledge(second["id"], second["claim_token"])
    assert store.next_due_ts(user_id="alice") is None


def test_time_parser_supports_seconds_and_iso_datetimes(monkeypatch):
    now = datetime(2026, 10, 16, 12, 0)
    monkeypatch.setattr(agenda.time, "time", lambda: now.timestamp())
    assert agenda.compute_due_ts(in_seconds=30) == now.timestamp() + 30
    assert agenda.compute_due_ts(in_minutes=1.5) == now.timestamp() + 90
    assert agenda.compute_due_ts(at="2026-10-17T14:30") == datetime(2026, 10, 17, 14, 30).timestamp()
    future_utc = datetime(2026, 10, 20, 14, 30, tzinfo=timezone.utc)
    assert agenda.compute_due_ts(at="2026-10-20T14:30:00Z") == future_utc.timestamp()
    assert agenda.compute_due_ts(at="11:00") == datetime(2026, 10, 17, 11, 0).timestamp()


@pytest.mark.parametrize("kwargs", [
    {}, {"in_seconds": 3, "in_minutes": 1}, {"at": "12:00", "in_seconds": 3},
    {"at": "2026-10-15T12:00"}, {"at": "2026-10-20"}, {"at": "25:00"},
    {"at": "2026-99-20T14:30"}, {"in_seconds": float("nan")}, {"in_seconds": True},
])
def test_time_parser_rejects_conflicting_invalid_or_past_input(monkeypatch, kwargs):
    monkeypatch.setattr(agenda.time, "time", lambda: datetime(2026, 10, 16, 12).timestamp())
    with pytest.raises(ValueError):
        agenda.compute_due_ts(**kwargs)


def test_due_format_describes_seconds_overdue_and_actual_calendar_day(monkeypatch):
    now = datetime(2026, 10, 16, 23, 0)
    monkeypatch.setattr(agenda.time, "time", lambda: now.timestamp())
    assert agenda.format_due(now.timestamp() + 30) == "in 30 seconds"
    assert agenda.format_due(now.timestamp() + 60) == "in 1 minute"
    assert agenda.format_due(now.timestamp() - 1) == "overdue"
    # Less than 48 hours away can still be the day after tomorrow.
    assert agenda.format_due(datetime(2026, 10, 18, 0, 30).timestamp()) == "Oct 18, 2026 at 00:30"
