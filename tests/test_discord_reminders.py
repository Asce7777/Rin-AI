import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from discord_app import reminders
from runtime.agenda import ReminderStore


class FakeBot:
    def __init__(self, cached=(), *, fetch_error=None):
        self.users = {account_id: SimpleNamespace(id=account_id) for account_id in cached}
        self.fetch_error = fetch_error
        self.fetches = []

    def get_user(self, account_id):
        return self.users.get(account_id)

    async def fetch_user(self, account_id):
        self.fetches.append(account_id)
        if self.fetch_error:
            raise self.fetch_error
        return SimpleNamespace(id=account_id)


@pytest.fixture
def store(tmp_path):
    instance = ReminderStore(str(tmp_path / "discord-reminders.db"))
    yield instance
    instance._conn.close()


def add(store, user_id="alice", surface="discord:1", text="tea"):
    return store.add_reminder(user_id=user_id, surface=surface, text=text, due_ts=time.time() - 10)


def test_delivery_is_scoped_to_discord_accounts_and_not_repeated(store, monkeypatch):
    add(store, "alice", "local", "private local reminder")
    add(store, "alice", "discord:1", "alice reminder")
    add(store, "bob", "discord:2", "bob reminder")
    bot, sent = FakeBot(cached=[1]), []

    async def send(recipient, text):
        sent.append((recipient.id, text))

    monkeypatch.setattr(reminders, "send_discord_message", send)

    async def run():
        retries, acks = {}, {}
        assert await reminders.deliver_due_reminders(bot, store, retries, pending_acks=acks) == 2
        assert await reminders.deliver_due_reminders(bot, store, retries, pending_acks=acks) == 0

    asyncio.run(run())
    assert sent == [(1, "Reminder: alice reminder"), (2, "Reminder: bob reminder")]
    assert bot.fetches == [2]
    assert [r["text"] for r in store.list_pending()] == ["private local reminder"]


def test_send_failure_stays_pending_and_backs_off_without_blocking_other_users(store, monkeypatch):
    add(store, "alice", "discord:1")
    add(store, "bob", "discord:2")
    attempts = []

    async def send(recipient, text):
        attempts.append(recipient.id)
        if recipient.id == 1:
            raise RuntimeError("DM closed")

    monkeypatch.setattr(reminders, "send_discord_message", send)

    async def run():
        retries = {}
        bot = FakeBot(cached=[1, 2])
        assert await reminders.deliver_due_reminders(bot, store, retries) == 1
        assert retries[("alice", "discord:1")] > time.monotonic()
        assert await reminders.deliver_due_reminders(bot, store, retries) == 0

    asyncio.run(run())
    assert attempts == [1, 2]
    assert store.list_pending(user_id="alice")[0]["status"] == "pending"
    assert store.list_pending(user_id="bob") == []


def test_recipient_fetch_failure_releases_lease_without_sending(store, monkeypatch):
    add(store)
    bot = FakeBot(fetch_error=LookupError("unknown account"))

    async def no_send(*args):
        pytest.fail("must not send without a recipient")

    monkeypatch.setattr(reminders, "send_discord_message", no_send)
    retries = {}
    assert asyncio.run(reminders.deliver_due_reminders(bot, store, retries)) == 0
    assert bot.fetches == [1]
    assert store.list_pending()[0]["status"] == "pending"
    assert ("alice", "discord:1") in retries


def test_cancellation_during_send_releases_lease(store, monkeypatch):
    add(store)

    async def run():
        entered = asyncio.Event()

        async def blocked_send(*args):
            entered.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(reminders, "send_discord_message", blocked_send)
        task = asyncio.create_task(reminders.deliver_due_reminders(FakeBot(cached=[1]), store, {}))
        await asyncio.wait_for(entered.wait(), timeout=3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert store.list_pending()[0]["status"] == "pending"


def test_cancellation_during_claim_waits_for_write_and_releases_lease(store, monkeypatch):
    add(store)
    original_claim = store.claim_due
    release = threading.Event()

    async def run():
        entered = asyncio.Event()
        loop = asyncio.get_running_loop()

        def blocked_claim(**kwargs):
            loop.call_soon_threadsafe(entered.set)
            assert release.wait(timeout=3)
            return original_claim(**kwargs)

        monkeypatch.setattr(store, "claim_due", blocked_claim)
        task = asyncio.create_task(reminders.deliver_due_reminders(FakeBot(cached=[1]), store, {}))
        try:
            await asyncio.wait_for(entered.wait(), timeout=3)
            task.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert store.list_pending()[0]["status"] == "pending"


def test_successful_send_retries_only_acknowledgment_after_database_failure(store, monkeypatch):
    add(store)
    sent, ack_calls = [], []
    original_ack = store.acknowledge

    async def send(recipient, text):
        sent.append(text)

    def flaky_ack(*args):
        ack_calls.append(args)
        if len(ack_calls) == 1:
            raise RuntimeError("database temporarily locked")
        return original_ack(*args)

    monkeypatch.setattr(reminders, "send_discord_message", send)
    monkeypatch.setattr(store, "acknowledge", flaky_ack)

    async def run():
        retries, pending_acks = {}, {}
        bot = FakeBot(cached=[1])
        assert await reminders.deliver_due_reminders(bot, store, retries, pending_acks=pending_acks) == 1
        assert store.list_pending()[0]["status"] == "claimed"
        assert ("alice", "discord:1") in pending_acks
        assert await reminders.deliver_due_reminders(bot, store, retries, pending_acks=pending_acks) == 0
        retries[("alice", "discord:1")] = 0
        assert await reminders.deliver_due_reminders(bot, store, retries, pending_acks=pending_acks) == 0
        assert pending_acks == {} and retries == {}

    asyncio.run(run())
    assert sent == ["Reminder: tea"]
    assert len(ack_calls) == 2
    assert store.list_pending() == []


def test_one_pass_limits_deliveries_and_later_pass_completes_remaining_users(store, monkeypatch):
    for index in range(3):
        add(store, str(index), f"discord:{index + 1}")
    sent = []

    async def send(recipient, text):
        sent.append(recipient.id)

    monkeypatch.setattr(reminders, "_MAX_DELIVERIES_PER_PASS", 2)
    monkeypatch.setattr(reminders, "send_discord_message", send)

    async def run():
        bot = FakeBot(cached=[1, 2, 3])
        assert await reminders.deliver_due_reminders(bot, store, {}) == 2
        assert await reminders.deliver_due_reminders(bot, store, {}) == 1
        assert await reminders.deliver_due_reminders(bot, store, {}) == 0

    asyncio.run(run())
    assert sent == [1, 2, 3]
