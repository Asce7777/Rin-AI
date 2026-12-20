from __future__ import annotations

import asyncio
from contextlib import contextmanager
import logging
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from autonomy import phone_runtime


class FakeService:
    def __init__(self, *, failure=None, block=False):
        self.locked = False
        self.active = False
        self.failure = failure
        self.block = block
        self.started = threading.Event()
        self.stopped = threading.Event()
        self.thread_id = None

    @contextmanager
    def worker(self):
        self.locked = True
        try:
            yield self
        finally:
            assert not self.active
            self.locked = False

    def run_once(self):
        assert self.locked
        self.thread_id = threading.get_ident()
        self.active = True
        self.started.set()
        try:
            if self.failure is not None:
                raise self.failure
            if self.block:
                assert self.stopped.wait(5), "Supervisor failed to stop the active worker"
            return False
        finally:
            self.active = False

    def stop(self):
        self.stopped.set()


class FakeBot:
    def __init__(self, service, *, behavior="wait", failure=None, close_failure=None):
        self.service = service
        self.behavior = behavior
        self.failure = failure
        self.close_failure = close_failure
        self.closed = None
        self.started = False
        self.finished = False
        self.entered = False

    async def __aenter__(self):
        assert self.service.locked
        self.entered = True
        self.closed = asyncio.Event()
        return self

    async def __aexit__(self, *_args):
        await self.close()

    async def start(self, token):
        assert token == "offline-test-token"
        assert self.entered and self.service.locked
        self.started = True
        try:
            async def worker_started():
                while not self.service.started.is_set():
                    await asyncio.sleep(0.001)
            await asyncio.wait_for(worker_started(), timeout=5)
            if self.failure is not None:
                raise self.failure
            if self.behavior == "wait":
                await self.closed.wait()
        finally:
            self.finished = True

    async def close(self):
        assert self.service.locked
        if self.closed is not None:
            self.closed.set()
        if self.close_failure is not None:
            raise self.close_failure


def loader(root, service, bot, shutdown_calls, *, shutdown_failure=None):
    def shutdown():
        assert service.locked and not service.active
        shutdown_calls.append(True)
        if shutdown_failure is not None:
            raise shutdown_failure

    def load(path, run_name):
        assert Path(path) == root / "discord_bot.py"
        assert run_name == "rin_phone_bot"
        assert service.locked
        return {"bot": bot, "DISCORD_BOT_TOKEN": "offline-test-token",
                "_shutdown_background_workers": shutdown}
    return load


def assert_stopped(service, bot, shutdown_calls):
    assert service.stopped.is_set()
    assert not service.locked and not service.active
    assert service.thread_id != threading.get_ident()
    assert bot.closed.is_set() and bot.finished
    assert shutdown_calls == [True]


def test_normal_bot_exit_stops_and_joins_active_worker(tmp_path):
    service = FakeService(block=True)
    bot = FakeBot(service, behavior="exit")
    shutdown_calls = []
    assert phone_runtime.run_phone(
        tmp_path, service, load_bot=loader(tmp_path, service, bot, shutdown_calls)) == 0
    assert_stopped(service, bot, shutdown_calls)


@pytest.mark.parametrize("configured,expected_calls", [("library_null", 1), ("discord", 0), ("root", 0)])
def test_default_loader_restores_discord_logging_without_overriding_handlers(tmp_path, monkeypatch, configured, expected_calls):
    service = FakeService()
    bot = FakeBot(service, behavior="exit")
    shutdown_calls, logging_calls = [], []
    monkeypatch.setattr(phone_runtime.runpy, "run_path", loader(tmp_path, service, bot, shutdown_calls))
    monkeypatch.setitem(sys.modules, "discord", SimpleNamespace(
        utils=SimpleNamespace(setup_logging=lambda: logging_calls.append(True))))
    logger = logging.Logger("discord")
    logger.addHandler(logging.NullHandler())  # Installed by discord.py on import.
    logger.parent = logging.Logger("test-root")
    if configured == "discord":
        logger.addHandler(logging.StreamHandler())
    elif configured == "root":
        logger.parent.addHandler(logging.StreamHandler())
    get_logger = phone_runtime.logging.getLogger
    monkeypatch.setattr(phone_runtime.logging, "getLogger", lambda name=None:
                        logger if name == "discord" else get_logger(name))
    assert phone_runtime.run_phone(tmp_path, service) == 0
    assert len(logging_calls) == expected_calls
    assert_stopped(service, bot, shutdown_calls)


def test_injected_loader_does_not_import_or_configure_discord_logging(tmp_path, monkeypatch):
    service = FakeService()
    bot = FakeBot(service, behavior="exit")
    shutdown_calls = []
    monkeypatch.setitem(sys.modules, "discord", None)
    assert phone_runtime.run_phone(
        tmp_path, service, load_bot=loader(tmp_path, service, bot, shutdown_calls)) == 0
    assert_stopped(service, bot, shutdown_calls)


def test_worker_failure_disconnects_bot_and_preserves_original_error(tmp_path):
    failure = OSError("offline worker failure")
    service = FakeService(failure=failure)
    bot = FakeBot(service)
    shutdown_calls = []
    with pytest.raises(OSError) as result:
        phone_runtime.run_phone(
            tmp_path, service, load_bot=loader(tmp_path, service, bot, shutdown_calls))
    assert result.value is failure
    assert_stopped(service, bot, shutdown_calls)


def test_bot_failure_stops_worker_and_survives_additional_cleanup_errors(tmp_path):
    failure = RuntimeError("offline bot failure")
    service = FakeService(block=True)
    bot = FakeBot(service, failure=failure, close_failure=OSError("close failure"))
    shutdown_calls = []
    with pytest.raises(RuntimeError) as result:
        phone_runtime.run_phone(tmp_path, service, load_bot=loader(
            tmp_path, service, bot, shutdown_calls, shutdown_failure=OSError("shutdown failure")))
    assert result.value is failure
    assert_stopped(service, bot, shutdown_calls)


def test_background_shutdown_failure_is_not_reported_as_success(tmp_path):
    failure = RuntimeError("background shutdown failure")
    service = FakeService()
    bot = FakeBot(service, behavior="exit")
    shutdown_calls = []
    with pytest.raises(RuntimeError) as result:
        phone_runtime.run_phone(tmp_path, service, load_bot=loader(
            tmp_path, service, bot, shutdown_calls, shutdown_failure=failure))
    assert result.value is failure
    assert_stopped(service, bot, shutdown_calls)


def test_import_failure_still_releases_worker_ownership(tmp_path):
    service = FakeService()
    failure = RuntimeError("offline import failure")

    def load(*_args, **_kwargs):
        assert service.locked
        raise failure

    with pytest.raises(RuntimeError) as result:
        phone_runtime.run_phone(tmp_path, service, load_bot=load)
    assert result.value is failure
    assert service.stopped.is_set() and not service.locked
    assert not service.started.is_set()


def test_incomplete_runtime_invokes_available_shutdown_hook(tmp_path):
    service = FakeService()
    calls = []
    with pytest.raises(RuntimeError, match="configured token"):
        phone_runtime.run_phone(tmp_path, service, load_bot=lambda *_args, **_kwargs: {
            "bot": object(), "_shutdown_background_workers": lambda: calls.append(True)})
    assert calls == [True]
    assert service.stopped.is_set() and not service.locked


def test_session_cancellation_closes_bot_and_joins_worker():
    service = FakeService(block=True)
    bot = FakeBot(service)
    stopped = threading.Event()

    async def scenario():
        with service.worker():
            task = asyncio.create_task(phone_runtime._run_session(
                bot, "offline-test-token", service, stopped))
            while not service.started.is_set():
                await asyncio.sleep(0.001)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert bot.closed.is_set() and bot.finished
            assert not service.active

    asyncio.run(scenario())
    assert service.stopped.is_set() and stopped.is_set()
    assert not service.locked


def test_idle_backoff_is_bounded_and_resets_after_work():
    waits = []

    class Event:
        def is_set(self):
            return len(waits) >= 12

        def wait(self, delay):
            waits.append(delay)

    class Service:
        count = 0

        def run_once(self):
            self.count += 1
            return self.count == 9

    phone_runtime._worker_loop(Service(), Event())
    assert all(0.3 <= delay <= 2.0 for delay in waits)
    assert 2.0 in waits[:8]
    assert waits[8] == 0.3


def test_stop_marker_closes_bot_and_joins_worker_without_console_signal(tmp_path):
    service = FakeService(block=True)
    bot = FakeBot(service)
    stop_file = tmp_path / "stop"
    async def scenario():
        with service.worker():
            stopped = threading.Event()
            task = asyncio.create_task(phone_runtime._run_session(
                bot, "offline-test-token", service, stopped, stop_file=stop_file))
            while not service.started.is_set():
                await asyncio.sleep(0.001)
            stop_file.touch()
            await asyncio.wait_for(task, timeout=3)
            assert stopped.is_set() and bot.finished and not service.active
    asyncio.run(scenario())
    assert service.stopped.is_set() and not service.locked


def test_health_monitor_failure_still_cleans_up_worker_and_bot(tmp_path, monkeypatch):
    service = FakeService(block=True)
    bot = FakeBot(service)
    failure = OSError("offline monitor failure")
    async def fail(*args, **kwargs):
        while not service.started.is_set():
            await asyncio.sleep(0.001)
        raise failure
    monkeypatch.setattr(phone_runtime, "_monitor", fail)
    async def scenario():
        with service.worker():
            with pytest.raises(OSError) as result:
                await phone_runtime._run_session(bot, "offline-test-token", service, threading.Event())
            assert result.value is failure
            assert bot.closed.is_set() and not service.active
    asyncio.run(scenario())
    assert service.stopped.is_set() and not service.locked
