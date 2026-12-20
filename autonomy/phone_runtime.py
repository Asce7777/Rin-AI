"""Keep the Discord connection and its owned task worker alive together."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
import runpy
import threading
import time


BOT_STOP_TIMEOUT = 10.0


def _logging_configured(logger):
    while logger is not None:
        # discord.py installs a NullHandler on import; that is not console
        # logging. Respect real handlers on this logger or its ancestors.
        if logger.disabled or any(not isinstance(handler, logging.NullHandler) for handler in logger.handlers):
            return True
        if not logger.propagate:
            break
        logger = logger.parent
    return False


def _worker_loop(service, stopped: threading.Event, telemetry=None) -> None:
    delay = 0.3
    while not stopped.is_set():
        if telemetry:
            telemetry.activity("workflow")
        if service.run_once():
            delay = 0.3
        else:
            if telemetry:
                telemetry.activity("idle")
            stopped.wait(delay)
            delay = min(2.0, delay * 1.5)


def _publish(telemetry, connection):
    if telemetry:
        try:
            telemetry.publish(connection)
        except (OSError, ValueError):
            # Losing diagnostics must never interrupt a running task.
            logging.getLogger(__name__).warning("Runtime heartbeat unavailable.")


async def _monitor(bot, stopped, *, stop_file=None, telemetry=None):
    """Observe the local stop marker and connection without touching credentials."""
    next_heartbeat = 0.0
    while not stopped.is_set():
        if stop_file is not None and Path(stop_file).is_file():
            return
        if telemetry and time.monotonic() >= next_heartbeat:
            next_heartbeat = time.monotonic() + 5.0
            try:
                connection = "connected" if bot.is_ready() else "connecting"
                if bot.is_closed():
                    connection = "disconnected"
            except (AttributeError, RuntimeError):
                connection = "unverified"
            _publish(telemetry, connection)
        await asyncio.sleep(0.25)


async def _supervise(bot, token, service, stopped, *, stop_file=None, telemetry=None):
    bot_task = asyncio.create_task(bot.start(token), name="rin-discord-connection")
    worker_task = asyncio.create_task(
        asyncio.to_thread(_worker_loop, service, stopped, telemetry), name="rin-task-worker")
    monitor_task = asyncio.create_task(_monitor(bot, stopped, stop_file=stop_file, telemetry=telemetry), name="rin-task-health")
    failure = None
    try:
        done, _ = await asyncio.wait((bot_task, worker_task, monitor_task), return_when=asyncio.FIRST_COMPLETED)
        if monitor_task in done:
            await monitor_task
        if worker_task in done:
            await worker_task
            if not stopped.is_set():
                raise RuntimeError("Rin task worker stopped unexpectedly; phone connection closed.")
        if bot_task in done:
            await bot_task
    except BaseException as exc:
        failure = exc
    finally:
        stopped.set()
        service.stop()
        if telemetry:
            telemetry.activity("stopping")
            _publish(telemetry, "stopped")
        monitor_task.cancel()
        try:
            await monitor_task
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            if failure is None:
                failure = exc
        # Close Discord first: a failed worker must not keep accepting requests.
        try:
            await asyncio.wait_for(bot.close(), timeout=BOT_STOP_TIMEOUT)
        except BaseException as exc:
            if failure is None:
                failure = exc
        if not bot_task.done():
            bot_task.cancel()
        try:
            await asyncio.wait_for(bot_task, timeout=BOT_STOP_TIMEOUT)
        except asyncio.CancelledError:
            pass
        except BaseException as exc:
            if failure is None:
                failure = exc
        try:
            # Workflows have their own bounded timeouts. Let the active task
            # finish recording its result; cancellation cannot stop its thread
            # and must not report a successful in-flight task as failed.
            await asyncio.shield(worker_task)
        except BaseException as exc:
            if failure is None:
                failure = exc
    if failure is not None:
        raise failure


async def _run_session(bot, token, service, stopped, **options):
    original_failure = None
    try:
        async with bot:
            try:
                await _supervise(bot, token, service, stopped, **options)
            except BaseException as exc:
                original_failure = exc
                raise
    except BaseException:
        # A later context-manager close failure must not hide the task failure.
        if original_failure is not None:
            raise original_failure
        raise


def run_phone(root: Path, service, *, load_bot=None, stop_file=None) -> int:
    """Run one owned worker and bot; propagate failures after both shut down.

    ``load_bot`` follows runpy.run_path's signature and exists for offline tests.
    Job applications are not driven from here: the Discord ``jobs`` command and
    Rin's tools queue them and start the separate ``autonomy.eightfold`` worker.
    No process-wide signal handlers are installed; asyncio.run handles Ctrl+C
    through cancellation, allowing the same cleanup path as other interruptions.
    """
    stopped = threading.Event()
    shutdown = None
    failure = None
    telemetry = None
    with service.worker():
        try:
            if load_bot is None:
                from autonomy.runtime_telemetry import RuntimeTelemetry
                try:
                    telemetry = RuntimeTelemetry(root).__enter__()
                    _publish(telemetry, "connecting")
                except (OSError, ValueError):
                    telemetry = None
                    logging.getLogger(__name__).warning("Runtime heartbeat unavailable.")
            namespace = (load_bot or runpy.run_path)(
                str(Path(root) / "discord_bot.py"), run_name="rin_phone_bot")
            shutdown = namespace.get("_shutdown_background_workers")
            if not callable(shutdown):
                raise RuntimeError("Discord runtime does not provide its shutdown hook.")
            # Client.run normally supplies Discord's console logging. Preserve
            # application/root handlers, and keep injected offline loaders free
            # of production logging and Discord imports.
            if load_bot is None and not _logging_configured(logging.getLogger("discord")):
                from discord import utils as discord_utils
                discord_utils.setup_logging()
            bot = namespace.get("bot")
            token = namespace.get("DISCORD_BOT_TOKEN")
            if bot is None or not token:
                raise RuntimeError("Discord runtime is missing its bot or configured token.")
            asyncio.run(_run_session(bot, token, service, stopped,
                                     stop_file=stop_file or os.environ.get("RIN_TASK_STOP_FILE"),
                                     telemetry=telemetry))
        except BaseException as exc:
            failure = exc
        finally:
            stopped.set()
            service.stop()
            if callable(shutdown):
                try:
                    shutdown()
                except BaseException as exc:
                    if failure is None:
                        failure = exc
            if telemetry:
                telemetry.__exit__(None, None, None)
        if failure is not None:
            raise failure
    return 0
