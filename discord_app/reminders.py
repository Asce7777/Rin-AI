"""Deliver persisted Discord reminders to their original requesting account."""
from __future__ import annotations

import asyncio
import time
from typing import Dict, Optional, Tuple

from discord_app.messaging import send_discord_message

_RETRY_DELAY_SEC = 30.0
_MAX_DELIVERIES_PER_PASS = 16
_SEND_TIMEOUT_SEC = 30.0
PendingAcknowledgements = Dict[Tuple[str, str], Tuple[str, str]]


async def _release_claim(store, row) -> None:
    try:
        await asyncio.to_thread(store.release, row["id"], row["claim_token"])
    except Exception as error:
        # The lease will recover even if the database is temporarily busy.
        print(f"[DISCORD REMINDER] release failed: {type(error).__name__}")


async def _claim_due(store, *, user_id: str, surface: str):
    claim = asyncio.create_task(asyncio.to_thread(store.claim_due, user_id=user_id, surface=surface))
    try:
        return await asyncio.shield(claim)
    except asyncio.CancelledError as cancellation:
        # Cancelling to_thread cannot stop its SQLite write. Wait for the
        # acquired leases so shutdown can return them immediately.
        try:
            rows = await claim
        except Exception as error:
            print(f"[DISCORD REMINDER] cancelled claim failed: {type(error).__name__}")
            raise cancellation
        for row in rows:
            await _release_claim(store, row)
        raise


async def _acknowledge(store, target, pending_acks, retry_after) -> None:
    reminder_id, claim_token = pending_acks[target]
    try:
        ack = asyncio.create_task(asyncio.to_thread(store.acknowledge, reminder_id, claim_token))
        try:
            acknowledged = await asyncio.shield(ack)
        except asyncio.CancelledError as cancellation:
            # Output already succeeded: finish this acknowledgment instead
            # of releasing a delivered reminder for duplicate delivery.
            try:
                await ack
            except Exception as error:
                print(f"[DISCORD REMINDER] cancelled acknowledgment failed: {type(error).__name__}")
            raise cancellation
        pending_acks.pop(target, None)
        retry_after.pop(target, None)
        if not acknowledged:
            print(f"[DISCORD REMINDER] delivery claim no longer owned for {target[1]}")
    except asyncio.CancelledError:
        raise
    except Exception as error:
        retry_after[target] = time.monotonic() + _RETRY_DELAY_SEC
        print(f"[DISCORD REMINDER] acknowledgment failed for {target[1]}: {type(error).__name__}")


async def deliver_due_reminders(
    bot, store, retry_after: Dict[Tuple[str, str], float], *,
    pending_acks: Optional[PendingAcknowledgements] = None,
) -> int:
    """Deliver due DMs; retry acknowledgments without resending successful DMs.

    The long-lived loop supplies ``pending_acks`` to retain successful sends
    across passes if SQLite temporarily fails after Discord accepts a DM.
    """
    if pending_acks is None:
        pending_acks = {}
    delivered = 0
    for target in list(pending_acks):
        if time.monotonic() >= retry_after.get(target, 0.0):
            await _acknowledge(store, target, pending_acks, retry_after)
    targets = await asyncio.to_thread(store.list_delivery_targets, surface_prefix="discord:")
    live_targets = set(targets) | set(pending_acks)
    for target in list(retry_after):
        if target not in live_targets:
            retry_after.pop(target, None)
    attempts = 0
    for user_id, surface in targets:
        target = (user_id, surface)
        if target in pending_acks or time.monotonic() < retry_after.get(target, 0.0):
            continue
        if attempts >= _MAX_DELIVERIES_PER_PASS:
            break
        account_id = surface.removeprefix("discord:")
        if not account_id.isdecimal():
            retry_after[target] = time.monotonic() + _RETRY_DELAY_SEC
            continue
        attempts += 1
        rows = await _claim_due(store, user_id=user_id, surface=surface)
        for row in rows:
            try:
                async def send():
                    recipient = bot.get_user(int(account_id))
                    if recipient is None:
                        recipient = await bot.fetch_user(int(account_id))
                    await send_discord_message(recipient, f"Reminder: {row['text']}")

                await asyncio.wait_for(send(), timeout=_SEND_TIMEOUT_SEC)
            except asyncio.CancelledError:
                await _release_claim(store, row)
                raise
            except Exception as error:
                await _release_claim(store, row)
                retry_after[target] = time.monotonic() + _RETRY_DELAY_SEC
                print(f"[DISCORD REMINDER] delivery failed for {surface}: {type(error).__name__}")
            else:
                delivered += 1
                pending_acks[target] = (row["id"], row["claim_token"])
                await _acknowledge(store, target, pending_acks, retry_after)
    return delivered


async def reminder_delivery_loop(bot, store, stop_event) -> None:
    retry_after: Dict[Tuple[str, str], float] = {}
    pending_acks: PendingAcknowledgements = {}
    while not stop_event.is_set() and not bot.is_closed():
        try:
            await deliver_due_reminders(bot, store, retry_after, pending_acks=pending_acks)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            print(f"[DISCORD REMINDER] check failed: {type(error).__name__}")
        await asyncio.sleep(1.0)
