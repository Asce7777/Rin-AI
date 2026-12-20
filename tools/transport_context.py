"""Trusted transport ownership for private tools, independent of chat aliases.

Only the actual transport entry point enters this scope. No model argument or
mutable conversation state can grant a private Discord turn. A ContextVar keeps
concurrent callers separate and resets even when a turn raises an exception.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

from tools.registry import ToolContext


# None: not a Discord turn. Empty string: a Discord turn with no private grant.
_private_discord_account: ContextVar[str | None] = ContextVar("rin_private_discord_account", default=None)


@contextmanager
def private_discord_turn(account_id: str | int | None):
    """Scope a trusted DM account, or pass None to deny private server access.

    The transport passes the actual message author ID only for a direct message.
    This is not an authentication API: tool_owner independently verifies that
    the account is an administrator and matches the tool's transport surface.
    """
    account = "" if account_id is None else str(account_id)
    if account and (not account.isascii() or not account.isdecimal() or len(account) > 32):
        raise ValueError("A Discord account ID must be ASCII digits")
    token = _private_discord_account.set(account)
    try:
        yield
    finally:
        _private_discord_account.reset(token)


def tool_owner(ctx: ToolContext) -> str:
    """Return an immutable transport owner, failing closed on mismatched scope."""
    account = _private_discord_account.get()
    if ctx.surface == "local" and account is None:
        user = str(ctx.user_id or "").strip()
        if user and len(user) <= 200:
            return f"local:{user}"
    elif account and ctx.surface == f"discord:{account}":
        from discord_app.permissions import ADMIN_USER_IDS
        if account in ADMIN_USER_IDS:
            return f"discord:{account}"
    raise PermissionError("This tool requires a known local user or a private Discord message from an authorized account.")
