"""Per-canonical-user runtime state cache for the Discord bot (audit REF-1).

Each canonical user gets their own ``RuntimeState`` instance so chat mode,
memory toggles, pending tool calls, etc. survive across turns. The same
state is reused by the voice router, message handler, and most commands,
so it lives at module scope here instead of being recreated on every
read.

The factory ``get_state_for_canonical`` is the only public way to read or
create a state — direct dict access is reserved for tests.

The shared ``IDENTITY`` map (Discord <-> canonical user id) also lives
here since both the voice router and the bot's text/command handlers
need to resolve identities through it.
"""
from __future__ import annotations

from typing import Dict

from config import (
    DEFAULT_CHAT_MODE,
    DEFAULT_STT_MODE,
    IDENTITY_MAP_PATH,
    MEMORY_SQLITE_PATH,
    MEMORY_READ_ENABLED,
    MEMORY_WRITE_ENABLED,
)
from contracts import RuntimeState
from runtime.identity import IdentityMap


# canonical_id -> RuntimeState. NOT keyed by discord_user_id so that
# multiple discord identities linked to the same canonical share state.
_states: Dict[str, RuntimeState] = {}

# Singleton identity resolver — Discord <-> canonical user id. Created at
# import time because all consumers rely on the same in-process instance.
IDENTITY: IdentityMap = IdentityMap(MEMORY_SQLITE_PATH, legacy_json_path=IDENTITY_MAP_PATH)


def get_state_for_canonical(canonical_id: str) -> RuntimeState:
    """Return the ``RuntimeState`` for ``canonical_id``, creating it on demand.

    The returned object is the live cache entry — callers can mutate it
    in place and the change persists for subsequent calls.
    """
    state = _states.get(canonical_id)
    if state is None:
        state = RuntimeState(
            user_id=canonical_id,
            stt_mode=DEFAULT_STT_MODE,
            chat_mode=DEFAULT_CHAT_MODE,
            memory_write_enabled=MEMORY_WRITE_ENABLED,
            memory_read_enabled=MEMORY_READ_ENABLED,
        )
        _states[canonical_id] = state
    return state


def reset_states_for_tests() -> None:
    """Wipe the cache. Test-only helper; production code never calls this."""
    _states.clear()


__all__ = (
    "IDENTITY",
    "_states",
    "get_state_for_canonical",
    "reset_states_for_tests",
)
