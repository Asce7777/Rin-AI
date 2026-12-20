"""Runtime text-turn pipeline.

This package drives the post-transcript processing flow: NLU parsing, memory
prefetch / writes, tool dispatch, brain routing, TTS streaming, and session
logging. ``_core`` coordinates focused modules for pending confirmations,
native tool turns, NLU actions, context construction, and memory writes.

Public API (callers should import only these names)::

    from runtime.text_turn import (
        process_text_turn,
        runtime_context,
        TurnResult,
        ParsedActions,
        parse_actions,
        set_timer,
    )
"""
from __future__ import annotations

from ._core import (
    ParsedActions,
    TurnResult,
    parse_actions,
    process_text_turn,
    runtime_context,
    set_timer,
)

__all__ = [
    "ParsedActions",
    "TurnResult",
    "parse_actions",
    "process_text_turn",
    "runtime_context",
    "set_timer",
]
