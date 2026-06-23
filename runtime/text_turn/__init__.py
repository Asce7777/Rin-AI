"""Runtime text-turn pipeline.

This package drives the post-transcript processing flow: NLU parsing, memory
prefetch / writes, tool dispatch, brain routing, TTS streaming, and session
logging. The implementation currently lives in ``_core`` as a single large
module for historical reasons; the package layout was introduced so future
refactors can peel off well-bounded submodules (memory ops, tool dispatch,
provisional-memory commands, episodic summary writer, etc.) without having
to churn every import site.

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
