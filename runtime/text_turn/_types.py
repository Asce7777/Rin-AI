"""Shared dataclasses for the ``runtime.text_turn`` package.

Pulled into their own module so submodules (``_pending``, ``_nlu_actions``,
``_core``) can all import them without creating an import cycle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from contracts import ActionType


@dataclass
class ParsedActions:
    actions: List[Tuple[ActionType, Dict[str, Any]]]
    cleaned_text: str


@dataclass
class TurnResult:
    reply: str
    should_sleep: bool = False
    should_exit: bool = False
    actions_executed: List[Dict[str, Any]] = field(default_factory=list)


__all__ = ["ParsedActions", "TurnResult"]
