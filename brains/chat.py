"""Shared types for multi-turn chat with native tool calling.

Both backends (Ollama, OpenAI) take the same neutral message list:

    {"role": "system" | "user" | "assistant" | "tool", "content": str}
    assistant messages may carry "tool_calls": [ToolCallRequest, ...]
    tool messages carry "tool_call_id" and "name" (the tool's name)

and return a :class:`ChatResult`. Each backend converts to its own wire format.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ChatResult:
    content: str
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: Dict[str, Any] = field(default_factory=dict)


# fn(messages, *, tools=None, on_sentence=None, first_sentence_min_chars=0, meta=None) -> ChatResult
ChatFn = Callable[..., ChatResult]


@dataclass(frozen=True)
class ChatCallers:
    local: ChatFn
    openai: ChatFn
    # brains.expert.ExpertCaller behind the ask_expert tool; None = no escalation.
    expert: Optional[Any] = None
