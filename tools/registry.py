from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from tools.permissions import ToolPermissions


@dataclass(frozen=True)
class ToolSchema:
    name: str
    description: str
    args_schema: Dict[str, Any]
    requires_confirmation: bool = False
    side_effects: bool = False


@dataclass(frozen=True)
class ToolDefinition:
    schema: ToolSchema
    handler: Callable[[Dict[str, Any], "ToolContext"], Any]
    summarize: Optional[Callable[[Any], str]] = None


@dataclass(frozen=True)
class ToolContext:
    user_prompt: str
    trace_id: Optional[str] = None
    permissions: Optional[ToolPermissions] = None
    # Canonical user id of the speaker, when known. Lets per-user tools
    # (reminders) scope their data without a global lookup.
    user_id: Optional[str] = None


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolDefinition] = {}

    def register(self, tool_def: ToolDefinition) -> None:
        name = tool_def.schema.name
        if not name:
            raise ValueError("Tool name cannot be empty.")
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        self._tools[name] = tool_def

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list(self) -> Dict[str, ToolDefinition]:
        return dict(self._tools)
