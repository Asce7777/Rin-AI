from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Callable, Dict, Optional

from tools.permissions import ToolPermissions


_SCHEMA_TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}
_SCHEMA_KEYS = {
    "type", "properties", "required", "additionalProperties", "items", "enum",
    "minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems",
    "title", "description", "default", "examples", "$comment",
}


def _validate_schema(schema: Any, depth: int = 0) -> None:
    """Validate the executor's supported JSON Schema subset at registration.

    Reject unsupported constraints rather than advertising checks the executor
    would silently ignore. Boolean child schemas allow or forbid a value.
    """
    if depth > 32:
        raise ValueError("Tool argument schema is too deeply nested.")
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise ValueError("Argument schemas must be objects or booleans.")
    if any(key not in _SCHEMA_KEYS for key in schema):
        raise ValueError("Unsupported argument schema keyword.")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not types or any(not isinstance(item, str) or item not in _SCHEMA_TYPES for item in types):
            raise ValueError("Invalid argument schema type.")
    for key in ("title", "description", "$comment"):
        if key in schema and not isinstance(schema[key], str):
            raise ValueError(f"Schema {key} must be a string.")
    if "examples" in schema and not isinstance(schema["examples"], list):
        raise ValueError("Schema examples must be an array.")
    if "enum" in schema and (not isinstance(schema["enum"], list) or not schema["enum"]):
        raise ValueError("Schema enum must be a nonempty array.")
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or any(not isinstance(key, str) for key in required):
            raise ValueError("Schema required must be an array of property names.")
        if len(set(required)) != len(required):
            raise ValueError("Schema required must not repeat property names.")
    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, dict) or any(not isinstance(key, str) for key in properties):
            raise ValueError("Schema properties must map property names to schemas.")
        for child in properties.values():
            _validate_schema(child, depth + 1)
    for key in ("items", "additionalProperties"):
        if key in schema:
            _validate_schema(schema[key], depth + 1)
    for low, high, integer in (("minimum", "maximum", False), ("minLength", "maxLength", True),
                               ("minItems", "maxItems", True)):
        for key in (low, high):
            if key not in schema:
                continue
            value = schema[key]
            if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
                raise ValueError(f"Invalid schema bound: {key}")
            if integer and value < 0:
                raise ValueError(f"Schema bound must be nonnegative: {key}")
        if low in schema and high in schema and schema[low] > schema[high]:
            raise ValueError(f"Schema {low} exceeds {high}.")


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
    surface: str = "local"


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, ToolDefinition] = {}
        self._plugin_names: set[str] = set()

    def register(self, tool_def: ToolDefinition) -> None:
        self.register_many([tool_def])

    def register_many(self, definitions, *, plugin: bool = False) -> None:
        """Validate a registration batch before changing the registry."""
        additions = {}
        for tool_def in definitions:
            if not isinstance(tool_def, ToolDefinition):
                raise ValueError("Expected a ToolDefinition.")
            schema = tool_def.schema
            if not isinstance(schema, ToolSchema):
                raise ValueError("Expected a ToolSchema.")
            name = schema.name
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,63}", name):
                raise ValueError("Tool names must be 1-64 letters, digits, underscores, or hyphens.")
            if name in self._tools or name in additions or (plugin and name == "ask_expert"):
                raise ValueError(f"Tool already registered or reserved: {name}")
            if not callable(tool_def.handler) or (tool_def.summarize is not None and not callable(tool_def.summarize)):
                raise ValueError(f"Tool handlers and summaries must be callable: {name}")
            if not isinstance(schema.description, str) or not isinstance(schema.requires_confirmation, bool) or not isinstance(schema.side_effects, bool):
                raise ValueError(f"Tool descriptions and safety flags have invalid types: {name}")
            if not isinstance(schema.args_schema, dict) or schema.args_schema.get("type") != "object":
                raise ValueError(f"Tool arguments require an object schema: {name}")
            json.dumps(schema.args_schema, allow_nan=False)
            _validate_schema(schema.args_schema)
            additions[name] = tool_def
        self._tools.update(additions)
        if plugin:
            self._plugin_names.update(additions)

    def plugin_tool_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._plugin_names))

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list(self) -> Dict[str, ToolDefinition]:
        return dict(self._tools)
