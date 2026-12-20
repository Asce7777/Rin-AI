from __future__ import annotations

import threading
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from tools.audit import ToolAuditLogger
from tools.permissions import ToolPermissions
from tools.registry import ToolContext, ToolRegistry

# Numbers a model wrote as text: "30", "-5", "30.0" (integer) and "0.5" (number).
_INTEGER_TEXT = re.compile(r"[+-]?\d+(?:\.0+)?")
_NUMBER_TEXT = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)")


@dataclass
class ToolResult:
    tool_name: str
    success: bool
    data: Optional[Any] = None
    error: Optional[str] = None
    summary: str = ""
    meta: Optional[Dict[str, Any]] = None


class ToolExecutor:
    def __init__(
        self,
        *,
        registry: ToolRegistry,
        permissions: ToolPermissions,
        audit_logger: Optional[ToolAuditLogger] = None,
        rate_limit_per_minute: Optional[int] = None,
        cooldowns: Optional[Dict[str, float]] = None,
    ) -> None:
        self._registry = registry
        self._permissions = permissions
        self._audit = audit_logger
        self._rate_limit_per_minute = rate_limit_per_minute
        self._call_times: List[float] = []
        self._cooldowns = cooldowns or {}
        self._last_call_by_tool: Dict[str, float] = {}
        # Rate-limit/cooldown bookkeeping can be hit from multiple threads
        # (Discord voice worker + CLI turn + background loops).
        self._limits_lock = threading.Lock()

    def requires_confirmation(self, name: str) -> bool:
        tool_def = self._registry.get(name)
        return bool(tool_def and tool_def.schema.requires_confirmation)

    def has_side_effects(self, name: str) -> bool:
        tool_def = self._registry.get(name)
        return bool(tool_def and tool_def.schema.side_effects)

    def _can_offer(self, name: str) -> bool:
        """A tool the current permissions always refuse is not offered to the model,
        so it never asks the user to confirm something it cannot do."""
        return name != "delete_file" or self._permissions.allow_delete

    def available_tool_names(self, builtins: Iterable[str]) -> tuple[str, ...]:
        """Expose approved builtins plus extensions explicitly loaded at startup."""
        names = dict.fromkeys([*builtins, *self._registry.plugin_tool_names()])
        return tuple(name for name in names if self._can_offer(name))

    def tool_specs(self, names: Iterable[str]) -> List[Dict[str, Any]]:
        """Function-calling definitions (Ollama / OpenAI format) for ``names``."""
        specs: List[Dict[str, Any]] = []
        for name in names:
            tool_def = self._registry.get(name)
            if tool_def is None or not self._can_offer(name):
                continue
            schema = tool_def.schema
            specs.append({
                "type": "function",
                "function": {
                    "name": schema.name,
                    "description": schema.description,
                    "parameters": schema.args_schema,
                },
            })
        return specs

    def execute(
        self,
        name: str,
        args: Dict[str, Any],
        *,
        user_prompt: str,
        confirmed: bool = False,
        trace_id: Optional[str] = None,
        user_id: Optional[str] = None,
        surface: str = "local",
        private: bool = False,
    ) -> ToolResult:
        tool_def = self._registry.get(name)
        if not tool_def:
            return ToolResult(tool_name=name, success=False, error="unknown_tool")

        schema = tool_def.schema
        args = self._repair_args(schema.args_schema, args)
        validation_error = self._validate_args(schema.args_schema, args)
        if validation_error:
            return ToolResult(tool_name=name, success=False, error=validation_error)

        if schema.requires_confirmation and not confirmed:
            return ToolResult(tool_name=name, success=False, error="confirmation_required")

        try:
            arg_bytes = len(json.dumps(args, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        except (ValueError, UnicodeError):
            return ToolResult(tool_name=name, success=False, error="args_not_json")
        if arg_bytes > self._permissions.max_total_arg_bytes:
            return ToolResult(tool_name=name, success=False, error="args_too_large")

        limit_error = self._reserve_call(name)
        if limit_error:
            return ToolResult(tool_name=name, success=False, error=limit_error)

        t0 = time.perf_counter()
        try:
            ctx = ToolContext(
                user_prompt=user_prompt,
                trace_id=trace_id,
                permissions=self._permissions,
                user_id=user_id,
                surface=surface,
            )
            data = tool_def.handler(args, ctx)
            result = ToolResult(
                tool_name=name,
                success=True,
                data=data,
                meta={"elapsed_s": time.perf_counter() - t0},
            )
        except Exception as e:
            result = ToolResult(
                tool_name=name,
                success=False,
                error=str(e),
                summary="",
                meta={"elapsed_s": time.perf_counter() - t0},
            )

        # The action has already happened. A broken formatter or audit sink
        # must not report it as failed and encourage a duplicate action.
        if result.success:
            try:
                result.summary = str(tool_def.summarize(result.data) if tool_def.summarize else result.data)
            except Exception as e:
                result.summary = f"{name} completed."
                result.meta["summary_error"] = str(e)

        if self._audit:
            try:
                entry = {
                    "type": "tool_call",
                    "tool": name,
                    "success": result.success,
                    "trace_id": trace_id,
                    "elapsed_s": result.meta.get("elapsed_s") if result.meta else None,
                }
                if private:
                    entry["private"] = True
                else:
                    entry.update(args=args, error=result.error, summary=result.summary, user_prompt=user_prompt)
                self._audit.log(entry)
            except Exception as e:
                result.meta["audit_error"] = str(e)
                print(f"[TOOLS] audit logging failed for {name}: {e}")

        return result

    def _reserve_call(self, name: str) -> Optional[str]:
        """Check and reserve both limits atomically, only for accepted calls."""
        cooldown = float(self._cooldowns.get(name, 0.0) or 0.0)
        with self._limits_lock:
            now = time.monotonic()
            rate_limit = self._rate_limit_per_minute
            if rate_limit and rate_limit > 0:
                self._call_times = [t for t in self._call_times if t > now - 60.0]
                if len(self._call_times) >= rate_limit:
                    return "rate_limited"
            last = self._last_call_by_tool.get(name)
            if cooldown > 0.0 and last is not None and now - last < cooldown:
                return "cooldown_active"
            if rate_limit and rate_limit > 0:
                self._call_times.append(now)
            if cooldown > 0.0:
                self._last_call_by_tool[name] = now
        return None

    def _repair_args(self, schema: Any, args: Any) -> Any:
        """Undo the harmless slips models make in top-level arguments.

        ``30.0`` or ``"30"`` for an integer, ``"0.5"`` for a number, and
        ``null`` for an optional argument mean what they obviously mean.
        Anything else is left for validation to reject. Returns a copy.
        """
        properties = schema.get("properties") if isinstance(schema, dict) else None
        if not isinstance(args, dict) or not isinstance(properties, dict):
            return args
        required = set(schema.get("required") or [])
        repaired: Dict[str, Any] = {}
        for key, value in args.items():
            prop = properties.get(key)
            expected = prop.get("type") if isinstance(prop, dict) else None
            if not expected or self._matches_type(value, expected):
                repaired[key] = value
                continue
            kinds = expected if isinstance(expected, list) else [expected]
            if value is None:
                if key in required:
                    repaired[key] = value
                continue
            text = value.strip() if isinstance(value, str) and len(value) <= 32 else None
            if "integer" in kinds and isinstance(value, float) and value.is_integer():
                value = int(value)
            elif "integer" in kinds and text and _INTEGER_TEXT.fullmatch(text):
                value = int(text.split(".")[0])
            elif "number" in kinds and text and _NUMBER_TEXT.fullmatch(text):
                value = float(text)
            repaired[key] = value
        return repaired

    def _validate_args(self, schema: Any, args: Any) -> Optional[str]:
        if not isinstance(args, dict):
            return "args_not_object"
        error = self._validate_json_value(args, "", set(), 0, [0])
        if error:
            return error
        return self._validate_value(schema, args, "")

    def _validate_json_value(self, value: Any, path: str, ancestors: set, depth: int, count: list) -> Optional[str]:
        """Reject malformed or excessive payloads before recursive schema checks."""
        count[0] += 1
        if depth > 32 or count[0] > 10_000:
            return "args_too_complex"
        if value is None or isinstance(value, (str, bool)):
            return None
        if isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                return f"invalid_number:{path}"
            if isinstance(value, int) and value.bit_length() > 4096:
                return f"invalid_number:{path}"
            return None
        if not isinstance(value, (dict, list)):
            return f"invalid_type:{path}"
        marker = id(value)
        if marker in ancestors:
            return "args_not_json"
        ancestors.add(marker)
        try:
            for key, item in (value.items() if isinstance(value, dict) else enumerate(value)):
                if isinstance(value, dict):
                    if not isinstance(key, str):
                        return "args_not_json"
                    child_path = f"{path}.{key}" if path else key
                else:
                    child_path = f"{path}[{key}]"
                error = self._validate_json_value(item, child_path, ancestors, depth + 1, count)
                if error:
                    return error
        finally:
            ancestors.remove(marker)
        return None

    @staticmethod
    def _enum_equal(left: Any, right: Any) -> bool:
        # JSON booleans are not numbers, unlike Python's True == 1.
        if isinstance(left, bool) != isinstance(right, bool):
            return False
        if isinstance(left, dict) and isinstance(right, dict):
            return left.keys() == right.keys() and all(ToolExecutor._enum_equal(left[k], right[k]) for k in left)
        if isinstance(left, list) and isinstance(right, list):
            return len(left) == len(right) and all(ToolExecutor._enum_equal(a, b) for a, b in zip(left, right))
        return left == right

    def _validate_value(self, schema: Any, value: Any, path: str) -> Optional[str]:
        if schema is False:
            return f"invalid_value:{path}"
        if not isinstance(schema, dict):
            return None
        expected = schema.get("type")
        if expected and not self._matches_type(value, expected):
            return f"invalid_type:{path}"
        if "enum" in schema and not any(self._enum_equal(value, choice) for choice in schema["enum"]):
            return f"invalid_value:{path}"
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if isinstance(value, float) and not math.isfinite(value):
                return f"invalid_number:{path}"
            if ("minimum" in schema and value < schema["minimum"]) or ("maximum" in schema and value > schema["maximum"]):
                return f"out_of_range:{path}"
        if isinstance(value, str):
            if len(value) < schema.get("minLength", 0) or len(value) > schema.get("maxLength", float("inf")):
                return f"invalid_length:{path}"
        if isinstance(value, list):
            if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", float("inf")):
                return f"invalid_length:{path}"
            for index, item in enumerate(value):
                error = self._validate_value(schema.get("items"), item, f"{path}[{index}]")
                if error:
                    return error
        if isinstance(value, dict):
            properties = schema.get("properties") or {}
            for key in schema.get("required") or []:
                if key not in value:
                    return f"missing_required:{path + '.' if path else ''}{key}"
            for key, item in value.items():
                child_path = f"{path}.{key}" if path else key
                if key not in properties and schema.get("additionalProperties") is False:
                    return f"unknown_argument:{child_path}"
                error = self._validate_value(properties.get(key, schema.get("additionalProperties")), item, child_path)
                if error:
                    return error
        return None

    def _matches_type(self, value: Any, expected: Any) -> bool:
        if isinstance(expected, list):
            return any(self._matches_type(value, item) for item in expected)
        if expected == "string":
            return isinstance(value, str)
        if expected == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if expected == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected == "boolean":
            return isinstance(value, bool)
        if expected == "object":
            return isinstance(value, dict)
        if expected == "array":
            return isinstance(value, list)
        if expected == "null":
            return value is None
        return True


def render_tool_results_block(results: Iterable[ToolResult]) -> str:
    lines: List[str] = ["TOOL RESULTS (authoritative):"]
    for res in results:
        if res.success:
            summary = res.summary.strip() if res.summary else "ok"
            lines.append(f"- {res.tool_name}: {summary}")
        else:
            lines.append(f"- {res.tool_name}: ERROR {res.error}")
    return "\n".join(lines)
