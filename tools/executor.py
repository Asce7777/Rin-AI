from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional

from tools.audit import ToolAuditLogger
from tools.permissions import ToolPermissions, total_arg_bytes
from tools.registry import ToolContext, ToolDefinition, ToolRegistry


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

    def tool_specs(self, names: Iterable[str]) -> List[Dict[str, Any]]:
        """Function-calling definitions (Ollama / OpenAI format) for ``names``."""
        specs: List[Dict[str, Any]] = []
        for name in names:
            tool_def = self._registry.get(name)
            if tool_def is None:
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
    ) -> ToolResult:
        tool_def = self._registry.get(name)
        if not tool_def:
            return ToolResult(tool_name=name, success=False, error="unknown_tool")

        schema = tool_def.schema
        validation_error = self._validate_args(schema.args_schema, args)
        if validation_error:
            return ToolResult(tool_name=name, success=False, error=validation_error)

        if schema.requires_confirmation and not confirmed:
            return ToolResult(tool_name=name, success=False, error="confirmation_required")

        arg_bytes = total_arg_bytes(args)
        if arg_bytes > self._permissions.max_total_arg_bytes:
            return ToolResult(tool_name=name, success=False, error="args_too_large")

        if self._rate_limited():
            return ToolResult(tool_name=name, success=False, error="rate_limited")
        if self._cooldown_active(name):
            return ToolResult(tool_name=name, success=False, error="cooldown_active")

        t0 = time.perf_counter()
        try:
            ctx = ToolContext(
                user_prompt=user_prompt,
                trace_id=trace_id,
                permissions=self._permissions,
                user_id=user_id,
            )
            data = tool_def.handler(args, ctx)
            summary = tool_def.summarize(data) if tool_def.summarize else str(data)
            result = ToolResult(
                tool_name=name,
                success=True,
                data=data,
                summary=summary,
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

        if self._audit:
            self._audit.log(
                {
                    "type": "tool_call",
                    "tool": name,
                    "args": args,
                    "success": result.success,
                    "error": result.error,
                    "summary": result.summary,
                    "trace_id": trace_id,
                    "user_prompt": user_prompt,
                    "elapsed_s": result.meta.get("elapsed_s") if result.meta else None,
                }
            )

        return result

    def _rate_limited(self) -> bool:
        if not self._rate_limit_per_minute or self._rate_limit_per_minute <= 0:
            return False
        now = time.time()
        window_start = now - 60.0
        with self._limits_lock:
            self._call_times = [t for t in self._call_times if t >= window_start]
            if len(self._call_times) >= self._rate_limit_per_minute:
                return True
            self._call_times.append(now)
        return False

    def _cooldown_active(self, name: str) -> bool:
        cooldown = float(self._cooldowns.get(name, 0.0) or 0.0)
        if cooldown <= 0.0:
            return False
        now = time.time()
        with self._limits_lock:
            last = self._last_call_by_tool.get(name)
            if last is not None and (now - last) < cooldown:
                return True
            self._last_call_by_tool[name] = now
        return False

    def _validate_args(self, schema: Any, args: Any) -> Optional[str]:
        if not isinstance(args, dict):
            return "args_not_object"
        if not isinstance(schema, dict):
            return None
        if schema.get("type") != "object":
            return None
        properties = schema.get("properties") or {}
        required = schema.get("required") or []
        for key in required:
            if key not in args:
                return f"missing_required:{key}"
        for key, value in args.items():
            prop = properties.get(key)
            if not prop:
                continue
            expected = prop.get("type")
            if expected and not self._matches_type(value, expected):
                return f"invalid_type:{key}"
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
