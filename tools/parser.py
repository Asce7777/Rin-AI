from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from runtime.text_utils import reply_lines


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: Dict[str, Any]
    confirmed: bool
    raw: str


def parse_tool_calls(text: str) -> Tuple[List[ToolCall], str, List[str]]:
    tool_calls: List[ToolCall] = []
    cleaned_lines: List[str] = []
    errors: List[str] = []

    for line, in_code in reply_lines(text):
        s = line.strip()
        if in_code or not s.upper().startswith("ACTION:TOOL"):
            cleaned_lines.append(line)
            continue

        try:
            call = _parse_tool_line(s)
            tool_calls.append(call)
        except Exception as e:
            errors.append(f"{s} :: {e}")

    cleaned_text = "\n".join(cleaned_lines).strip()
    return tool_calls, cleaned_text, errors


def _parse_tool_line(line: str) -> ToolCall:
    if not re.match(r"^ACTION:TOOL\b", line, re.IGNORECASE):
        raise ValueError("not_tool_action")

    rest = line[len("ACTION:TOOL"):].strip()
    name = _extract_value(rest, "name")
    args_raw = _extract_tail(rest, "args")
    confirm_raw = _extract_value(rest, "confirm", required=False)

    confirmed = False
    if confirm_raw is not None:
        confirmed = confirm_raw.strip().lower() in {"true", "1", "yes"}

    args = _parse_args(args_raw)
    if not isinstance(args, dict):
        raise ValueError("args_must_be_object")

    return ToolCall(name=name, args=args, confirmed=confirmed, raw=line)


def _extract_value(src: str, key: str, required: bool = True) -> Optional[str]:
    m = re.search(rf"\b{re.escape(key)}\s*=\s*([^\s]+)", src)
    if not m:
        if required:
            raise ValueError(f"missing_{key}")
        return None
    return m.group(1).strip()


def _extract_tail(src: str, key: str) -> str:
    m = re.search(rf"\b{re.escape(key)}\s*=\s*(.+)$", src)
    if not m:
        raise ValueError(f"missing_{key}")
    return m.group(1).strip()


MAX_TOOL_ARGS_CHARS = 20_000


def _parse_args(raw: str) -> Any:
    text = raw.strip()
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    if len(text) > MAX_TOOL_ARGS_CHARS:
        raise ValueError("args_too_large")

    # Try standard JSON first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fallback: LLMs sometimes emit Python-style single-quoted dicts.
    # Use ast.literal_eval which safely handles {'key': 'value'} syntax.
    try:
        result = ast.literal_eval(text)
        if isinstance(result, dict):
            return result
    except (ValueError, SyntaxError):
        pass

    # Last resort: naively swap single quotes → double quotes and retry JSON
    try:
        return json.loads(text.replace("'", '"'))
    except json.JSONDecodeError:
        pass

    raise ValueError(f"cannot_parse_args: {text[:200]}")
