from __future__ import annotations

import argparse
import json
import difflib
from pathlib import Path

from tools.builtins import build_default_registry
from tools.executor import ToolExecutor
from tools.parser import parse_tool_calls
from tools.permissions import ToolPermissions


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay tool calls from JSONL or ACTION lines.")
    ap.add_argument("input", help="Path to JSONL or text file with tool calls")
    ap.add_argument("--workspace", default=".", help="Root directory for allowlists")
    ap.add_argument("--rate-limit", type=int, default=0, help="Max tool calls per minute (0=off)")
    ap.add_argument("--dry-run", action="store_true", help="Validate only; do not execute")
    ap.add_argument("--diff", action="store_true", help="Print diffs for write/delete operations")
    ap.add_argument("--diff-out", default="", help="Optional path to write diffs")
    ap.add_argument("--summary-out", default="", help="Optional JSON summary path")
    args = ap.parse_args()

    root = Path(args.workspace).resolve()
    registry = build_default_registry()
    perms = ToolPermissions(
        allowed_read_roots={root},
        allowed_write_roots={root},
        allow_delete=False,
        max_total_arg_bytes=20000,
    )
    executor = ToolExecutor(
        registry=registry,
        permissions=perms,
        rate_limit_per_minute=args.rate_limit if args.rate_limit > 0 else None,
    )

    path = Path(args.input)
    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    lines = raw_text.splitlines()

    executed = 0
    summary = {
        "total_lines": 0,
        "executed": 0,
        "schema_errors": 0,
        "parse_errors": 0,
        "skipped": 0,
        "success": 0,
        "fail": 0,
        "dry_run": bool(args.dry_run),
        "diff_enabled": bool(args.diff),
    }
    diff_f = None
    if args.diff_out:
        diff_path = Path(args.diff_out)
        diff_path.parent.mkdir(parents=True, exist_ok=True)
        diff_f = diff_path.open("w", encoding="utf-8")
    for line in lines:
        summary["total_lines"] += 1
        s = line.strip()
        if not s:
            summary["skipped"] += 1
            continue
        if s.startswith("ACTION:TOOL"):
            calls, _, errors = parse_tool_calls(s)
            if errors:
                print(f"[PARSE ERROR] {errors}")
                summary["parse_errors"] += 1
                continue
            for call in calls:
                ok, msg = _validate_jsonl_call({"tool": call.name, "confirm": call.confirmed, "args": call.args})
                if not ok:
                    print(f"[SCHEMA ERROR] {msg}")
                    summary["schema_errors"] += 1
                    continue
                if args.dry_run:
                    print(f"[DRY RUN] {call.name} args={call.args}")
                else:
                    before = _read_if_needed(root, call.name, call.args)
                    res = executor.execute(
                        call.name,
                        call.args,
                        user_prompt="replay",
                        confirmed=call.confirmed,
                    )
                    after = _read_if_needed(root, call.name, call.args)
                    print(f"[EXEC] {call.name} success={res.success} error={res.error}")
                    if args.diff:
                        _print_diff(call.name, call.args, before, after, diff_f)
                    if res.success:
                        summary["success"] += 1
                    else:
                        summary["fail"] += 1
                executed += 1
                summary["executed"] += 1
            continue
        # JSONL format: {"tool":"...", "confirm":true, "args":{...}}
        try:
            obj = json.loads(s)
        except Exception:
            print(f"[SKIP] {s[:80]}")
            continue
        ok, msg = _validate_jsonl_call(obj)
        if not ok:
            print(f"[SCHEMA ERROR] {msg}")
            summary["schema_errors"] += 1
            continue
        tool = obj.get("tool")
        args_obj = obj.get("args") or {}
        confirm = bool(obj.get("confirm", False))
        if args.dry_run:
            print(f"[DRY RUN] {tool} args={args_obj}")
        else:
            before = _read_if_needed(root, tool, args_obj)
            res = executor.execute(tool, args_obj, user_prompt="replay", confirmed=confirm)
            after = _read_if_needed(root, tool, args_obj)
            print(f"[EXEC] {tool} success={res.success} error={res.error}")
            if args.diff:
                _print_diff(tool, args_obj, before, after, diff_f)
            if res.success:
                summary["success"] += 1
            else:
                summary["fail"] += 1
        executed += 1
        summary["executed"] += 1

    print(f"Replayed {executed} tool calls.")
    if diff_f:
        diff_f.close()
    if args.summary_out:
        summary_path = Path(args.summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _validate_jsonl_call(obj: object) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "not_object"
    schema_version = obj.get("schema_version")
    if schema_version is not None and not isinstance(schema_version, (int, str)):
        return False, "invalid_schema_version"
    tool = obj.get("tool")
    args = obj.get("args")
    if not isinstance(tool, str) or not tool:
        return False, "missing_tool"
    if not isinstance(args, dict):
        return False, "missing_args"
    confirm = obj.get("confirm", False)
    if not isinstance(confirm, bool):
        return False, "confirm_not_bool"
    return True, ""


def _read_if_needed(root: Path, tool: str, args: dict) -> tuple[str, str] | None:
    if tool not in {"write_file", "write_file_chunk", "delete_file"}:
        return None
    path = args.get("path")
    if not isinstance(path, str):
        return None
    p = Path(path)
    if not p.is_absolute():
        p = root / p
    if not p.exists():
        return (str(p), "")
    try:
        return (str(p), p.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return (str(p), "")


def _print_diff(
    tool: str,
    args: dict,
    before: tuple[str, str] | None,
    after: tuple[str, str] | None,
    diff_f,
) -> None:
    if before is None and after is None:
        return
    path = args.get("path")
    label = f"[DIFF] {tool} {path}"
    if tool == "delete_file":
        if before and before[1]:
            msg = f"{label}: deleted {before[0]}"
            print(msg)
            if diff_f:
                diff_f.write(msg + "\n")
        return
    if before is None or after is None:
        return
    a = before[1].splitlines(keepends=True)
    b = after[1].splitlines(keepends=True)
    diff = difflib.unified_diff(a, b, fromfile="before", tofile="after")
    diff_text = "".join(diff)
    if diff_text:
        print(label)
        print(diff_text)
        if diff_f:
            diff_f.write(label + "\n")
            diff_f.write(diff_text + "\n")


if __name__ == "__main__":
    main()
