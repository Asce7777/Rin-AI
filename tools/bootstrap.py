"""Shared tool-executor construction.

Both `main.py` and `discord_bot.py` previously assembled a `ToolExecutor` by
hand from the same `config.py` knobs. This module is the one-call builder
they both use; it also wires the audit log cleanup hook so we don't forget
it on one of the entry points.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from config import (
    LOG_ARCHIVE_DIR,
    LOG_ARCHIVE_ENABLED,
    LOG_MAX_FILES,
    LOG_RETENTION_DAYS,
    TOOL_COOLDOWN_HEAVY_SECONDS,
    TOOLS_ALLOW_DELETE,
    TOOLS_AUDIT_DIR,
    TOOLS_ENABLED,
    TOOLS_RATE_LIMIT_PER_MIN,
)
from tools import ToolAuditLogger, ToolExecutor, build_default_registry, default_permissions
from tools.permissions import ToolPermissions


def build_tool_executor(*, workspace_root: Optional[Path] = None) -> Optional[ToolExecutor]:
    """Return a configured `ToolExecutor`, or None when tools are disabled.

    Callers pass `workspace_root` (defaults to the project root) so the
    permissions object scopes reads/writes to known-safe roots.
    """
    if not TOOLS_ENABLED:
        return None

    root = workspace_root or Path(__file__).resolve().parent.parent

    registry = build_default_registry()
    audit = ToolAuditLogger(log_dir=Path(TOOLS_AUDIT_DIR))

    # Prune stale audit logs now so long-running CLI sessions don't grow
    # unbounded. Imported lazily to avoid widening the module's import graph.
    try:
        from runtime import session_log  # type: ignore
        session_log._cleanup_logs(
            TOOLS_AUDIT_DIR,
            prefix="tool_calls_",
            max_age_days=LOG_RETENTION_DAYS,
            max_files=LOG_MAX_FILES,
            archive_enabled=LOG_ARCHIVE_ENABLED,
            archive_dir=LOG_ARCHIVE_DIR,
        )
    except Exception:
        # Cleanup is best-effort; never let it block tool startup.
        pass

    perms = default_permissions(root)
    if TOOLS_ALLOW_DELETE:
        perms = ToolPermissions(
            allowed_read_roots=perms.allowed_read_roots,
            allowed_write_roots=perms.allowed_write_roots,
            allow_delete=True,
            max_total_arg_bytes=perms.max_total_arg_bytes,
        )

    return ToolExecutor(
        registry=registry,
        permissions=perms,
        audit_logger=audit,
        rate_limit_per_minute=TOOLS_RATE_LIMIT_PER_MIN if TOOLS_RATE_LIMIT_PER_MIN > 0 else None,
        cooldowns={
            "generate_image": TOOL_COOLDOWN_HEAVY_SECONDS,
            "analyze_screenshot": TOOL_COOLDOWN_HEAVY_SECONDS,
            "analyze_image": TOOL_COOLDOWN_HEAVY_SECONDS,
        },
    )
