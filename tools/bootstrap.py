"""Shared tool-executor construction.

Both `main.py` and `discord_bot.py` previously assembled a `ToolExecutor` by
hand from the same `config.py` knobs. This module is the one-call builder
they both use; it also wires the audit log cleanup hook so we don't forget
it on one of the entry points.
"""
from __future__ import annotations

from dataclasses import replace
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
    TOOL_PLUGINS,
)
from tools import ToolAuditLogger, ToolExecutor, build_default_registry, default_permissions


def build_tool_executor(*, workspace_root: Optional[Path] = None) -> Optional[ToolExecutor]:
    """Return a configured `ToolExecutor`, or None when tools are disabled.

    Callers pass `workspace_root` (defaults to the project root) so the
    permissions object scopes reads/writes to known-safe roots.
    """
    if not TOOLS_ENABLED:
        return None

    root = workspace_root or Path(__file__).resolve().parent.parent

    registry = build_default_registry()
    from tools.automation import register_automation_tools
    register_automation_tools(registry, root=root)
    from tools.jobs import register_job_tools
    register_job_tools(registry, root=root)
    from tools.studio import register_studio_tools
    register_studio_tools(registry, root=root)
    if TOOL_PLUGINS:
        from tools.plugins import load_tool_plugins
        for report in load_tool_plugins(registry, TOOL_PLUGINS):
            if report["loaded"]:
                print(f"[TOOLS] plugin {report['plugin']}: {', '.join(report['tools']) or 'no tools'}")
            else:
                print(f"[TOOLS] plugin {report['plugin']} unavailable: {report['error']}")
    # Her room camera (RIN_PERCEPTION_HOME): its tools come from the camera project's own folder.
    from runtime.room_camera import register_camera_tools
    camera = register_camera_tools(registry)
    if camera is not None:
        print("[TOOLS] room camera: " + (", ".join(camera["tools"]) if camera["loaded"]
                                         else "unavailable: " + camera["error"]))
    audit =ToolAuditLogger(log_dir=Path(TOOLS_AUDIT_DIR))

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
        perms = replace(perms, allow_delete=True)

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
