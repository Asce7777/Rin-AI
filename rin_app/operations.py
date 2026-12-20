"""Background-service health for the dashboard.

The only long-running background service besides voice is the optional Discord
worker. Job applications have their own queue and progress (``rin_app.jobs``).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path


def collect_snapshot(root) -> dict:
    """Read the Discord worker's lock and heartbeat. No models, browser or network."""
    from autonomy.runtime_status import runtime_status
    return {"captured_at": datetime.now(timezone.utc).isoformat(),
            "runtime": runtime_status(Path(root).resolve()), "warnings": []}
