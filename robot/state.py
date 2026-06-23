"""Robot runtime state.

Mirrors the role `contracts.RuntimeState` plays for the voice loop: a single
dataclass the rest of the system passes around. All physical-world values
live here; everything else builds on top.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class RobotState:
    """Mutable runtime snapshot of the embodied agent.

    Coordinates are in the caller's frame of reference; pose is stored as
    (x, y, z) meters and yaw in degrees. `armed` is the single source of
    truth for "is the motor spinning / can the agent move right now".
    """

    armed: bool = False
    connected: bool = False

    pose_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0

    battery_pct: float = 100.0
    # 0 = no signal, 5 = excellent. Mirrors typical RC telemetry.
    link_quality: int = 5

    last_error: Optional[str] = None
    last_command_id: Optional[str] = field(default=None, repr=False)
