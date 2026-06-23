"""Safety envelope for robot actuator calls.

The LLM-facing tool layer asks `SafetyMonitor.check(state, command)` before
dispatching anything to a `Transport`. The monitor returns a
`SafetyDecision` that either greenlights the command or explains why it
was rejected; the tool executor is expected to surface that reason back to
the user.

Everything here is intentionally pure (no I/O, no threads): we want the
decision logic unit-testable without spinning up a real transport.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .state import RobotState


@dataclass(frozen=True)
class SafetyDecision:
    allow: bool
    reason: Optional[str] = None

    @classmethod
    def ok(cls) -> "SafetyDecision":
        return cls(allow=True)

    @classmethod
    def reject(cls, reason: str) -> "SafetyDecision":
        return cls(allow=False, reason=reason)


@dataclass
class SafetyMonitor:
    """Applies a fixed envelope to candidate robot commands.

    Defaults are conservative: refuse to move on low battery, refuse to
    move while disarmed / disconnected, and refuse to move beyond a
    maximum altitude. The concrete list of rules will grow as we move
    beyond the scaffold stage; keep additions *pure functions of state*
    so tests stay easy.
    """

    min_battery_pct: float = 20.0
    max_altitude_m: float = 30.0

    def check(self, state: RobotState, command: str, **kwargs) -> SafetyDecision:
        if not state.connected:
            return SafetyDecision.reject("robot_not_connected")
        if command == "arm":
            if state.battery_pct < self.min_battery_pct:
                return SafetyDecision.reject(
                    f"battery_below_floor ({state.battery_pct:.0f}% < {self.min_battery_pct:.0f}%)"
                )
            return SafetyDecision.ok()
        if command == "disarm":
            return SafetyDecision.ok()
        if command in {"takeoff", "goto", "move"}:
            if not state.armed:
                return SafetyDecision.reject("robot_not_armed")
            if state.battery_pct < self.min_battery_pct:
                return SafetyDecision.reject(
                    f"battery_below_floor ({state.battery_pct:.0f}% < {self.min_battery_pct:.0f}%)"
                )
            target_z = kwargs.get("z")
            if command == "takeoff":
                target_z = kwargs.get("altitude_m", target_z)
            if target_z is not None and float(target_z) > self.max_altitude_m:
                return SafetyDecision.reject(
                    f"altitude_above_ceiling ({float(target_z):.1f}m > {self.max_altitude_m:.1f}m)"
                )
            return SafetyDecision.ok()
        if command in {"land", "stop", "return_to_home"}:
            return SafetyDecision.ok()
        return SafetyDecision.reject(f"unknown_command: {command}")
