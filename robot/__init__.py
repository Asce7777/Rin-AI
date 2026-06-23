"""Robot / embodiment scaffold.

Long-term, Rin is meant to drive a real drone (and eventually other
form-factors). This package holds the abstractions we want to own *today*
so the rest of the codebase can grow against a stable interface without
shipping any flight code:

- `Transport`: protocol any physical backend (MAVLink, ROS, mock) has to
  satisfy. Callers only know this interface.
- `MockTransport`: an in-memory implementation used for tests, demos, and
  the "robot simulator" development loop.
- `RobotState`: dataclass mirroring what `RuntimeState` does for the voice
  loop. Pose, velocity, battery, armed flag, and so on.
- `SafetyMonitor`: enforces envelope limits (battery floor, geo-fence,
  armed-only commands) so the LLM can't drive us into a wall.

Nothing here is wired into the tool registry yet; the plan gates prompt
exposure on a future `ROBOT_ENABLED` flag.
"""
from __future__ import annotations

from .state import RobotState
from .safety import SafetyMonitor, SafetyDecision
from .transport import Transport, MockTransport, TransportError

__all__ = [
    "RobotState",
    "SafetyMonitor",
    "SafetyDecision",
    "Transport",
    "MockTransport",
    "TransportError",
]
