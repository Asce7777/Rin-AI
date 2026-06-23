"""Robot transport protocol + mock implementation.

`Transport` is the contract any physical backend (MAVLink, ROS, custom
UART, ...) has to satisfy. The rest of the codebase only knows this
interface; swapping backends is a one-line change.

`MockTransport` is the in-memory implementation used for tests, demos,
and the dev loop. It mutates a shared `RobotState` so higher layers can
observe the "robot" responding without any hardware.
"""
from __future__ import annotations

from typing import Protocol, Tuple

from .state import RobotState


class TransportError(Exception):
    """Raised when a transport cannot execute the requested command."""


class Transport(Protocol):
    """Minimum surface area for a robot backend.

    Methods raise `TransportError` on failure; callers are expected to
    surface the message into a tool result, not to crash.
    """

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def arm(self) -> None: ...

    def disarm(self) -> None: ...

    def takeoff(self, altitude_m: float) -> None: ...

    def land(self) -> None: ...

    def goto(self, xyz: Tuple[float, float, float], yaw_deg: float = 0.0) -> None: ...

    def stop(self) -> None: ...


class MockTransport:
    """In-memory transport that just mutates a `RobotState`.

    Useful for the tool-layer tests: every method immediately updates the
    state the safety monitor inspects, so a full arm -> takeoff -> land
    sequence can run without touching hardware.
    """

    def __init__(self, state: RobotState) -> None:
        self.state = state

    def connect(self) -> None:
        self.state.connected = True

    def disconnect(self) -> None:
        self.state.connected = False
        self.state.armed = False

    def arm(self) -> None:
        if not self.state.connected:
            raise TransportError("not_connected")
        self.state.armed = True

    def disarm(self) -> None:
        self.state.armed = False

    def takeoff(self, altitude_m: float) -> None:
        if not self.state.armed:
            raise TransportError("not_armed")
        x, y, _z = self.state.pose_xyz
        self.state.pose_xyz = (x, y, float(altitude_m))

    def land(self) -> None:
        x, y, _z = self.state.pose_xyz
        self.state.pose_xyz = (x, y, 0.0)
        self.state.armed = False

    def goto(self, xyz: Tuple[float, float, float], yaw_deg: float = 0.0) -> None:
        if not self.state.armed:
            raise TransportError("not_armed")
        self.state.pose_xyz = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        self.state.yaw_deg = float(yaw_deg)

    def stop(self) -> None:
        self.state.velocity_xyz = (0.0, 0.0, 0.0)
