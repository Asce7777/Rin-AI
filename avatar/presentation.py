"""Validated desktop placement, shared between the IPC and Qt threads."""
import threading
from avatar.motion import bounded

POSITIONS = {"bottom-left", "bottom-right", "top-left", "top-right", "center", "cursor"}


def placement(rect, width, height, position, cursor=None):
    """Constrain even oversized avatars to a monitor's available work area."""
    left, top, right, bottom = rect
    width, height = min(width, right - left), min(height, bottom - top)
    margin = 16
    x = left + margin if "left" in position else right - width - margin
    y = top + margin if "top" in position else bottom - height
    if position == "center":
        x, y = left + (right - left - width) / 2, top + (bottom - top - height) / 2
    elif position == "cursor" and cursor:
        x, y = cursor[0] - width / 2, cursor[1] - height / 2
    return int(max(left, min(right - width, x))), int(max(top, min(bottom - height, y)))


class Presentation:
    def __init__(self, height=440):
        self.lock = threading.Lock()
        self.state = {"visible": True, "position": "bottom-right", "height": height,
                      "monitor": 0, "roam": False, "move_speed": 180., "revision": 0, "moves": 0,
                      "receiving": False, "error": "Waiting for VTube Studio Spout output"}

    def status(self):
        with self.lock:
            return dict(self.state)

    def report(self, **values):
        with self.lock:
            self.state.update(values)

    def command(self, action, data):
        change = {}
        if action == "move":
            position = data.get("position", "bottom-right")
            if position not in POSITIONS:
                raise ValueError("Unknown desktop position")
            change.update(position=position, monitor=int(bounded(data.get("monitor", 0), 0, 15)), move_speed=bounded(data.get("speed",180),40,700), visible=True, roam=False)
        elif action in {"show", "hide"}:
            change["visible"] = action == "show"
        elif action == "resize":
            change["height"] = int(bounded(data.get("height", 440), 180, 1000))
        elif action == "roam":
            if not isinstance(data.get("enabled", True), bool):
                raise ValueError("Roaming enabled must be a boolean")
            change["roam"] = data.get("enabled", True)
        else:
            raise ValueError("Unknown desktop command")
        with self.lock:
            self.state.update(change)
            self.state["revision"] += 1
            if action == "move":        # asking for the same corner again is still a request to go there
                self.state["moves"] += 1
