"""Rin's room camera: the depth camera project in its own folder next to this one.

One setting says where that project is:

    RIN_PERCEPTION_HOME=C:\\Users\\you\\Documents\\Oak Project

Everything else follows from the folder: the camera program's address (this computer, and the port
in its ``config/camera.toml``), its access token (``config/server_token.txt``) and its plugin for Rin
(``integrations/rin/rin_perception_tools.py``), which is loaded from where it lies, so there is one
copy of it. ``RIN_PERCEPTION_URL`` and ``RIN_PERCEPTION_TOKEN`` still win when they are set, which is
how a camera on another machine is named.

What Rin gets from it:

  * tools: ``check_room``, ``look_through_camera``, ``remember_face``, ``forget_face``
    (and ``move_camera`` once ``RIN_PERCEPTION_MOUNT=1`` says the camera sits on a motor mount)
  * a ROOM CAMERA line in her prompt: who and what is in view, and how near the nearest surface is
  * in a voice session, what is worth saying aloud about the room: "Welcome back.", somebody the
    camera does not know coming in, a fault of the camera

The camera program itself is started and stopped by the app (``rin_app/camera.py``), not from here.
Without the setting none of this exists: no tools, no line, no thread.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import threading
from typing import Any, Mapping, Optional

PLUGIN_FILE = Path("integrations") / "rin" / "rin_perception_tools.py"
PLUGIN_MODULE = "rin_perception_tools"
DEFAULT_PORT = 8790
REFRESH_SECONDS = 8.0           # how often the line about the room is read again
_LOCAL_HOSTS = {"", "0.0.0.0", "::", "localhost", "127.0.0.1"}

_lock = threading.Lock()
_clients: dict = {}             # (address, token, timeout, certificate) -> the one client this process uses for it


def _values(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if env is None else env


def home(env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """The camera project's folder, or None when no camera is set up (or the folder is not one)."""
    text = (_values(env).get("RIN_PERCEPTION_HOME") or "").strip().strip('"')
    if not text:
        return None
    folder = Path(text).expanduser()
    return folder if (folder / PLUGIN_FILE).is_file() else None


def _server_settings(folder: Path) -> dict:
    """The [server] table of the camera's own settings file; empty when there is none to read."""
    try:
        import tomllib
        with open(folder / "config" / "camera.toml", "rb") as file:
            table = tomllib.load(file).get("server")
        return table if isinstance(table, dict) else {}
    except (OSError, ValueError):
        return {}


def node_address(folder: Path, env: Optional[Mapping[str, str]] = None) -> str:
    """Where the camera program answers."""
    named = (_values(env).get("RIN_PERCEPTION_URL") or "").strip()
    if named:
        return named
    server = _server_settings(folder)
    host = str(server.get("host") or "").strip()
    port = server.get("port")
    if type(port) is not int or not 1 <= port <= 65535:
        port = DEFAULT_PORT
    if host in _LOCAL_HOSTS:
        host = "127.0.0.1"          # it listens on this computer, whatever else it listens on
    return f"http://{'[' + host + ']' if ':' in host else host}:{port}"


def node_token(folder: Path, env: Optional[Mapping[str, str]] = None) -> str:
    """The camera program's access token; "" when it has not been started once yet."""
    named = (_values(env).get("RIN_PERCEPTION_TOKEN") or "").strip()
    if named:
        return named
    server = _server_settings(folder)
    if str(server.get("token") or "").strip():
        return str(server["token"]).strip()
    path = Path(str(server.get("token_file") or "config/server_token.txt"))
    try:
        return (path if path.is_absolute() else folder / path).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def plugin(folder: Path):
    """The camera project's plugin module for Rin, loaded from its own folder."""
    path = (folder / PLUGIN_FILE).resolve()
    with _lock:
        module = sys.modules.get(PLUGIN_MODULE)
        if module is not None and Path(getattr(module, "__file__", "") or ".").resolve() == path:
            return module
        spec = importlib.util.spec_from_file_location(PLUGIN_MODULE, path)
        if spec is None or spec.loader is None:
            raise ImportError("the camera plugin could not be read")
        module = importlib.util.module_from_spec(spec)
        sys.modules[PLUGIN_MODULE] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(PLUGIN_MODULE, None)
            raise
        return module


def client(folder: Path, env: Optional[Mapping[str, str]] = None):
    """This process's client for the camera program. The tools, the line about the room and the
    notices share it, so a camera that is off is found out once, not once by each.

    Raises ValueError with a short code ("camera_token_missing", ...) when the settings do not make one.
    """
    values = _values(env)
    module = plugin(folder)
    try:
        timeout = float((values.get("RIN_PERCEPTION_TIMEOUT_S") or "").strip() or module.JSON_TIMEOUT_S)
    except ValueError:
        raise ValueError("camera_timeout_invalid") from None
    certificate = (values.get("RIN_PERCEPTION_CA_FILE") or "").strip()
    key = (node_address(folder, env), node_token(folder, env), timeout, certificate)
    with _lock:
        found = _clients.get(key)
        if found is None or not isinstance(found, module.PerceptionClient):
            found = _clients[key] = module.PerceptionClient(key[0], key[1], timeout=timeout, ca_file=certificate)
        return found


def _reason(error: BaseException) -> str:
    """Why the camera could not be set up, in a line for the console. Codes and type names only."""
    text = str(error)
    plain = text if text.startswith("camera_") and text.replace("_", "").isalnum() else ""
    if plain == "camera_token_missing":
        return "the camera has no access token yet; it writes one the first time it is started"
    return plain or type(error).__name__


def register_camera_tools(registry, env: Optional[Mapping[str, str]] = None) -> Optional[dict]:
    """Add the camera's tools to ``registry``. None when no camera is set up; otherwise a report
    ``{"loaded": True, "tools": [...]}`` or ``{"loaded": False, "error": "..."}``. Like any plugin,
    the tools arrive all together or not at all, and a failure leaves the other tools as they were.
    """
    folder = home(env)
    if folder is None:
        return None
    try:
        from tools.registry import ToolRegistry
        module = plugin(folder)
        staged = ToolRegistry()
        module.register_tools(staged, client=client(folder, env))
        definitions = staged.list()
        registry.register_many(definitions.values(), plugin=True)
        return {"loaded": True, "tools": list(definitions)}
    except Exception as error:
        return {"loaded": False, "error": _reason(error)}


def owner_name(env: Optional[Mapping[str, str]] = None) -> str:
    """The name the owner's face is enrolled under, as far as Rin can tell: who she welcomes back."""
    named = (_values(env).get("RIN_PERCEPTION_OWNER") or "").strip()
    if named:
        return named
    try:
        import config
        return str(config.OWNER_CANONICAL_ID or config.DEFAULT_USER_ID or "")
    except Exception:
        return ""


class RoomAwareness:
    """Keeps a line about the room fresh, and collects what is worth saying aloud about it."""

    def __init__(self, module: Any, camera: Any, *, owner: str = "", speak: bool = True,
                 refresh_seconds: float = REFRESH_SECONDS) -> None:
        self._module, self._camera, self._owner, self._speak = module, camera, owner, bool(speak)
        self._refresh_seconds = float(refresh_seconds)
        self.context = module.PerceptionContext(camera)
        self.notices = None

    def start(self, stop_event: threading.Event) -> "RoomAwareness":
        if self._speak:
            self.notices = self._module.CompanionNotices(self._camera, stop_event=stop_event, owner=self._owner)
            self.notices.start()
        threading.Thread(target=self._keep_fresh, args=(stop_event,), daemon=True, name="room-camera-context").start()
        return self

    def _keep_fresh(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            self.refresh()
            stop_event.wait(self._refresh_seconds)

    def refresh(self) -> None:
        try:
            self.context.refresh()
        except Exception as error:          # a reply nobody expected must not end the thread
            print(f"[ROOM CAMERA] could not read the room: {type(error).__name__}")

    def line(self) -> Optional[str]:
        """What the camera measures right now, for the prompt; None when it is off, private or out of date."""
        try:
            return self.context.to_context_string() or None
        except Exception:
            return None

    def notices_with(self, sentinel: Any) -> Any:
        """One source of notices for the agenda loop: the sentinel's first, then the room's."""
        if self.notices is None:
            return sentinel
        return self._module.Notices(sentinel, self.notices)


def start_room_awareness(stop_event: threading.Event, *, speak: bool = True,
                         env: Optional[Mapping[str, str]] = None) -> Optional[RoomAwareness]:
    """Begin watching the room for this session. None when no camera is set up or it cannot be used.

    ``speak=False`` is for a typed conversation: the line about the room, without notices.
    """
    folder = home(env)
    if folder is None:
        return None
    try:
        awareness = RoomAwareness(plugin(folder), client(folder, env), owner=owner_name(env), speak=speak)
        awareness.start(stop_event)
    except Exception as error:
        print(f"[ROOM CAMERA] not in use: {_reason(error)}")
        return None
    print(f"[ROOM CAMERA] in use: its measurements are read from {node_address(folder, env)}")
    return awareness
