# tools/system_control.py
"""PC-control tools: system volume, media keys, and launching apps.

Volume steps and media transport use virtual key events via ``ctypes`` (the
same thing the keyboard's media keys send); reading or setting an exact volume
and muting go through Windows Core Audio. App launching never runs a command line: it
opens a well-known program from a fixed list, or a shortcut that already
exists in the Start Menu, so the model can't be talked into executing
arbitrary commands.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolSchema

_KEYEVENTF_KEYUP = 0x0002

_VK = {
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "volume_mute": 0xAD,
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
}

# name -> ("exe", executable-on-PATH) | ("uri", shell URI) | ("shell", windows shell name)
_APP_ALLOWLIST: Dict[str, tuple] = {
    "notepad": ("exe", "notepad"),
    "calculator": ("exe", "calc"),
    "paint": ("exe", "mspaint"),
    "explorer": ("exe", "explorer"),
    "file explorer": ("exe", "explorer"),
    "task manager": ("exe", "taskmgr"),
    "terminal": ("exe", "wt"),
    "cmd": ("exe", "cmd"),
    "vscode": ("exe", "code"),
    "chrome": ("exe", "chrome"),
    "firefox": ("exe", "firefox"),
    "edge": ("exe", "msedge"),
    "spotify": ("uri", "spotify:"),
    "steam": ("uri", "steam://open/main"),
    "discord": ("uri", "discord:"),
    "settings": ("uri", "ms-settings:"),
}

# Start Menu entries that are not programs someone asks to "open".
_SHORTCUT_NOISE = re.compile(
    r"\b(?:uninstall|uninstaller|remove|readme|read me|release notes|license|documentation|manual|"
    r"help|website|web site|homepage|support|changelog|repair|updater|crash reporter)\b",
    re.IGNORECASE,
)
_SHORTCUT_CACHE_SECONDS = 300.0
_shortcut_cache: Tuple[float, Dict[str, Path]] = (0.0, {})


def _press_key(vk: int, times: int = 1) -> None:
    if sys.platform != "win32":
        raise RuntimeError("system control keys are Windows-only")
    user32 = ctypes.windll.user32
    for _ in range(max(1, times)):
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)


# ---------------------------------------------------------------------------
# Exact volume (Windows Core Audio)
# ---------------------------------------------------------------------------

def _endpoint_volume():
    """The default speaker's IAudioEndpointVolume, plus a release callback."""
    if sys.platform != "win32":
        raise RuntimeError("system volume is Windows-only")
    import comtypes
    from comtypes import CLSCTX_ALL, COMMETHOD, GUID, HRESULT, IUnknown
    from ctypes import POINTER, c_float, c_int, c_uint, c_void_p
    from ctypes.wintypes import BOOL, DWORD, LPCWSTR

    class IAudioEndpointVolume(IUnknown):
        _iid_ = GUID("{5CDF2C82-841E-4546-9722-0CF74078229A}")
        _methods_ = [
            COMMETHOD([], HRESULT, "RegisterControlChangeNotify", (["in"], c_void_p, "notify")),
            COMMETHOD([], HRESULT, "UnregisterControlChangeNotify", (["in"], c_void_p, "notify")),
            COMMETHOD([], HRESULT, "GetChannelCount", (["out"], POINTER(c_uint), "count")),
            COMMETHOD([], HRESULT, "SetMasterVolumeLevel", (["in"], c_float, "level"), (["in"], c_void_p, "context")),
            COMMETHOD([], HRESULT, "SetMasterVolumeLevelScalar", (["in"], c_float, "level"), (["in"], c_void_p, "context")),
            COMMETHOD([], HRESULT, "GetMasterVolumeLevel", (["out"], POINTER(c_float), "level")),
            COMMETHOD([], HRESULT, "GetMasterVolumeLevelScalar", (["out"], POINTER(c_float), "level")),
            COMMETHOD([], HRESULT, "SetChannelVolumeLevel", (["in"], c_uint, "channel"), (["in"], c_float, "level"), (["in"], c_void_p, "context")),
            COMMETHOD([], HRESULT, "SetChannelVolumeLevelScalar", (["in"], c_uint, "channel"), (["in"], c_float, "level"), (["in"], c_void_p, "context")),
            COMMETHOD([], HRESULT, "GetChannelVolumeLevel", (["in"], c_uint, "channel"), (["out"], POINTER(c_float), "level")),
            COMMETHOD([], HRESULT, "GetChannelVolumeLevelScalar", (["in"], c_uint, "channel"), (["out"], POINTER(c_float), "level")),
            COMMETHOD([], HRESULT, "SetMute", (["in"], BOOL, "mute"), (["in"], c_void_p, "context")),
            COMMETHOD([], HRESULT, "GetMute", (["out"], POINTER(BOOL), "mute")),
        ]

    class IMMDevice(IUnknown):
        _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Activate", (["in"], POINTER(GUID), "iid"), (["in"], DWORD, "context"),
                      (["in"], c_void_p, "params"), (["out"], POINTER(POINTER(IUnknown)), "interface")),
        ]

    class IMMDeviceEnumerator(IUnknown):
        _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
        _methods_ = [
            COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], c_int, "flow"), (["in"], DWORD, "mask"),
                      (["out"], POINTER(c_void_p), "devices")),
            COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint", (["in"], c_int, "flow"), (["in"], c_int, "role"),
                      (["out"], POINTER(POINTER(IMMDevice)), "device")),
            COMMETHOD([], HRESULT, "GetDevice", (["in"], LPCWSTR, "id"), (["out"], POINTER(POINTER(IMMDevice)), "device")),
        ]

    initialized = False
    try:
        comtypes.CoInitialize()
        initialized = True
    except OSError:
        pass  # This thread already uses COM in another mode; the calls below still work.
    enumerator = comtypes.CoCreateInstance(
        GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"), IMMDeviceEnumerator, CLSCTX_ALL)
    device = enumerator.GetDefaultAudioEndpoint(0, 1)  # eRender, eMultimedia
    endpoint = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None).QueryInterface(IAudioEndpointVolume)

    def release() -> None:
        if initialized:
            comtypes.CoUninitialize()

    return endpoint, release


def get_volume() -> Dict[str, Any]:
    endpoint, release = _endpoint_volume()
    try:
        return {"level": round(endpoint.GetMasterVolumeLevelScalar() * 100), "muted": bool(endpoint.GetMute())}
    finally:
        del endpoint
        release()


def set_volume(level: int) -> Dict[str, Any]:
    level = max(0, min(100, int(level)))
    endpoint, release = _endpoint_volume()
    try:
        endpoint.SetMasterVolumeLevelScalar(level / 100.0, None)
        if level > 0 and endpoint.GetMute():
            endpoint.SetMute(False, None)
        return {"level": round(endpoint.GetMasterVolumeLevelScalar() * 100), "muted": bool(endpoint.GetMute())}
    finally:
        del endpoint
        release()


def set_mute(muted: bool) -> Dict[str, Any]:
    endpoint, release = _endpoint_volume()
    try:
        endpoint.SetMute(bool(muted), None)
        return {"level": round(endpoint.GetMasterVolumeLevelScalar() * 100), "muted": bool(endpoint.GetMute())}
    finally:
        del endpoint
        release()


def _system_volume(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    action = str(args.get("action", "")).lower().strip()
    if action == "get":
        return {"action": "get", **get_volume()}
    if action == "set":
        if args.get("level") is None:
            raise ValueError("set needs a level from 0 to 100")
        return {"action": "set", **set_volume(int(args["level"]))}
    if action in {"mute", "unmute"}:
        try:
            return {"action": action, **set_mute(action == "mute")}
        except Exception:
            # Core Audio is unavailable: the mute key still works, but it only
            # flips the current state, so the result must not claim either one.
            _press_key(_VK["volume_mute"])
            return {"action": action, "toggled": True}
    steps = int(args.get("steps", 5))
    steps = max(1, min(25, steps))
    if action == "up":
        _press_key(_VK["volume_up"], steps)
    elif action == "down":
        _press_key(_VK["volume_down"], steps)
    else:
        raise ValueError("action must be one of: up, down, mute, unmute, set, get")
    return {"action": action, "steps": steps}


def _summarize_volume(data: Dict[str, Any]) -> str:
    if data.get("action") in {"mute", "unmute"}:
        if data.get("toggled"):
            return "Toggled mute; I couldn't check whether the sound is now on or off."
        return "The sound is muted." if data.get("muted") else f"The sound is on, at {data['level']} percent."
    if data.get("action") in {"get", "set"}:
        state = f"Volume is {'now ' if data['action'] == 'set' else ''}{data['level']} percent"
        return state + (", muted." if data.get("muted") else ".")
    # Each key press nudges Windows volume by 2%.
    return f"volume {data['action']} by ~{data['steps'] * 2}%"


def _media_control(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    action = str(args.get("action", "")).lower().strip()
    key = {"play_pause": "play_pause", "play": "play_pause", "pause": "play_pause",
           "next": "next", "skip": "next", "previous": "previous", "back": "previous",
           "stop": "stop"}.get(action)
    if not key:
        raise ValueError("action must be one of: play_pause, next, previous, stop")
    _press_key(_VK[key])
    return {"action": key}


# ---------------------------------------------------------------------------
# Launching apps
# ---------------------------------------------------------------------------

def _normalize(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9+#]+", " ", name.lower()).split())


def _start_menu_roots() -> List[Path]:
    roots = []
    for variable in ("APPDATA", "PROGRAMDATA"):
        base = os.environ.get(variable)
        if base:
            roots.append(Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    return roots


def installed_apps(*, roots: Optional[List[Path]] = None, refresh: bool = False) -> Dict[str, Path]:
    """Start Menu shortcuts by spoken name. These are what Windows itself offers to open."""
    global _shortcut_cache
    stamp, cached = _shortcut_cache
    if roots is None and not refresh and cached and time.monotonic() - stamp < _SHORTCUT_CACHE_SECONDS:
        return cached
    found: Dict[str, Path] = {}
    for root in (roots if roots is not None else _start_menu_roots()):
        if not root.is_dir():
            continue
        for pattern in ("*.lnk", "*.url"):
            try:
                shortcuts = sorted(root.rglob(pattern))
            except OSError:
                continue
            for shortcut in shortcuts:
                if _SHORTCUT_NOISE.search(shortcut.stem):
                    continue
                key = _normalize(shortcut.stem)
                if key:
                    found.setdefault(key, shortcut)
    if roots is None:
        _shortcut_cache = (time.monotonic(), found)
    return found


class AppNotInStartMenu(ValueError):
    """No Start Menu shortcut carries the spoken name (as opposed to several that do)."""


def match_installed_app(name: str, apps: Dict[str, Path]) -> Tuple[str, Path]:
    """Resolve a spoken app name to one shortcut; refuse to guess between several."""
    wanted = _normalize(name)
    if not wanted:
        raise ValueError("app name is required")
    if wanted in apps:
        return wanted, apps[wanted]
    words = wanted.split()
    candidates = [key for key in apps if all(word in key.split() for word in words)]
    if not candidates:
        candidates = [key for key in apps if wanted in key]
    if not candidates:
        raise AppNotInStartMenu(f"'{name}' isn't in the Start Menu, so I can't open it by name")
    # "blender" should open "blender 4.2" rather than fail: the closest name wins
    # (names that start with what was said, then the fewest extra words).
    def closeness(key: str) -> Tuple[int, int]:
        return (0 if key.startswith(wanted) else 1, len(key.split()) - len(words))

    candidates.sort(key=lambda key: (*closeness(key), len(key), key))
    best = candidates[0]
    tied = [key for key in candidates[1:] if closeness(key) == closeness(best)]
    if tied:
        options = ", ".join([best, *tied][:4])
        raise ValueError(f"more than one app matches '{name}': {options}")
    return best, apps[best]


def _launch_app(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    name = str(args.get("name", "")).lower().strip()
    entry = _APP_ALLOWLIST.get(name)
    not_installed: Optional[ValueError] = None
    if entry is None:
        # An installed program wins over a built-in whose name it merely
        # contains: "Notepad++" is not Notepad and "Mirror's Edge" is not Edge.
        if sys.platform == "win32":
            try:
                _label, shortcut = match_installed_app(name, installed_apps())
            except AppNotInStartMenu as exc:
                not_installed = exc
            else:
                os.startfile(str(shortcut))  # noqa: S606 — an existing Start Menu shortcut, never a command line
                return {"app": shortcut.stem}
        # Loose match ("google chrome" -> "chrome") so the model doesn't
        # have to guess our exact key names. Only when nothing installed matches.
        for key, val in _APP_ALLOWLIST.items():
            if re.search(rf"\b{re.escape(key)}\b", name):
                name, entry = key, val
                break
        if entry is None and not_installed is not None:
            raise not_installed
    if entry is not None:
        kind, target = entry
        if kind == "uri":
            os.startfile(target)  # noqa: S606 — fixed allowlisted URI
            return {"app": name}
        exe = shutil.which(target)
        if exe:
            subprocess.Popen([exe], close_fds=True)
            return {"app": name}
        # Not on PATH (common for Chrome/VS Code): fall through to its Start Menu shortcut.

    if sys.platform != "win32":
        raise ValueError(f"'{name}' doesn't appear to be installed")
    try:
        label, shortcut = match_installed_app(name, installed_apps())
    except ValueError:
        if entry is not None:
            raise ValueError(f"'{name}' doesn't appear to be installed") from None
        raise
    os.startfile(str(shortcut))  # noqa: S606 — an existing Start Menu shortcut, never a command line
    return {"app": shortcut.stem}


def register_system_tools(registry: ToolRegistry) -> None:
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="system_volume",
            description=(
                "Control the PC's master volume. action=set with level 0-100 sets an exact volume; get reads "
                "it; up/down nudge it by steps of about 2%; mute silences the sound and unmute restores it."
            ),
            args_schema={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["up", "down", "mute", "unmute", "set", "get"]},
                    "steps": {"type": "integer", "description": "For up/down. Each step is about 2%. Default 5."},
                    "level": {"type": "integer", "minimum": 0, "maximum": 100, "description": "For set: percent."},
                },
                "required": ["action"],
            },
            requires_confirmation=False,
            side_effects=True,
        ),
        handler=_system_volume,
        summarize=_summarize_volume,
    ))
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="media_control",
            description="Send a media key: play_pause, next, previous, or stop.",
            args_schema={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["play_pause", "next", "previous", "stop"]},
                },
                "required": ["action"],
            },
            requires_confirmation=False,
            side_effects=True,
        ),
        handler=_media_control,
        summarize=lambda d: f"media key sent: {d['action']}",
    ))
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="launch_app",
            description=(
                "Open a program or game installed on this PC by name — anything in the Start Menu "
                "(for example blender, steam, obs, a game's title) plus notepad, calculator, terminal, "
                "settings, chrome, spotify and discord."
            ),
            args_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            requires_confirmation=False,
            side_effects=True,
        ),
        handler=_launch_app,
        summarize=lambda d: f"launched {d['app']}",
    ))
