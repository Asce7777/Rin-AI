# tools/system_control.py
"""PC-control tools: system volume, media keys, and launching apps.

All three are dependency-free on Windows — volume and media transport use
virtual key events via ``ctypes`` (the same thing the keyboard's media keys
send), and app launching is restricted to a fixed allowlist of well-known
programs so the model can't be talked into executing arbitrary commands.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
from typing import Any, Dict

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


def _press_key(vk: int, times: int = 1) -> None:
    if sys.platform != "win32":
        raise RuntimeError("system control keys are Windows-only")
    user32 = ctypes.windll.user32
    for _ in range(max(1, times)):
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, _KEYEVENTF_KEYUP, 0)


def _system_volume(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    action = str(args.get("action", "")).lower().strip()
    steps = int(args.get("steps", 5))
    steps = max(1, min(25, steps))
    if action == "up":
        _press_key(_VK["volume_up"], steps)
    elif action == "down":
        _press_key(_VK["volume_down"], steps)
    elif action == "mute":
        _press_key(_VK["volume_mute"])
    else:
        raise ValueError("action must be one of: up, down, mute")
    return {"action": action, "steps": steps if action != "mute" else None}


def _summarize_volume(data: Dict[str, Any]) -> str:
    if data.get("action") == "mute":
        return "toggled mute"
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


def _launch_app(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    name = str(args.get("name", "")).lower().strip()
    entry = _APP_ALLOWLIST.get(name)
    if entry is None:
        # Loose match ("google chrome" -> "chrome") so the model doesn't
        # have to guess our exact key names.
        for key, val in _APP_ALLOWLIST.items():
            if key in name:
                name, entry = key, val
                break
    if entry is None:
        known = ", ".join(sorted(_APP_ALLOWLIST))
        raise ValueError(f"unknown app '{name}'. Known apps: {known}")

    kind, target = entry
    if kind == "uri":
        os.startfile(target)  # noqa: S606 — fixed allowlisted URI
    else:
        exe = shutil.which(target)
        if not exe:
            raise ValueError(f"'{name}' doesn't appear to be installed (no '{target}' on PATH)")
        subprocess.Popen([exe], close_fds=True)
    return {"app": name}


def register_system_tools(registry: ToolRegistry) -> None:
    registry.register(ToolDefinition(
        schema=ToolSchema(
            name="system_volume",
            description="Adjust the PC's master volume (up/down/mute).",
            args_schema={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["up", "down", "mute"]},
                    "steps": {"type": "integer", "description": "Each step is about 2%. Default 5."},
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
            description="Launch a well-known application from a fixed allowlist (notepad, chrome, spotify, steam, discord, vscode, terminal, settings, ...).",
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
