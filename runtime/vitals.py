"""This computer's vital signs: CPU, memory, GPU, disks, battery, busiest programs.

One reader shared by the ``pc_status`` tool, the proactive sentinel and the
dashboard. Every probe is optional: a missing GPU tool or battery simply
leaves that section out rather than failing the whole reading.
"""
from __future__ import annotations

import os
import subprocess
import time
from typing import Any, Dict, List, Optional

try:
    import psutil
except ImportError:  # pragma: no cover - psutil ships in requirements.txt
    psutil = None  # type: ignore

_GIB = 1024 ** 3
_GPU_QUERY = "name,utilization.gpu,temperature.gpu,memory.used,memory.total,power.draw"


def _number(text: str) -> Optional[float]:
    try:
        return float(text.strip())
    except (TypeError, ValueError):
        return None


def read_gpus(*, timeout: float = 4.0) -> List[Dict[str, Any]]:
    """NVIDIA GPUs via ``nvidia-smi``; an empty list when it is unavailable."""
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={_GPU_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    gpus = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 5 or not parts[0]:
            continue
        used, total = _number(parts[3]), _number(parts[4])
        gpus.append({
            "name": parts[0].replace("NVIDIA GeForce ", "").replace("NVIDIA ", ""),
            "load_percent": _number(parts[1]),
            "temperature_c": _number(parts[2]),
            "vram_used_gb": round(used / 1024, 1) if used is not None else None,
            "vram_total_gb": round(total / 1024, 1) if total is not None else None,
            "power_w": _number(parts[5]) if len(parts) > 5 else None,
        })
    return gpus


def _disks() -> List[Dict[str, Any]]:
    disks = []
    for part in psutil.disk_partitions(all=False):
        if "cdrom" in part.opts or not part.fstype:
            continue
        try:
            usage = psutil.disk_usage(part.mountpoint)
        except OSError:
            continue
        disks.append({
            "drive": part.mountpoint.rstrip("\\/") or part.mountpoint,
            "free_gb": round(usage.free / _GIB, 1),
            "total_gb": round(usage.total / _GIB, 1),
            "free_percent": round(100.0 - usage.percent, 1),
        })
    return disks


def top_processes(limit: int = 5) -> List[Dict[str, Any]]:
    """Programs using the most memory, with instances of one program added together."""
    if psutil is None:
        return []
    totals: Dict[str, Dict[str, Any]] = {}
    for proc in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (proc.info.get("name") or "").removesuffix(".exe")
            memory = proc.info.get("memory_info")
            if not name or memory is None or name.lower() in {"system idle process", "memcompression"}:
                continue
        except (psutil.Error, OSError):
            continue
        entry = totals.setdefault(name.lower(), {"name": name, "memory_gb": 0.0, "instances": 0})
        entry["memory_gb"] += memory.rss / _GIB
        entry["instances"] += 1
    ranked = sorted(totals.values(), key=lambda item: item["memory_gb"], reverse=True)[:max(1, limit)]
    return [{**item, "memory_gb": round(item["memory_gb"], 1)} for item in ranked]


def read_vitals(*, processes: int = 0, cpu_sample_seconds: float = 0.25) -> Dict[str, Any]:
    """A snapshot of the machine. ``processes`` > 0 adds the biggest memory users."""
    vitals: Dict[str, Any] = {"captured_at": time.time()}
    if psutil is not None:
        vitals["cpu_percent"] = round(psutil.cpu_percent(interval=max(0.0, cpu_sample_seconds)), 1)
        vitals["cpu_cores"] = psutil.cpu_count(logical=True)
        memory = psutil.virtual_memory()
        vitals["ram_used_gb"] = round((memory.total - memory.available) / _GIB, 1)
        vitals["ram_total_gb"] = round(memory.total / _GIB, 1)
        vitals["ram_percent"] = round(memory.percent, 1)
        vitals["disks"] = _disks()
        try:
            battery = psutil.sensors_battery()
        except (AttributeError, OSError):
            battery = None
        if battery is not None:
            vitals["battery"] = {
                "percent": round(battery.percent),
                "plugged_in": bool(battery.power_plugged),
                "minutes_left": (round(battery.secsleft / 60)
                                 if battery.secsleft and battery.secsleft > 0 else None),
            }
        vitals["uptime_hours"] = round((time.time() - psutil.boot_time()) / 3600.0, 1)
    gpus = read_gpus()
    if gpus:
        vitals["gpus"] = gpus
    if processes > 0:
        vitals["top_processes"] = top_processes(processes)
    return vitals


def system_drive(vitals: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    wanted = (os.environ.get("SystemDrive") or "C:").upper()
    disks = vitals.get("disks") or []
    return next((disk for disk in disks if str(disk["drive"]).upper() == wanted), disks[0] if disks else None)


def describe_vitals(vitals: Dict[str, Any]) -> str:
    """One compact, speakable paragraph."""
    parts: List[str] = []
    if "cpu_percent" in vitals:
        parts.append(f"CPU at {vitals['cpu_percent']:.0f} percent")
    if "ram_percent" in vitals:
        parts.append(
            f"memory {vitals['ram_used_gb']:.0f} of {vitals['ram_total_gb']:.0f} gigabytes "
            f"({vitals['ram_percent']:.0f} percent)"
        )
    for gpu in vitals.get("gpus") or []:
        bits = [gpu["name"]]
        if gpu.get("load_percent") is not None:
            bits.append(f"{gpu['load_percent']:.0f} percent load")
        if gpu.get("temperature_c") is not None:
            bits.append(f"{gpu['temperature_c']:.0f} degrees Celsius")
        if gpu.get("vram_used_gb") is not None and gpu.get("vram_total_gb"):
            bits.append(f"{gpu['vram_used_gb']:.0f} of {gpu['vram_total_gb']:.0f} gigabytes of video memory in use")
        parts.append(", ".join(bits))
    drive = system_drive(vitals)
    if drive:
        parts.append(f"{drive['free_gb']:.0f} gigabytes free on {drive['drive']}")
    battery = vitals.get("battery")
    if battery:
        parts.append(f"battery {battery['percent']} percent, " + ("plugged in" if battery["plugged_in"] else "on battery"))
    if vitals.get("top_processes"):
        hogs = ", ".join(f"{p['name']} {p['memory_gb']:.1f} GB" for p in vitals["top_processes"][:3])
        parts.append(f"biggest memory users: {hogs}")
    return "; ".join(parts) + "." if parts else "No system readings are available."
