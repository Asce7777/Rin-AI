r"""Sample Windows/Ollama/GPU memory without recording prompts or audio.

Run alongside main.py:
    .venv\Scripts\python.exe scripts/profile_runtime_memory.py --duration 600
Use --duration 0 for a single snapshot. No models are loaded or unloaded.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import urllib.request


def system_memory() -> dict:
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load_percent", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in (
                "total_physical", "available_physical", "total_pagefile", "available_pagefile",
                "total_virtual", "available_virtual", "available_extended_virtual",
            )
        ]
    status = Status()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    return {name: getattr(status, name) for name in ("load_percent", "total_physical", "available_physical")}


def process_memory() -> list:
    # Read numeric process statistics only, never command lines or environment.
    command = (
        "@(Get-Process -Name '*ollama*','llama*','runner*','python*' -ErrorAction SilentlyContinue | "
        "Select-Object ProcessName,Id,WorkingSet64,PrivateMemorySize64,Handles) | ConvertTo-Json -Compress"
    )
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                            capture_output=True, text=True, timeout=10, check=True)
    values = json.loads(result.stdout or "[]")
    return values if isinstance(values, list) else [values]


def ollama_memory(host: str) -> list:
    # Loopback must bypass system proxies, matching Rin's local HTTP transport.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(host.rstrip("/") + "/api/ps", timeout=3) as response:
        models = json.load(response).get("models", [])
    return [{key: model.get(key) for key in ("name", "size", "size_vram", "context_length", "expires_at")}
            for model in models]


def gpu_memory() -> list:
    result = subprocess.run([
        "nvidia-smi", "--query-gpu=index,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits",
    ], capture_output=True, text=True, timeout=5, check=True)
    keys = ("index", "total_mib", "used_mib", "free_mib")
    return [dict(zip(keys, map(int, line.split(",")))) for line in result.stdout.splitlines() if line.strip()]


def sample(host: str) -> dict:
    result = {"ts": datetime.now(timezone.utc).isoformat()}
    for name, collect in (("system", system_memory), ("processes", process_memory),
                          ("ollama_models", lambda: ollama_memory(host)), ("gpus", gpu_memory)):
        try:
            result[name] = collect()
        except Exception as error:
            result[name + "_error"] = str(error)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=600, help="Sampling duration in seconds (0 = once)")
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.duration < 0 or args.interval <= 0:
        parser.error("duration must be nonnegative and interval must be positive")
    output = args.output or Path("logs") / f"runtime_memory_{datetime.now():%Y-%m-%d_%H%M%S}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.duration
    print(f"Recording memory only to {output}. Press Ctrl+C to stop.", flush=True)
    with output.open("a", encoding="utf-8") as log:
        try:
            while True:
                started = time.monotonic()
                row = sample(args.host)
                log.write(json.dumps(row) + "\n")
                log.flush()
                load = row.get("system", {}).get("load_percent", "?")
                print(f"{row['ts']} RAM={load}% loaded_models={len(row.get('ollama_models', []))}", flush=True)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(remaining, max(0.1, args.interval - (time.monotonic() - started))))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
