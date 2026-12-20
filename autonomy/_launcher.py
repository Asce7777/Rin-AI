"""Internal launch gate: child code starts only after the parent owns its tree."""
from __future__ import annotations

import json
import subprocess
import sys


def main():
    raw = sys.stdin.buffer.readline(131073)
    if not raw or len(raw) > 131072:
        return 125
    command = json.loads(raw)
    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, shell=False)
    return child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
