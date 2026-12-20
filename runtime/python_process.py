"""Launch the actual interpreter while retaining this virtual environment.

On Windows a venv's python.exe is itself a redirector process. Owning its PID
is insufficient when children may break away from a Job. CPython's own venv
launcher uses __PYVENV_LAUNCHER__ to retain the venv path for the real executable.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys


def interpreter_launch(env: dict, *, windowless: bool = False) -> tuple[str, dict]:
    values = dict(env)
    if os.name != "nt":
        return sys.executable, values
    name = "pythonw.exe" if windowless else "python.exe"
    virtual = Path(sys.executable).with_name(name)
    actual = Path(getattr(sys, "_base_executable", sys.executable)).with_name(name)
    if not actual.is_file():
        raise FileNotFoundError(f"Python interpreter is missing: {actual}")
    if Path(sys.prefix).resolve() != Path(sys.base_prefix).resolve():
        values["__PYVENV_LAUNCHER__"] = str(virtual)
    return str(actual), values
