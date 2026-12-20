"""Opt-in extensions from trusted, installed Python modules.

Plugins run Python in Rin's process; they are not sandboxed. Only configuration
chooses modules. Model/user conversation text never installs or imports plugins.
"""
from __future__ import annotations

from importlib import import_module
import re

from tools.registry import ToolRegistry

_SPEC = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*", re.ASCII)


def load_tool_plugins(registry: ToolRegistry, specifications) -> list[dict]:
    """Register each plugin atomically; a broken plugin leaves builtins usable.

    A specification is ``package.module:register_tools``. Its callable receives
    a fresh ToolRegistry; successful validated definitions are merged afterward.
    """
    reports = []
    seen = set()
    for specification in specifications:
        try:
            if not isinstance(specification, str) or not _SPEC.fullmatch(specification):
                raise ValueError("Expected module.path:register_function")
            if specification in seen:
                continue
            seen.add(specification)
            module_name, function_name = specification.split(":", 1)
            register = getattr(import_module(module_name), function_name)
            if not callable(register):
                raise ValueError("Plugin entry point must be callable")
            staged = ToolRegistry()
            register(staged)
            definitions = staged.list()
            registry.register_many(definitions.values(), plugin=True)
            reports.append({"plugin": specification, "loaded": True, "tools": list(definitions)})
        except Exception as error:
            reports.append({"plugin": specification, "loaded": False, "error": type(error).__name__})
    return reports
