"""Validate operator-owned recipes; conversational requests cannot supply code."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re


def writable_roots(root: Path, extra=()):
    pairs = (
        ("RIN_TOOLS_WORKSPACE_DIR", "rin_workspace"),
        ("RIN_SCREENSHOT_DIR", "screenshots"),
        ("RIN_IMAGE_OUTPUT_DIR", "generated_images"))
    values = [default for _, default in pairs]
    values.extend(os.environ[key].strip() for key, _ in pairs if os.environ.get(key, "").strip())
    return tuple((root / value).resolve() for value in values) + tuple(Path(p).resolve() for p in extra)


def load_recipes(path: Path, *, forbidden_roots=()) -> dict[str, dict]:
    if not path.exists():
        return {}
    if path.resolve() != path.parent.resolve() / path.name:
        raise ValueError("Automation configuration must stay in the project .rin directory")
    if path.stat().st_size > 131072:
        raise ValueError("Automation configuration exceeds 128 KiB")
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or set(data) != {"version", "recipes"} or data["version"] != 1:
        raise ValueError("Automation configuration requires version 1 and recipes")
    recipes = data["recipes"]
    if not isinstance(recipes, dict) or len(recipes) > 100:
        raise ValueError("Automation configuration supports up to 100 named recipes")
    checked = {}
    for name, recipe in recipes.items():
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name):
            raise ValueError("Invalid recipe name")
        checked[name] = validate_recipe(recipe, forbidden_roots=forbidden_roots)
    return checked


def validate_recipe(recipe: dict, *, forbidden_roots=()) -> dict:
    if not isinstance(recipe, dict) or set(recipe) != {"description", "argv", "cwd", "timeout_seconds"}:
        raise ValueError("Each recipe requires description, argv, cwd and timeout_seconds")
    description = recipe["description"]
    if not isinstance(description, str) or not description.strip() or len(description) > 500:
        raise ValueError("Recipe description must contain 1-500 characters")
    argv = recipe["argv"]
    if (not isinstance(argv, list) or not 1 <= len(argv) <= 128
            or any(not isinstance(arg, str) or "\x00" in arg or len(arg) > 8192 for arg in argv)
            or sum(len(arg) for arg in argv) > 65536):
        raise ValueError("Recipe argv must be a bounded list of literal arguments")
    if len(json.dumps(argv, ensure_ascii=False).encode("utf-8")) > 120000:
        raise ValueError("Encoded recipe arguments exceed the launch limit")
    executable = Path(argv[0])
    if not executable.is_absolute() or not executable.is_file():
        raise ValueError("Recipe executable must be an existing absolute file path")
    if executable.suffix.lower() in {".bat", ".cmd"}:
        raise ValueError("Batch scripts are not supported; configure an executable directly")
    cwd = recipe["cwd"]
    if not isinstance(cwd, str) or not Path(cwd).is_absolute() or not Path(cwd).is_dir():
        raise ValueError("Recipe cwd must be an existing absolute directory")
    timeout = recipe["timeout_seconds"]
    if type(timeout) is not int or not 1 <= timeout <= 86400:
        raise ValueError("Recipe timeout_seconds must be an integer between 1 and 86400")
    # Fixed argv must not point straight at model-editable programs/configuration.
    # This check is deliberately conservative, not a sandbox for program internals.
    for value in [cwd, *argv]:
        candidate = value.split("=", 1)[1] if value.startswith("-") and "=" in value else value
        if not candidate or candidate.startswith("-"):
            continue
        try:
            location = (Path(cwd) / candidate).resolve()
        except (OSError, ValueError):
            continue
        if any(location == forbidden or forbidden in location.parents for forbidden in forbidden_roots):
            raise ValueError("Recipe paths cannot point into model-writable folders")
    return {"description": description.strip(), "argv": list(argv),
            "cwd": str(Path(cwd).resolve()), "timeout_seconds": timeout}
