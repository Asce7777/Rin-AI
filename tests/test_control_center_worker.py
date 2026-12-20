"""Worker import boundaries without starting models, Discord, or task services."""
from __future__ import annotations

import builtins
import io
import os
from types import SimpleNamespace

from rin_app import worker


SCREEN_FLAGS = ("RIN_SCREEN_AWARENESS_ENABLED", "RIN_SCREEN_AWARENESS_IN_DISCORD", "RIN_SCREEN_GAME_MODE")


def configured_worker(monkeypatch, tmp_path, mode, start="START\n"):
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker.sys, "argv", ["rin_app.worker", mode])
    monkeypatch.setattr(worker.sys, "stdin", io.StringIO(start))
    for name in SCREEN_FLAGS:
        monkeypatch.setenv(name, "1")


def test_tasks_disable_capture_before_importing_automation(monkeypatch, tmp_path, capsys):
    configured_worker(monkeypatch, tmp_path, "tasks")
    calls = []
    real_import = builtins.__import__

    def import_automation(name, *args, **kwargs):
        if name == "autonomy.__main__":
            # This must already be true when config or Discord can first load.
            assert all(os.environ[name] == "0" for name in SCREEN_FLAGS)
            calls.append("import")
            return SimpleNamespace(initialize=lambda root: calls.append(("initialize", root)),
                                   main=lambda args: calls.append(("main", args)) or 17)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_automation)
    assert worker.main() == 17
    assert calls == ["import", ("initialize", tmp_path), ("main", ["phone"])]
    assert "[CONTROL] Automatic desktop screen capture disabled for task worker." in capsys.readouterr().out


def test_assistant_keeps_configured_capture_flags(monkeypatch, tmp_path):
    configured_worker(monkeypatch, tmp_path, "assistant")
    calls = []

    def run_assistant(path, *, run_name):
        assert all(os.environ[name] == "1" for name in SCREEN_FLAGS)
        calls.append((path, run_name))

    monkeypatch.setattr(worker.runpy, "run_path", run_assistant)
    assert worker.main() == 0
    assert calls == [(str(tmp_path / "main.py"), "__main__")]


def test_unreleased_task_worker_does_not_import_runtime_or_change_flags(monkeypatch, tmp_path, capsys):
    configured_worker(monkeypatch, tmp_path, "tasks", start="")
    real_import = builtins.__import__

    def reject_runtime(name, *args, **kwargs):
        assert name != "autonomy.__main__", "Unreleased worker imported the task runtime"
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_runtime)
    assert worker.main() == 2
    assert all(os.environ[name] == "1" for name in SCREEN_FLAGS)
    assert not capsys.readouterr().out
