"""Desktop task ownership and cooperative stopping without live services."""
from pathlib import Path
import threading

import pytest

from test_control_center_controller import app, control, wait_for
from test_runtime_status import held_lock, lock_file


def test_tasks_start_independently_and_stop_without_force_deadline(control):
    controller = control.controller
    assert controller.start_tasks()
    process, = control.factory.created
    assert process.mode == "tasks"
    assert not controller.start_tasks()
    assert "RIN_CONTROL_STOP_FILE" not in process.env
    assert controller.snapshot()["status"] == "stopped"
    assert controller.snapshot()["task_owned"]
    assert controller.stop_tasks() and controller.stop_tasks()
    assert Path(process.env["RIN_TASK_STOP_FILE"]).exists()
    for _ in range(5):
        controller._poll()
    assert process.terminated == 0
    assert controller.snapshot()["task_status"] == "stopping"
    process.returncode = 0
    controller._poll()
    assert process.released == 1
    assert not Path(process.env["RIN_TASK_STOP_FILE"]).parent.exists()
    assert not controller.snapshot()["task_owned"]


def test_tasks_disable_inherited_passive_capture_without_changing_assistant(control):
    screen_flags = ("RIN_SCREEN_AWARENESS_ENABLED", "RIN_SCREEN_AWARENESS_IN_DISCORD", "RIN_SCREEN_GAME_MODE")
    control.env.update({name: "1" for name in screen_flags})
    controller = control.controller
    assert controller.start_tasks()
    tasks, = control.factory.created
    assert all(tasks.env[name] == "0" for name in screen_flags)
    assert any("Automatic desktop screen capture is disabled" in line for line in control.logs)
    assert controller.start()
    assistant = control.factory.created[1]
    assert assistant.mode == "assistant"
    assert all(assistant.env[name] == "1" for name in screen_flags)
    assert all(control.env[name] == "1" for name in screen_flags)


def test_external_worker_is_visible_but_never_adopted_or_stopped(control):
    controller = control.controller
    path = lock_file(controller.root)
    with held_lock(path):
        assert not controller.start_tasks()
        assert controller.snapshot()["task_status"] == "external"
        assert controller.snapshot()["discord_connection"] == "unverified"
        assert not controller.snapshot()["task_owned"]
        assert not controller.stop_tasks()
        controller.shutdown()
        assert not control.factory.created
        assert control.shutdowns == [True]


def test_close_waits_for_owned_tasks_even_when_voice_is_stopped(control):
    controller = control.controller
    controller.start_tasks()
    process = control.factory.created[0]
    controller.shutdown()
    assert not control.shutdowns
    assert controller.snapshot()["task_status"] == "stopping"
    assert process.terminated == 0
    process.returncode = 0
    controller._poll()
    assert control.shutdowns == [True]
    assert not controller.start_tasks()


def test_tasks_output_uses_own_generation_and_redacts_secrets(control):
    controller = control.controller
    controller.start_tasks()
    process = control.factory.created[0]
    process.on_line("session token=" + control.env["SERVICE_TOKEN"])
    assert control.logs[-1] == "[Discord] session token=[redacted]"
    before = list(control.logs)
    controller._on_line("tasks", "old-generation", "stale output")
    assert control.logs == before


def test_operations_reads_do_not_overlap_or_publish_after_shutdown(control, monkeypatch):
    from rin_app import operations
    entered, release = threading.Event(), threading.Event()
    def collect(root):
        entered.set()
        assert release.wait(3)
        return {"runtime": {"worker_running": True, "discord_connection": "connected"}}
    monkeypatch.setattr(operations, "collect_snapshot", collect)
    controller = control.controller
    received = []
    controller.operations_changed.connect(received.append)
    assert controller.refresh_operations()
    assert entered.wait(3)
    assert not controller.refresh_operations()
    controller.shutdown()
    release.set()
    wait_for(control.app, lambda: not controller._operations_busy)
    assert not received


def test_hidden_dashboard_reduces_status_refresh_frequency(control):
    controller = control.controller
    controller.set_dashboard_visible(False)
    assert controller.operations_timer.interval() == 20000
    controller.set_dashboard_visible(True)
    assert controller.operations_timer.interval() == 5000


@pytest.mark.parametrize("owned", [False, True])
def test_failed_status_refresh_clears_stale_health_without_leaking_details(control, monkeypatch, owned):
    from rin_app import operations
    controller = control.controller
    if owned:
        controller.start_tasks()
        wait_for(control.app, lambda: not controller._operations_busy)
    controller._on_operations({"runtime": {"worker_running": True, "worker_status": "running",
                                           "discord_connection": "connected"}})
    assert controller.snapshot()["discord_connection"] == "connected"
    def fail(root):
        raise RuntimeError("PRIVATE TOKEN OR PROFILE")
    monkeypatch.setattr(operations, "collect_snapshot", fail)
    reports = []
    controller.operations_changed.connect(reports.append)
    assert controller.refresh_operations()
    wait_for(control.app, lambda: not controller._operations_busy)
    report = reports[-1]
    assert report["warnings"] and "PRIVATE" not in str(report)
    assert "errors" not in report
    assert report["captured_at"] is None
    assert report["runtime"]["worker_running"] is None
    assert controller.snapshot()["task_status"] == "unknown"
    assert controller.snapshot()["discord_connection"] == "unverified"
    assert controller.snapshot()["task_owned"] is owned


def test_closing_the_app_gives_discord_a_deadline_then_ends_it(control, monkeypatch):
    from rin_app import controller as controller_module
    controller = control.controller
    clock = [500.0]
    monkeypatch.setattr(controller_module.time, "monotonic", lambda: clock[0])
    controller.start_tasks()
    process = control.factory.created[0]
    assert controller.stop_tasks()                       # Stop Discord alone still waits, however long
    clock[0] += 600
    controller._poll()
    assert process.terminated == 0 and not controller._task_stop_deadline
    controller.shutdown()                                # closing the app cannot wait for ever
    assert not control.shutdowns
    clock[0] += controller_module.TASK_SHUTDOWN_SECONDS - 1
    controller._poll()
    assert process.terminated == 0 and not control.shutdowns
    clock[0] += 2
    controller._poll()
    assert process.terminated == 1 and process.released == 1
    assert control.shutdowns == [True]
    assert controller.snapshot()["task_status"] == "stopped" and not controller.snapshot()["task_owned"]
    assert any("Shutdown timeout" in line for line in control.logs)
