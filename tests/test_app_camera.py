"""The app's switch for Rin's room camera (rin_app/camera.py).

The camera program is a stand-in that records what is asked of it, and so is what it answers.
One test runs a real child process (this Python, printing two lines) to see that the app's
environment is cleaned for it and that closing its input stops it. No camera is involved.
"""
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from rin_app import camera as camera_module
from rin_app.camera import CameraController, CameraProcess, describe

TOKEN = "t" * 40
WATCHING = {"schema": "rin.perception.scene/1", "age_ms": 60, "people_present": 1,
            "summary": "One person is in view,\n 0.8 m away, straight ahead.",
            "status": {"camera": "ok", "privacy": False},
            "obstacles": {"nearest": {"range_m": 0.74, "bearing_deg": -19.2}}}
PAUSED = {"schema": "rin.perception.scene/1", "age_ms": 60, "people_present": None, "summary": "",
          "status": {"camera": "ok", "privacy": True}, "obstacles": None}


class FakeProgram:
    def __init__(self, folder, *, on_line):
        self.folder, self.on_line = folder, on_line
        self.returncode = None
        self.asked_to_stop = self.terminated = self.released = 0
        self.obeys = True

    def poll(self):
        return self.returncode

    def ask_to_stop(self):
        self.asked_to_stop += 1
        if self.obeys:
            self.returncode = 0

    def terminate(self):
        self.terminated += 1
        self.returncode = -9

    def release(self):
        self.released += 1


@pytest.fixture(scope="module")
def app():
    instance = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    instance.setQuitOnLastWindowClosed(False)
    return instance


def wait_for(app, predicate):
    deadline = time.monotonic() + 3
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.001)
    app.processEvents()
    assert predicate(), "the camera's answer was not delivered"


@pytest.fixture
def room(app, tmp_path):
    folder = tmp_path / "Camera Project"
    (folder / "integrations" / "rin").mkdir(parents=True)
    (folder / "integrations" / "rin" / "rin_perception_tools.py").write_text("", encoding="utf-8")
    (folder / "config").mkdir()
    (folder / "config" / "server_token.txt").write_text(TOKEN, encoding="utf-8")
    harness = SimpleNamespace(app=app, folder=folder, env={"RIN_PERCEPTION_HOME": str(folder)}, programs=[],
                              asked=[], answer=None, logs=[], states=[], stopped=[])

    def start_program(where, *, on_line):
        harness.programs.append(FakeProgram(where, on_line=on_line))
        return harness.programs[-1]

    def ask(address, token, path, body=None):
        harness.asked.append((address, token, path, body))
        if body is not None and isinstance(harness.answer, dict):
            harness.answer = PAUSED if body["enabled"] else WATCHING
            return {"privacy": body["enabled"]}
        return harness.answer

    def make(**options):
        controller = CameraController(tmp_path, process_factory=start_program, ask=ask,
                                      environment=lambda: dict(harness.env), **options)
        controller.timer.stop()                 # the tests poll, so that nothing depends on the clock
        controller.log_line.connect(harness.logs.append)
        controller.changed.connect(harness.states.append)
        controller.stopped.connect(lambda: harness.stopped.append(True))
        harness.controllers.append(controller)
        return controller

    harness.controllers, harness.make = [], make
    yield harness
    for controller in harness.controllers:
        controller.timer.stop()
        controller.emergency_close()
        controller.deleteLater()
    app.processEvents()


def settle(room, controller, predicate):
    """Poll as the timer would until ``predicate`` holds."""
    deadline = time.monotonic() + 3
    while not predicate() and time.monotonic() < deadline:
        controller.poll()
        room.app.processEvents()
        time.sleep(0.002)
    room.app.processEvents()
    assert predicate(), controller.snapshot()


def test_without_a_camera_project_there_is_nothing_to_turn_on(room):
    room.env.clear()
    controller = room.make()
    assert controller.snapshot()["available"] is False
    assert controller.start() is False and controller.stop() is False
    assert not room.programs and not room.asked and not controller.active


def test_turning_it_on_starts_the_program_and_shows_what_it_reports(room):
    controller = room.make()
    assert controller.snapshot() == {"available": True, "status": "off", "detail": CameraController.OFF_DETAIL,
                                     "wanted": False, "owned": False, "running": False, "privacy": False, "people": None}
    assert controller.start() is True and controller.start() is False       # a second press changes nothing
    wait_for(room.app, lambda: len(room.programs) == 1)                     # nothing answered: the app starts its own
    assert room.programs[0].folder == room.folder and controller.active
    assert controller.snapshot()["status"] == "starting" and controller.snapshot()["owned"] is True
    room.answer = WATCHING
    settle(room, controller, lambda: controller.snapshot()["status"] == "on")
    state = controller.snapshot()
    assert state["running"] and state["owned"] and state["wanted"] and state["people"] == 1
    assert state["detail"] == "One person is in view, 0.8 m away, straight ahead.  ·  Nearest surface 0.7 m, to the right."
    address, token, path, body = room.asked[-1]
    assert (address, token, body) == ("http://127.0.0.1:8790", TOKEN, None) and path.startswith("/v1/scene")
    assert len(room.programs) == 1                                          # and only the one


def test_turning_it_off_asks_the_program_to_stop_and_waits_for_it(room):
    controller = room.make()
    controller.start()
    wait_for(room.app, lambda: bool(room.programs))
    room.answer = WATCHING
    settle(room, controller, lambda: controller.snapshot()["status"] == "on")
    program = room.programs[0]
    program.obeys = False
    assert controller.stop() is True
    assert program.asked_to_stop == 1 and controller.snapshot()["status"] == "stopping"
    assert controller.start() is False                                      # not while it is still turning off
    controller.poll()
    assert controller.active and program.terminated == 0 and not room.stopped   # it is given its time
    program.returncode = 0
    controller.poll()
    assert not controller.active and program.released == 1 and program.terminated == 0
    assert controller.snapshot()["status"] == "off" and controller.snapshot()["running"] is False
    assert room.stopped == [True]
    room.answer = None                                                      # the program is gone: nothing answers
    assert controller.start() is True                                       # and can be turned on again
    # The answer that was on its way when it stopped ("somebody is in view") is not taken for a
    # camera program that still runs somewhere: the app starts its own again.
    settle(room, controller, lambda: len(room.programs) == 2)
    assert controller.snapshot()["owned"] is True and not any("already running" in line for line in room.logs)


def test_a_program_that_does_not_stop_is_ended(room, monkeypatch):
    controller = room.make()
    controller.start()
    wait_for(room.app, lambda: bool(room.programs))
    program = room.programs[0]
    program.obeys = False
    controller.shutdown()                                                   # the app is closing
    assert program.asked_to_stop == 1
    monkeypatch.setattr(camera_module, "STOP_SECONDS", 0.0)
    controller._stop_deadline = time.monotonic() - 1
    controller.poll()
    assert program.terminated == 1 and not controller.active and room.stopped == [True]
    assert controller.start() is False                                      # nothing starts while closing


def test_a_program_that_ends_by_itself_is_reported_and_not_restarted(room):
    controller = room.make()
    controller.start()
    wait_for(room.app, lambda: bool(room.programs))
    room.programs[0].returncode = 1
    controller.poll()
    state = controller.snapshot()
    assert state["status"] == "error" and "stopped by itself" in state["detail"] and not state["wanted"]
    assert any("ended by itself (exit 1)" in line for line in room.logs) and room.stopped == [True]
    for _ in range(3):
        controller.poll()
        room.app.processEvents()
    assert len(room.programs) == 1


def test_a_program_that_is_already_running_is_used_and_left_running(room):
    room.answer = WATCHING
    controller = room.make()
    controller.start()
    settle(room, controller, lambda: controller.snapshot()["status"] == "on")
    state = controller.snapshot()
    assert not room.programs and not controller.active and state["running"] and state["owned"] is False
    assert any("already running" in line for line in room.logs)
    assert controller.stop() is True
    assert controller.snapshot()["status"] == "off" and not room.stopped
    assert any("keeps running" in line for line in room.logs)
    # Used again, and this time it goes away by itself: the app does not start one in its place.
    controller.start()
    settle(room, controller, lambda: controller.snapshot()["status"] == "on")
    room.answer = None
    settle(room, controller, lambda: controller.snapshot()["status"] == "off")
    assert not room.programs and any("has stopped" in line for line in room.logs)


def test_pausing_tells_the_program_and_shows_as_paused(room):
    controller = room.make()
    assert controller.set_privacy(True) is False                            # nothing runs: nothing to pause
    room.answer = WATCHING
    controller.start()
    settle(room, controller, lambda: controller.snapshot()["status"] == "on")
    assert controller.set_privacy(True) is True
    settle(room, controller, lambda: controller.snapshot()["status"] == "private")
    assert ("http://127.0.0.1:8790", TOKEN, "/v1/privacy", {"enabled": True}) in room.asked
    state = controller.snapshot()
    assert state["privacy"] is True and state["people"] is None and state["detail"].startswith("Paused.")
    controller.set_privacy(False)
    settle(room, controller, lambda: controller.snapshot()["status"] == "on")
    assert room.asked.count(("http://127.0.0.1:8790", TOKEN, "/v1/privacy", {"enabled": False})) == 1


def test_a_camera_that_never_ran_gets_its_token_once_the_program_wrote_it(room):
    (room.folder / "config" / "server_token.txt").unlink()
    controller = room.make()
    controller.start()
    wait_for(room.app, lambda: bool(room.programs))
    assert not room.asked                                                   # no token: nothing was sent anywhere
    (room.folder / "config" / "server_token.txt").write_text(TOKEN, encoding="utf-8")
    room.answer = WATCHING
    settle(room, controller, lambda: controller.snapshot()["status"] == "on")
    assert {token for _, token, _, _ in room.asked} == {TOKEN}


def test_what_the_program_prints_reaches_activity_without_its_token_and_without_chatter(room, monkeypatch):
    controller = room.make()
    controller.start()
    wait_for(room.app, lambda: bool(room.programs))
    program = room.programs[0]
    program.on_line("21:53:01 INFO    camera found")
    program.on_line(f"21:53:01 INFO    token {TOKEN} written")
    program.on_line("")
    wait_for(room.app, lambda: any("written" in line for line in room.logs))
    assert "[Camera] 21:53:01 INFO    camera found" in room.logs
    assert "[Camera] 21:53:01 INFO    token [redacted] written" in room.logs and TOKEN not in "".join(room.logs)
    controller._started_at = time.monotonic() - 120                         # it has been running for a while
    program.on_line("21:55:01 INFO    still fine")
    program.on_line("21:55:02 WARNING the chip is hot")
    wait_for(room.app, lambda: any("hot" in line for line in room.logs))
    assert not any("still fine" in line for line in room.logs)
    # Turned off and on again: a late line of the first program is not shown as the second one's.
    controller.stop()
    controller.poll()
    controller.start()
    wait_for(room.app, lambda: len(room.programs) == 2)
    program.on_line("21:56:00 ERROR   from the old one")
    room.programs[1].on_line("21:56:01 INFO    from the new one")
    wait_for(room.app, lambda: any("new one" in line for line in room.logs))
    assert not any("old one" in line for line in room.logs)


def test_a_program_that_runs_but_never_answers_is_a_problem_to_see(room, monkeypatch):
    controller = room.make()
    controller.start()
    wait_for(room.app, lambda: bool(room.programs))
    controller._started_at = time.monotonic() - camera_module.START_TIMEOUT_SECONDS - 1
    settle(room, controller, lambda: controller.snapshot()["status"] == "error")
    state = controller.snapshot()
    assert "does not answer" in state["detail"] and state["wanted"] and controller.active   # "Turn off" still works
    assert controller.stop() is True and room.programs[0].asked_to_stop == 1


def test_what_the_dashboard_says_about_each_kind_of_answer():
    assert describe(WATCHING)["status"] == "on"
    assert describe(PAUSED) == {"privacy": True, "people": None, "status": "private",
                                "detail": "Paused. Rin gets nothing from the camera until you resume it."}
    starting = describe({**WATCHING, "status": {"camera": "starting"}})
    assert starting["status"] == "starting" and "first pictures" in starting["detail"]
    assert describe({**WATCHING, "age_ms": 10 ** 9})["status"] == "starting"        # pictures have stopped coming
    fault = describe({**WATCHING, "status": {"camera": "fault"}})
    assert fault["status"] == "error" and "plugged in" in fault["detail"]
    plain = describe({"status": {"camera": "ok"}, "age_ms": 10, "summary": "", "people_present": True})
    assert plain == {"privacy": False, "people": None, "status": "on", "detail": "Watching the room."}
    left = describe({**WATCHING, "obstacles": {"nearest": {"range_m": 2.0, "bearing_deg": 20}}})
    assert left["detail"].endswith("Nearest surface 2.0 m, to the left.")
    assert describe({})["status"] == "starting" and describe({"status": "odd", "obstacles": 4})["status"] == "starting"


def test_the_real_child_gets_a_clean_environment_and_stops_when_its_input_closes(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("RIN_SECRET_FROM_DOTENV=from-the-file\nOPENAI_API_KEY=sk-file\n", encoding="utf-8")
    monkeypatch.setenv("RIN_SECRET_FROM_DOTENV", "loaded-into-the-app")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-loaded")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("RIN_ORDINARY_SETTING", "kept")
    monkeypatch.setattr(camera_module, "camera_python", lambda folder: Path(sys.executable))
    monkeypatch.setattr(camera_module, "COMMAND", ("-c", (
        "import os, sys\n"
        "print('|'.join(os.environ.get(n, 'absent') for n in "
        "('RIN_SECRET_FROM_DOTENV', 'OPENAI_API_KEY', 'PYTHONPATH', 'RIN_ORDINARY_SETTING')), flush=True)\n"
        "sys.stdin.read()\n"
        "print('input closed', flush=True)\n")))
    lines = []
    program = CameraProcess(tmp_path, on_line=lines.append, root=tmp_path)
    try:
        deadline = time.monotonic() + 15
        while not lines and time.monotonic() < deadline:
            time.sleep(0.01)
        assert lines == ["absent|absent|absent|kept"] and program.poll() is None    # it waits for its input to close
        program.ask_to_stop()
        while program.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert program.poll() == 0
        program.reader.join(5)
        assert lines[-1] == "input closed"
    finally:
        program.terminate()
        program.release()


def test_a_camera_project_without_its_own_python_is_said_plainly(room):
    def no_python(folder, *, on_line):
        return CameraProcess(folder, on_line=on_line)                       # the stand-in project has no .venv

    controller = CameraController(room.folder.parent, process_factory=no_python, ask=lambda *a, **k: None,
                                  environment=lambda: dict(room.env))
    room.controllers.append(controller)
    controller.timer.stop()
    controller.log_line.connect(room.logs.append)
    controller.start()
    wait_for(room.app, lambda: controller.snapshot()["status"] == "error")
    assert "could not start (FileNotFoundError)" in controller.snapshot()["detail"]
    assert any("no Python environment (.venv)" in line for line in room.logs)
    assert not controller.active and controller.snapshot()["wanted"] is False
