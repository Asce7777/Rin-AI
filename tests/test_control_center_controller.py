"""Exercise control-center lifecycle without real workers, microphones or models."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from rin_app import controller as controller_module
from rin_app import settings as preferences


class FakeProcess:
    def __init__(self, mode, *, env, root, on_line, pid=1000):
        self.mode, self.env, self.root = mode, dict(env), root
        self.on_line, self.pid = on_line, pid
        self.returncode = None
        self.terminated = self.released = 0

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated += 1
        self.returncode = -9

    def release(self):
        self.released += 1


class FakeProcessFactory:
    def __init__(self):
        self.created = []
        # The device list comes from a short-lived process of its own, kept apart from the
        # sessions above. None: it cannot start, so the app falls back to its own list.
        self.audio_report = None
        self.audio_checks = []

    def __call__(self, mode, **kwargs):
        if mode == "audio-check":
            if self.audio_report is None:
                raise OSError("no fresh device check in this test")
            process = FakeProcess(mode, pid=2000 + len(self.audio_checks), **kwargs)
            self.audio_checks.append(process)
            if self.audio_report != "hangs":
                process.on_line("[CONTROL] unrelated output")
                process.on_line(self.audio_report if isinstance(self.audio_report, str)
                                else "[CONTROL_RESULT] " + json.dumps(self.audio_report))
                process.returncode = 0
            return process
        process = FakeProcess(mode, pid=1000 + len(self.created), **kwargs)
        self.created.append(process)
        return process


@pytest.fixture(scope="module")
def app():
    # Never create QCoreApplication first: widget tests reuse this same instance.
    instance = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    instance.setQuitOnLastWindowClosed(False)
    return instance


@pytest.fixture
def control(app, tmp_path, monkeypatch):
    env = {"RIN_LOCAL_WHISPER_MODEL": "small", "RIN_LOCAL_WHISPER_DEVICE": "cuda",
           "RIN_LOCAL_WHISPER_COMPUTE": "float16", "RIN_LOCAL_WHISPER_BEAM": "1",
           "OPENAI_API_KEY": "fake-private-key-for-test", "SERVICE_TOKEN": "fake-private-token-for-test"}
    monkeypatch.setattr(preferences, "environment_values", lambda root: dict(env))
    monkeypatch.setattr(preferences, "cached_model_path", lambda *args: None)
    factory = FakeProcessFactory()
    controller = controller_module.Controller(root=tmp_path, process_factory=factory)
    controller.timer.stop()  # Poll explicitly so the deadline tests are deterministic.
    harness = SimpleNamespace(controller=controller, factory=factory, env=env, app=app,
                              logs=[], errors=[], results=[], shutdowns=[])
    controller.log_line.connect(harness.logs.append)
    controller.error.connect(harness.errors.append)
    controller.diagnostics_ready.connect(harness.results.append)
    controller.shutdown_complete.connect(lambda: harness.shutdowns.append(True))
    yield harness
    controller.timer.stop()
    controller.emergency_close()
    controller.deleteLater()
    app.processEvents()


def wait_for(app, predicate):
    deadline = time.monotonic() + 3
    while not predicate() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.001)
    app.processEvents()
    assert predicate(), "Qt worker result was not delivered"


def test_initialize_does_not_query_or_record_audio_until_explicit_refresh(control, monkeypatch):
    controller = control.controller
    devices = [{"index": 0, "name": "USB mic", "hostapi": 0, "max_input_channels": 1,
                "default_samplerate": 48000},
               {"index": 1, "name": "USB speaker", "hostapi": 0, "max_output_channels": 2,
                "default_samplerate": 48000}]
    checks, opened = [], []

    def no_stream(**kwargs):
        opened.append(kwargs)
        raise AssertionError("Opening the app must not open an audio stream")

    fake_audio = SimpleNamespace(
        query_devices=lambda *args, **kwargs: devices[kwargs["kind"] == "output"] if kwargs else devices,
        query_hostapis=lambda: [{"name": "Test API"}], default=SimpleNamespace(device=[0, 1]),
        check_input_settings=lambda **kwargs: checks.append(("input", kwargs)),
        check_output_settings=lambda **kwargs: checks.append(("output", kwargs)),
        InputStream=no_stream, OutputStream=no_stream, RawInputStream=no_stream,
    )
    monkeypatch.setitem(sys.modules, "sounddevice", fake_audio)
    assert controller.snapshot()["status"] == "stopped"
    assert not control.factory.created
    controller.initialize()
    assert not checks and not opened and not control.factory.created
    controller.refresh_devices()
    wait_for(control.app, lambda: not controller._devices_busy)
    assert not opened and not control.factory.created and not control.errors
    assert [direction for direction, _ in checks] == ["input", "output", "output", "output"]
    state = controller.snapshot()
    assert state["voice_state"] == "Microphone off"
    assert state["input_devices"][1]["id"] == "USB mic, Test API"
    assert state["output_devices"][1]["id"] == "USB speaker, Test API"


def test_start_waits_for_capture_ready_and_never_spawns_twice(control):
    controller = control.controller
    assert controller.start()
    process, = control.factory.created
    assert not controller.start()
    assert process.mode == "assistant"
    assert process.env["RIN_STT_MODE"] == "local"
    assert process.env["RIN_ALLOW_CLOUD_FALLBACK"] == "0"
    assert controller.snapshot()["assistant_pid"] == process.pid
    for phase in ("idle", "sleeping", "listening", "processing"):
        process.on_line(f"[CONTROL] phase={phase}")
        assert controller.snapshot()["status"] == "starting"
    process.on_line("[CONTROL] capture_ready")
    assert controller.snapshot()["status"] == "running"
    process.on_line("[CONTROL] phase=speaking")
    assert controller.snapshot()["voice_state"] == "Speaking"


def test_stop_is_cooperative_idempotent_and_removes_only_session_marker(control):
    controller = control.controller
    controller.start()
    process, = control.factory.created
    stop_file = Path(process.env["RIN_CONTROL_STOP_FILE"])
    assert stop_file.is_absolute() and not stop_file.exists()
    unrelated = controller.data_dir / "keep.txt"
    unrelated.write_text("keep", encoding="utf-8")
    controller.stop()
    deadline = controller._stop_deadline
    controller.stop()
    assert stop_file.is_file() and process.terminated == 0
    assert controller._stop_deadline == deadline
    assert controller.snapshot()["status"] == "stopping"
    process.on_line("[CONTROL] capture_ready")
    assert controller.snapshot()["status"] == "stopping"
    process.returncode = 0
    controller._poll()
    assert process.released == 1 and process.terminated == 0
    assert not stop_file.parent.exists() and unrelated.read_text(encoding="utf-8") == "keep"
    assert controller.snapshot()["status"] == "stopped"
    assert controller.snapshot()["assistant_pid"] is None


def test_stop_timeout_terminates_only_owned_worker(control, monkeypatch):
    controller = control.controller
    clock = [100.0]
    monkeypatch.setattr(controller_module.time, "monotonic", lambda: clock[0])
    unrelated = FakeProcess("external", env={}, root=controller.root, on_line=lambda line: None)
    controller.start()
    assistant = control.factory.created[-1]
    controller.open_workshop()
    workshop = control.factory.created[-1]
    controller.stop()
    assert workshop.terminated == 1 and assistant.terminated == unrelated.terminated == 0
    clock[0] += 24
    controller._poll()
    assert assistant.terminated == 0
    clock[0] += 2
    controller._poll()
    assert assistant.terminated == assistant.released == 1
    assert unrelated.terminated == unrelated.released == 0
    assert controller.snapshot()["status"] == "stopped"


def test_saved_preferences_are_pending_until_restart_and_old_output_is_ignored(control):
    controller = control.controller
    controller.start()
    old = control.factory.created[-1]
    old.on_line("[CONTROL] capture_ready")
    active_spec = dict(controller.snapshot()["effective_stt"])
    settings = asdict(controller.settings) | {"stt_profile": "turbo", "input_device": "USB mic, MME",
                                               "output_device": "USB speaker, MME", "allow_cloud_transcription": True}
    assert controller.save_settings(settings)
    state = controller.snapshot()
    assert state["pending_restart"] and state["effective_stt"] == active_spec
    assert old.env["RIN_LOCAL_WHISPER_MODEL"] == "small"
    assert old.env["RIN_ALLOW_CLOUD_FALLBACK"] == "0"
    controller.restart()
    assert len(control.factory.created) == 1 and Path(old.env["RIN_CONTROL_STOP_FILE"]).exists()
    old.returncode = 0
    controller._poll()
    new = control.factory.created[-1]
    assert new is not old and old.released == 1
    assert new.env["RIN_LOCAL_WHISPER_MODEL"] == "large-v3-turbo"
    assert new.env["RIN_LOCAL_WHISPER_BEAM"] == "5"
    assert new.env["RIN_INPUT_DEVICE"] == "USB mic, MME"
    assert new.env["RIN_OUTPUT_DEVICE"] == "USB speaker, MME"
    assert new.env["RIN_ALLOW_CLOUD_FALLBACK"] == "1"
    assert not controller.snapshot()["pending_restart"]
    logs = list(control.logs)
    old.on_line("[CONTROL] capture_ready")
    old.on_line('[CONTROL] stt={"mode":"cloud","model":"stale-cloud"}')
    assert control.logs == logs and controller.snapshot()["status"] == "starting"
    assert controller.snapshot()["effective_stt"]["model"] == "large-v3-turbo"
    new.on_line("[CONTROL] capture_ready")
    assert controller.snapshot()["status"] == "running"


def test_active_custom_spec_does_not_change_when_environment_changes(control):
    controller = control.controller
    controller.start()
    old = control.factory.created[-1]
    control.env["RIN_LOCAL_WHISPER_MODEL"] = "large-v3"
    assert controller.snapshot()["effective_stt"]["model"] == "small"
    controller.restart()
    old.returncode = 0
    controller._poll()
    assert controller.snapshot()["effective_stt"]["model"] == "large-v3"
    assert control.factory.created[-1].env["RIN_LOCAL_WHISPER_MODEL"] == "large-v3"


def test_partial_preferences_preserve_audio_routes_and_none_selects_default(control):
    controller = control.controller
    assert controller.save_settings({"input_device": "USB mic, MME", "output_device": "USB speaker, MME"})
    assert controller.save_settings({"stt_profile": "turbo"})
    assert controller.settings.input_device == "USB mic, MME"
    assert controller.settings.output_device == "USB speaker, MME"
    assert controller.save_settings({"input_device": None})
    assert controller.settings.input_device == "" and controller.settings.output_device == "USB speaker, MME"


def test_cloud_fallback_status_restores_original_local_model_after_recovery(control):
    controller = control.controller
    controller.start()
    process = control.factory.created[-1]
    process.on_line('[CONTROL] stt={"mode":"cloud","model":"gpt-transcribe"}')
    cloud = controller.snapshot()
    assert cloud["effective_stt"]["model"] == "gpt-transcribe"
    assert "Cloud" in cloud["effective_stt"]["label"]
    process.on_line('[CONTROL] stt={"mode":"local","device":"cpu"}')
    local = controller.snapshot()
    assert local["effective_stt"]["model"] == "small"
    assert local["effective_stt"]["device"] == "cpu"
    assert "small" in local["effective_stt"]["label"] and "CPU" in local["effective_stt"]["label"]
    assert local["observed_stt"] == {"mode": "local", "device": "cpu"}


@pytest.mark.parametrize("payload", ["null", "[]", '"text"', "{invalid json", '{"mode":"unknown"}'])
def test_malformed_stt_status_cannot_change_session_or_crash_ui(control, payload):
    controller = control.controller
    controller.start()
    before = controller.snapshot()
    # Call the slot directly so exceptions cannot be swallowed by Qt's signal boundary.
    controller._on_line("assistant", controller._generation, "[CONTROL] stt=" + payload)
    after = controller.snapshot()
    assert after["status"] == before["status"]
    assert after["effective_stt"] == before["effective_stt"] and after["observed_stt"] is None


def test_calibration_requires_exclusive_capture_and_can_be_cancelled(control):
    controller = control.controller
    assert controller.calibrate()
    calibration = control.factory.created[-1]
    assert calibration.mode == "calibrate" and controller.snapshot()["calibrating"]
    assert not controller.calibrate() and not controller.start()
    assert len(control.factory.created) == 1
    controller.cancel_calibration()
    controller.cancel_calibration()
    assert calibration.terminated == 1 and not controller.snapshot()["calibrating"]
    assert controller.start()
    assert not controller.calibrate()
    assert len(control.factory.created) == 2
    assert any("Stop Rin" in error for error in control.errors)


def test_cancelled_calibration_cannot_deliver_results_into_next_measurement(control):
    controller = control.controller
    controller.calibrate()
    old = control.factory.created[-1]
    controller.cancel_calibration()
    controller.calibrate()
    current = control.factory.created[-1]
    logs = list(control.logs)
    old.on_line('[CONTROL_RESULT] {"calibration":{"stale":true}}')
    old.on_line("late microphone message")
    assert not control.results and control.logs == logs
    report = {"calibration": {"advice": ["Move closer"]}, "recorded_audio": False}
    current.on_line("[CONTROL_RESULT] " + json.dumps(report))
    assert control.results == [report]
    current.returncode = 0
    controller._poll()
    assert current.released == 1 and not controller.snapshot()["calibrating"]


@pytest.mark.parametrize("payload", ["null", "[]", "{invalid json"])
def test_invalid_calibration_payload_reports_error_instead_of_emitting_result(control, payload):
    controller = control.controller
    controller.calibrate()
    controller._on_line("calibrate", controller._calibration_generation, "[CONTROL_RESULT] " + payload)
    assert not control.results and len(control.errors) == 1
    assert "measurement result" in control.errors[0]


def test_stopped_workshop_does_not_deliver_stale_output(control):
    controller = control.controller
    assert controller.open_workshop() and controller.open_workshop()
    assert len(control.factory.created) == 1
    old = control.factory.created[-1]
    controller.stop()
    assert old.terminated == 1
    controller.open_workshop()
    current = control.factory.created[-1]
    logs = list(control.logs)
    old.on_line("late old workshop log")
    assert control.logs == logs
    current.on_line("new workshop ready")
    assert control.logs[-1] == "[Workshop] new workshop ready"


@pytest.mark.parametrize("exit_code,status", [(0, "stopped"), (1, "error")])
def test_assistant_exit_releases_session_and_closes_owned_workshop(control, exit_code, status):
    controller = control.controller
    controller.start()
    assistant = control.factory.created[-1]
    controller.open_workshop()
    workshop = control.factory.created[-1]
    assistant.returncode = exit_code
    controller._poll()
    assert assistant.released == 1 and assistant.terminated == 0
    assert workshop.terminated == 1 and not controller.snapshot()["workshop_open"]
    assert controller.snapshot()["status"] == status
    assert controller.snapshot()["voice_state"] == "Microphone off"


def test_shutdown_cancels_measurement_and_workshop_and_rejects_future_starts(control):
    controller = control.controller
    controller.calibrate()
    controller.open_workshop()
    owned = list(control.factory.created)
    controller.shutdown()
    controller.shutdown()
    assert all(process.terminated == 1 for process in owned)
    assert len(control.shutdowns) == 1
    assert not controller.start() and not controller.calibrate() and not controller.open_workshop()
    owned[0].on_line('[CONTROL_RESULT] {"calibration":{"stale":true}}')
    assert not control.results


def test_shutdown_waits_for_assistant_and_cancels_pending_restart(control):
    controller = control.controller
    controller.start()
    assistant = control.factory.created[-1]
    controller.restart()
    controller.shutdown()
    assert not control.shutdowns and assistant.terminated == 0
    assistant.returncode = 0
    controller._poll()
    assert control.shutdowns == [True] and len(control.factory.created) == 1
    assert not controller.timer.isActive()


class FakeCameraProgram:
    def __init__(self, folder, *, on_line):
        self.folder, self.returncode, self.asked_to_stop, self.terminated = folder, None, 0, 0

    def poll(self):
        return self.returncode

    def ask_to_stop(self):
        self.asked_to_stop += 1

    def terminate(self):
        self.terminated += 1
        self.returncode = -9

    def release(self):
        pass


def test_the_room_camera_starts_with_the_app_where_one_is_set_up_and_closes_with_it(control, tmp_path):
    # No camera project named: opening the app starts nothing and shows no camera.
    control.controller.initialize()
    assert control.controller.camera.snapshot()["available"] is False and not control.controller.camera.active

    project = tmp_path / "Camera Project"
    (project / "integrations" / "rin").mkdir(parents=True)
    (project / "integrations" / "rin" / "rin_perception_tools.py").write_text("", encoding="utf-8")
    (project / "config").mkdir()
    (project / "config" / "server_token.txt").write_text("t" * 40, encoding="utf-8")
    control.env["RIN_PERCEPTION_HOME"] = str(project)
    data = tmp_path / "with-camera"
    controller = controller_module.Controller(root=tmp_path, data_dir=data, process_factory=control.factory)
    controller.timer.stop()
    programs, shutdowns = [], []
    camera = controller.camera
    camera._process_factory = lambda folder, **kwargs: programs.append(FakeCameraProgram(folder, **kwargs)) or programs[-1]
    camera._ask = lambda *args, **kwargs: None
    controller.shutdown_complete.connect(lambda: shutdowns.append(True))
    try:
        assert camera.snapshot()["available"] is True and controller.settings.camera_on_launch
        controller.initialize()
        camera.timer.stop()
        wait_for(control.app, lambda: len(programs) == 1)
        assert programs[0].folder == project and camera.active
        controller.stop_all()                                   # "Stop all" turns the camera off as well
        assert programs[0].asked_to_stop == 1
        programs[0].returncode = 0
        camera.poll()
        assert not camera.active and camera.snapshot()["status"] == "off"
        # Turned on again, the app does not finish closing until the camera program has gone.
        camera.start()
        wait_for(control.app, lambda: len(programs) == 2)
        controller.shutdown()
        assert programs[1].asked_to_stop == 1 and not shutdowns
        programs[1].returncode = 0
        camera.poll()
        wait_for(control.app, lambda: shutdowns == [True])
        # With the preference off, the next opening leaves the camera alone.
        data.mkdir(exist_ok=True)
        (data / "settings.json").write_text(json.dumps({"camera_on_launch": False}), encoding="utf-8")
        later = controller_module.Controller(root=tmp_path, data_dir=data, process_factory=control.factory)
        later.timer.stop()
        later.camera._process_factory = camera._process_factory
        later.camera._ask = camera._ask
        later.initialize()
        control.app.processEvents()
        assert len(programs) == 2 and later.camera.snapshot()["status"] == "off"
        # Nor does a screenshot of the window (python -m rin_app --capture) switch a camera on.
        later.save_settings({"camera_on_launch": True})
        later.initialize(camera=False)
        control.app.processEvents()
        assert len(programs) == 2 and later.camera.snapshot()["status"] == "off"
        later.emergency_close()
        later.operations_timer.stop()
        later.deleteLater()
    finally:
        controller.timer.stop()
        controller.emergency_close()
        controller.deleteLater()
        control.app.processEvents()


def test_start_failure_redacts_credentials_and_cleans_session(control):
    controller = control.controller

    def fail(*args, **kwargs):
        raise OSError("Cannot start: " + control.env["OPENAI_API_KEY"])

    controller.process_factory = fail
    assert not controller.start()
    assert controller.snapshot()["status"] == "error"
    assert controller.snapshot()["voice_state"] == "Microphone off"
    assert control.env["OPENAI_API_KEY"] not in control.errors[-1]
    assert "[redacted]" in control.errors[-1]
    assert not list((controller.data_dir / "sessions").iterdir())


def test_logs_redact_environment_credentials_and_unknown_bearer_tokens(control):
    controller = control.controller
    controller.start()
    process = control.factory.created[-1]
    process.on_line("key=" + control.env["OPENAI_API_KEY"] + " token=" + control.env["SERVICE_TOKEN"])
    process.on_line("Authorization: Bearer additional-secret-not-in-environment")
    rendered = "\n".join(control.logs)
    for secret in (control.env["OPENAI_API_KEY"], control.env["SERVICE_TOKEN"], "additional-secret-not-in-environment"):
        assert secret not in rendered
    assert rendered.count("[redacted]") == 3


def test_invalid_existing_beam_does_not_crash_snapshot_or_settings_ui(control):
    control.env["RIN_LOCAL_WHISPER_BEAM"] = "not-an-integer"
    assert control.controller.snapshot()["effective_stt"]["beam"] == "not-an-integer"
    assert control.controller.start()
    assert control.factory.created[-1].env["RIN_LOCAL_WHISPER_BEAM"] == "not-an-integer"
    assert control.controller.snapshot()["effective_stt"]["model"] == "small"


def test_invalid_preferences_are_rejected_without_changing_saved_or_active_settings(control):
    controller = control.controller
    before = controller.settings
    assert not controller.save_settings({"allow_cloud_transcription": "true"})
    assert not controller.save_settings({"OPENAI_API_KEY": "do-not-save-this-secret"})
    assert controller.settings == before and not (controller.data_dir / "settings.json").exists()
    assert len(control.errors) == 2


def device_entry(index, name, direction):
    return {"index": index, "name": name, "host_api": "Test API", "selector": f"{name}, Test API", "channels": 1,
            "default_sample_rate": 48000, "system_default": False, "direction": direction}


def launch_time_audio(queries):
    """The app's own PortAudio view: frozen at the devices present when the app opened."""
    devices = [{"index": 0, "name": "Old mic", "hostapi": 0, "max_input_channels": 1, "default_samplerate": 48000},
               {"index": 1, "name": "Old speaker", "hostapi": 0, "max_output_channels": 2, "default_samplerate": 48000}]

    def query_devices(*args, **kwargs):
        queries.append(kwargs)
        return devices[kwargs["kind"] == "output"] if kwargs else devices

    return SimpleNamespace(query_devices=query_devices, query_hostapis=lambda: [{"name": "Test API"}],
                           default=SimpleNamespace(device=[0, 1]), check_input_settings=lambda **kwargs: None,
                           check_output_settings=lambda **kwargs: None)


def test_refresh_lists_devices_in_a_fresh_process_so_one_plugged_in_later_appears(control, monkeypatch):
    controller, queries = control.controller, []
    monkeypatch.setitem(sys.modules, "sounddevice", launch_time_audio(queries))
    assert controller.save_settings({"input_device": "Old mic, Test API"})
    control.factory.audio_report = {
        "inputs": [device_entry(0, "Old mic", "input"), device_entry(2, "New headset", "input")],
        "outputs": [device_entry(1, "Old speaker", "output"), device_entry(3, "New headset", "output")],
        "error": None, "output_error": None}
    assert controller.refresh_devices()
    wait_for(control.app, lambda: not controller._devices_busy)
    state = controller.snapshot()
    assert [item["id"] for item in state["input_devices"]] == ["", "Old mic, Test API", "New headset, Test API"]
    assert [item["id"] for item in state["output_devices"]] == ["", "Old speaker, Test API", "New headset, Test API"]
    check, = control.factory.audio_checks
    assert check.env["RIN_INPUT_DEVICE"] == "Old mic, Test API" and check.env["RIN_OUTPUT_DEVICE"] == ""
    assert check.terminated == 1                         # nothing of the check is left running
    assert not queries and not control.factory.created   # the stale in-process list was never consulted
    assert not any("could not rescan" in line for line in control.logs)


@pytest.mark.parametrize("failure", ["hangs", "[CONTROL_RESULT] {not json", '[CONTROL_RESULT] {"inputs": null}', "no result"])
def test_refresh_falls_back_to_the_apps_own_list_when_the_fresh_check_fails(control, monkeypatch, failure):
    controller, queries = control.controller, []
    monkeypatch.setitem(sys.modules, "sounddevice", launch_time_audio(queries))
    monkeypatch.setattr(controller_module, "AUDIO_CHECK_SECONDS", 0.05)
    control.factory.audio_report = failure
    assert controller.refresh_devices()
    assert not controller.refresh_devices()              # one check at a time
    wait_for(control.app, lambda: not controller._devices_busy)
    assert [item["id"] for item in controller.snapshot()["input_devices"]] == ["", "Old mic, Test API"]
    assert queries and control.factory.audio_checks[0].terminated == 1
    assert any("could not rescan" in line for line in control.logs) and not control.errors


def test_only_what_the_voice_session_read_at_start_asks_for_a_restart(control):
    controller = control.controller
    controller.start()
    for applied_at_once in ({"liveliness": "calm"}, {"desktop_on_launch": True}, {"camera_on_launch": False}):
        assert controller.save_settings(applied_at_once)
        assert not controller.snapshot()["pending_restart"]
        assert control.logs[-1] == "Preferences saved."
    assert controller.save_settings({"chattiness": "chatty"})
    assert controller.snapshot()["pending_restart"] and "until restarted" in control.logs[-1]
    assert controller.save_settings({"chattiness": "normal"})      # back to what the session is using
    assert not controller.snapshot()["pending_restart"]


def test_an_unknown_or_bad_saved_preference_does_not_cost_the_rest(control, tmp_path):
    data = tmp_path / "older-version"
    data.mkdir()
    (data / "settings.json").write_text(json.dumps({
        "input_device": "USB mic, MME", "output_device": "USB speaker, MME", "stt_profile": "turbo",
        "chattiness": "talkative", "a_setting_from_another_version": True}), encoding="utf-8")
    controller = controller_module.Controller(root=tmp_path, data_dir=data, process_factory=control.factory)
    controller.timer.stop()
    try:
        assert controller._settings_error is None
        assert controller.settings == preferences.AppSettings(input_device="USB mic, MME", output_device="USB speaker, MME",
                                                              stt_profile="turbo")
        assert controller.save_settings({"liveliness": "calm"})     # the next save keeps them too
        saved = json.loads((data / "settings.json").read_text(encoding="utf-8"))
        assert saved["input_device"] == "USB mic, MME" and saved["stt_profile"] == "turbo"
        assert saved["chattiness"] == "normal" and "a_setting_from_another_version" not in saved
    finally:
        controller.emergency_close()
        controller.deleteLater()
