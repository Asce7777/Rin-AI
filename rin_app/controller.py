"""Nonblocking desktop orchestration for Rin: voice session, Discord worker, workshop, diagnostics.

Job applications have their own small controller (``rin_app.jobs``), exposed here as ``.jobs``.
"""
from __future__ import annotations

from dataclasses import asdict
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import uuid

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from . import settings as preferences
from .body import BodyController
from .camera import CameraController
from .chat import ChatController
from .jobs import JobsController
from .processes import ManagedProcess
from .studio import StudioController

# Closing the app waits this long for the Discord worker to finish what it is doing, then ends it.
TASK_SHUTDOWN_SECONDS = 30.0
# A fresh process lists the audio devices; past this the app falls back to its own (older) list.
AUDIO_CHECK_SECONDS = 15.0


class Controller(QObject):
    state_changed = Signal(dict)
    log_line = Signal(str)
    diagnostics_ready = Signal(dict)
    operations_changed = Signal(dict)
    error = Signal(str)
    shutdown_complete = Signal()
    _worker_line = Signal(str, str, str)
    _devices_finished = Signal(dict)
    _diagnostic_finished = Signal(dict)
    _operations_finished = Signal(dict)

    def __init__(self, *, root=preferences.ROOT, data_dir=None, process_factory=ManagedProcess,
                 assistant_mode="assistant", parent=None):
        super().__init__(parent)
        self.root = Path(root)
        self.data_dir = Path(data_dir) if data_dir else self.root / ".rin"
        self.process_factory, self.assistant_mode = process_factory, assistant_mode
        self._settings_error = None
        try:
            self.settings = preferences.load_settings(self.data_dir / "settings.json", self.root)
        except (ValueError, OSError, TypeError) as exc:
            self.settings = preferences.initial_settings(self.root)
            self._settings_error = f"Saved preferences could not be read. Existing configuration is available: {exc}"
        self.active_settings = None
        self._assistant = self._workshop = self._calibration = None
        self._tasks = None
        self._task_session = None
        self._task_generation = None
        self._task_stop_requested = False
        self._task_stop_deadline = 0.0     # set only while the app is closing
        self._operations_busy = False
        self._operations = {}
        self.jobs = JobsController(self.root, parent=self)
        # Rin's video studio (the Studio page); its work runs in its own background worker.
        self.studio = StudioController(self.root, parent=self)
        # Typed conversation with Rin (the Chat page); it shares the local model with voice.
        self.chat = ChatController(self.root, process_factory=process_factory,
                                   voice_running=lambda: self._assistant is not None, parent=self)
        self.chat.log_line.connect(self._log)
        self.chat.stopped.connect(self._complete_shutdown)
        self.chat.changed.connect(lambda _state: self._emit())
        # Rin on the desktop without a voice session (the Dashboard's model panel).
        self.body = BodyController(self.root, settings=lambda: self.settings, process_factory=process_factory,
                                   voice_running=lambda: self._assistant is not None, parent=self)
        self.body.log_line.connect(self._log)
        self.body.stopped.connect(self._complete_shutdown)
        # Her room camera (the Dashboard's camera strip); there is one only where .env names its folder.
        self.camera = CameraController(self.root, parent=self)
        self.camera.log_line.connect(self._log)
        self.camera.stopped.connect(self._complete_shutdown)
        self._session = None
        self._generation = ""
        self._calibration_generation = self._workshop_generation = None
        self._effective_spec = None
        self._configured_spec = None
        self._local_spec = None
        self._observed_stt = None
        self._closing = self._restart = self._stop_requested = False
        self._stop_deadline = 0.0
        self._devices_busy = self._diagnostics_busy = False
        env = preferences.environment_values(self.root)
        self._secrets = [v for k, v in env.items() if len(v) >= 8 and any(word in k.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD"))]
        self._state = {"status": "stopped", "detail": "Ready when you are. Start Rin to open her voice session and desktop avatar.",
                       "voice_state": "Microphone off", "avatar_state": "Not running", "input_devices": [], "output_devices": [],
                       "task_status": "unknown", "task_detail": "Checking whether Discord is connected…",
                       "discord_connection": "unverified"}
        self._worker_line.connect(self._on_line)
        self._devices_finished.connect(self._on_devices)
        self._diagnostic_finished.connect(self._on_diagnostics)
        self._operations_finished.connect(self._on_operations)
        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self._poll)
        self.timer.start()
        self.operations_timer = QTimer(self)
        self.operations_timer.setInterval(5000)
        self.operations_timer.timeout.connect(self.refresh_operations)

    def initialize(self, *, camera=True):
        self.refresh_operations()
        self.operations_timer.start()
        self.jobs.start()
        self.studio.start()
        if self.settings.desktop_on_launch:
            self.body.start()
        if camera and self.settings.camera_on_launch:
            self.camera.start()                 # does nothing where no camera is set up
        if self._settings_error:
            self.error.emit(self._settings_error)

    def snapshot(self):
        state = dict(self._state)
        if self._effective_spec is None and self._configured_spec is None:
            self._configured_spec = preferences.effective_stt(self.settings, self.root)
        state.update(settings=asdict(self.settings),
                     profiles=[{"id": key, **value} for key, value in preferences.PROFILES.items()],
                     effective_stt=self._effective_spec or self._configured_spec,
                     observed_stt=self._observed_stt,
                     pending_restart=self._restart_pending(self.settings),
                     workshop_open=self._workshop is not None,
                     calibrating=self._calibration is not None,
                     task_owned=self._tasks is not None,
                     chat_active=self.chat.active,
                     task_pid=self._tasks.pid if self._tasks else None,
                     assistant_pid=self._assistant.pid if self._assistant else None)
        return state

    def _restart_pending(self, settings):
        """True when the running voice session started with something these preferences change."""
        return self.active_settings is not None and preferences.needs_voice_restart(self.active_settings, settings)

    def _emit(self, **values):
        self._state.update(values)
        self.timer.setInterval(250 if any((self._assistant, self._tasks, self._workshop, self._calibration)) else 1000)
        self.state_changed.emit(self.snapshot())

    def _redact(self, text):
        for value in self._secrets:
            text = text.replace(value, "[redacted]")
        return re.sub(r"(?i)(Authorization:\s*Bearer\s+)\S+", r"\1[redacted]", text)

    def _log(self, text):
        self.log_line.emit(self._redact(str(text)))

    def _start_worker(self, mode, env, *, generation=""):
        return self.process_factory(mode, env=env, root=self.root,
                                    on_line=lambda line: self._worker_line.emit(mode, generation, line))

    @Slot()
    def start_tasks(self):
        """Start the Discord worker (bot + named automations); an external one stays external."""
        if self._closing or self._tasks:
            return False
        from autonomy.runtime_status import runtime_status
        observed = runtime_status(self.root)
        if observed["worker_running"] is not False:
            self._apply_runtime(observed)
            if observed["worker_running"] is None:
                self.error.emit("Could not verify whether Discord is already running. Try again in a moment.")
            return False
        try:
            self._task_generation = uuid.uuid4().hex
            self._task_session = self.data_dir / "sessions" / ("tasks-" + self._task_generation)
            self._task_session.mkdir(parents=True)
            env = preferences.environment_values(self.root)
            env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", RIN_AUTOMATION_ENABLED="1",
                       RIN_TASK_STOP_FILE=str(self._task_session / "stop"),
                       RIN_SCREEN_AWARENESS_ENABLED="0", RIN_SCREEN_AWARENESS_IN_DISCORD="0",
                       RIN_SCREEN_GAME_MODE="0")
            # Passive desktop awareness belongs to the assistant session. The task
            # worker reuses Discord, but must not inherit its automatic capture.
            self._task_stop_requested = False
            self._task_stop_deadline = 0.0
            self._tasks = self._start_worker("tasks", env, generation=self._task_generation)
            self._emit(task_status="starting", task_detail="Connecting Rin to Discord…", discord_connection="connecting")
            self._log("Starting the Discord worker. Automatic desktop screen capture is disabled for it. Voice and the desktop avatar are controlled separately.")
            self.refresh_operations()
            return True
        except Exception as exc:
            self._tasks = None
            self._clean_task_session()
            self._emit(task_status="error", task_detail="The Discord worker could not start.", discord_connection="unverified")
            self.error.emit(self._redact(str(exc)))
            return False

    @Slot()
    def stop_tasks(self):
        if not self._tasks:
            if self._state.get("task_status") == "external":
                self._log("Discord is running from a separate window. Stop it there (Ctrl+C).")
            return False
        if self._closing and not self._task_stop_deadline:
            # Stop Discord waits for the operation in hand, however long. Closing the app cannot:
            # the window is already greyed out, so the worker gets a deadline like the voice session's.
            self._task_stop_deadline = time.monotonic() + TASK_SHUTDOWN_SECONDS
        if not self._task_stop_requested:
            try:
                (self._task_session / "stop").touch()
            except OSError:
                self.error.emit("The stop request could not be saved. Discord remains connected.")
                return False
            self._task_stop_requested = True
            self._emit(task_status="stopping", task_detail="Finishing the active operation and disconnecting…")
            self._log("Discord stop requested. Waiting for the current operation to finish.")
        return True

    @Slot()
    def start_all(self):
        if self._closing:
            return False
        tasks = bool(self._tasks) or self.start_tasks() or self._state.get("task_status") == "external"
        voice = bool(self._assistant) or self.start()
        return bool(tasks and voice)

    @Slot()
    def stop_all(self):
        self.stop_tasks()
        self.chat.stop()
        self.body.stop()
        self.camera.stop()
        self.stop()

    def _clean_task_session(self):
        if self._task_session and self._task_session.parent == self.data_dir / "sessions":
            try:
                (self._task_session / "stop").unlink(missing_ok=True)
                self._task_session.rmdir()
            except OSError:
                pass
        self._task_session = None

    @Slot(bool)
    def set_dashboard_visible(self, visible):
        self.operations_timer.setInterval(5000 if visible else 20000)
        self.jobs.set_visible(bool(visible))
        if visible and not self._closing:
            self.refresh_operations()

    @Slot()
    def refresh_operations(self):
        """One bounded read at a time, off the Qt thread; no models or browser."""
        if self._operations_busy or self._closing:
            return False
        self._operations_busy = True

        def work():
            try:
                from .operations import collect_snapshot
                report = collect_snapshot(self.root)
            except Exception as exc:
                # Path/OS errors can contain personal values. Only show the type.
                report = {"warnings": [f"Discord status unavailable ({type(exc).__name__}). Retrying."], "captured_at": None,
                          "runtime": {"worker_running": None, "worker_status": "unknown", "discord_connection": "unverified"}}
            try:
                # The dashboard's "This computer" readout; a failed probe just leaves dashes.
                from runtime.vitals import read_vitals
                report["vitals"] = read_vitals(cpu_sample_seconds=0.2)
            except Exception:
                report["vitals"] = {}
            self._operations_finished.emit(report)
        threading.Thread(target=work, name="rin-operations-read", daemon=True).start()
        return True

    def _apply_runtime(self, runtime):
        if not runtime:
            return
        connection = runtime.get("discord_connection", "unverified")
        values = {"discord_connection": connection}
        if self._tasks:
            if self._task_stop_requested:
                values.update(task_status="stopping", task_detail="Finishing the active operation before stopping…")
            elif runtime.get("worker_running") is True:
                values.update(task_status="running", task_detail="Discord connected. Rin answers there and runs her named automations."
                              if connection == "connected" else "Worker running. Discord: " + connection + ".")
            elif runtime.get("worker_running") is None:
                values.update(task_status="unknown", task_detail="The Discord worker is open, but its health could not be read yet.")
        elif runtime.get("worker_running") is True:
            values.update(task_status="external", task_detail="Discord is running from a separate window. Stop it there.")
        elif runtime.get("worker_running") is False:
            if self._state.get("task_status") != "error":
                values.update(task_status="stopped", task_detail="Discord is off. Start it to chat with Rin from your phone or server.")
        else:
            values.update(task_status="unknown", task_detail="Discord status is unavailable right now.")
        self._emit(**values)

    @Slot(dict)
    def _on_operations(self, report):
        self._operations_busy = False
        if self._closing:
            return
        self._operations = report
        # Refresh configured environment periodically, not on every status signal.
        self._configured_spec = None
        self._apply_runtime(report.get("runtime", {}))
        self.operations_changed.emit(report)

    @Slot()
    def start(self):
        if self._closing or self._assistant:
            return False
        if self._calibration:
            self.error.emit("Finish or cancel the microphone measurement before starting Rin.")
            return False
        try:
            self._generation = uuid.uuid4().hex
            self._session = self.data_dir / "sessions" / self._generation
            self._session.mkdir(parents=True)
            self.active_settings = self.settings
            self._effective_spec = preferences.effective_stt(self.settings, self.root)
            self._local_spec = dict(self._effective_spec)
            self._observed_stt = None
            env = preferences.runtime_environment(self.settings, root=self.root, stop_file=self._session / "stop")
            if self.body.active:
                # She is already out, owned by the app: the voice session joins that body and
                # leaves it running when it ends.
                env["RIN_AVATAR_ADOPT_EXISTING"] = "0"
            self._stop_requested = False
            self._emit(status="starting", detail="Loading local speech and assistant services…", voice_state="Starting", avatar_state="Starting" if self.settings.show_avatar else "Disabled")
            self._assistant = self._start_worker(self.assistant_mode, env, generation=self._generation)
            self._log("Starting Rin. Voice capture begins when her local services are ready.")
            self.chat.voice_changed(True)
            self.body.voice_changed(True)
            self._emit()
            return True
        except Exception as exc:
            self.active_settings = None
            self._effective_spec = None
            self._assistant = None
            self._clean_session()
            self._emit(status="error", detail="Rin could not start.", voice_state="Microphone off", avatar_state="Not running")
            self.error.emit(self._redact(str(exc)))
            return False

    @Slot()
    def stop(self):
        self._restart = False
        self._stop_workshop()
        self.cancel_calibration()
        if not self._assistant:
            self._emit(status="stopped", detail="Rin is stopped.", voice_state="Microphone off", avatar_state="Not running")
            self._complete_shutdown()
            return
        if not self._stop_requested:
            self._stop_requested = True
            self._stop_deadline = time.monotonic() + 25
            (self._session / "stop").touch()
            self._log("Stopping Rin and her avatar; finishing session cleanup…")
            self._emit(status="stopping", detail="Closing voice, avatar and session services…", voice_state="Stopping", avatar_state="Closing")

    @Slot()
    def restart(self):
        if self._closing:
            return
        if not self._assistant:
            self.start()
            return
        self.stop()
        self._restart = True

    @Slot()
    def shutdown(self):
        if self._closing:
            return
        self._closing = True
        self.operations_timer.stop()
        self.jobs.shutdown()
        self.studio.shutdown()
        self.chat.shutdown()
        self.body.shutdown()
        self.camera.shutdown()
        self.stop_all()

    def emergency_close(self):
        """Last resort on OS/app exit; handles only workers this instance owns."""
        self.operations_timer.stop()
        self.jobs.shutdown()
        self.studio.shutdown()
        self.chat.emergency_close()
        self.body.emergency_close()
        self.camera.emergency_close()
        for child in (self._assistant, self._workshop, self._calibration, self._tasks):
            if child:
                child.terminate()
        self._assistant = self._workshop = self._calibration = None
        self._tasks = None

    def _complete_shutdown(self):
        if (self._closing and self._assistant is None and self._workshop is None and self._calibration is None
                and self._tasks is None and not self.chat.active and not self.body.active
                and not self.camera.active):
            self.timer.stop()
            self.operations_timer.stop()
            self.shutdown_complete.emit()

    def _clean_session(self):
        if self._session and self._session.parent == self.data_dir / "sessions":
            try:
                (self._session / "stop").unlink(missing_ok=True)
                self._session.rmdir()
            except OSError:
                pass
        self._session = None

    @Slot()
    def _poll(self):
        if self._tasks:
            code = self._tasks.poll()
            forced = False
            if code is None and self._task_stop_deadline and time.monotonic() >= self._task_stop_deadline:
                self._log("Shutdown timeout reached; closing the Discord worker without waiting for its current operation.")
                self._tasks.terminate()
                code, forced = self._tasks.poll(), True
            if code is not None:
                self._tasks.release()
                self._tasks = None
                self._task_generation = None
                self._task_stop_deadline = 0.0
                normal = code == 0 or forced
                self._clean_task_session()
                self._emit(task_status="stopped" if normal else "error", discord_connection="unverified",
                           task_detail="Discord is off." if normal else f"The Discord worker ended unexpectedly (exit {code}). See Activity for details.")
                self._log(f"Discord worker ended (exit {code}).")
                self.refresh_operations()
        if self._assistant:
            code = self._assistant.poll()
            if code is None and self._stop_requested and time.monotonic() >= self._stop_deadline:
                self._log("Cleanup timeout reached; closing only this Rin session's remaining processes.")
                self._assistant.terminate()
                code = self._assistant.poll()
            if code is not None:
                self._assistant.release()
                self._assistant = None
                self.chat.voice_changed(False)
                self.body.voice_changed(False)
                self._stop_workshop()
                normal = self._stop_requested or code == 0
                self.active_settings = None
                self._effective_spec = None
                self._observed_stt = None
                self._clean_session()
                self._emit(status="stopped" if normal else "error", detail="Rin is stopped." if normal else f"Rin stopped unexpectedly (exit {code}). See Activity for details.",
                           voice_state="Microphone off", avatar_state="Not running")
                self._log(f"Rin session ended (exit {code}). Owned avatar processes have closed.")
                restart, self._restart = self._restart, False
                if restart and not self._closing:
                    self.start()
        if self._workshop and self._workshop.poll() is not None:
            self._workshop.release()
            self._workshop = None
            self._emit()
        if self._calibration and self._calibration.poll() is not None:
            code = self._calibration.poll()
            self._calibration.release()
            self._calibration = None
            self._emit()
            if code:
                self.error.emit("Microphone measurement ended with an error. See Activity for device details.")
        self._complete_shutdown()

    @Slot(str, str, str)
    def _on_line(self, mode, generation, line):
        if mode == "tasks":
            if generation != self._task_generation:
                return
            self._log("[Discord] " + line)
            return
        if mode == "calibrate":
            if generation != self._calibration_generation or self._closing:
                return
            if line.startswith("[CONTROL_RESULT] "):
                try:
                    report = json.loads(line[len("[CONTROL_RESULT] "):])
                    if not isinstance(report, dict):
                        raise ValueError("Expected an object")
                    self.diagnostics_ready.emit(report)
                    self._log("Microphone measurement complete. Results are shown in Activity.")
                except ValueError:
                    self.error.emit("Could not read the microphone measurement result.")
            else:
                self._log("[Microphone] " + line)
            return
        if mode == "workshop" and generation != self._workshop_generation:
            return
        if mode == self.assistant_mode and generation != self._generation:
            return
        self._log(line if mode == self.assistant_mode else f"[Workshop] {line}")
        if mode != self.assistant_mode or not self._assistant or self._stop_requested:
            return
        match = re.fullmatch(r"\[CONTROL\] phase=(idle|listening|processing|speaking|sleeping)", line.strip())
        phase = match.group(1) if match else None
        if phase:
            labels = {"sleeping": "Waiting for wake word", "idle": "Ready", "listening": "Listening", "processing": "Thinking", "speaking": "Speaking"}
            self._emit(voice_state=labels[phase])
        elif line.strip() == "[CONTROL] capture_ready":
            self._emit(status="running", detail="Rin is running. Stop or close this window to end the session.")
        elif line.startswith("[CONTROL] lifecycle probe ready"):
            self._emit(status="running", detail="Lifecycle test ready", voice_state="Test · no microphone")
        if line.startswith("[CONTROL] stt="):
            try:
                actual = json.loads(line[len("[CONTROL] stt="):])
                if isinstance(actual, dict) and actual.get("mode") in {"local", "cloud"}:
                    self._observed_stt = actual
                    if actual["mode"] == "cloud":
                        self._effective_spec = {**(self._effective_spec or {}), **actual, "label": "Cloud transcription · " + str(actual.get("model", ""))}
                    elif self._local_spec:
                        self._effective_spec = {**self._local_spec, "mode": "local", "device": actual.get("device", "unknown"),
                                                "label": "Local · " + str(self._local_spec.get("model", "")) + " · " + str(actual.get("device", "unknown")).upper()}
                    self._emit()
            except (ValueError, TypeError):
                pass
        if line.startswith("[STT ERROR]") or line.startswith("[AUDIO ERROR]"):
            self._emit(voice_state="Needs attention", detail="Audio or recognition needs attention. See Activity for details; Stop ends the session.")
        if line.startswith("[AVATAR]") and ("desktop ready" in line or "connected" in line.lower()):
            self._emit(avatar_state="On desktop")
        elif line.startswith("[AVATAR]") and ("failed" in line or "skipped" in line):
            self._emit(avatar_state="Needs attention")

    @Slot(dict)
    def save_settings(self, values):
        try:
            values = dict(values)
            for key in ("input_device", "output_device"):
                if key in values and values[key] is None:
                    values[key] = ""
            settings = preferences.AppSettings.from_mapping(asdict(self.settings) | values)
            preferences.save_settings(settings, self.data_dir / "settings.json")
            changed = settings.liveliness != self.settings.liveliness
            self.settings = settings
            self._configured_spec = None
            if changed:
                self.body.set_liveliness(settings.liveliness)   # takes effect at once if she is out
            self._emit()
            self._log("Preferences saved. The running voice session keeps its current settings until restarted."
                      if self._restart_pending(settings) else "Preferences saved.")
            return True
        except (ValueError, TypeError, OSError) as exc:
            self.error.emit(str(exc))
            return False

    def _collect_audio(self):
        import sounddevice as sd
        from scripts.check_rin_audio import device_report
        from audio.devices import parse_audio_device
        return device_report(sd, parse_audio_device(self.settings.input_device), parse_audio_device(self.settings.output_device))

    def _collect_audio_fresh(self, settings):
        """The device list from a new process (``rin_app.worker audio-check``).

        PortAudio lists devices once per process, so this app's own list never gains a headset
        plugged in after it opened. Runs on a worker thread; raises when no list came back in time.
        """
        env = preferences.environment_values(self.root)
        env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                   RIN_INPUT_DEVICE=settings.input_device, RIN_OUTPUT_DEVICE=settings.output_device)
        lines = []
        process = self.process_factory("audio-check", env=env, root=self.root, on_line=lines.append)
        try:
            deadline = time.monotonic() + AUDIO_CHECK_SECONDS
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if process.poll() is None:
                raise TimeoutError("the device check took too long")
            reader = getattr(process, "reader", None)
            if reader is not None:
                reader.join(2)                      # its last line may still be on the way
        finally:
            process.terminate()
        for line in reversed(lines):
            if line.startswith("[CONTROL_RESULT] "):
                report = json.loads(line[len("[CONTROL_RESULT] "):])
                if (isinstance(report, dict) and isinstance(report.get("inputs"), list)
                        and isinstance(report.get("outputs"), list)):
                    return report
        raise RuntimeError("the device check returned no list")

    @Slot()
    def refresh_devices(self):
        if self._devices_busy or self._closing:
            return False
        self._devices_busy = True
        settings = self.settings
        def work():
            try:
                result = self._collect_audio_fresh(settings)
            except Exception as fresh_error:
                # Still a usable list, but only as recent as when this app opened.
                try:
                    result = self._collect_audio()
                except Exception as exc:
                    result = {"error": str(exc), "inputs": [], "outputs": []}
                result["stale"] = type(fresh_error).__name__
            self._devices_finished.emit(result)
        threading.Thread(target=work, name="rin-device-list", daemon=True).start()
        return True

    @Slot(dict)
    def _on_devices(self, report):
        self._devices_busy = False
        choices = {}
        for direction in ("input", "output"):
            items = report.get(direction + "s", [])
            counts = {item["selector"]: sum(other["selector"] == item["selector"] for other in items) for item in items}
            choices[direction + "_devices"] = [{"id": "", "label": "Windows default"}] + [
                {"id": item["selector"] if counts[item["selector"]] == 1 else str(item["index"]),
                 "label": f"{item['name']} · {item['host_api']}" + (f" · #{item['index']}" if counts[item["selector"]] > 1 else "")}
                for item in items]
        self._emit(**choices)
        if report.get("stale"):
            self._log(f"Audio check: could not rescan devices ({report['stale']}); showing the list from when the app "
                      "opened. A device plugged in since then appears after Rin is reopened.")
        if report.get("error") or report.get("output_error"):
            self._log("Audio check: " + str(report.get("error") or report.get("output_error")))

    @Slot()
    def run_diagnostics(self):
        if self._diagnostics_busy or self._closing:
            return False
        self._diagnostics_busy = True
        def work():
            report = {"recorded_audio": False, "transcription": preferences.effective_stt(self.settings, self.root)}
            try:
                report["audio"] = self._collect_audio()
                report["packages"] = {name: importlib.metadata.version(name) for name in ("PySide6", "faster-whisper", "ctranslate2", "sounddevice")}
                spec = json.loads((self.root / "assets/rin/design/runtime-model.json").read_text(encoding="utf-8"))
                report["avatar"] = {key: spec[key] for key in ("name", "triangles", "joints", "runtime_color_size")}
                report["local_model_cached"] = bool(preferences.cached_model_path(report["transcription"]["model"], self.root))
                try:
                    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                                            capture_output=True, text=True, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    report["gpu_name_total_used_MiB"] = result.stdout.strip() if result.returncode == 0 else "GPU information unavailable"
                except (OSError, subprocess.TimeoutExpired):
                    report["gpu_name_total_used_MiB"] = "GPU information unavailable"
            except Exception as exc:
                report["error"] = self._redact(str(exc))
            self._diagnostic_finished.emit(report)
        threading.Thread(target=work, name="rin-diagnostics", daemon=True).start()
        return True

    @Slot(dict)
    def _on_diagnostics(self, report):
        self._diagnostics_busy = False
        self.diagnostics_ready.emit(report)

    @Slot()
    def open_workshop(self):
        if self._closing:
            return False
        if self._workshop and self._workshop.poll() is None:
            self._log("The 3D workshop is already open. Use its window to review Rin.")
            return True
        try:
            self._workshop_generation = uuid.uuid4().hex
            self._workshop = self._start_worker("workshop", preferences.runtime_environment(self.settings, root=self.root), generation=self._workshop_generation)
            self._log("Opening the full 3D workshop. It closes when you stop or quit Rin.")
            self._emit()
            return True
        except Exception as exc:
            self.error.emit(self._redact(str(exc)))
            return False

    def _stop_workshop(self):
        self._workshop_generation = None
        if self._workshop:
            self._workshop.terminate()
            self._workshop = None
            self._emit()

    @Slot()
    def calibrate(self):
        if self._closing or self._calibration:
            return False
        if self._assistant:
            self.error.emit("Stop Rin before measuring the microphone so only one capture session uses it.")
            return False
        try:
            self._log("Starting a local microphone level check: remain quiet for 4 seconds, then speak for 8 seconds. Audio is not saved or uploaded.")
            self._calibration_generation = uuid.uuid4().hex
            self._calibration = self._start_worker("calibrate", preferences.runtime_environment(self.settings, root=self.root), generation=self._calibration_generation)
            self._emit()
            return True
        except Exception as exc:
            self.error.emit(self._redact(str(exc)))
            return False

    @Slot()
    def cancel_calibration(self):
        self._calibration_generation = None
        if self._calibration:
            self._calibration.terminate()
            self._calibration = None
            self._log("Microphone measurement cancelled.")
            self._emit()

    @Slot()
    def open_model(self):
        # Editing is a separate authoring task, so Blender is never terminated
        # by closing the companion (which could otherwise discard unsaved work).
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        try:
            spec = json.loads((self.root / "assets/rin/design/runtime-model.json").read_text(encoding="utf-8"))
            path = (self.root / spec["authoring_master"]).resolve()
            if not path.is_relative_to((self.root / "assets/rin").resolve()) or not path.is_file():
                raise ValueError("The selected Blender model is missing")
            if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
                raise RuntimeError("Windows could not open the .blend file. Associate it with Blender first.")
            return True
        except Exception as exc:
            self.error.emit(str(exc))
            return False
