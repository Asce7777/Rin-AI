"""Rin's room camera, switched on and off from the app.

The camera is its own project in its own folder with its own Python environment
(``RIN_PERCEPTION_HOME``; see ``runtime/room_camera.py``). This controller starts that project's
program as a process the app owns, shows what it reports, pauses it and stops it again. A camera
program somebody started by hand is used as it is and is left running.

Without the setting there is no camera: ``available`` is False and the dashboard shows no panel.
Every request to the program is made off the Qt thread, so one that is slow or gone never stalls the app.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.error
import urllib.request

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from . import settings as preferences
from .processes import WindowsJob

COMMAND = ("-u", "-m", "camera", "run", "--until-stdin-closes")
REQUEST_SECONDS = 2.0
START_TIMEOUT_SECONDS = 45.0        # the program answers within a second or two; past this it is a problem
STOP_SECONDS = 12.0                 # asked to stop, it closes the camera and is gone in 1 to 5 s; past this it is ended
QUIET_AFTER_SECONDS = 30.0          # after this long, only its warnings and errors go to Activity
MAX_REPLY_BYTES = 64_000


def camera_python(folder: Path) -> Path:
    """The camera project's own interpreter. Its packages (the camera's driver) are not Rin's."""
    return folder / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


class CameraProcess:
    """The camera program as a child of the app. It runs until its input closes, so it can never
    outlive the app that started it; ``ask_to_stop`` closes the input and lets it shut the camera down."""

    def __init__(self, folder: Path, *, on_line, root: Path = preferences.ROOT):
        python = camera_python(folder)
        if not python.is_file():
            raise FileNotFoundError("the camera project has no Python environment (.venv) to run it with")
        self.on_line = on_line
        self.job = WindowsJob()
        self.process = None
        self.reader = None
        # The camera program gets this computer's ordinary environment: nothing from Rin's .env
        # (her keys are none of its business) and nothing that points Python at Rin's own packages.
        env = dict(os.environ)
        try:
            from dotenv import dotenv_values
            for name in dotenv_values(root / ".env"):
                env.pop(name, None)
        except Exception:
            pass
        for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"):
            env.pop(name, None)
        env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        try:
            self.process = subprocess.Popen(
                [str(python), *COMMAND], cwd=folder, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                start_new_session=os.name != "nt")
            self.job.assign(self.process)
            self.reader = threading.Thread(target=self._read, name="rin-camera-log", daemon=True)
            self.reader.start()
        except Exception:
            self.terminate()
            raise

    def _read(self):
        stream = self.process.stdout
        try:
            while True:
                raw = stream.readline(65536)
                if not raw:
                    return
                self.on_line(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
        finally:
            stream.close()

    @property
    def pid(self):
        return self.process.pid if self.process else None

    def poll(self):
        return self.process.poll() if self.process else 1

    def ask_to_stop(self):
        stream = self.process.stdin if self.process else None
        if stream is not None and not stream.closed:
            try:
                stream.close()
            except OSError:
                pass

    def terminate(self):
        self.job.close()
        if self.process and self.process.poll() is None:
            self.process.kill()
        if self.process:
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            self.ask_to_stop()
            if self.reader is None and self.process.stdout:
                self.process.stdout.close()

    def release(self):
        self.ask_to_stop()
        self.job.close()


def ask_camera(address: str, token: str, path: str, body=None, *, timeout: float = REQUEST_SECONDS):
    """One request to the camera program; its JSON answer, or None when it gave none."""
    try:
        request = urllib.request.Request(
            address.rstrip("/") + path, data=None if body is None else json.dumps(body).encode("ascii"),
            headers={"Authorization": "Bearer " + token, "Accept": "application/json",
                     **({} if body is None else {"Content-Type": "application/json"})})
        # It is on this computer or this network: never through a system proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            answer = json.loads(response.read(MAX_REPLY_BYTES))
        return answer if isinstance(answer, dict) else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def _where(bearing) -> str:
    if not isinstance(bearing, (int, float)) or abs(bearing) < 8:
        return "straight ahead"
    return "to the left" if bearing > 0 else "to the right"


def describe(scene: dict) -> dict:
    """What the dashboard shows of one answer of the camera program."""
    status = scene.get("status") if isinstance(scene.get("status"), dict) else {}
    private = status.get("privacy") is True
    state = str(status.get("camera") or "")
    people = scene.get("people_present")
    values = {"privacy": private, "people": people if type(people) is int else None}
    if private:
        return {**values, "status": "private",
                "detail": "Paused. Rin gets nothing from the camera until you resume it."}
    if state == "fault":
        return {**values, "status": "error",
                "detail": "The camera is not delivering pictures. Check that it is plugged in; Activity may say more."}
    age = scene.get("age_ms")
    if state != "ok" or not isinstance(age, (int, float)) or age > 5000:
        return {**values, "status": "starting", "detail": "Waiting for the camera's first pictures…"}
    detail = " ".join(str(scene.get("summary") or "").split())[:240] or "Watching the room."
    obstacles = scene.get("obstacles") if isinstance(scene.get("obstacles"), dict) else {}
    nearest = obstacles.get("nearest") if isinstance(obstacles.get("nearest"), dict) else {}
    if isinstance(nearest.get("range_m"), (int, float)):
        detail += f"  ·  Nearest surface {nearest['range_m']:.1f} m, {_where(nearest.get('bearing_deg'))}."
    return {**values, "status": "on", "detail": detail}


class CameraController(QObject):
    changed = Signal(dict)
    log_line = Signal(str)
    stopped = Signal()
    _answered = Signal(object, int)
    _said = Signal(str, int)
    _look_again = Signal()

    OFF_DETAIL = "The camera is off. Rin knows nothing about the room until you turn it on."

    def __init__(self, root: Path = preferences.ROOT, *, process_factory=CameraProcess, ask=ask_camera,
                 environment=None, poll_ms: int = 2000, parent=None):
        super().__init__(parent)
        self.root = Path(root)
        self._process_factory, self._ask = process_factory, ask
        self._environment = environment or (lambda: preferences.environment_values(self.root))
        self._process = None
        self._generation = 0                    # one per process started: late lines of an old one are dropped
        self._epoch = 0                         # moves on whenever an answer still on its way has become stale
        self._started_at = self._stop_deadline = 0.0
        self._wanted = self._closing = self._asking = self._external = False
        self._where = None                      # (folder, address, token) while the camera is in use
        self._state = {"available": self._folder() is not None, "status": "off", "detail": self.OFF_DETAIL,
                       "wanted": False, "owned": False, "running": False, "privacy": False, "people": None}
        self._answered.connect(self._on_answer)
        self._said.connect(self._on_line)
        self._look_again.connect(self._request)
        self.timer = QTimer(self)
        self.timer.setInterval(poll_ms)
        self.timer.timeout.connect(self.poll)

    # ------------------------------------------------------------------ state
    def _folder(self):
        from runtime.room_camera import home
        return home(self._environment())

    @property
    def active(self) -> bool:
        """True while the app owns a running camera program."""
        return self._process is not None

    def snapshot(self) -> dict:
        return dict(self._state)

    def _emit(self, **values):
        self._state.update(values)
        self.changed.emit(self.snapshot())

    def _off(self, **values):
        self.timer.stop()
        self._where, self._wanted, self._external = None, False, False
        self._epoch += 1                        # an answer still on its way is about a camera that is now off
        self._emit(**{"status": "off", "detail": self.OFF_DETAIL, "wanted": False, "owned": False,
                      "running": False, "privacy": False, "people": None, **values})

    # ------------------------------------------------------------------ start and stop
    @Slot()
    def start(self) -> bool:
        """Turn the camera on. One that is already answering (started by hand) is used as it is."""
        if self._closing or self._wanted or self._process:      # also not while it is still turning off
            return False
        from runtime.room_camera import node_address, node_token
        env = self._environment()
        folder = self._folder()
        if folder is None:
            self._emit(available=False)
            return False
        self._where = (folder, node_address(folder, env), node_token(folder, env))
        self._wanted, self._external = True, False
        self._emit(available=True, status="starting", wanted=True, detail="Looking for the camera…")
        self.timer.start()
        self._request()                         # the answer decides: use what runs, or start our own
        return True

    def _launch(self) -> bool:
        folder = self._where[0]
        self._generation += 1
        self._epoch += 1                        # asked before our own program was started: says nothing about it
        generation = self._generation
        try:
            self._process = self._process_factory(folder, on_line=lambda line: self._said.emit(line, generation))
        except Exception as exc:
            self._process = None
            self.log_line.emit(f"[Camera] could not start: {exc}")
            self._off(status="error", detail=f"The camera could not start ({type(exc).__name__}). See Activity.")
            return False
        self._started_at = time.monotonic()
        self._stop_deadline = 0.0
        self.log_line.emit("[Camera] Turning the room camera on. Its pictures stay on this computer.")
        self._emit(status="starting", owned=True, detail="Starting the camera…")
        return True

    @Slot()
    def stop(self) -> bool:
        """Turn the camera off. A camera program started outside the app is only let go of."""
        if not self._wanted and not self._process:
            return False
        self._wanted = False
        if self._process:
            if not self._stop_deadline:
                self._stop_deadline = time.monotonic() + STOP_SECONDS
                self._process.ask_to_stop()
                self._emit(status="stopping", wanted=False, detail="Turning the camera off…")
            return True
        if self._external:
            self.log_line.emit("[Camera] The camera program was started outside this app and keeps running. "
                               "Pause it here, or stop it where it was started.")
        self._off()
        return True

    def shutdown(self):
        self._closing = True
        self.stop()

    def emergency_close(self):
        self.timer.stop()
        if self._process:
            self._process.terminate()
            self._process = None

    @Slot(bool)
    def set_privacy(self, paused: bool) -> bool:
        """Pause or resume: a paused camera program hands out nothing about the room, to anyone."""
        if self._where is None or not self._state.get("running"):
            return False
        _, address, token = self._where

        def work():
            answer = self._ask(address, token, "/v1/privacy", {"enabled": bool(paused)})
            if answer is None:
                self.log_line.emit("[Camera] The camera did not take that; it is unchanged.")
            self._look_again.emit()
        threading.Thread(target=work, name="rin-camera-privacy", daemon=True).start()
        self.log_line.emit("[Camera] Paused: nothing about the room is handed out." if paused
                           else "[Camera] Resumed.")
        return True

    # ------------------------------------------------------------------ watching it
    @Slot()
    def _request(self):
        if self._where is None or self._asking:
            return
        self._asking = True
        folder, address, token = self._where
        if not token:
            # A camera program that has never run has no access token yet; ours writes one as it starts.
            from runtime.room_camera import node_token
            token = node_token(folder, self._environment())
            self._where = (folder, address, token)
        epoch = self._epoch

        def work():
            answer = self._ask(address, token, "/v1/scene?brief=1&max_tracks=0") if token else None
            self._answered.emit(answer, epoch)
        threading.Thread(target=work, name="rin-camera-status", daemon=True).start()

    @Slot()
    def poll(self):
        if self._process:
            code = self._process.poll()
            if code is None and self._stop_deadline and time.monotonic() >= self._stop_deadline:
                self.log_line.emit("[Camera] It did not stop when asked; ending it.")
                self._process.terminate()
                code = self._process.poll()
            if code is not None:
                self._process.release()
                self._process = None
                asked = bool(self._stop_deadline)
                self._stop_deadline = 0.0
                if asked:
                    self.log_line.emit("[Camera] The room camera is off.")
                    self._off()
                else:
                    self.log_line.emit(f"[Camera] The camera program ended by itself (exit {code}).")
                    self._wanted = False
                    self._off(status="error", detail="The camera program stopped by itself. See Activity; "
                                                     "turn it on to try again.")
                self.stopped.emit()
                return
        if self._wanted or self._process:
            self._request()

    @Slot(object, int)
    def _on_answer(self, answer, epoch):
        self._asking = False
        if self._where is None or self._stop_deadline or not self._wanted or epoch != self._epoch:
            return
        if not isinstance(answer, dict):
            if self._process is None:
                if self._external:
                    # The program somebody else started has gone. Ours is not started behind their back.
                    self.log_line.emit("[Camera] The camera program that was running has stopped.")
                    self._wanted = False
                    self._off()
                else:
                    self._launch()
                return
            if time.monotonic() - self._started_at >= START_TIMEOUT_SECONDS:
                self._emit(status="error", running=False,
                           detail="The camera program is running but does not answer. Turn it off and on again; "
                                  "Activity may show why.")
            elif not self._state.get("running"):
                self._emit(status="starting", detail="Starting the camera…")
            return
        if self._process is None and not self._external:
            self._external = True
            self.log_line.emit("[Camera] A camera program is already running; Rin uses that one.")
        self._emit(running=True, owned=self._process is not None, **describe(answer))

    @Slot(str, int)
    def _on_line(self, line, generation):
        if generation != self._generation or not line.strip():
            return
        token = self._where[2] if self._where else ""
        if token:
            line = line.replace(token, "[redacted]")
        quiet = self._started_at and time.monotonic() - self._started_at > QUIET_AFTER_SECONDS
        if quiet and (" INFO " in line[:20] or " DEBUG " in line[:20]):
            return
        self.log_line.emit("[Camera] " + line)
