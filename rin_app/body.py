"""Rin on the desktop, started from the app without a voice session.

Her desktop body is the same host process the voice session uses (``python -m avatar run``).
This controller starts one that the app owns, notices one the voice session started, asks her
to do things, and reports what she is up to. Nothing here touches the microphone or a model:
the body is a renderer plus her own behaviour.

All socket work happens off the Qt thread; a host that is slow or gone can never stall the app.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
import time

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from . import settings as preferences
from .processes import ManagedProcess

ACTIVITIES = (("Explore", "explore", "Wander off, climb a window, see what is around."),
              ("Come here", "come", "Walk over to the pointer and say hello."),
              ("Chase pointer", "play", "Forty seconds of chasing your pointer along the bottom of the screen."),
              ("Climb", "climb", "Climb onto a window that has room on top."),
              ("Dance", "dance", "A short dance."),
              ("Nap", "nap", "Lie down and sleep until you come back to her."))
LIVELINESS = (("Calm", "calm", "Mostly rests. Sleeps while the voice session waits for its wake word."),
              ("Lively", "lively", "Explores, climbs and fidgets every few seconds."),
              ("Playful", "playful", "Always up to something, and quick to come over."))
# A body the app started that has still not appeared after this long is reported as a problem.
START_TIMEOUT_SECONDS = 60.0


def avatar_settings(env: dict, root: Path):
    """The avatar host's address as the workers see it (``.env`` may move its port or folder)."""
    from avatar.settings import Settings
    try:
        port = int(env.get("RIN_AVATAR_PORT") or 8002)
    except ValueError:
        port = 8002
    return replace(Settings(), port=port, directory=Path(env.get("RIN_AVATAR_DIRECTORY") or root / ".avatar").expanduser(),
                   renderer="native3d", enabled=True)


def _client(settings):
    from avatar.transport import AvatarClient
    return AvatarClient(settings)


class BodyController(QObject):
    changed = Signal(dict)
    log_line = Signal(str)
    stopped = Signal()
    _answered = Signal(object, float)

    def __init__(self, root: Path = preferences.ROOT, *, settings=lambda: preferences.AppSettings(),
                 process_factory=ManagedProcess, client_factory=_client, voice_running=lambda: False,
                 poll_ms: int = 1500, parent=None):
        super().__init__(parent)
        self.root = Path(root)
        self._settings, self._process_factory, self._client_factory = settings, process_factory, client_factory
        self._voice_running = voice_running
        self._process = None
        self._started_at = 0.0
        self._waiting_since = 0.0               # when our own body last began not showing; 0 while she is
        self._stop_deadline = 0.0
        self._relaunches = 0                    # times in a row she was brought back after falling over
        self._wanted = self._closing = self._asking = False
        self._host = None                       # last status the host gave, or None
        self._state = {"status": "off", "detail": "Rin is not on the desktop.", "wanted": False, "running": False,
                       "owned": False, "activity": "", "mood": "", "animation": "", "liveliness": "", "aside": False}
        self._answered.connect(self._on_answer)
        self.timer = QTimer(self)
        self.timer.setInterval(poll_ms)
        self.timer.timeout.connect(self.poll)

    # ------------------------------------------------------------------ state
    @property
    def active(self) -> bool:
        """True while the app owns a running body process."""
        return self._process is not None

    @property
    def wanted(self) -> bool:
        return self._wanted

    def snapshot(self) -> dict:
        return dict(self._state)

    def _emit(self, **values):
        self._state.update(values)
        self.changed.emit(self.snapshot())

    def _environment(self) -> dict:
        settings = self._settings()
        env = preferences.runtime_environment(settings, root=self.root)
        env.update(RIN_AVATAR_ENABLED="1")
        return env

    # ------------------------------------------------------------------ start and stop
    @Slot()
    def start(self) -> bool:
        """Bring her onto the desktop. Uses the voice session's body when one is already showing."""
        if self._closing:
            return False
        self._wanted = True
        self.timer.start()
        if self._host is not None and not self._process:
            self._request("show")
            self._emit(wanted=True)
            return True
        if self._process:
            self._emit(wanted=True)
            return True
        self._relaunches = 0
        return self._launch()

    def _launch(self) -> bool:
        try:
            self._process = self._process_factory("body", env=self._environment(), root=self.root,
                                                  on_line=lambda line: self.log_line.emit("[Desktop] " + line))
        except Exception as exc:
            self._process = None
            self._wanted = False
            self._emit(status="error", wanted=False, running=False, owned=False,
                       detail=f"Rin's desktop body could not start ({type(exc).__name__}). See Activity.")
            self.log_line.emit(f"[Desktop] could not start: {exc}")
            return False
        self._started_at = self._waiting_since = time.monotonic()
        self._stop_deadline = 0.0
        self.log_line.emit("[Desktop] Bringing Rin onto the desktop. No microphone or model is started for this.")
        self._emit(status="starting", wanted=True, owned=True, detail="Loading her model…")
        return True

    @Slot()
    def stop(self) -> bool:
        """Send her home. A body the voice session owns is hidden, not closed."""
        self._wanted = False
        if self._process:
            if not self._stop_deadline:
                self._stop_deadline = time.monotonic() + 4
                self._request("stop")
                self._emit(status="stopping", wanted=False, detail="Rin is leaving the desktop…")
            return True
        if self._host is not None:
            self._request("hide")
        self._emit(wanted=False)
        self._finish_if_idle()
        return True

    def shutdown(self):
        self._closing = True
        self.stop()

    def emergency_close(self):
        self.timer.stop()
        if self._process:
            self._process.terminate()
            self._process = None

    def _finish_if_idle(self, *, ended=False):
        """``ended``: a body this app owned has just closed (the app's shutdown waits for that)."""
        if not self._process:
            if not (self._wanted or self._voice_running()):
                self.timer.stop()
                self._host = None
                self._emit(status="off", running=False, owned=False, detail="Rin is not on the desktop.",
                           activity="", mood="", animation="")
            if ended:
                self.stopped.emit()

    # ------------------------------------------------------------------ talking to the host
    def _request(self, action="status", **args):
        """One request on a worker thread; only a status request reports back."""
        def work():
            answer = None
            try:
                client = self._client_factory(avatar_settings(preferences.environment_values(self.root), self.root))
                try:
                    answer = client.request(action, **args)
                finally:
                    client.disconnect()
            except Exception:
                answer = None
            if action == "status":
                self._answered.emit(answer, time.monotonic())
        threading.Thread(target=work, name="rin-desktop-body", daemon=True).start()

    @Slot(str)
    def ask(self, name: str) -> bool:
        """Ask her to go and do something (see ``ACTIVITIES``)."""
        if self._host is None:
            return False
        self._request("activity", name=name)
        return True

    @Slot(str)
    def set_liveliness(self, level: str) -> bool:
        if self._host is None:
            return False
        self._request("liveliness", name=level)
        return True

    def voice_changed(self, running: bool):
        """The voice session shows the same body; keep watching while it runs."""
        if running:
            self.timer.start()
        else:
            self._finish_if_idle()

    @Slot()
    def poll(self):
        if self._process:
            code = self._process.poll()
            if code is None and self._stop_deadline and time.monotonic() >= self._stop_deadline:
                self._process.terminate()
                code = self._process.poll()
            if code is not None:
                self._process.release()
                self._process = None
                self._host = None
                asked = bool(self._stop_deadline)
                self._stop_deadline = 0.0
                if not asked and code == 0:
                    # A clean exit nobody here asked for is her own "Quit desktop body" (or the avatar
                    # command line's stop): a decision to honour, not a crash to undo.
                    self.log_line.emit("[Desktop] Rin was sent home from her own menu.")
                    self._wanted = False
                    self._emit(wanted=False, running=False, owned=False)
                    self._finish_if_idle(ended=True)
                    return
                if not asked:
                    self.log_line.emit(f"[Desktop] Rin's desktop body ended (exit {code}).")
                uptime = time.monotonic() - self._started_at
                if uptime > 600:
                    self._relaunches = 0                # a long healthy run earns a fresh allowance
                if self._wanted and not self._closing and not asked and uptime > 20 and self._relaunches < 2:
                    self._relaunches += 1               # it was up for a while and fell over: bring her back,
                    self._launch()                      # but not for ever if she keeps falling over
                    return
                if not asked:
                    self._wanted = False
                    self._emit(status="error", wanted=False, running=False, owned=False,
                               detail="Rin's desktop body closed unexpectedly. See Activity.")
                    self.stopped.emit()
                    return
                self._finish_if_idle(ended=True)
                return
        elif self._wanted and self._host is None and not self._asking and not self._closing and not self._voice_running():
            # She was with the voice session, which has ended: bring out our own.
            self._launch()
            return
        if not self._asking and (self._process or self._wanted or self._voice_running()):
            self._asking = True
            self._request("status")

    def _still_starting(self, detail: str, **values):
        """She is not showing yet: ``starting``, or a plain problem once our own body has had long enough.

        The process is left running (a slow first load still ends with her on the desktop); the
        error state gives back "Send Rin home" and "Stop all" so a renderer that never appears
        can be closed.
        """
        now = time.monotonic()
        if self._process and not self._waiting_since:
            self._waiting_since = now               # she was showing and has dropped out
        if self._process and now - self._waiting_since >= START_TIMEOUT_SECONDS:
            self._emit(status="error", running=False, **values,
                       detail="Rin has not appeared on the desktop for a minute. Send her home and try again; "
                              "Activity may show why.")
        else:
            self._emit(status="starting", running=False, detail=detail, **values)

    @Slot(object, float)
    def _on_answer(self, answer, _when):
        self._asking = False
        if not isinstance(answer, dict):
            self._host = None
            if self._process and not self._stop_deadline:
                self._still_starting("Loading her model…")
            elif not self._process:
                self._emit(status="off", running=False, owned=False, activity="", mood="", animation="",
                           detail="Rin is not on the desktop.")
            return
        self._host = answer
        desktop = answer.get("desktop") or {}
        ready = bool(answer.get("connected") and desktop.get("receiving"))
        visible = bool(desktop.get("visible", True))
        owned = self._process is not None
        if self._stop_deadline:
            return
        if not ready:
            self._still_starting(str(answer.get("error") or "Loading her model…"), owned=owned)
            return
        self._waiting_since = 0.0
        activity, mood = str(desktop.get("activity") or ""), str(desktop.get("mood") or "")
        if desktop.get("aside"):
            detail = "Stepped aside while a full-screen app is in front."
        elif not visible:
            detail = "Hidden. Bring her back to see her."
        else:
            detail = (activity[:1].upper() + activity[1:] if activity else "On your desktop") + (f" · feeling {mood}" if mood else "")
        self._emit(status="on" if visible else "hidden", running=True, owned=owned, detail=detail, activity=activity, mood=mood,
                   animation=str(desktop.get("animation") or ""), liveliness=str(desktop.get("liveliness") or ""),
                   aside=bool(desktop.get("aside")))
