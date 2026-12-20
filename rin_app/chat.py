"""Chat: the Control Center's bridge to a typed conversation with Rin.

The first message starts a worker (``rin_app.worker chat``) that loads Rin's
brain, memory and tools without the microphone; messages typed before it is
ready wait in order. The worker's ``[CHAT_EVENT] ...`` lines become signals for the
page, and everything else it prints goes to the Activity log like any session.
"""
from __future__ import annotations

import json
from pathlib import Path
import time
import uuid

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from . import settings as preferences
from .processes import ManagedProcess

PREFIX = "[CHAT_EVENT] "
STOP_GRACE_SECONDS = 12.0
MAX_MESSAGE_CHARS = 8000


class ChatController(QObject):
    changed = Signal(dict)       # {"status": off|starting|ready|thinking|stopping|error, "detail": str, "waiting": int}
    message = Signal(dict)       # {"role": "rin" | "notice" | "error", "text": str}
    log_line = Signal(str)
    stopped = Signal()
    _worker_line = Signal(str, str)

    def __init__(self, root, *, process_factory=ManagedProcess, voice_running=lambda: False, parent=None):
        super().__init__(parent)
        self.root = Path(root)
        self.process_factory = process_factory
        self._voice_running = voice_running
        self._process = None
        self._generation = ""
        self._status = "off"
        self._detail = "Send a message to wake Rin. Her microphone stays off."
        self._queue: list[str] = []
        self._awaiting = 0           # messages sent to the worker whose reply has not arrived
        self._stop_deadline = 0.0
        self._closing = False
        self._worker_line.connect(self._on_line)
        self.timer = QTimer(self)
        self.timer.setInterval(500)
        self.timer.timeout.connect(self._poll)

    # ---- state ------------------------------------------------------------------------

    def snapshot(self) -> dict:
        return {"status": self._status, "detail": self._detail, "waiting": len(self._queue) + self._awaiting,
                "running": self._process is not None}

    def _set(self, status: str, detail: str) -> None:
        self._status, self._detail = status, detail
        self.changed.emit(self.snapshot())

    @property
    def active(self) -> bool:
        return self._process is not None

    # ---- actions ----------------------------------------------------------------------

    @Slot(str)
    def send(self, text: str) -> bool:
        """Queue a typed message; starts Rin's chat brain on the first one."""
        text = (text or "").strip()[:MAX_MESSAGE_CHARS]
        if not text or self._closing or self._status == "stopping":
            return False
        self._queue.append(text)
        if self._process is None:
            if not self._start():
                self._queue.clear()
                return False
        elif self._status in {"ready", "thinking"}:
            self._flush()
        self.changed.emit(self.snapshot())
        return True

    def _start(self) -> bool:
        try:
            self._generation = uuid.uuid4().hex
            env = preferences.environment_values(self.root)
            env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                       RIN_SCREEN_AWARENESS_ENABLED="0", RIN_SCREEN_GAME_MODE="0")
            generation = self._generation
            self._process = self.process_factory(
                "chat", env=env, root=self.root, interactive=True,
                on_line=lambda line: self._worker_line.emit(generation, line))
        except Exception as error:
            self._process = None
            self._set("error", "Rin's chat could not start. See Activity for details.")
            self.log_line.emit(f"Chat could not start: {type(error).__name__}: {error}")
            return False
        self.timer.start()
        self._set("starting", "Waking Rin up. The first reply takes a little longer while her model loads.")
        self.log_line.emit("Starting Rin's chat. The microphone and avatar are not started for typed chat.")
        return True

    def _flush(self) -> None:
        """Hand waiting messages to the worker, which answers them in order."""
        while self._queue and self._process is not None:
            text = self._queue[0]
            # ASCII-escaped JSON: the worker's pipe encoding can never garble what was typed.
            if not self._process.send(json.dumps({"text": text})):
                return
            self._queue.pop(0)
            self._awaiting += 1
        if self._awaiting:
            self._set("thinking", "Rin is thinking…")

    def voice_changed(self, running: bool) -> None:
        """Tell the worker whether the voice session shares the local model right now."""
        if self._process is not None:
            self._process.send(json.dumps({"cmd": "voice", "running": bool(running)}))

    @Slot()
    def stop(self) -> bool:
        """End the chat worker politely; it frees the GPU unless voice is still using the model."""
        if self._process is None:
            if self._status != "off":
                self._set("off", "Chat is off. Send a message to wake Rin.")
            return False
        if self._status == "stopping":
            return True
        self._queue.clear()
        self._stop_deadline = time.monotonic() + STOP_GRACE_SECONDS
        if not self._process.send(json.dumps({"cmd": "stop", "unload": not self._voice_running()})):
            self._process.terminate()
        self._set("stopping", "Closing Rin's chat…")
        return True

    def shutdown(self) -> None:
        self._closing = True
        self.stop()

    def emergency_close(self) -> None:
        self.timer.stop()
        if self._process is not None:
            self._process.terminate()
            self._process = None

    # ---- worker output ----------------------------------------------------------------

    @Slot(str, str)
    def _on_line(self, generation: str, line: str) -> None:
        if generation != self._generation:
            return
        if not line.startswith(PREFIX):
            self.log_line.emit("[Chat] " + line)
            return
        kind, _, raw = line[len(PREFIX):].partition(" ")
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            self.log_line.emit("[Chat] " + line)   # an ordinary log line that happens to share the prefix
            return
        if kind == "ready":
            self._set("ready", "Rin is here. Type to talk to her.")
            self.voice_changed(self._voice_running())
            self._flush()
        elif kind == "thinking":
            if self._status != "stopping":
                self._set("thinking", "Rin is thinking…")
        elif kind in {"reply", "error"}:
            self._awaiting = max(0, self._awaiting - 1)
            text = str(payload.get("text") or "").strip()
            if text:
                self.message.emit({"role": "rin" if kind == "reply" else "error", "text": text})
            if self._status != "stopping":
                if self._awaiting or self._queue:
                    self._set("thinking", "Rin is thinking…")
                else:
                    self._set("ready", "Rin is here. Type to talk to her.")
        elif kind == "notice":
            text = str(payload.get("text") or "").strip()
            if text:
                self.message.emit({"role": "notice", "text": text})
        else:
            self.log_line.emit("[Chat] " + line)

    @Slot()
    def _poll(self) -> None:
        if self._process is None:
            self.timer.stop()
            return
        code = self._process.poll()
        if code is None and self._status == "stopping" and time.monotonic() >= self._stop_deadline:
            self._process.terminate()
            code = self._process.poll()
        if code is None:
            return
        self._process.release()
        self._process = None
        self._generation = ""
        lost = self._awaiting + len(self._queue)
        self._awaiting = 0
        self._queue.clear()
        self.timer.stop()
        expected = self._status == "stopping" or code == 0
        if expected:
            self._set("off", "Chat is off. Send a message to wake Rin.")
        else:
            self._set("error", f"Rin's chat stopped unexpectedly (exit {code}). See Activity; type again to restart.")
            if lost:
                self.message.emit({"role": "error", "text": "I lost that message when my chat process stopped. Send it again?"})
        self.log_line.emit(f"Chat worker ended (exit {code}).")
        self.stopped.emit()
