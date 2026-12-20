"""Serialize STT segments while the microphone keeps listening for continuation."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
import queue
import re
import threading
import time

_backend_condition = threading.Condition()
_active_backends: set[int] = set()


@dataclass(frozen=True)
class SegmentTranscript:
    text: str
    seconds: float


class SerialTranscriber:
    """One backend owner: a new segment cannot reset an in-flight commit.

    Audio is queued immediately, preserving cloud streaming as well as local
    inference. Resumed speech can queue behind a commit without losing its onset.
    """
    def __init__(self, backend):
        self.backend = backend
        self._queue = queue.Queue()
        self._closed = False
        self._state_lock = threading.Lock()
        self._abort = threading.Event()
        self._thread = None
        self.finals: list[Future] = []

    def begin_turn(self):
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Transcription capture is closed.")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name="turn-stt")
                self._thread.start()
            self._queue.put(("begin", None))

    def append_frame_16k(self, frame):
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Transcription capture is closed.")
            self._queue.put(("audio", frame.copy()))

    def commit(self):
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Transcription capture is closed.")
            future = Future()
            self.finals.append(future)
            self._queue.put(("commit", future))
            return future

    def _run(self):
        # A failed/aborted capture can leave an inference call finishing in
        # the background. The next capture must never reset that same backend.
        key = id(self.backend)
        with _backend_condition:
            _backend_condition.wait_for(lambda: self._abort.is_set() or key not in _active_backends)
            if self._abort.is_set():
                return
            _active_backends.add(key)
        try:
            self._consume()
        finally:
            with _backend_condition:
                _active_backends.remove(key)
                _backend_condition.notify_all()

    def _consume(self):
        error = None
        while True:
            kind, value = self._queue.get()
            if kind == "stop":
                return
            if self._abort.is_set():
                if kind == "commit":
                    value.cancel()
                continue
            if error is not None:
                if kind == "commit":
                    value.set_exception(error)
                continue
            try:
                if kind == "begin":
                    self.backend.begin_turn()
                elif kind == "audio":
                    self.backend.append_frame_16k(value)
                else:
                    started = time.perf_counter()
                    text = self.backend.commit_and_wait_final() or ""
                    value.set_result(SegmentTranscript(text, time.perf_counter() - started))
            except Exception as exc:
                error = exc
                if kind == "commit":
                    value.set_exception(exc)

    def close(self, *, abort=False):
        with self._state_lock:
            if abort:
                self._abort.set()
                while True:
                    try:
                        kind, value = self._queue.get_nowait()
                    except queue.Empty:
                        break
                    if kind == "commit":
                        value.cancel()
                with _backend_condition:
                    _backend_condition.notify_all()
            if not self._closed or abort:
                self._closed = True
                self._queue.put(("stop", None))
        if self._thread is not None:
            self._thread.join(timeout=0.2)


_THINKING_TAIL = re.compile(
    r"(?:\b(?:and|or|but|because|although|unless|with|without|about|for|to|the|a|an|"
    r"my|your|our|their|is|are|was|were|would|could|should|if|when|whether|um|uh)"
    r"|\b(?:let me think(?: for a (?:second|moment))?|let me see|give me a second|hang on|one moment))$", re.I,
)


def thinking_pause_seconds(text: str, *, ordinary: float, extended: float) -> float:
    """A small local heuristic, not a semantic turn detector.

    Complete replies pay no extra wait. A dangling phrase can keep the floor
    briefly, even when the recognizer added punctuation to an unfinished thought.
    """
    stripped = text.strip()
    if stripped.endswith("?"):
        # "What are you up to?", "Who is it for?" - a question that ends on a small word is
        # finished. Waiting the long pause after each of these made her feel slow to answer.
        return ordinary
    tail = re.sub(r"[\s.,!?;:\u2026]+$", "", stripped)
    return max(ordinary, extended) if _THINKING_TAIL.search(tail) else ordinary


def join_transcripts(parts):
    # Segments are disjoint in speech; do not deduplicate legitimate repeated
    # words such as "very, very" or overwrite the beginning with the last part.
    return " ".join(part.strip() for part in parts if part and part.strip())
