"""Centralized coordinator for Ollama model access.

Prevents resource contention between chat, tools, and screen awareness
by providing priority-aware gating. Since Ollama processes requests FIFO
on a single GPU, submitting a slow screen-analysis request right before
a chat request would block the user-facing response.  This coordinator
lets screen awareness check whether it should defer.

Architecture:
    - All Ollama-using subsystems share a single OllamaCoordinator instance.
    - Chat/tool calls bracket their Ollama usage with `chat_session()`.
    - Screen awareness checks `should_screen_defer()` before each vision call.
    - The idle unloader reads `idle_seconds` instead of a separate global.
    - User interaction state (speaking, processing) is tracked so screen
      awareness defers proactively even before the Ollama call starts.

This replaces the scattered _last_ollama_activity / _ollama_unloaded globals
with a single source of truth.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager


class OllamaCoordinator:
    """Single source of truth for Ollama model state and scheduling."""

    # Seconds after a user turn ends before screen awareness is allowed
    # to submit a vision request.  Prevents the race where the user starts
    # speaking immediately after Rin finishes and the chat request queues
    # behind a freshly submitted vision call.
    SCREEN_COOLDOWN_SEC: float = 8.0

    def __init__(self) -> None:
        self._lock = threading.Lock()

        # Activity tracking (replaces _last_ollama_activity / _ollama_unloaded)
        self._last_activity: float = time.time()
        self._model_loaded: bool = False

        # Chat session state: True while a chat/tool Ollama call is in flight
        self._chat_active = threading.Event()
        self._chat_active.set()  # SET = no chat active

        # User interaction state: True from the moment the user starts speaking
        # until the response is fully delivered.  Screen awareness defers during
        # this entire window, not just while the Ollama call is running.
        self._user_interacting: bool = False

        # Timestamp when the last user turn ended — used for cooldown
        self._last_turn_end: float = 0.0

    # ------------------------------------------------------------------
    # Activity tracking (replaces _touch_ollama_activity / _ollama_unloaded)
    # ------------------------------------------------------------------

    def touch(self) -> None:
        """Record Ollama activity.  Resets idle timer and marks model loaded."""
        with self._lock:
            self._last_activity = time.time()
            self._model_loaded = True

    def mark_unloaded(self) -> None:
        """Called when the idle monitor explicitly unloads the model."""
        with self._lock:
            self._model_loaded = False

    @property
    def idle_seconds(self) -> float:
        return time.time() - self._last_activity

    @property
    def model_loaded(self) -> bool:
        return self._model_loaded

    # ------------------------------------------------------------------
    # User interaction tracking
    # ------------------------------------------------------------------

    def user_turn_start(self) -> None:
        """Called when the user starts speaking / a turn begins.

        Screen awareness will defer from this point until user_turn_end().
        """
        self._user_interacting = True

    def user_turn_end(self) -> None:
        """Called when the full response has been delivered to the user."""
        self._user_interacting = False
        self._last_turn_end = time.time()
        self.touch()

    @property
    def user_interacting(self) -> bool:
        return self._user_interacting

    # ------------------------------------------------------------------
    # Chat session bracketing
    # ------------------------------------------------------------------

    @contextmanager
    def chat_session(self):
        """Bracket an Ollama chat/tool request.

        While active, ``should_screen_defer()`` returns True.  Also
        updates activity tracking on entry and exit.

        Usage::

            with coordinator.chat_session():
                reply = call_local(text, prompt, meta)
        """
        self._chat_active.clear()
        self.touch()
        try:
            yield
        finally:
            self.touch()
            self._chat_active.set()

    def wait_for_chat_done(self, timeout: float = 60.0) -> bool:
        """Block until no chat session is active.  Returns True if cleared."""
        return self._chat_active.wait(timeout)

    @property
    def chat_active(self) -> bool:
        return not self._chat_active.is_set()

    # ------------------------------------------------------------------
    # Screen awareness gating
    # ------------------------------------------------------------------

    def should_screen_defer(self) -> bool:
        """Screen awareness calls this before every vision analysis.

        Returns True if the analysis should be skipped this cycle because:
        - The user is interacting (speaking / processing / receiving response)
        - A chat request is currently in flight
        - A user turn ended less than SCREEN_COOLDOWN_SEC ago (prevents
          the race where the user speaks right after Rin finishes and
          the chat request queues behind a freshly submitted vision call)

        This is the core mechanism that prevents screen awareness from
        blocking user-facing responses.
        """
        if self._user_interacting:
            return True
        if not self._chat_active.is_set():
            return True
        if self._last_turn_end > 0 and (time.time() - self._last_turn_end) < self.SCREEN_COOLDOWN_SEC:
            return True
        return False
