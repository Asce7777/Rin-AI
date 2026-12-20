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

import atexit
import os
import threading
import time
from contextlib import contextmanager
from typing import Callable, List, TYPE_CHECKING

if TYPE_CHECKING:
    from brains.local_brain import OllamaConfig


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


class OllamaCoordinator:
    """Single source of truth for Ollama model state and scheduling."""

    # Seconds after a user turn ends before screen awareness is allowed
    # to submit a vision request.  Prevents the race where the user starts
    # speaking immediately after Rin finishes and the chat request queues
    # behind a freshly submitted vision call. Lowered from 8.0 -> 3.5 in
    # 2026-05 because the original value combined with the 20s periodic
    # interval starved screen awareness during normal back-and-forth
    # conversation (turn-after-turn within 8s gave it zero windows to
    # fire). Override with RIN_SCREEN_COOLDOWN_SEC.
    SCREEN_COOLDOWN_SEC: float = _env_float("RIN_SCREEN_COOLDOWN_SEC", 3.5)

    def __init__(self) -> None:
        self._lock = threading.Lock()

        # Activity tracking (replaces _last_ollama_activity / _ollama_unloaded)
        self._last_activity: float = time.time()
        self._model_loaded: bool = False

        # Chat session state: True while a chat/tool Ollama call is in flight
        self._chat_active = threading.Event()
        self._chat_active.set()  # SET = no chat active
        self._chat_count = 0

        # User interaction state: True from the moment the user starts speaking
        # until the response is fully delivered.  Screen awareness defers during
        # this entire window, not just while the Ollama call is running.
        self._user_interacting: bool = False

        # Timestamp when the last user turn ended — used for cooldown
        self._last_turn_end: float = 0.0

        # Callbacks fired at the start of every user turn (audit §5).
        # Used by screen awareness to abort an in-flight vision call.
        self._turn_start_hooks: List[Callable[[], None]] = []

        # Every model this process may have loaded (chat + vision); see unload_all().
        self._unload_cfgs: "list[OllamaConfig]" = []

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
        Registered hooks (e.g. ``runtime/screen_awareness.py``'s vision
        cancel event) fire first so the in-flight vision call is aborted
        before the user's chat reaches Ollama. See audit §5 — this used
        to be a monkey-patch over ``user_turn_start``; the explicit hook
        list is much easier to reason about.
        """
        self._user_interacting = True
        for hook in list(self._turn_start_hooks):
            try:
                hook()
            except Exception:
                pass

    def register_user_turn_start_hook(self, hook: Callable[[], None]) -> None:
        """Register a callback to fire when ``user_turn_start`` is called.

        Used by screen awareness to set its ``_vision_cancel`` event so the
        in-flight ``llava`` request is aborted as soon as the user starts
        a new turn. Any number of hooks may be registered; exceptions are
        suppressed so a buggy hook can't break the turn flow.
        """
        self._turn_start_hooks.append(hook)

    def user_turn_end(self) -> None:
        """Called when the full response has been delivered to the user."""
        self._user_interacting = False
        self._last_turn_end = time.time()
        self.touch()

    @property
    def user_interacting(self) -> bool:
        return self._user_interacting

    @property
    def last_turn_end(self) -> float:
        """Epoch time the last user turn finished (0.0 before the first one)."""
        return self._last_turn_end

    # ------------------------------------------------------------------
    # Chat session bracketing
    # ------------------------------------------------------------------

    @contextmanager
    def chat_session(self):
        """Bracket an Ollama chat/tool request.

        While active, ``should_screen_defer()`` returns True.  Also
        updates activity tracking on entry and exit.

        Audit REF-7: production turn flow runs through ``user_turn_start``
        / ``user_turn_end`` (set from main.py / discord_bot.py around the
        STT capture and TTS playback respectively), which already keeps
        screen awareness deferred. ``chat_session`` is therefore only
        used by the **startup warmup ping** in main.py / discord_bot.py
        — that's a non-user-facing chat where ``_user_interacting`` is
        False but we still don't want screen awareness to race the cold
        Ollama process. Keeping it as a thin context manager is cheap
        and makes the warmup intent explicit.

        Usage::

            with coordinator.chat_session():
                reply = call_local(text, prompt, meta)
        """
        with self._lock:
            self._chat_count += 1
            self._chat_active.clear()
            self._last_activity = time.time()
        try:
            yield
        except BaseException:
            self.mark_unloaded()
            raise
        else:
            self.touch()
        finally:
            with self._lock:
                self._chat_count -= 1
                if not self._chat_count:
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

    # ------------------------------------------------------------------
    # Process-level lifecycle wiring (unload on exit + idle unloader)
    # ------------------------------------------------------------------

    def register_process_lifecycle(
        self,
        cfg: "OllamaConfig",
        *,
        extra_unload_configs: "list[OllamaConfig] | None" = None,
        idle_unload_seconds: int = 0,
        warmup_lock: "threading.Lock | None" = None,
        register_atexit: bool = True,
    ) -> None:
        """Wire atexit unload + optional idle-unload monitor for this process.

        Consolidates what `main.py` and `discord_bot.py` used to do in two
        separate copy-pasted blocks. Safe to call at most once per process;
        repeated calls install a second monitor thread, which you don't want.

        Parameters
        ----------
        cfg:
            OllamaConfig for the primary chat model. Used by both the idle-
            unload monitor and the atexit hook.
        extra_unload_configs:
            Additional configs (e.g. the vision model) whose models should
            also be unloaded at process exit. Only consulted by
            ``unload_all``; the idle monitor only targets *cfg*.
        idle_unload_seconds:
            If > 0, a background thread will `ollama stop <model>` after the
            chat model has been idle for this many seconds. 0 disables it.
        warmup_lock:
            Optional lock held by the entry-point's warmup path. Passed so
            we can avoid unloading right as a warmup is starting.
        register_atexit:
            If True (default), install an atexit hook that runs
            ``unload_all``. Entry points should still call ``unload_all``
            themselves after stopping their background threads; atexit
            hooks run in reverse registration order, so this one can fire
            before the hook that stops screen awareness.
        """
        from brains.local_brain import unload_model  # local import avoids cycle

        self._unload_cfgs = [cfg] + list(extra_unload_configs or [])

        if register_atexit:
            atexit.register(self.unload_all)

        if idle_unload_seconds and idle_unload_seconds > 0:
            def _idle_monitor() -> None:
                while True:
                    time.sleep(10.0)
                    if not self.model_loaded:
                        continue
                    if self.idle_seconds < float(idle_unload_seconds):
                        continue
                    if warmup_lock is not None and warmup_lock.locked():
                        continue
                    if self.user_interacting or self.chat_active:
                        continue
                    try:
                        unload_model(cfg)
                    finally:
                        self.mark_unloaded()

            t = threading.Thread(target=_idle_monitor, daemon=True, name="ollama-idle-monitor")
            t.start()

    def unload_all(self) -> None:
        """Unload every registered model (chat + vision) from Ollama.

        Not gated on ``model_loaded``: that flag tracks the chat model, and
        the vision model can still be resident after the chat model was
        idle-unloaded. Models already unloaded since their last use are
        skipped, so calling this again (e.g. from atexit) is cheap.
        """
        from brains.local_brain import unload_model  # local import avoids cycle

        try:
            for c in self._unload_cfgs:
                try:
                    unload_model(c)
                except Exception:
                    pass
        finally:
            self.mark_unloaded()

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
