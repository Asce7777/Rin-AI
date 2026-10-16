"""Shared screen-awareness thread starter (audit REF-3).

Both ``main.py`` and ``discord_bot.py`` had a copy of "import config,
build a ``ScreenContext``, install it on ``tools.builtins``, spawn the
``screen_awareness_loop`` thread, log success/failure". The differences
were limited to which ``is_speaking_fn`` / ``is_awake_fn`` / game-mode
flag to use — ideal for a small builder.
"""
from __future__ import annotations

import threading
from typing import Callable, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    from brains.ollama_coordinator import OllamaCoordinator
    from runtime.screen_awareness import ScreenContext


def start_screen_awareness_thread(
    *,
    ollama_host: str,
    ollama_coordinator: Optional["OllamaCoordinator"],
    stop_event: threading.Event,
    is_speaking_fn: Optional[Callable[[], bool]] = None,
    is_awake_fn: Optional[Callable[[], bool]] = None,
    game_mode_fn: Optional[Callable[[], bool]] = None,
    label: str = "",
) -> Tuple[Optional["ScreenContext"], Optional[threading.Thread]]:
    """Spin up the screen-awareness daemon thread, returning ``(ctx, thread)``.

    All knobs are read from ``config`` so the caller doesn't have to
    repeat the import dance. The function is idempotent-on-failure:
    exceptions are caught, logged, and ``(None, None)`` is returned so
    the caller can fall through cleanly. Callers join the thread on
    shutdown (after setting ``stop_event``) so no vision call starts after
    the final model unload.

    ``label`` is appended to the success log line ("CLI" / "Discord")
    so split logs are easy to grep.
    """
    try:
        from config import (
            SCREEN_AWARENESS_ENABLED,
            SCREEN_CAPTURE_INTERVAL_SEC,
            SCREEN_VISION_MODEL,
            SCREEN_CHANGE_THRESHOLD,
            SCREEN_VISION_BACKEND,
            SCREEN_GAME_CAPTURE_SEC,
            SCREEN_GAME_VISION_BACKEND,
            SCREEN_GAME_CAPTURE_MIN_SEC,
            SCREEN_VISION_MODEL_CLOUD,
        )
    except Exception as e:
        print(f"[SCREEN] Config import failed: {e}")
        return (None, None)

    if not SCREEN_AWARENESS_ENABLED:
        return (None, None)

    # Hard floor on game-mode capture frequency to cap cloud-vision spend
    # — see audit §5. Mirrors the inline computation in both entry points.
    game_capture_sec = max(
        float(SCREEN_GAME_CAPTURE_SEC), float(SCREEN_GAME_CAPTURE_MIN_SEC)
    )

    try:
        from runtime.screen_awareness import ScreenContext, screen_awareness_loop
        from tools.builtins import set_screen_context

        ctx = ScreenContext()
        set_screen_context(ctx)

        def _thread_target() -> None:
            screen_awareness_loop(
                context=ctx,
                capture_interval_sec=SCREEN_CAPTURE_INTERVAL_SEC,
                change_threshold=SCREEN_CHANGE_THRESHOLD,
                vision_model=SCREEN_VISION_MODEL,
                vision_backend=SCREEN_VISION_BACKEND,
                ollama_host=ollama_host,
                is_speaking_fn=is_speaking_fn,
                is_awake_fn=is_awake_fn,
                ollama_coordinator=ollama_coordinator,
                stop_event=stop_event,
                game_mode_fn=game_mode_fn,
                game_capture_sec=game_capture_sec,
                game_vision_backend=SCREEN_GAME_VISION_BACKEND,
                vision_model_cloud=SCREEN_VISION_MODEL_CLOUD,
            )

        thread = threading.Thread(
            target=_thread_target,
            daemon=True,
            name=f"screen-awareness-{label or 'main'}",
        )
        thread.start()
        suffix = f" ({label})" if label else ""
        print(
            f"[SCREEN] Screen awareness started{suffix} "
            f"(model={SCREEN_VISION_MODEL}, backend={SCREEN_VISION_BACKEND})."
        )
        return (ctx, thread)
    except Exception as e:
        suffix = f" ({label})" if label else ""
        print(f"[SCREEN] Screen awareness not available{suffix}: {e}")
        return (None, None)


__all__ = ("start_screen_awareness_thread",)
