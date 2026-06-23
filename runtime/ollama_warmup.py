"""Shared Ollama warmup helper (audit REF-3).

Both ``main.py`` and ``discord_bot.py`` previously defined an identical
``_maybe_warm_ollama`` closure that pinged the local model so it would be
resident in memory by the time the user spoke. They now share this builder.

Why a builder instead of a top-level function? The warmup ping calls
``call_local`` which is bound to a specific ``BrainKnobs``-derived caller
created per-process. Returning a closure keeps that binding explicit
without forcing every caller to pass the brain plumbing through.
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional

from brains.ollama_coordinator import OllamaCoordinator
from config import OLLAMA_WARMUP


def make_ollama_warmup(
    *,
    coordinator: OllamaCoordinator,
    warm_lock: threading.Lock,
    call_local: Callable[[str, str, Dict[str, Any]], str],
    enabled: Optional[bool] = None,
    idle_skip_seconds: float = 5.0,
) -> Callable[..., None]:
    """Return a thread-safe ``_maybe_warm_ollama(*, reason="")`` callable.

    Parameters
    ----------
    coordinator:
        Shared ``OllamaCoordinator`` for activity tracking + chat-session
        bracketing. Avoids racing the screen awareness loop into the cold
        Ollama process.
    warm_lock:
        Lock held for the duration of the warmup ping so concurrent
        warmups don't hammer Ollama.
    call_local:
        The brain caller. Bound at builder time so each entry point can
        wire up its own ``build_brain_callers`` output.
    enabled:
        Override for ``OLLAMA_WARMUP``. Defaults to the config value.
    idle_skip_seconds:
        Skip warming if the model is already loaded *and* the last
        activity was within this many seconds. Avoids redundant pings.
    """
    if enabled is None:
        enabled = OLLAMA_WARMUP

    def _maybe_warm_ollama(*, reason: str = "") -> None:
        if not enabled:
            return
        with warm_lock:
            if coordinator.model_loaded and coordinator.idle_seconds < idle_skip_seconds:
                return
            try:
                with coordinator.chat_session():
                    _ = call_local("ping", "You are a system warmup. Reply with 'ok'.", {})
                msg = (
                    f"[OLLAMA] warmup complete ({reason})"
                    if reason
                    else "[OLLAMA] warmup complete"
                )
                print(msg)
            except Exception as e:
                print(f"[OLLAMA] warmup failed: {e}")

    return _maybe_warm_ollama


__all__ = ("make_ollama_warmup",)
