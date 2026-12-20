# runtime/screen_awareness.py
"""Continuous screen and game awareness system for Rin.

Runs as a background thread that periodically captures the screen and
analyzes it with a vision model, building an awareness of what the user
is doing.  Also detects foreground window changes (event-driven) and
significant visual changes via perceptual hashing to trigger immediate
re-analysis.

The latest context is exposed via `ScreenContext` and injected into the
LLM's runtime context so Rin can naturally comment on or react to
what's on screen.
"""
from __future__ import annotations

import io
import os
import time
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

try:
    import mss
    import mss.tools
except ImportError:
    mss = None  # type: ignore

try:
    from PIL import Image
    import imagehash
except ImportError:
    Image = None  # type: ignore
    imagehash = None  # type: ignore

try:
    import win32gui  # type: ignore
except ImportError:
    win32gui = None  # type: ignore

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class ScreenContext:
    """Latest awareness of what's on screen."""
    current_app: str = ""
    window_title: str = ""
    scene_description: str = ""
    last_capture_time: float = 0.0
    last_analysis_time: float = 0.0
    confidence: float = 0.0
    last_screenshot_path: Optional[str] = None
    last_hash: Optional[str] = None
    # Proactive help: consecutive analyses that looked like an error, and a
    # one-shot offer line for the agenda loop to voice (popped atomically).
    error_streak: int = 0
    pending_help_offer: str = ""
    last_help_offer_time: float = 0.0

    def pop_help_offer(self) -> Optional[str]:
        """Return and clear the pending proactive-help line, if any."""
        offer = self.pending_help_offer
        if not offer:
            return None
        self.pending_help_offer = ""
        return offer

    def to_context_string(self) -> str:
        """Render as a compact string for the LLM runtime context."""
        parts: List[str] = []
        if self.current_app:
            parts.append(f"App: {self.current_app}")
        if self.scene_description:
            parts.append(self.scene_description)
        if not parts:
            return ""
        age = time.time() - self.last_analysis_time if self.last_analysis_time else 999
        freshness = "just now" if age < 15 else f"{int(age)}s ago"
        return f"[{freshness}] " + " | ".join(parts)

    def is_stale(self, max_age_sec: float = 60.0) -> bool:
        if self.last_analysis_time <= 0:
            return True
        return (time.time() - self.last_analysis_time) > max_age_sec


# ---------------------------------------------------------------------------
# Window title detection (Windows)
# ---------------------------------------------------------------------------

def _get_foreground_window_title() -> str:
    """Return the title of the foreground window (Windows only)."""
    if win32gui is None:
        return ""
    try:
        hwnd = win32gui.GetForegroundWindow()
        return win32gui.GetWindowText(hwnd) or ""
    except Exception:
        return ""


def _extract_app_name(title: str) -> str:
    """Extract a likely application name from a window title."""
    if not title:
        return ""
    parts = title.rsplit(" - ", 1)
    if len(parts) == 2:
        return parts[-1].strip()
    parts = title.rsplit(" \u2014 ", 1)
    if len(parts) == 2:
        return parts[-1].strip()
    return title.strip()


# ---------------------------------------------------------------------------
# Screenshot + hashing
# ---------------------------------------------------------------------------

def _capture_screenshot(output_dir: str = "screenshots") -> Optional[str]:
    """Capture primary monitor and return the file path."""
    if mss is None:
        return None
    try:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        filename = f"screen_{int(time.time() * 1000)}.png"
        filepath = out / filename
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            img = sct.grab(monitor)
            mss.tools.to_png(img.rgb, img.size, output=str(filepath))
        return str(filepath)
    except Exception:
        return None


def _compute_phash(image_path: str) -> Optional[str]:
    """Compute a perceptual hash of an image for change detection."""
    if Image is None or imagehash is None:
        return None
    try:
        img = Image.open(image_path)
        return str(imagehash.phash(img))
    except Exception:
        return None


def _hash_distance(h1: Optional[str], h2: Optional[str]) -> int:
    """Hamming distance between two hex-encoded perceptual hashes."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 999
    try:
        from imagehash import hex_to_hash
        return hex_to_hash(h1) - hex_to_hash(h2)
    except Exception:
        return 999


# ---------------------------------------------------------------------------
# Vision analysis
# ---------------------------------------------------------------------------

_PERIODIC_PROMPT = (
    "Describe what is on screen. "
    "Focus on: what application or game is visible, what the user seems to be doing, "
    "and any notable content or UI elements. "
    "Try to keep it concise but include all relevant details."
)

_EVENT_PROMPT = (
    "The screen just changed significantly. Describe what is now on screen. "
    "Focus on: what application or game is visible, what the user appears to be doing, "
    "and any notable UI elements or content. "
    "Try to keep it concise but don't omit important details."
)

_GAME_PROMPT = (
    "What game is this? Describe what is happening in the game. "
    "Focus on: the game name, current scene/level, what the player is doing, "
    "and any important game state (health, score, objectives). "
    "Try to keep it concise but include all relevant details."
)


def _analyze_screenshot(
    image_path: str,
    *,
    prompt: str = _PERIODIC_PROMPT,
    vision_model: str = "",
    vision_backend: str = "local",
    ollama_host: str = "http://127.0.0.1:11434",
    cancel_event: Optional[threading.Event] = None,
    stop_event: Optional[threading.Event] = None,
) -> str:
    """Send a screenshot to a vision model for analysis.

    Routes to local Ollama multimodal model by default, falling back to
    OpenAI vision API when configured.
    """
    if vision_backend == "local":
        return _analyze_local(
            image_path, prompt=prompt, model=vision_model, host=ollama_host,
            cancel_event=cancel_event, stop_event=stop_event,
        )
    return _analyze_openai(image_path, prompt=prompt, model=vision_model)


def _analyze_local(
    image_path: str,
    *,
    prompt: str,
    model: str,
    host: str,
    cancel_event: Optional[threading.Event] = None,
    stop_event: Optional[threading.Event] = None,
) -> str:
    """Analyze a screenshot using the local Ollama multimodal model.

    Supports cancellation: if *cancel_event* (user started talking) or
    *stop_event* (shutdown) is set while the request is in-flight, we return
    early with an empty string so the loop never outlives the process's
    final model unload.
    """
    def _cancelled() -> bool:
        return bool((cancel_event and cancel_event.is_set()) or (stop_event and stop_event.is_set()))

    if _cancelled():
        return ""
    try:
        from brains.bootstrap import vision_ollama_config
        from brains.local_brain import vision_chat, ensure_server_running
        cfg = vision_ollama_config(host=host, model=model)
        ensure_server_running(cfg)

        if _cancelled():
            return ""

        result_box: Dict[str, str] = {}
        error_box: Dict[str, Exception] = {}

        def _run():
            try:
                result_box["text"] = vision_chat(
                    cfg, image_path, prompt, timeout_s=30.0,
                    cancel_event=cancel_event, stop_event=stop_event,
                )
            except Exception as e:
                error_box["err"] = e

        t = threading.Thread(target=_run, daemon=True)
        t.start()

        while t.is_alive():
            if _cancelled():
                reason = "shutdown" if stop_event and stop_event.is_set() else "user interaction"
                print(f"[SCREEN] vision call cancelled ({reason})")
                t.join(timeout=0.15)
                return ""
            t.join(timeout=0.5)

        if _cancelled():
            return ""
        if "err" in error_box:
            raise error_box["err"]
        return result_box.get("text", "")
    except Exception as e:
        print(f"[SCREEN] local vision error: {e}")
        return ""


def _analyze_openai(image_path: str, *, prompt: str, model: str) -> str:
    """Analyze a screenshot using the OpenAI vision API (fallback)."""
    from brains.openai_brain import is_ready, request_client
    if not is_ready():
        return ""
    try:
        from brains.local_brain import encode_image_b64
        from config import VISION_MAX_IMAGE_SIDE
        b64 = encode_image_b64(image_path, VISION_MAX_IMAGE_SIDE)
        with request_client(timeout_s=30.0) as client:
            resp = client.responses.create(
                model=model or "gpt-4o-mini",
                input=[{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                    ],
                }],
            )
        out = getattr(resp, "output_text", None) or ""
        if not out:
            for item in getattr(resp, "output", []) or []:
                for c in getattr(item, "content", []) or []:
                    if getattr(c, "type", None) == "output_text":
                        out = getattr(c, "text", "") or ""
                        break
                if out:
                    break
        return out.strip()
    except Exception as e:
        print(f"[SCREEN] openai vision error: {e}")
        return ""


# ---------------------------------------------------------------------------
# Cleanup
# ---------------------------------------------------------------------------

def _cleanup_old_screenshots(directory: str, max_files: int = 20) -> None:
    """Trim screenshot folder by age first, then by count.

    The age cap (``SCREENSHOT_RETENTION_DAYS``, default 7 days) is the primary
    guard so we don't keep weeks of stale screen captures sitting on disk.
    The ``max_files`` count cap is a secondary guard for bursty sessions that
    snap many screenshots in a single day.
    """
    try:
        from runtime.retention import sweep_screenshots
        sweep_screenshots(directory=directory, max_files=max_files)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Background loop
# ---------------------------------------------------------------------------

def screen_awareness_loop(
    *,
    context: ScreenContext,
    capture_interval_sec: float = 20.0,
    change_threshold: int = 12,
    vision_model: str = "",
    vision_backend: str = "local",
    ollama_host: str = "http://127.0.0.1:11434",
    screenshot_dir: str = "screenshots",
    is_speaking_fn: Optional[Callable[[], bool]] = None,
    is_awake_fn: Optional[Callable[[], bool]] = None,
    ollama_coordinator=None,
    stop_event: threading.Event,
    game_mode_fn: Optional[Callable[[], bool]] = None,
    game_capture_sec: float = 5.0,
    game_vision_backend: str = "openai",
    vision_model_cloud: str = "gpt-4o-mini",
) -> None:
    """Background loop for continuous screen awareness.

    Designed to run as a daemon thread.  Combines periodic captures with
    event-driven triggers (window title change + perceptual hash diff).

    Args:
        context: Shared ScreenContext updated in-place.
        capture_interval_sec: Seconds between periodic captures.
        change_threshold: Perceptual hash distance to trigger re-analysis.
        vision_model: Model name for local image analysis.
        vision_backend: "local" (Ollama) or "openai".
        ollama_host: Ollama server URL (used when backend is local).
        screenshot_dir: Directory for temporary screenshot files.
        is_speaking_fn: Callback returning True if Rin is currently speaking.
        is_awake_fn: Callback returning True if Rin is awake (past wake word).
                     When asleep, window titles are still tracked but expensive
                     vision analysis is skipped.
        ollama_coordinator: OllamaCoordinator instance for priority-aware
                           scheduling.  When provided, screen awareness defers
                           to user-facing chat requests automatically.
                           In-flight vision calls are cancelled when the user
                           starts interacting.
        stop_event: Threading event to signal loop shutdown.
        game_mode_fn: Callback returning True when game mode is active.
                      Overrides capture interval and vision backend.
        game_capture_sec: Capture interval in game mode.
        game_vision_backend: Vision backend override in game mode.
        vision_model_cloud: Model name for cloud (OpenAI) vision analysis.
    """
    last_window_title = ""
    last_periodic = 0.0
    _vision_cancel = threading.Event()

    # Audit §5: previously this monkey-patched ``ollama_coordinator.user_turn_start``
    # to set ``_vision_cancel`` before the real handler ran. The coordinator
    # now exposes ``register_user_turn_start_hook`` so we don't have to
    # rebind methods at a distance.
    if ollama_coordinator is not None:
        ollama_coordinator.register_user_turn_start_hook(_vision_cancel.set)

    # When screen awareness is starved by user activity it goes long
    # stretches without firing. The user has no way to see this from logs
    # (only successful captures print). Emit a one-line "still alive"
    # heartbeat at most once per minute so it's clear the loop is running
    # and *why* it isn't producing output.
    last_defer_log = 0.0
    DEFER_LOG_PERIOD = 60.0

    while not stop_event.is_set():
        stop_event.wait(2.0)
        if stop_event.is_set():
            break

        if is_speaking_fn and is_speaking_fn():
            continue

        _game_active = game_mode_fn() if game_mode_fn else False
        _interval = game_capture_sec if _game_active else capture_interval_sec
        _backend = game_vision_backend if _game_active else vision_backend

        now = time.time()
        trigger = "none"
        prompt = _PERIODIC_PROMPT

        current_title = _get_foreground_window_title()
        if current_title and current_title != last_window_title:
            last_window_title = current_title
            context.window_title = current_title
            context.current_app = _extract_app_name(current_title)
            trigger = "window_change"
            prompt = _EVENT_PROMPT

        if trigger == "none" and (now - last_periodic) >= _interval:
            trigger = "periodic"
            prompt = _PERIODIC_PROMPT

        if trigger == "none":
            continue

        if is_awake_fn and not is_awake_fn():
            continue

        # In game mode with cloud backend, skip coordinator deferral since
        # we won't be using the local GPU.
        # Clear the previous cycle's signal before checking activity. Clearing
        # it after capture would erase a user turn that began during capture.
        _vision_cancel.clear()
        if _backend == "local" and ollama_coordinator is not None and ollama_coordinator.should_screen_defer():
            now_log = time.time()
            if now_log - last_defer_log >= DEFER_LOG_PERIOD:
                reason = "user_interacting" if ollama_coordinator.user_interacting else "post-turn cooldown"
                print(f"[SCREEN] deferred ({reason}) — still alive, will retry")
                last_defer_log = now_log
            continue

        path = _capture_screenshot(screenshot_dir)
        if not path:
            continue
        context.last_capture_time = now
        context.last_screenshot_path = path

        new_hash = _compute_phash(path)
        if trigger == "periodic" and new_hash and context.last_hash:
            dist = _hash_distance(new_hash, context.last_hash)
            if dist < change_threshold:
                last_periodic = now
                continue

        if _looks_like_game(context.window_title or context.current_app):
            prompt = _GAME_PROMPT

        if stop_event.is_set():
            break
        if _backend == "local" and (
            _vision_cancel.is_set()
            or ollama_coordinator is not None and ollama_coordinator.should_screen_defer()
        ):
            continue

        _model = vision_model_cloud if _backend == "openai" else vision_model
        analysis = _analyze_screenshot(
            path, prompt=prompt, vision_model=_model,
            vision_backend=_backend, ollama_host=ollama_host,
            cancel_event=_vision_cancel, stop_event=stop_event,
        )
        if stop_event.is_set():
            break
        if analysis and ollama_coordinator is not None and _backend == "local":
            ollama_coordinator.touch()
        if analysis:
            context.scene_description = analysis
            context.last_analysis_time = now
            context.confidence = 0.8 if trigger == "window_change" else 0.6
            context.last_hash = new_hash
            _update_error_watch(context, analysis)
            try:
                from avatar.runtime import notice_scene
                notice_scene(analysis, context.current_app)
            except Exception:
                pass  # The visual body never blocks or invalidates screen analysis.
            if trigger != "periodic":
                print(f"[SCREEN] {trigger}: {context.current_app} — {analysis}")
            else:
                # Compact one-line confirmation so users can verify the loop
                # is producing useful output, without spamming the full
                # scene description on every poll.
                summary = (analysis or "").strip().splitlines()[0][:120]
                print(f"[SCREEN] periodic: {context.current_app or 'unknown'} — {summary}")

        last_periodic = now
        _cleanup_old_screenshots(screenshot_dir)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_GAME_KEYWORDS = {
    "minecraft", "fortnite", "valorant", "league of legends", "overwatch",
    "apex legends", "counter-strike", "cs2", "csgo", "dota", "genshin",
    "elden ring", "dark souls", "hollow knight", "celeste", "terraria",
    "roblox", "among us", "osu!", "osu", "steam", "epic games",
    "battlefield", "call of duty", "warzone", "rocket league", "fifa",
    "baldur's gate", "cyberpunk", "starfield", "palworld", "lethal company",
    "the finals", "helldivers", "stardew valley", "animal crossing",
}


def _looks_like_game(title_or_app: str) -> bool:
    """Heuristic: does the window title/app name look like a game?"""
    s = (title_or_app or "").lower()
    return any(kw in s for kw in _GAME_KEYWORDS)


# ---------------------------------------------------------------------------
# Proactive error help
# ---------------------------------------------------------------------------

_ERROR_MARKERS = (
    "error message", "error dialog", "an error", "exception", "traceback",
    "stack trace", "crash", "crashed", "failed to", "fatal", "blue screen",
)
# Two consecutive error-looking analyses ≈ the problem has been on screen
# for at least one full capture interval — long enough that the user is
# probably actually stuck, not just glancing at it.
_ERROR_STREAK_THRESHOLD = 2
# Don't offer help more than once per 15 minutes (Clippy guard).
_HELP_OFFER_COOLDOWN_SEC = 900.0


def _update_error_watch(context: ScreenContext, analysis: str) -> None:
    """Queue a proactive help offer when an error persists on screen."""
    s = (analysis or "").lower()
    if any(marker in s for marker in _ERROR_MARKERS):
        context.error_streak += 1
    else:
        context.error_streak = 0
        return

    now = time.time()
    if context.error_streak < _ERROR_STREAK_THRESHOLD:
        return
    if (now - context.last_help_offer_time) < _HELP_OFFER_COOLDOWN_SEC:
        return
    where = f" in {context.current_app}" if context.current_app else ""
    context.pending_help_offer = (
        f"Hey, I keep seeing an error{where} on your screen. Want a hand with it?"
    )
    context.last_help_offer_time = now
    context.error_streak = 0
