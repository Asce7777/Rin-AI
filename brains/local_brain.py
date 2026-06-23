# brains/local_brain.py
from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional
import re


@dataclass(frozen=True)
class OllamaConfig:
    host: str
    model: str
    auto_start: bool = True
    auto_pull: bool = False
    keep_alive: Optional[str] = None
    num_ctx: int = 0  # 0 = use model default
    temperature: float = 0.0  # 0 = use model default
    repeat_penalty: float = 0.0  # 0 = use model default


def _healthcheck(cfg: OllamaConfig, timeout_s: float = 1.0) -> bool:
    try:
        url = cfg.host.rstrip("/") + "/api/tags"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status == 200
    except Exception:
        return False


# Positive-cache the /api/tags healthcheck so every chat/chat_stream call
# doesn't re-probe Ollama. Once we've seen it alive, every successful
# request refreshes the TTL via touch_server_alive(); we only re-verify
# when the cache expires or a request has explicitly marked it stale.
_HEALTH_CACHE_TTL_S = 30.0
_health_cache_lock = threading.Lock()
_health_cache: dict[str, float] = {}  # host -> expiry epoch (positive entries only)


def _health_cache_hit(host: str) -> bool:
    with _health_cache_lock:
        expiry = _health_cache.get(host, 0.0)
    return expiry > time.time()


def _health_cache_set(host: str, ttl: float = _HEALTH_CACHE_TTL_S) -> None:
    with _health_cache_lock:
        _health_cache[host] = time.time() + ttl


def _health_cache_clear(host: str) -> None:
    with _health_cache_lock:
        _health_cache.pop(host, None)


def touch_server_alive(cfg: OllamaConfig) -> None:
    """Mark Ollama as alive (call after any successful request).

    Also discards the model from the "already unloaded" set, since a
    successful chat/vision response means the model is resident again
    (Ollama auto-loads on demand). Without this, a single idle unload
    would permanently disable subsequent unload_model() calls for the
    rest of the process lifetime — see audit BUG-2.
    """
    _health_cache_set(cfg.host)
    _UNLOADED_MODELS.discard(cfg.model)


def ensure_server_running(cfg: OllamaConfig) -> None:
    if _health_cache_hit(cfg.host):
        return
    if _healthcheck(cfg):
        _health_cache_set(cfg.host)
        return
    _health_cache_clear(cfg.host)
    if not cfg.auto_start:
        raise RuntimeError("[OLLAMA] Not running and auto-start disabled.")

    print("\n[OLLAMA] Not running — starting Ollama server...")
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0),
        )
    except FileNotFoundError as e:
        raise RuntimeError(
            "Could not find 'ollama' on PATH. Install Ollama and ensure `ollama` works in a terminal."
        ) from e

    t0 = time.time()
    while time.time() - t0 < 8.0:
        if _healthcheck(cfg, timeout_s=1.0):
            _health_cache_set(cfg.host)
            print("[OLLAMA] Server is up.")
            return
        time.sleep(0.25)

    raise RuntimeError("[OLLAMA] Started server but it did not become ready.")


def ensure_model_pulled(cfg: OllamaConfig) -> None:
    if not cfg.auto_pull:
        return
    try:
        out = subprocess.check_output(["ollama", "list"], text=True, stderr=subprocess.DEVNULL)
        if cfg.model.lower() in out.lower():
            return
    except Exception:
        pass

    print(f"\n[OLLAMA] Model '{cfg.model}' not found — pulling (can take a while)...")
    subprocess.check_call(["ollama", "pull", cfg.model])
    print("[OLLAMA] Pull complete.")


def _normalize_keep_alive(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    # Support "-1" as "very long" keep-alive.
    if raw == "-1":
        return "87600h"  # ~10 years
    if re.fullmatch(r"\d+", raw):
        return f"{raw}s"
    if re.fullmatch(r"\d+(ms|s|m|h|d|w)", raw):
        return raw
    return raw


def _build_options(cfg: OllamaConfig) -> dict:
    opts = {}
    if cfg.num_ctx > 0:
        opts["num_ctx"] = cfg.num_ctx
    if cfg.temperature > 0:
        opts["temperature"] = cfg.temperature
    if cfg.repeat_penalty > 0:
        opts["repeat_penalty"] = cfg.repeat_penalty
    return opts


def chat(
    cfg: OllamaConfig,
    user_text: str,
    system_prompt: str,
    timeout_s: float = 60.0,
) -> str:
    url = cfg.host.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
    }
    keep_alive = _normalize_keep_alive(cfg.keep_alive)
    if keep_alive:
        payload["keep_alive"] = keep_alive
    opts = _build_options(cfg)
    if opts:
        payload["options"] = opts
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            j = json.loads(raw)
            msg = (j.get("message") or {}).get("content") or ""
            touch_server_alive(cfg)
            return str(msg).strip()
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        _health_cache_clear(cfg.host)
        raise RuntimeError(f"Ollama HTTP {e.code}: {body or e.reason}") from e


def chat_stream(
    cfg: OllamaConfig,
    user_text: str,
    system_prompt: str,
    *,
    on_sentence: "Optional[Callable[[str], None]]" = None,
    timeout_s: float = 60.0,
    first_sentence_min_chars: int = 0,
) -> str:
    """Stream tokens from Ollama, calling *on_sentence* as each sentence completes.

    This enables overlapped TTS: the callback fires as soon as a sentence
    boundary is detected in the token stream, so TTS synthesis can begin
    while the LLM is still generating the rest of the response.

    Returns the full concatenated response text.
    """
    import re as _re

    url = cfg.host.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "stream": True,
    }
    keep_alive = _normalize_keep_alive(cfg.keep_alive)
    if keep_alive:
        payload["keep_alive"] = keep_alive
    opts = _build_options(cfg)
    if opts:
        payload["options"] = opts
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    _SENTENCE_END = _re.compile(r'[.!?…]\s*$')

    full_text = ""
    buffer = ""
    _t_request = time.perf_counter()
    _t_first_token = 0.0
    _sentence_count = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                token = (chunk.get("message") or {}).get("content") or ""
                if not token:
                    if chunk.get("done"):
                        break
                    continue

                if not _t_first_token:
                    _t_first_token = time.perf_counter()

                full_text += token
                buffer += token

                if on_sentence and _SENTENCE_END.search(buffer):
                    sentence = buffer.strip()
                    # Defer the first emission if the buffered text hasn't
                    # reached the configured minimum length yet. Prevents
                    # single-word first "sentences" ("Yes.") from spawning
                    # an expensive TTS round-trip on a useless fragment.
                    defer = (
                        sentence
                        and _sentence_count == 0
                        and first_sentence_min_chars > 0
                        and len(sentence) < first_sentence_min_chars
                    )
                    if sentence and not defer:
                        _sentence_count += 1
                        if _sentence_count == 1:
                            print(f"[STREAM] first-token: {_t_first_token - _t_request:.2f}s, "
                                  f"first-sentence: {time.perf_counter() - _t_request:.2f}s")
                        on_sentence(sentence)
                        buffer = ""
                    elif not defer:
                        # Empty sentence after strip(): safe to clear
                        buffer = ""
                    # else: keep buffer intact so next token can extend it

                if chunk.get("done"):
                    break

    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        _health_cache_clear(cfg.host)
        raise RuntimeError(f"Ollama HTTP {e.code}: {body or e.reason}") from e

    touch_server_alive(cfg)
    if on_sentence and buffer.strip():
        _sentence_count += 1
        if _sentence_count == 1 and _t_first_token:
            print(f"[STREAM] first-token: {_t_first_token - _t_request:.2f}s, "
                  f"first-sentence: {time.perf_counter() - _t_request:.2f}s")
        on_sentence(buffer.strip())

    _total = time.perf_counter() - _t_request
    print(f"[STREAM] done: {_sentence_count} sentence(s) in {_total:.2f}s")
    return full_text.strip()


def vision_chat(
    cfg: OllamaConfig,
    image_path: str,
    prompt: str,
    *,
    timeout_s: float = 60.0,
) -> str:
    """Send an image + prompt to an Ollama multimodal model for analysis.

    The model must support vision (e.g., qwen3-vl, llava, minicpm-v).
    The image is base64-encoded and included in the Ollama message payload.

    Returns the model's text response.
    """
    import base64

    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    url = cfg.host.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.model,
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [b64],
        }],
        "stream": False,
    }
    keep_alive = _normalize_keep_alive(cfg.keep_alive)
    if keep_alive:
        payload["keep_alive"] = keep_alive
    opts = _build_options(cfg)
    if opts:
        payload["options"] = opts
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            j = json.loads(raw)
            msg = (j.get("message") or {}).get("content") or ""
            touch_server_alive(cfg)
            return str(msg).strip()
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        _health_cache_clear(cfg.host)
        raise RuntimeError(f"Ollama vision HTTP {e.code}: {body or e.reason}") from e


# Audit BUG-2 / §4: this set short-circuits redundant ``ollama stop`` calls
# for models that are already unloaded. It is **not** a permanent flag — the
# successful chat/generate paths in ``call_local`` (line ~72) discard the
# model from this set, so a subsequent idle-timeout will re-trigger the
# unload as expected.
_UNLOADED_MODELS: set = set()


def unload_model(cfg: OllamaConfig) -> None:
    """
    Unload the model from Ollama (frees VRAM) without stopping the Ollama server.
    Equivalent to running: `ollama stop <model>`
    """
    if cfg.model in _UNLOADED_MODELS:
        return
    try:
        subprocess.check_call(
            ["ollama", "stop", cfg.model],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"[OLLAMA] Unloaded model '{cfg.model}'.")
        _UNLOADED_MODELS.add(cfg.model)
    except FileNotFoundError:
        # If ollama isn't on PATH, just skip
        print("[OLLAMA] Could not unload model (ollama not found on PATH).")
    except Exception as e:
        # Don't crash shutdown if unload fails
        print(f"[OLLAMA] Unload failed: {e}")