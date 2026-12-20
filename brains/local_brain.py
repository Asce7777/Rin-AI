# brains/local_brain.py
from __future__ import annotations

import json
import os
from functools import wraps
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional
import re
from brains.ollama_http import normalize_ollama_host, is_loopback_host, open_ollama

if TYPE_CHECKING:
    from brains.chat import ChatResult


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
    top_p: float = 0.0  # 0 = use model default
    top_k: int = 0  # 0 = use model default
    think: bool = False
    max_image_side: int = 0  # vision_chat downscales larger images; 0 = send as-is

    def __post_init__(self):
        object.__setattr__(self, "host", normalize_ollama_host(self.host))


def _retry_runner_startup(function):
    """Retry one crashed model load, never replay speech already emitted."""
    @wraps(function)
    def call(cfg, *args, **kwargs):
        emitted = False
        callback = kwargs.get("on_sentence")
        if callback is not None:
            def tracked(sentence):
                nonlocal emitted
                emitted = True
                return callback(sentence)
            kwargs["on_sentence"] = tracked
        for attempt in range(2):
            try:
                # A cancelled/failed request may still have loaded the model.
                # Shutdown must attempt unloading it even without a response.
                _UNLOADED_MODELS.discard((cfg.host, cfg.model))
                return function(cfg, *args, **kwargs)
            except RuntimeError as error:
                message = str(error).lower()
                startup_failure = "shared object initialization failed" in message and (
                    "ollama http 500" in message or "ollama vision http 500" in message or "ollama error:" in message
                )
                if attempt or emitted or not startup_failure:
                    raise
                _health_cache_clear(cfg.host)
                print(f"[OLLAMA] CUDA runner initialization failed at {cfg.host}; retrying model load once on the same GPU backend.")
                time.sleep(0.25)
    return call


def _healthcheck(cfg: OllamaConfig, timeout_s: float = 1.0) -> bool:
    try:
        url = cfg.host.rstrip("/") + "/api/tags"
        req = urllib.request.Request(url, method="GET")
        with open_ollama(req, timeout=timeout_s) as resp:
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
_startup_lock = threading.Lock()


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
    _UNLOADED_MODELS.discard((cfg.host, cfg.model))


def ensure_server_running(cfg: OllamaConfig) -> None:
    if _health_cache_hit(cfg.host):
        return
    with _startup_lock:
        _ensure_server_running(cfg)


def _ensure_server_running(cfg: OllamaConfig) -> None:
    if _health_cache_hit(cfg.host):
        return
    if _healthcheck(cfg):
        _health_cache_set(cfg.host)
        return
    _health_cache_clear(cfg.host)
    if not cfg.auto_start:
        raise RuntimeError("[OLLAMA] Not running and auto-start disabled.")
    if not is_loopback_host(cfg.host):
        raise RuntimeError(f"Ollama endpoint {cfg.host} is unavailable; automatic startup is only supported for loopback hosts.")

    print("\n[OLLAMA] Not running — starting Ollama server...")
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "OLLAMA_HOST": cfg.host},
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
        out = subprocess.check_output(["ollama", "list"], text=True, stderr=subprocess.DEVNULL,
                                      env={**os.environ, "OLLAMA_HOST": cfg.host})
        installed = {line.split()[0].lower() for line in out.splitlines()[1:] if line.split()}
        wanted = cfg.model.lower()
        if wanted in installed or (":" not in wanted and f"{wanted}:latest" in installed):
            return
    except Exception:
        pass

    print(f"\n[OLLAMA] Model '{cfg.model}' not found — pulling (can take a while)...")
    subprocess.check_call(["ollama", "pull", cfg.model], env={**os.environ, "OLLAMA_HOST": cfg.host})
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
    if cfg.top_p > 0:
        opts["top_p"] = cfg.top_p
    if cfg.top_k > 0:
        opts["top_k"] = cfg.top_k
    return opts


@_retry_runner_startup
def chat(
    cfg: OllamaConfig,
    user_text: str,
    system_prompt: str,
    timeout_s: float = 60.0,
    *,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    url = cfg.host.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
        "think": cfg.think,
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
    request_kwargs = {"cancel_events": (cancel_event,)} if cancel_event is not None else {}
    try:
        with open_ollama(req, timeout=timeout_s, **request_kwargs) as resp:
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
    except OSError:
        # Refused or dropped: Ollama went away. Forget "it answered a moment ago", so the next
        # call checks (and restarts it) instead of failing the same way for half a minute.
        _health_cache_clear(cfg.host)
        raise


@_retry_runner_startup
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
    from brains.stream_split import streaming_sentences

    url = cfg.host.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "stream": True,
        "think": cfg.think,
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

    full_text = ""
    _t_request = time.perf_counter()
    _t_first_token = 0.0

    def _emit(sentence: str) -> None:
        if splitter is not None and splitter.count == 1:
            print(f"[STREAM] first-token: {_t_first_token - _t_request:.2f}s, "
                  f"first-sentence: {time.perf_counter() - _t_request:.2f}s")
        on_sentence(sentence)

    splitter = streaming_sentences(_emit, first_sentence_min_chars) if on_sentence else None

    try:
        with open_ollama(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue

                if chunk.get("error"):
                    raise RuntimeError(f"Ollama error: {chunk['error']}")
                token = (chunk.get("message") or {}).get("content") or ""
                if not token:
                    if chunk.get("done"):
                        break
                    continue

                if not _t_first_token:
                    _t_first_token = time.perf_counter()

                full_text += token
                if splitter is not None:
                    splitter.feed(token)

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
    except OSError:
        # Refused or dropped: Ollama went away. Forget "it answered a moment ago", so the next
        # call checks (and restarts it) instead of failing the same way for half a minute.
        _health_cache_clear(cfg.host)
        raise

    touch_server_alive(cfg)
    if splitter is not None:
        splitter.flush()

    _total = time.perf_counter() - _t_request
    _count = splitter.count if splitter is not None else 0
    print(f"[STREAM] done: {_count} sentence(s) in {_total:.2f}s")
    return full_text.strip()


_TOOL_CALL_TEXT_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _to_ollama_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            # Qwen's template renders an assistant turn's content OR its tool
            # calls, never both; keep the calls so the tool responses line up.
            out.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": c.name, "arguments": c.arguments}}
                    for c in m["tool_calls"]
                ],
            })
        elif role == "tool":
            out.append({"role": "tool", "content": m.get("content", ""), "tool_name": m.get("name", "")})
        else:
            out.append({"role": role, "content": m.get("content", "")})
    return out


@_retry_runner_startup
def chat_messages(
    cfg: OllamaConfig,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    on_sentence: Optional[Callable[[str], None]] = None,
    first_sentence_min_chars: int = 0,
    timeout_s: float = 90.0,
) -> "ChatResult":
    """Multi-turn chat with optional native tool calling, streamed sentence by sentence."""
    from brains.chat import ChatResult, ToolCallRequest
    from brains.stream_split import streaming_sentences
    from brains.context_budget import fit_chat_history

    messages = fit_chat_history(messages, tools, cfg.num_ctx)

    payload: Dict[str, Any] = {
        "model": cfg.model,
        "messages": _to_ollama_messages(messages),
        "stream": True,
        "think": cfg.think,
    }
    if tools:
        payload["tools"] = tools
    keep_alive = _normalize_keep_alive(cfg.keep_alive)
    if keep_alive:
        payload["keep_alive"] = keep_alive
    opts = _build_options(cfg)
    if opts:
        payload["options"] = opts
    req = urllib.request.Request(
        cfg.host.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    content = ""
    calls: List[ToolCallRequest] = []
    splitter = streaming_sentences(on_sentence, first_sentence_min_chars) if on_sentence else None
    t0 = time.perf_counter()
    t_first = 0.0
    stats: Dict[str, Any] = {}
    try:
        with open_ollama(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    raise RuntimeError(f"Ollama error: {chunk['error']}")
                msg = chunk.get("message") or {}
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments") or {}
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except json.JSONDecodeError:
                            args = {}
                    calls.append(ToolCallRequest(
                        id=str(tc.get("id") or f"call_{len(calls) + 1}"),
                        name=str(fn.get("name") or ""),
                        arguments=args if isinstance(args, dict) else {},
                    ))
                token = msg.get("content") or ""
                if token:
                    if not t_first:
                        t_first = time.perf_counter()
                    content += token
                    if splitter is not None:
                        splitter.feed(token)
                if chunk.get("done"):
                    stats = chunk
                    break
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="ignore")
        except Exception:
            pass
        _health_cache_clear(cfg.host)
        raise RuntimeError(f"Ollama HTTP {e.code}: {body or e.reason}") from e
    except OSError:
        # Refused or dropped: Ollama went away. Forget "it answered a moment ago", so the next
        # call checks (and restarts it) instead of failing the same way for half a minute.
        _health_cache_clear(cfg.host)
        raise

    touch_server_alive(cfg)
    if not stats:
        # A clean TCP EOF is not necessarily a completed model response.
        # Keep emitted text but make this failure visible to the caller.
        print("[CHAT] incomplete stream: missing final done record")
    if splitter is not None:
        splitter.flush()

    # Fallback for tool calls the server left in the text instead of parsing.
    if not calls and "<tool_call>" in content:
        for m in _TOOL_CALL_TEXT_RE.finditer(content):
            try:
                obj = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            args = obj.get("arguments") if isinstance(obj.get("arguments"), dict) else {}
            calls.append(ToolCallRequest(id=f"call_{len(calls) + 1}", name=str(obj.get("name") or ""), arguments=args))
        content = _TOOL_CALL_TEXT_RE.sub("", content)

    first = f"first-token {t_first - t0:.2f}s, " if t_first else ""
    prompt_eval = (stats.get("prompt_eval_duration") or 0) / 1e9
    print(
        f"[CHAT] local {first}done {time.perf_counter() - t0:.2f}s "
        f"(prompt {stats.get('prompt_eval_count', '?')} tok / {prompt_eval:.2f}s) "
        f"tool_calls={[c.name for c in calls]} "
        f"finish={stats.get('done_reason', 'stop' if stats else 'incomplete')} "
        f"generated={stats.get('eval_count', '?')} ctx={cfg.num_ctx or 'model-default'}"
    )
    return ChatResult(
        content=content.strip(), tool_calls=calls,
        finish_reason=str(stats.get("done_reason") or ("stop" if stats else "incomplete")),
        usage={key: stats[key] for key in ("prompt_eval_count", "eval_count") if key in stats},
    )


def encode_image_b64(image_path: str, max_side: int) -> str:
    """Base64 PNG for the vision model, shrunk so its longest side is <= ``max_side``."""
    import base64

    if max_side > 0:
        try:
            import io
            from PIL import Image
            with Image.open(image_path) as img:
                if max(img.size) > max_side:
                    small = img.convert("RGB")
                    small.thumbnail((max_side, max_side), Image.LANCZOS)
                    buf = io.BytesIO()
                    small.save(buf, format="PNG")
                    return base64.b64encode(buf.getvalue()).decode("utf-8")
        except Exception as e:
            print(f"[VISION] downscale skipped: {e}")
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


@_retry_runner_startup
def vision_chat(
    cfg: OllamaConfig,
    image_path: str,
    prompt: str,
    *,
    timeout_s: float = 60.0,
    cancel_event: Optional[threading.Event] = None,
    stop_event: Optional[threading.Event] = None,
) -> str:
    """Send an image + prompt to an Ollama multimodal model for analysis.

    The model must support vision (e.g., qwen3-vl, llava, minicpm-v).
    The image is base64-encoded and included in the Ollama message payload.

    Returns the model's text response.
    """
    b64 = encode_image_b64(image_path, cfg.max_image_side)

    url = cfg.host.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.model,
        "messages": [{
            "role": "user",
            "content": prompt,
            "images": [b64],
        }],
        "stream": False,
        "think": cfg.think,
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
        with open_ollama(req, timeout=timeout_s, cancel_events=(cancel_event, stop_event)) as resp:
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
    key = (cfg.host, cfg.model)
    if key in _UNLOADED_MODELS:
        return
    try:
        subprocess.check_call(
            ["ollama", "stop", cfg.model],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "OLLAMA_HOST": cfg.host},
            timeout=10.0,
        )
        print(f"[OLLAMA] Unloaded model '{cfg.model}'.")
        _UNLOADED_MODELS.add(key)
    except FileNotFoundError:
        # If ollama isn't on PATH, just skip
        print("[OLLAMA] Could not unload model (ollama not found on PATH).")
    except Exception as e:
        # Don't crash shutdown if unload fails
        print(f"[OLLAMA] Unload failed: {e}")
