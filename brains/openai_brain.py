# brains/openai_brain.py
from __future__ import annotations

import json
import os
import hashlib
import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from brains.chat import ChatResult, ToolCallRequest
from brains.stream_split import streaming_sentences

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore


@dataclass(frozen=True)
class OpenAIChatConfig:
    model: str
    store: bool = False


_QUOTA_COOLDOWN_SECONDS = 300.0
_quota_lock = threading.Lock()
_quota_pauses: Dict[str, tuple[float, str]] = {}
_QUOTA_REASONS = {
    "credit_balance_exhausted": "API credits are exhausted; add credits in billing settings",
    "organization_spend_limit_exceeded": "the organization API spend limit was reached; review its limit",
    "project_spend_limit_exceeded": "the project API spend limit was reached; review its limit",
    "organization_usage_limit_exceeded": "the organization API usage limit was reached; review its limit",
    "billing_hard_limit_reached": "the API billing limit was reached; review billing settings",
    "insufficient_quota": "API quota is unavailable; check billing and usage limits",
}


class OpenAIQuotaUnavailable(RuntimeError):
    """A billing failure that repeated requests cannot repair."""
    status_code = 429
    type = "insufficient_quota"
    cooldown_managed = True

    def __init__(self, code: str, remaining_s: float) -> None:
        self.code = code
        super().__init__(
            f"OpenAI unavailable: {_QUOTA_REASONS[code]}. "
            f"Cloud requests paused; next request allowed in {max(1, math.ceil(remaining_s))}s."
        )


def _credential_fingerprint(api_key: str) -> str:
    # Keep only a digest in the cooldown registry, never credentials or prompts.
    context = [api_key] + [os.environ.get(name, "") for name in (
        "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID",
    )]
    return hashlib.sha256(json.dumps(context).encode("utf-8")).hexdigest()


def _paused_error(fingerprint: str) -> Optional[OpenAIQuotaUnavailable]:
    now = time.monotonic()
    with _quota_lock:
        for key, (until, _) in list(_quota_pauses.items()):
            if until <= now:
                _quota_pauses.pop(key, None)
        pause = _quota_pauses.get(fingerprint)
    return OpenAIQuotaUnavailable(pause[1], pause[0] - now) if pause else None


def unavailable_reason() -> Optional[str]:
    """Explain missing configuration or a current billing cooldown without I/O."""
    if OpenAI is None:
        return "openai package not installed. Run: pip install openai"
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return "OPENAI_API_KEY is not set. Cannot call OpenAI."
    paused = _paused_error(_credential_fingerprint(api_key))
    return str(paused) if paused else None


def is_ready() -> bool:
    return unavailable_reason() is None


def is_configured() -> bool:
    """Whether a cloud caller can be wired, even during a temporary cooldown."""
    return OpenAI is not None and bool(os.environ.get("OPENAI_API_KEY", "").strip())


def _quota_code(error: Exception) -> Optional[str]:
    # 429 also covers ordinary rate limits. Only structured billing/quota codes
    # trigger the long cooldown; token/request throttling can recover next turn.
    if getattr(error, "status_code", None) not in (None, 429):
        return None
    body = getattr(error, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    fields = body if isinstance(body, dict) else {}
    code = getattr(error, "code", None) or fields.get("code")
    error_type = getattr(error, "type", None) or fields.get("type")
    if code in _QUOTA_REASONS:
        return code
    return "insufficient_quota" if error_type == "insufficient_quota" else None


@contextmanager
def request_client(timeout_s: float = 60.0):
    """Share quota cooldown, bounded retries and cleanup across cloud callers."""
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if OpenAI is None or not api_key:
        raise RuntimeError(unavailable_reason())
    fingerprint = _credential_fingerprint(api_key)
    paused = _paused_error(fingerprint)
    if paused:
        raise paused
    timeout = float(timeout_s)
    if not math.isfinite(timeout) or timeout <= 0:
        timeout = 60.0
    # Rin's caller handles fallback; SDK retries would delay it after every 429.
    client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
    try:
        yield client
    except Exception as error:
        code = _quota_code(error)
        if code is not None:
            with _quota_lock:
                if fingerprint not in _quota_pauses and len(_quota_pauses) >= 16:
                    oldest = min(_quota_pauses, key=lambda key: _quota_pauses[key][0])
                    _quota_pauses.pop(oldest, None)
                _quota_pauses[fingerprint] = (time.monotonic() + _QUOTA_COOLDOWN_SECONDS, code)
            raise OpenAIQuotaUnavailable(code, _QUOTA_COOLDOWN_SECONDS) from None
        if api_key in str(error):
            raise RuntimeError("OpenAI request failed; credential-bearing error details were redacted.") from None
        raise
    finally:
        try:
            client.close()
        except Exception:
            pass  # Cleanup must not replace the response or the original failure.


@contextmanager
def _stream_events(stream):
    try:
        yield stream
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


class _StreamFailure(RuntimeError):
    def __init__(self, error: Any) -> None:
        self.code = error.get("code") if isinstance(error, dict) else getattr(error, "code", None)
        self.type = error.get("type") if isinstance(error, dict) else getattr(error, "type", None)
        message = error.get("message") if isinstance(error, dict) else getattr(error, "message", None)
        super().__init__(f"OpenAI response failed: {message or self.code or 'unknown error'}")


def _check_response(resp: Any) -> None:
    if getattr(resp, "status", None) == "failed":
        raise _StreamFailure(getattr(resp, "error", None))


def chat(cfg: OpenAIChatConfig, text: str, system_prompt: str) -> str:
    with request_client() as client:
        resp = client.responses.create(
            model=cfg.model,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": text},
            ],
            store=cfg.store,
        )
        _check_response(resp)
        return _output_text(resp)


def _output_text(resp: Any) -> str:
    # Compatible extraction (works even if SDK shape changes slightly)
    out = []
    for item in getattr(resp, "output", []) or []:
        for c in getattr(item, "content", []) or []:
            if getattr(c, "type", None) == "output_text":
                out.append(getattr(c, "text", "") or "")
    final = "".join(out).strip()

    # Some SDK versions expose output_text directly
    if not final:
        final = (getattr(resp, "output_text", None) or "").strip()
    return final


def ask(
    model: str,
    system_prompt: str,
    text: str,
    *,
    reasoning_effort: str = "",
    timeout_s: float = 60.0,
) -> str:
    """One-shot Responses API call for the expert.

    Retries without ``reasoning`` when the model doesn't accept an effort level.
    """
    kwargs: Dict[str, Any] = {
        "model": model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        "store": False,
    }
    if reasoning_effort:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    with request_client(timeout_s) as client:
        try:
            resp = client.responses.create(**kwargs)
        except Exception as e:
            if "reasoning" in kwargs and getattr(e, "status_code", None) == 400 and "reasoning" in str(e).lower():
                kwargs.pop("reasoning")
                resp = client.responses.create(**kwargs)
            else:
                raise
        _check_response(resp)
        return _output_text(resp)


def chat_stream(
    cfg: OpenAIChatConfig,
    text: str,
    system_prompt: str,
    *,
    on_sentence: Optional[Callable[[str], None]] = None,
    timeout_s: float = 60.0,
    first_sentence_min_chars: int = 0,
) -> str:
    """Stream tokens from OpenAI, calling *on_sentence* as each sentence completes.

    This enables overlapped TTS: the callback fires as soon as a sentence
    boundary is detected in the token stream, so TTS synthesis can begin
    while the LLM is still generating the rest of the response.

    Returns the full concatenated response text.
    """
    create_kwargs: Dict[str, Any] = {
        "model": cfg.model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        "store": cfg.store,
        "stream": True,
    }
    full_text = ""
    splitter = streaming_sentences(on_sentence, first_sentence_min_chars) if on_sentence else None

    with request_client(timeout_s) as client:
        with _stream_events(client.responses.create(**create_kwargs)) as stream:
            for event in stream:
                event_type = getattr(event, "type", "")
                if event_type == "error":
                    raise _StreamFailure(event)
                if event_type == "response.failed":
                    raise _StreamFailure(getattr(getattr(event, "response", None), "error", None))
                if event_type == "response.completed":
                    break
                if event_type != "response.output_text.delta":
                    continue
                delta = getattr(event, "delta", "") or ""
                if delta:
                    full_text += delta
                    if splitter is not None:
                        splitter.feed(delta)
            if splitter is not None:
                splitter.flush()

    return full_text.strip()


def _to_openai_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            out.append({
                "role": "assistant",
                "content": m.get("content") or None,
                "tool_calls": [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in m["tool_calls"]
                ],
            })
        elif role == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id", ""), "content": m.get("content", "")})
        else:
            out.append({"role": role, "content": m.get("content", "")})
    return out


def chat_messages(
    cfg: OpenAIChatConfig,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    on_sentence: Optional[Callable[[str], None]] = None,
    first_sentence_min_chars: int = 0,
    timeout_s: float = 60.0,
) -> ChatResult:
    """Multi-turn chat with optional native tool calling (Chat Completions API)."""
    kwargs: Dict[str, Any] = {
        "model": cfg.model,
        "messages": _to_openai_messages(messages),
        "stream": True,
    }
    if tools:
        kwargs["tools"] = tools
    if cfg.store:
        kwargs["store"] = True
    content = ""
    partial: Dict[int, Dict[str, str]] = {}
    splitter = streaming_sentences(on_sentence, first_sentence_min_chars) if on_sentence else None
    with request_client(timeout_s) as client:
        with _stream_events(client.chat.completions.create(**kwargs)) as stream:
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                token = getattr(delta, "content", None) or ""
                if token:
                    content += token
                    if splitter is not None:
                        splitter.feed(token)
                for tc in getattr(delta, "tool_calls", None) or []:
                    slot = partial.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function is not None:
                        slot["name"] += tc.function.name or ""
                        slot["arguments"] += tc.function.arguments or ""
            if splitter is not None:
                splitter.flush()

    calls: List[ToolCallRequest] = []
    for idx in sorted(partial):
        slot = partial[idx]
        try:
            args = json.loads(slot["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}
        calls.append(ToolCallRequest(
            id=slot["id"] or f"call_{idx + 1}",
            name=slot["name"],
            arguments=args if isinstance(args, dict) else {},
        ))
    return ChatResult(content=content.strip(), tool_calls=calls)
