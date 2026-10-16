# brains/openai_brain.py
from __future__ import annotations

import json
import os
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


def is_ready() -> bool:
    return (OpenAI is not None) and bool(os.environ.get("OPENAI_API_KEY"))


def chat(cfg: OpenAIChatConfig, text: str, system_prompt: str) -> str:
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Cannot call OpenAI chat.")

    client = OpenAI()
    resp = client.responses.create(
        model=cfg.model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        store=cfg.store,
    )
    return _output_text(resp) or str(resp)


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
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Cannot call OpenAI.")
    # No SDK retries: the caller falls back to the local expert right away,
    # and retrying a quota error just adds seconds of dead air.
    client = OpenAI().with_options(timeout=float(timeout_s), max_retries=0)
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
    try:
        resp = client.responses.create(**kwargs)
    except Exception as e:
        if "reasoning" in kwargs and getattr(e, "status_code", None) == 400 and "reasoning" in str(e).lower():
            kwargs.pop("reasoning")
            resp = client.responses.create(**kwargs)
        else:
            raise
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
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Cannot call OpenAI chat.")

    client = OpenAI()

    # Pass the audit-promised request timeout through to the SDK — see
    # audit §4. Previously ``timeout_s`` was accepted but ignored, so a
    # hung connection would block forever instead of failing fast.
    create_kwargs: Dict[str, Any] = {
        "model": cfg.model,
        "input": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        "store": cfg.store,
        "stream": True,
    }
    if timeout_s and timeout_s > 0:
        # Per-request timeout (does not mutate the global client config).
        request_client = client.with_options(timeout=float(timeout_s))
    else:
        request_client = client
    stream = request_client.responses.create(**create_kwargs)

    full_text = ""
    splitter = streaming_sentences(on_sentence, first_sentence_min_chars) if on_sentence else None

    for event in stream:
        # Extract delta text from the streaming event
        delta = ""
        event_type = getattr(event, "type", "")

        if event_type == "response.output_text.delta":
            delta = getattr(event, "delta", "") or ""
        elif event_type == "response.output_text.done":
            pass
        elif event_type == "response.completed":
            break
        else:
            continue

        if not delta:
            continue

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
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Cannot call OpenAI chat.")

    client = OpenAI().with_options(timeout=float(timeout_s))
    kwargs: Dict[str, Any] = {
        "model": cfg.model,
        "messages": _to_openai_messages(messages),
        "stream": True,
    }
    if tools:
        kwargs["tools"] = tools
    if cfg.store:
        kwargs["store"] = True
    stream = client.chat.completions.create(**kwargs)

    content = ""
    partial: Dict[int, Dict[str, str]] = {}
    splitter = streaming_sentences(on_sentence, first_sentence_min_chars) if on_sentence else None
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
