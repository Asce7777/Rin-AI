# brains/openai_brain.py
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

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

    return final or str(resp)


# Sentence boundary pattern for streaming (matches local_brain's …/ellipsis support)
_SENTENCE_END_RE = re.compile(r"[.!?…]\s")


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
    sentence_buf = ""
    _emitted_count = 0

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
        sentence_buf += delta

        # Fire callback at sentence boundaries
        if on_sentence:
            while True:
                m = _SENTENCE_END_RE.search(sentence_buf)
                if not m:
                    break
                end = m.end()
                sentence = sentence_buf[:end].strip()
                # Defer the first emission if it's below the configured
                # minimum character threshold (e.g. single-word "Yes.").
                if (
                    _emitted_count == 0
                    and first_sentence_min_chars > 0
                    and sentence
                    and len(sentence) < first_sentence_min_chars
                ):
                    break
                sentence_buf = sentence_buf[end:]
                if sentence:
                    _emitted_count += 1
                    on_sentence(sentence)

    # Flush remaining buffer
    if on_sentence and sentence_buf.strip():
        on_sentence(sentence_buf.strip())

    return full_text.strip()
