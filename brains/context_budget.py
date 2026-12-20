"""Use available context while keeping enough space to finish the answer."""
from __future__ import annotations

import json
import math
from typing import Any


# Internal turn metadata. Provider message builders allowlist their wire fields;
# local continuation snapshots retain this flag when a confirmation is resumed.
SYNTHETIC_USER_KEY = "_rin_synthetic_user"


def estimate_prompt_tokens(messages: list[dict], tools: Any = None) -> int:
    # Heuristic, not the model tokenizer. Include schemas and template margin;
    # non-ASCII bytes make the estimate more conservative for multilingual text.
    body = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False, default=vars)
    return math.ceil(len(body.encode("utf-8")) / 4) + 256


def _prompt_size_parts(messages: list[dict], tools: Any) -> tuple[int, list[int]]:
    """Count the same JSON bytes once, so trimming long histories stays linear."""
    envelope = json.dumps({"messages": [], "tools": tools}, ensure_ascii=False, default=vars)
    sizes = [len(json.dumps(message, ensure_ascii=False, default=vars).encode("utf-8"))
             for message in messages]
    return len(envelope.encode("utf-8")) + sum(sizes) + 2 * max(0, len(sizes) - 1), sizes


def fit_chat_history(messages: list[dict], tools: Any, num_ctx: int) -> list[dict]:
    """Drop oldest complete exchanges, preserving system and current tool chain.

    Output headroom scales from 1024 tokens at 8K to 4096 at 64K, plus an
    estimation margin. Never slice a user request or orphan tool results.
    """
    if num_ctx <= 0:
        return list(messages)
    reserve = min(4096, max(1, num_ctx // 4), max(1024, num_ctx // 16))
    budget = num_ctx - reserve - min(256, num_ctx // 16)
    byte_count, sizes = _prompt_size_parts(messages, tools)
    users = [i for i, message in enumerate(messages)
             if message.get("role") == "user" and not message.get(SYNTHETIC_USER_KEY)]
    dropped = 0
    while math.ceil(byte_count / 4) + 256 > budget:
        if dropped + 1 >= len(users):
            raise RuntimeError(
                f"Ollama context budget exceeded: current request and tools need approximately "
                f"{math.ceil(byte_count / 4) + 256} tokens; prompt budget={budget}, "
                f"num_ctx={num_ctx}. Narrow the request or reduce attached context."
            )
        # Internal user-role nudges belong to their real user's exchange.
        # Everything through the next real user belongs to the oldest exchange.
        # Preserve any leading system/developer instructions.
        first, following = users[dropped:dropped + 2]
        byte_count -= sum(sizes[first:following]) + 2 * (following - first)
        dropped += 1
    fitted = list(messages) if not dropped else messages[:users[0]] + messages[users[dropped]:]
    if dropped:
        print(f"[CONTEXT] dropped {dropped} old exchange(s); estimated_prompt="
              f"{math.ceil(byte_count / 4) + 256} output_reserve={reserve} num_ctx={num_ctx}")
    return fitted
