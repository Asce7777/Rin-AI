# brains/router.py
from __future__ import annotations

from typing import Sequence

from contracts import RouteDecision, Transcript, IntentResult, RuntimeState


def decide_route(
    transcript: Transcript,
    intent: IntentResult,
    *,
    force_openai_words: Sequence[str],
    local_max_chars: int,
    state: RuntimeState,
) -> RouteDecision:
    """
    Router B contract + Router A injectability.
    - Uses transcript.trace_id for end-to-end tracing
    - No config imports (pass knobs in)
    """
    t = (transcript.normalized_text or "").strip()
    tlow = t.lower()

    # Hard rules: local commands / exits always local.
    # (Keep this list tight — only things that truly require local side-effects.)
    if intent.exit or intent.name in {"sleep", "stt_mode"}:
        return RouteDecision(
            trace_id=transcript.trace_id,
            route="LOCAL",
            why="hard control handled locally",
            meta={"intent": intent.name, "exit": bool(intent.exit)},
        )
    
    # User Prompted Brain Selection
    forced_mode = (state.chat_mode or "auto").lower().strip()
    if forced_mode == "cloud":
        return RouteDecision(
            trace_id=transcript.trace_id,
            route="OPENAI",
            why="forced by runtime_state.chat_mode=cloud",
            meta={"chat_mode": forced_mode},
        )
    if forced_mode == "local":
        return RouteDecision(
            trace_id=transcript.trace_id,
            route="LOCAL",
            why="forced by runtime_state.chat_mode=local",
            meta={"chat_mode": forced_mode},
        )

    # Keyword heuristic -> OpenAI
    matched = [w for w in force_openai_words if w and (w in tlow)]
    if matched:
        return RouteDecision(
            trace_id=transcript.trace_id,
            route="OPENAI",
            why="keyword suggests complex reasoning",
            meta={"matched": matched},
        )

    # Length heuristic -> OpenAI
    if len(t) > int(local_max_chars):
        return RouteDecision(
            trace_id=transcript.trace_id,
            route="OPENAI",
            why=f"message length {len(t)} > {local_max_chars}",
            meta={"len": len(t), "threshold": int(local_max_chars)},
        )

    # Default -> local
    return RouteDecision(
        trace_id=transcript.trace_id,
        route="LOCAL",
        why="short/simple chat; local response OK",
        meta={"len": len(t)},
    )