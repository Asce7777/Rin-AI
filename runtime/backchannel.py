# runtime/backchannel.py
"""Short backchannel reply generation shared between CLI and Discord."""
from __future__ import annotations

from typing import Any, Callable, Dict

BACKCHANNEL_SYSTEM_PROMPT = (
    "You are Rin, a friendly voice assistant. Reply in one very short, natural phrase only (1-8 words). "
    "Use backchannels like: yeah, got it, which one?, wait what?, oh really?, sure, okay, mhm, right. "
    "Match the user's tone: if they sound unsure, say something like 'which part?' or 'want me to clarify?'; "
    "if they're telling a story, just acknowledge: 'oh wow', 'no way', 'that's wild'. "
    "No full sentences or explanations."
)


def backchannel_reply(
    user_text: str,
    call_local: Callable[..., str],
    call_openai: Callable[..., str],
) -> str:
    """Fast path: short backchannel when intent is unclear. Returns one short phrase."""
    meta: Dict[str, Any] = {}
    out = ""
    try:
        out = call_local(user_text or "?", BACKCHANNEL_SYSTEM_PROMPT, meta)
    except Exception:
        try:
            out = call_openai(user_text or "?", BACKCHANNEL_SYSTEM_PROMPT, meta)
        except Exception:
            pass
    if not out or not isinstance(out, str):
        return "Mm?"
    out = out.strip()
    if not out:
        return "Mm?"
    return out[:80].split("\n")[0].strip()
