# runtime/backchannel.py
"""Short backchannel reply generation shared between CLI and Discord.

Audit REF-4 / dead-code §4: this is the single owner of the backchannel
system prompt. ``runtime.conversation_manager.generate_backchannel_prompt``
is preserved as a thin wrapper that adds the tone hint Discord wants,
but it sources the base prompt from here so we don't drift.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from runtime.conversation_manager import EmotionalTone

BACKCHANNEL_SYSTEM_PROMPT = (
    "You are Rin, a dry, quick, attentive AI companion. Reply in one very short, natural phrase only (1-8 words). "
    "Use backchannels like: yeah, got it, which one?, wait what?, oh really?, sure, okay, mhm, right. "
    "Match the user's tone: if they sound unsure, say something like 'which part?' or 'want me to clarify?'; "
    "if they're telling a story, just acknowledge: 'oh wow', 'no way', 'that's wild'. "
    "No full sentences or explanations."
)


def generate_backchannel_prompt(user_text: str, tone: "EmotionalTone") -> str:
    """Build a tone-aware backchannel prompt.

    Used by Discord which has live ``ConversationContext.current_tone``;
    the CLI path goes through ``backchannel_reply`` directly with the
    tone-agnostic system prompt for now.
    """
    from runtime.conversation_manager import tone_instruction
    tone_hint = tone_instruction(tone)
    return f"{BACKCHANNEL_SYSTEM_PROMPT}\n{tone_hint}\nUser said: \"{user_text}\""


def backchannel_reply(
    user_text: str,
    call_local: Callable[..., str],
    call_openai: Callable[..., str],
    tone: Optional["EmotionalTone"] = None,
) -> str:
    """Fast path: short backchannel when intent is unclear. Returns one short phrase.

    Prefers OpenAI (cheap+fast TTFT for 1-8 token replies) and falls back
    to the local Ollama model if cloud is unreachable — see audit LAT-7.
    The local model spins through prompt/eval that easily takes 1-2s for
    a single token; OpenAI returns a backchannel in ~250-500ms.

    Pass ``tone`` (the live ConversationContext tone) to get an
    emotionally-matched backchannel instead of the generic prompt.
    """
    prompt = BACKCHANNEL_SYSTEM_PROMPT
    if tone is not None:
        try:
            prompt = generate_backchannel_prompt(user_text, tone)
        except Exception:
            prompt = BACKCHANNEL_SYSTEM_PROMPT
    meta: Dict[str, Any] = {}
    out = ""
    try:
        out = call_openai(user_text or "?", prompt, meta)
    except Exception as cloud_err:
        try:
            out = call_local(user_text or "?", prompt, meta)
        except Exception as local_err:
            print(f"[BACKCHANNEL] cloud and local both failed: {cloud_err} / {local_err}")
    if not out or not isinstance(out, str):
        return "Mm?"
    out = out.strip()
    if not out:
        return "Mm?"
    return out[:80].split("\n")[0].strip()
