# runtime/summarizers.py
"""LLM-powered summarization helpers.

Provides functions for summarizing web search results and session
highlights using the local or cloud brain.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List

from contracts import RuntimeState

from runtime.text_utils import sanitize_model_reply
from runtime.memory_format import clean_session_highlights_text


def get_user_label(state: RuntimeState) -> str:
    raw = state.user_id if state.user_id and not str(state.user_id).startswith(("discord:", "local:")) else None
    if raw:
        if isinstance(raw, str) and raw.islower() and raw.isalpha():
            return raw.capitalize()
        return raw
    if state.user_label:
        label = state.user_label
        if isinstance(label, str) and label.islower() and label.isalpha():
            return label.capitalize()
        return label
    raw = "You"
    if isinstance(raw, str) and raw.islower() and raw.isalpha():
        raw = raw.capitalize()
    return raw


def summarize_web_results_with_brain(
    *,
    query: str,
    results: List[Dict[str, Any]],
    call_local,
    call_openai,
) -> str:
    if not results:
        return "No results found."
    lines: List[str] = []
    for i, r in enumerate(results[:8], start=1):
        title = (r.get("title") or "").strip()
        snippet = (r.get("snippet") or "").strip()
        url = (r.get("url") or "").strip()
        snippet = re.sub(r"\s+", " ", snippet).strip()
        lines.append(f"{i}. Title: {title}\n   Snippet: {snippet}\n   URL: {url}")
    convo_text = (
        f"USER QUERY: {query}\n\n"
        "RESULTS:\n"
        + "\n".join(lines)
        + "\n\n"
        "Summarize the results for a spoken response."
    )
    sys_prompt = (
        "You are a concise assistant summarizing web search results.\n"
        "Use ONLY the provided snippets and titles. Do not invent facts.\n"
        "Write 2-3 sentences max. No bullets, no URLs, no tool calls."
    )
    try:
        meta2: Dict[str, Any] = {}
        draft = call_local(convo_text, sys_prompt, meta2)
    except Exception:
        try:
            meta2 = {}
            draft = call_openai(convo_text, sys_prompt, meta2)
        except Exception:
            draft = ""
    cleaned, _ = sanitize_model_reply(draft)
    cleaned = cleaned.strip()
    return cleaned or "Here are the top results. Ask me to open one if you'd like."


_VISION_ERROR_PREFIXES = ("local vision error", "vision error", "vision api not available")


def summarize_vision_for_reply(
    *,
    question: str,
    analysis: str,
    call_local,
    call_openai,
) -> str:
    """Turn a raw vision-model description into Rin's short spoken answer.

    Vision models answer with long Markdown reports; returning those as the
    reply meant headings and bullet lists were read aloud.
    """
    analysis = (analysis or "").strip()
    if not analysis or analysis.lower().startswith(_VISION_ERROR_PREFIXES):
        return "I couldn't get a good look at the screen just now — my vision model hiccupped."
    sys_prompt = (
        "You are Rin, a witty voice companion who can see the user's screen.\n"
        "Using ONLY the screen description provided, answer the user's question in "
        "1-3 short, natural spoken sentences. No markdown, lists, or headings. "
        "Don't mention 'the screenshot' or 'the description' — talk like you're looking at it."
    )
    convo = f"USER QUESTION: {question or 'What is on my screen?'}\n\nSCREEN DESCRIPTION:\n{analysis[:4000]}"
    draft = ""
    try:
        draft = call_local(convo, sys_prompt, {})
    except Exception:
        try:
            draft = call_openai(convo, sys_prompt, {})
        except Exception:
            draft = ""
    cleaned, _ = sanitize_model_reply(draft)
    cleaned = cleaned.strip()
    if cleaned:
        return cleaned
    first_line = next((ln.strip(" #*-") for ln in analysis.splitlines() if ln.strip(" #*-")), "")
    return first_line[:300] or "I can see your screen, but I couldn't put it into words."


def summarize_daily_highlights(
    *,
    summaries: List[str],
    user_label: str,
    assistant_label: str,
    call_local,
    call_openai,
) -> str:
    if not summaries:
        return ""
    joined = "\n".join(f"- {s}" for s in summaries if s.strip())
    system_prompt = (
        "You summarize session highlights.\n"
        "Rules:\n"
        "- Output 3-5 concise bullet points, each starting with '- '.\n"
        "- Use only the provided content; do not invent facts.\n"
        f"- Refer to the user as '{user_label}' and assistant as '{assistant_label}'.\n"
        "- Do NOT add commitments (e.g., promises to use items in future orders).\n"
        "- Do NOT mention TODO/ONGOING/summary meta text.\n"
        "- Keep each bullet under ~18 words.\n"
        "- Output ONLY the bullets.\n"
    )
    convo = f"SESSION HIGHLIGHTS:\n{joined}"
    meta: Dict[str, Any] = {}
    draft = ""
    try:
        draft = call_local(convo, system_prompt, meta)
    except Exception:
        draft = ""
    if not draft:
        try:
            draft = call_openai(convo, system_prompt, meta)
        except Exception:
            draft = ""
    cleaned, _ = sanitize_model_reply(draft)
    bullets = clean_session_highlights_text(
        text=cleaned,
        user_label=user_label,
        assistant_label=assistant_label,
    )
    if bullets:
        return "\n".join(f"- {b}" for b in bullets)
    return ""
