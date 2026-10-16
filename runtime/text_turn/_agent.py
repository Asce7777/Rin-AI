"""Native tool-calling turn.

Recent turns are sent as real chat messages, tools as function definitions,
and a short loop runs the model's tool calls and feeds the full results back
until it answers. Replaces the ``ACTION:TOOL`` text protocol when the entry
point passes ``chat_callers`` to ``process_text_turn`` (``RIN_NATIVE_TOOLS=1``).

Per-turn context (time, state, memories, screen) rides in a ``<context>``
block on the latest user message rather than in the system prompt: Ollama
renders tool definitions after the system prompt, so anything that changes
there would force the tools and the whole history to be re-processed every
turn instead of coming from the prompt cache.
"""
from __future__ import annotations

import json
import random
import re
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from brains.chat import ChatCallers, ChatResult, ToolCallRequest
from brains.orchestrator import BrainKnobs, style_extras
from brains.prompts import rin_system_prompt_native
from brains.router import decide_route
from contracts import IntentResult, ResponseDraft, RuntimeState, Transcript
from runtime.session import get_recent_turns
from tools.executor import ToolResult

from ._natural_tool import friendly_tool_error
from ._post_brain import (
    _RESULT_DATA_PASSTHROUGH_TOOLS,
    _SIMPLE_TOOL_RESULT_REPLY,
    needs_user_confirmation,
    stage_tool_confirmation,
)

# Tools offered to the chat model. Others in the registry stay reachable via
# the confirmation flow (read_file_full) but aren't advertised.
EXPOSED_TOOLS = (
    "web_search", "open_url", "read_file", "write_file", "delete_file",
    "analyze_screenshot", "generate_image", "play_music",
    "set_reminder", "list_reminders", "cancel_reminder",
    "system_volume", "media_control", "launch_app",
)
EXPERT_TOOL_NAME = "ask_expert"
# Handled by the agent itself (it needs the brains and the conversation), not
# the tool registry, and offered to every speaker: it answers, it doesn't act.
EXPERT_TOOL_SPEC: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": EXPERT_TOOL_NAME,
        "description": (
            "Consult a stronger reasoning model for questions that need careful thinking: math, "
            "logic, code, in-depth explanations, planning, or knowledge you're not confident about. "
            "It has no internet access and doesn't see this chat, so ask a complete, "
            "self-contained question."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The full question, including any details from the conversation it needs.",
                },
            },
            "required": ["question"],
        },
    },
}
HISTORY_PAIRS = 8
TOOL_RESULT_MAX_CHARS = 4000
# Spoken while a slow tool runs, unless the model already said something.
_SLOW_TOOL_FILLERS = {
    "web_search": ("One sec, looking that up.", "Let me check.", "Hang on, searching."),
    "analyze_screenshot": ("Let me take a look.", "One sec, looking at your screen."),
    "generate_image": ("Give me a moment to draw that.",),
    "play_music": ("Finding it now.", "One sec, grabbing that."),
    EXPERT_TOOL_NAME: (
        "Ooh, good one. Let me think that through properly.",
        "Give me a sec to really think about this.",
        "Hmm, let me work that out.",
    ),
}
FALLBACK_REPLY = "My brains are having trouble right now. Try again in a moment."
_TOOL_CALL_TEXT_RE = re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.DOTALL)
# "Let me check config.py." with no tool call: small models announce a lookup
# and stop. Such a reply gets one nudge to actually make the call.
_ANNOUNCE_RE = re.compile(
    r"\b(?:let me|i'll|i will|i'm going to|i am going to|gonna)\s+(?:go ahead and\s+)?"
    r"(?:check|look|search|find|read|open|pull up|take a look|see|google)\b",
    re.IGNORECASE,
)
_NUDGE = "(Go ahead and use the tool now instead of saying you will.)"
# "I don't have access to config.py" when the user named a real project file.
_REFUSAL_RE = re.compile(
    r"\b(?:don'?t|do not|can'?t|cannot|unable to)\s+(?:have\s+)?(?:access|see|read|open|check|view)\b"
    r"|\bunless you (?:provide|share|paste|send)\b",
    re.IGNORECASE,
)
_FILE_MENTION_RE = re.compile(r"[\w./\\-]+\.(?:py|txt|md|json|ya?ml|toml|ini|cfg|log|csv)\b", re.IGNORECASE)


def _mentioned_project_file(text: str) -> Optional[str]:
    from runtime.file_resolve import resolve_read_path
    for m in _FILE_MENTION_RE.finditer(text or ""):
        resolved, _suggestions, _fuzzy = resolve_read_path(m.group(0))
        if resolved:
            return resolved
    return None
_VISION_TOOLS = {"analyze_screenshot", "analyze_image", "describe_screen", "analyze_game"}


def build_messages(
    *,
    system_prompt: str,
    history: Sequence[Tuple[str, str]],
    context: str,
    user_text: str,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for user, assistant in history:
        if user and assistant:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
    body = user_text
    if context.strip():
        body = f"<context>\n{context.strip()}\n</context>\n\n{user_text}"
    messages.append({"role": "user", "content": body})
    return messages


_QUESTION_STOPWORDS = {
    "the", "and", "what", "whats", "are", "was", "for",
    "tell", "check", "please", "can", "could", "you", "this", "that", "file",
    "with", "does", "how", "which", "where", "there", "about", "from", "its", "say", "says",
    "show", "read", "look", "find", "set", "inside", "into", "any",
}


def _relevant_lines(content: str, question: str, *, exclude: set, limit: int = 12) -> str:
    """Numbered lines sharing the most words with the question.

    A 14B model reading a truncated file tends to answer from whatever it was
    shown instead of searching again, so the likely answer lines go up front.
    """
    words = {
        w for w in re.findall(r"[a-z0-9]+", (question or "").lower())
        if len(w) >= 3 and w not in _QUESTION_STOPWORDS and w not in exclude
    }
    if not words:
        return ""
    need = 1 if len(words) == 1 else 2
    scored = []
    for n, line in enumerate(content.splitlines(), start=1):
        normalized = re.sub(r"[_\-]+", " ", line.lower())
        hits = sum(1 for w in words if w in normalized)
        if hits >= need:
            scored.append((hits, n, line.strip()[:200]))
    top = sorted(scored, key=lambda t: (-t[0], t[1]))[:limit]
    return "\n".join(f"{n}: {line}" for _, n, line in sorted(top, key=lambda t: t[1]))


def format_tool_result(res: Any, question: str = "") -> str:
    """What the model sees from a tool: the real data, trimmed to fit the context."""
    if not res.success:
        return f"ERROR: {friendly_tool_error(res.tool_name, res.error)}"
    data = res.data
    if res.tool_name == "web_search" and isinstance(data, dict):
        lines = [
            f"{i}. {r.get('title', '')} — {(r.get('snippet') or '')[:300]} ({r.get('url', '')})"
            for i, r in enumerate((data.get("results") or [])[:5], start=1)
        ]
        return "\n".join(lines) or "No results."
    if res.tool_name in {"read_file", "read_file_full"} and isinstance(data, dict):
        path = str(data.get("path", ""))
        content = str(data.get("content") or "")
        if len(content) <= TOOL_RESULT_MAX_CHARS:
            return f"{path}:\n{content}"
        name_words = set(re.findall(r"[a-z0-9]+", path.lower()))
        relevant = _relevant_lines(content, question, exclude=name_words)
        parts = [
            f"{path} is too big to show in full ({len(content)} characters). "
            "Call read_file again with `find` to search it."
        ]
        if relevant:
            parts.append("Lines that look relevant to the question:\n" + relevant)
        head = max(1000, TOOL_RESULT_MAX_CHARS - len(relevant))
        parts.append("Start of the file:\n" + content[:head])
        return "\n\n".join(parts)
    if res.tool_name in _VISION_TOOLS and isinstance(data, dict):
        text = data.get("analysis") or data.get("description") or res.summary
        return str(text or "")[:TOOL_RESULT_MAX_CHARS]
    if res.tool_name == EXPERT_TOOL_NAME and isinstance(data, dict):
        return (
            "EXPERT ANSWER — relay it in your own voice, keeping the key details and any numbers exact:\n"
            + str(data.get("answer") or "")
        )[:TOOL_RESULT_MAX_CHARS]
    text = (res.summary or "").strip()
    if data is not None and not isinstance(data, (str, bytes)):
        try:
            text = f"{text}\n{json.dumps(data, ensure_ascii=False, default=str)}".strip()
        except (TypeError, ValueError):
            pass
    return text[:TOOL_RESULT_MAX_CHARS] or "ok"


def run_native_turn(
    *,
    chat_callers: ChatCallers,
    transcript: Transcript,
    intent_result: IntentResult,
    brain_knobs: BrainKnobs,
    state: RuntimeState,
    context: str,
    text_for_brain: str,
    trace_id: Optional[str],
    tool_executor: Any,
    allow_tools: bool,
    on_sentence: Optional[Callable[[str], None]],
    speak: Optional[Callable[[str], None]],
    actions_executed: List[Dict[str, Any]],
    max_steps: int = 4,
) -> Tuple[ResponseDraft, str]:
    """Run one chat turn with native tool calling.

    ``on_sentence`` receives the model's streamed text; ``speak`` is for
    lines Rin says herself (confirmation questions, tool fast-path results).
    Returns the draft and its final reply text.
    """
    # The local model escalates hard questions itself via ask_expert, so the
    # keyword/length heuristics are off here; only a forced chat mode routes.
    decision = decide_route(
        transcript,
        intent_result,
        force_openai_words=(),
        local_max_chars=10**9,
        state=state,
    )
    if brain_knobs.print_router_debug:
        print(f"[ROUTER] trace={decision.trace_id} route={decision.route} why={decision.why} meta={decision.meta}")
    meta: Dict[str, Any] = {
        "decision": {"route": decision.route, "why": decision.why, "meta": decision.meta},
        "native_tools": True,
    }

    few_shot, variant = style_extras(text_for_brain)
    if few_shot:
        context = f"{context}\n\nSTYLE REFERENCE (match this tone and personality):\n{few_shot.strip()}"
    allow_registry = tool_executor is not None and allow_tools
    expert = getattr(chat_callers, "expert", None)
    if expert is not None and not expert.available():
        expert = None
    specs: List[Dict[str, Any]] = tool_executor.tool_specs(EXPOSED_TOOLS) if allow_registry else []
    if expert is not None:
        specs.append(EXPERT_TOOL_SPEC)
    tools: Optional[List[Dict[str, Any]]] = specs or None
    if not allow_registry:
        if tool_executor is not None:
            note = (
                "TOOLS: you can't take actions for this speaker right now (voice not verified or "
                "not an admin). If they ask for one, say you can't do that for them yet."
            )
        else:
            note = "TOOLS: no actions available right now. Don't promise any."
        if expert is not None:
            note += " ask_expert is still available for hard questions."
        context += "\n\n" + note

    messages = build_messages(
        system_prompt=rin_system_prompt_native(prompt_variant=variant),
        history=get_recent_turns(state.user_id, max_pairs=HISTORY_PAIRS),
        context=context,
        user_text=text_for_brain,
    )

    if decision.route == "OPENAI":
        order = ["openai", "local"]
    else:
        order = ["local", "openai"] if brain_knobs.fallback_to_cloud else ["local"]
    try:
        from config import TTS_FIRST_SENTENCE_MIN_CHARS as first_min
    except Exception:
        first_min = 0

    source = "mixed"
    errors: Dict[str, str] = {}
    named_file = _mentioned_project_file(text_for_brain) if allow_registry else None
    local_only = (state.chat_mode or "").lower() == "local"

    def ask_model(
        step_tools: Optional[List[Dict[str, Any]]],
        emit: Optional[Callable[[str], None]],
    ) -> Optional[ChatResult]:
        nonlocal source
        for backend in order:
            fn = chat_callers.local if backend == "local" else chat_callers.openai
            try:
                result = fn(
                    messages, tools=step_tools, on_sentence=emit,
                    first_sentence_min_chars=first_min, meta=meta,
                )
            except Exception as e:
                errors[backend] = str(e)
                print(f"[AGENT] {backend} brain failed: {e}")
                continue
            source = backend
            return result
        return None

    announced = ""  # spoken lead-in from a nudged step; part of the final reply
    nudged = False

    def finish(text: str, **extra: Any) -> Tuple[ResponseDraft, str]:
        if announced and text != FALLBACK_REPLY:
            text = f"{announced} {text}".strip()
        meta.update(extra)
        if errors:
            meta["errors"] = errors
        draft = ResponseDraft(
            trace_id=transcript.trace_id,
            text=text,
            source=source if source in ("local", "openai") else "mixed",
            uncertainty=1.0 if text == FALLBACK_REPLY else 0.0,
            meta=meta,
        )
        return draft, text

    def say(text: str) -> None:
        if speak is not None:
            try:
                speak(text)
            except Exception as e:
                print(f"[AGENT] speak failed: {e}")

    steps = max(1, int(max_steps))
    for step in range(steps):
        meta["steps"] = step + 1
        offer_tools = tools if step < steps - 1 else None
        # When the user names a project file, the first reply is buffered: a
        # refusal ("I don't have access to config.py") must not be spoken
        # before the nudge below gets the file read.
        held: Optional[List[str]] = [] if (step == 0 and named_file and on_sentence) else None
        result = ask_model(offer_tools, held.append if held is not None else on_sentence)
        if result is None:
            return finish(FALLBACK_REPLY)
        content = _TOOL_CALL_TEXT_RE.sub("", result.content).strip()
        if not result.tool_calls:
            # One nudge, and only while a later step can still use tools.
            nudge = None
            if offer_tools is not None and not nudged and step < steps - 2:
                if _ANNOUNCE_RE.search(content):
                    nudge = _NUDGE
                    announced = "" if held is not None else content
                elif named_file and _REFUSAL_RE.search(content):
                    nudge = f'(You can read it: call read_file with path="{named_file}".)'
            if nudge:
                nudged = True
                meta["filler_spoken"] = held is None
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content": nudge})
                print("[AGENT] reply skipped an available tool; nudging once")
                continue
        if held:
            for sentence in held:
                on_sentence(sentence)
        if not result.tool_calls:
            return finish(content or "Hmm, I lost my train of thought — say that again?")
        if offer_tools is None:
            return finish(content or "I can't do that one right now.")

        gated = next(
            (
                c for c in result.tool_calls
                if allow_registry and c.name in EXPOSED_TOOLS and needs_user_confirmation(tool_executor, c.name)
            ),
            None,
        )
        if gated is not None:
            ask = stage_tool_confirmation(state, gated.name, gated.arguments)
            say(ask)
            return finish(ask, tool_confirm_pending=True)

        messages.append({"role": "assistant", "content": content, "tool_calls": result.tool_calls})
        slow = next((c.name for c in result.tool_calls if c.name in _SLOW_TOOL_FILLERS), None)
        if slow and not content and not meta.get("filler_spoken"):
            say(random.choice(_SLOW_TOOL_FILLERS[slow]))
            meta["filler_spoken"] = True
        results = [
            _run_tool(
                call,
                tool_executor=tool_executor if allow_registry else None,
                expert=expert,
                local_only=local_only,
                state=state,
                text_for_brain=text_for_brain,
                trace_id=trace_id,
                actions_executed=actions_executed,
                messages=messages,
            )
            for call in result.tool_calls
        ]
        meta.setdefault("tool_calls", []).extend(r.tool_name for r in results)

        # Self-explanatory results (opened a site, wrote a file...) don't need
        # another model pass; anything else goes back to the model.
        if all(r.success and r.tool_name in _SIMPLE_TOOL_RESULT_REPLY for r in results):
            if content:
                return finish(content, tool_fast_path=True)
            summary = " ".join((r.summary or "Done.").strip() for r in results)
            say(summary)
            return finish(summary, tool_fast_path=True)
    return finish(FALLBACK_REPLY)


def _expert_context(user_id: str, latest: str) -> str:
    """What the expert needs to make sense of the question: time and recent chat."""
    now = datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")
    lines = [f"Current date and time: {now}."]
    recent = [(u, a) for u, a in get_recent_turns(user_id, max_pairs=3) if u and a]
    if recent:
        lines.append("Recent conversation between the user and Rin, for context:")
        for user, assistant in recent:
            lines.append(f"User: {user}")
            lines.append(f"Rin: {assistant}")
    lines.append(f"The user's latest message: {latest}")
    return "\n".join(lines)


def _consult_expert(call: ToolCallRequest, *, expert: Any, user_id: str, text_for_brain: str,
                    local_only: bool) -> ToolResult:
    question = str(call.arguments.get("question") or "").strip() or text_for_brain
    t0 = time.perf_counter()
    try:
        answer, model = expert.ask(question, _expert_context(user_id, text_for_brain), local_only=local_only)
    except Exception as e:
        print(f"[EXPERT] unavailable: {e}")
        return ToolResult(tool_name=EXPERT_TOOL_NAME, success=False, error="expert_unavailable")
    print(f"[EXPERT] {model} answered in {time.perf_counter() - t0:.1f}s")
    return ToolResult(
        tool_name=EXPERT_TOOL_NAME, success=True,
        data={"answer": answer, "model": model}, summary=answer,
    )


def _run_tool(
    call: ToolCallRequest,
    *,
    tool_executor: Any,
    expert: Any,
    local_only: bool,
    state: RuntimeState,
    text_for_brain: str,
    trace_id: Optional[str],
    actions_executed: List[Dict[str, Any]],
    messages: List[Dict[str, Any]],
) -> Any:
    """Run one tool call. ``tool_executor`` is None when the speaker may not act."""
    if call.name == EXPERT_TOOL_NAME and expert is not None:
        res = _consult_expert(
            call, expert=expert, user_id=state.user_id,
            text_for_brain=text_for_brain, local_only=local_only,
        )
    elif call.name in EXPOSED_TOOLS and tool_executor is not None:
        res = tool_executor.execute(
            call.name,
            call.arguments,
            user_prompt=text_for_brain,
            confirmed=True,
            trace_id=trace_id,
            user_id=state.user_id,
        )
    elif call.name in EXPOSED_TOOLS:
        res = ToolResult(tool_name=call.name, success=False, error="restricted")
    else:
        res = ToolResult(tool_name=call.name, success=False, error="unknown_tool")

    entry: Dict[str, Any] = {
        "type": "TOOL_CALL",
        "payload": {"name": call.name, "args": call.arguments},
        "success": res.success,
        "error": res.error,
    }
    if call.name in _RESULT_DATA_PASSTHROUGH_TOOLS and isinstance(res.data, dict):
        entry["data"] = res.data
    actions_executed.append(entry)
    if res.success and call.name == "web_search" and isinstance(res.data, dict):
        state.last_web_search_results = res.data.get("results") or []
        state.last_web_search_query = res.data.get("query") or ""

    messages.append({
        "role": "tool",
        "tool_call_id": call.id,
        "name": call.name,
        "content": format_tool_result(res, question=text_for_brain),
    })
    print(f"[TOOLS] {call.name} -> {'ok' if res.success else res.error}")
    return res


__all__ = ["EXPERT_TOOL_NAME", "EXPOSED_TOOLS", "build_messages", "format_tool_result", "run_native_turn"]
