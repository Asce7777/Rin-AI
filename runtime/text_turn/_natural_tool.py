"""Natural-language tool dispatch for ``process_text_turn`` (audit REF-2).

This handles the "I can do that" branch: when the user *speaks* a tool
request like "search the web for…" or "open notepad". It runs before the
LLM call and either:

* fully resolves the request (e.g. one-shot ``web_search`` summarized
  inline) and returns a :class:`TurnResult`, or
* stages a ``pending_tool_call`` for confirmation and returns a confirm
  prompt :class:`TurnResult`, or
* returns ``None`` to let the rest of ``process_text_turn`` continue
  (chat fall-through, no natural tool detected).

The whole block was previously inlined in ``_core.process_text_turn``;
extracting it shrinks the orchestrator and isolates the tool-side
branching from NLU action handling.
"""
from __future__ import annotations

import time
import re
from typing import Any, Callable, Dict, List, Optional

from config import MEMORY_ENABLED, TOOLS_CONFIRM_OPEN_URL, TOOLS_LLM_FALLBACK
from contracts import RuntimeState
from runtime.file_resolve import resolve_read_path as _resolve_read_path
from runtime.summarizers import (
    summarize_vision_for_reply as _summarize_vision_for_reply,
    summarize_web_results_with_brain as _summarize_web_results_with_brain,
)
from runtime.tool_dispatch import (
    format_last_search_sources as _format_last_search_sources,
    format_tool_preview as _format_tool_preview,
    infer_tool_action_with_llm as _infer_tool_action_with_llm,
    is_source_request as _is_source_request,
    looks_like_internet_request as _looks_like_internet_request,
    looks_like_tool_request as _looks_like_tool_request,
    parse_natural_tool_request as _parse_natural_tool_request,
    tool_restricted_message as _tool_restricted_message,
)
from tools import ToolCall, ToolExecutor
from voice import VoiceProfileStore

from ._types import TurnResult


CallFn = Callable[[str, str, Dict[str, Any]], str]
AddTurnFn = Callable[[str, str], None]
SummarizeFileFn = Callable[[str, str], str]

# A tool-looking command that ends on a dangling conjunction is almost
# certainly a truncated STT transcript ("Open Google.com and."): ask for
# the rest instead of executing half a command.
_TRUNCATED_TAIL_RE = re.compile(r"\b(and|or|then|with|for|to)[\s.,!?]*$", re.IGNORECASE)

# In voice turns, files longer than this are summarized instead of read aloud.
SPOKEN_FILE_MAX_CHARS = 400


def friendly_tool_error(name: str, error: Optional[str]) -> str:
    """Turn executor error codes into something Rin can actually say.

    "Tool failed: url_invalid_scheme" spoken aloud is very un-Rin (CLI
    session audit) — map the common codes to natural phrasing.
    """
    err = (error or "unknown_error").strip()
    mapping = {
        "url_invalid_scheme": "Hm, I fumbled the link format on that one — ask me again and I'll build the URL properly.",
        "confirmation_required": "That one needs your go-ahead first — ask again and say yes when I check.",
        "rate_limited": "I'm firing off tools a little too fast — give me a few seconds and try again.",
        "cooldown_active": "I just ran that one — give it a moment before we go again.",
        "args_too_large": "That request was a bit too big to pass along — can you trim it down?",
        "unknown_tool": "I don't actually have a tool for that, sadly.",
        "path_not_allowed": "That file's off-limits for me — I can only change files in my rin_workspace folder.",
        "delete_not_allowed": "Deleting files is switched off for me right now.",
        "not_found": "I couldn't find that file.",
        "is_directory": "That's a folder, not a file.",
        "restricted": "That one's limited to verified users, so I can't do it for you right now.",
        "expert_unavailable": "I couldn't reach my expert just now, so I'll answer as best I can myself.",
        "audio_dependencies_unavailable": "Discord audio playback needs yt-dlp and FFmpeg installed on my computer. I can still find a video link for you.",
        "video_url_not_supported": "I need a YouTube video link or a title I can search for.",
        "video_not_found": "I couldn't find a matching video. A more specific title or a direct link would help.",
        "media_query_needed": "Which video or song did you have in mind? A topic, title, or link works.",
        "no_results_or_download_failed": "I couldn't download that audio for Discord. I can still find a video link for you.",
        "open_failed": "My browser didn't accept the link, so I couldn't open it.",
        "home_location_unknown": "I don't know where home is yet. Tell me your city and I'll remember it for next time.",
        "location_not_found": "I couldn't find that place. Try the city with its state or country.",
        "weather_service_unreachable": "The weather services aren't answering right now.",
        "page_unreachable": "That page didn't answer, so I couldn't read it.",
        "page_not_public": "That address is on this computer or the local network, and I only read public web pages.",
        "page_not_text": "That link is a file or media, not a page I can read as text.",
        "page_too_many_redirects": "That link kept redirecting, so I gave up on it.",
        "window_not_found": "I don't see a window with that name open.",
        "window_title_required": "Which window? Give me part of its title.",
        "window_focus_refused": "Windows wouldn't let me bring that window forward.",
        "clipboard_text_required": "I need the text you want copied.",
        "pc_control_windows_only": "That control only works on Windows.",
    }
    if err in mapping:
        return mapping[err]
    if err.startswith("page_error_"):
        return f"That page refused the request (HTTP {err.rsplit('_', 1)[-1]}), so I couldn't read it."
    if err.startswith("window_ambiguous"):
        return "More than one window matches that" + (err[len("window_ambiguous"):] or "") + ". Which one?"
    if "isn't in the Start Menu" in err or err.startswith("more than one app matches"):
        return err[0].upper() + err[1:] + "."
    if err.startswith("missing_required"):
        return "I didn't catch enough detail to run that — give me the whole request in one go."
    if err.startswith("invalid_type"):
        return "I garbled the details on that one — mind asking again?"
    return f"That didn't work — {name} hit a snag ({err}). Want me to try again?"


def try_natural_tool(
    *,
    text: str,
    text_for_brain: str,
    trace_id: Optional[str],
    state: RuntimeState,
    nlu: Any,
    tool_executor: Optional[ToolExecutor],
    voice_store: Optional[VoiceProfileStore],
    allow_tools_for_user: Callable[[str], bool],
    call_local: CallFn,
    call_openai: CallFn,
    add_turn_to_history: AddTurnFn,
    summarize_file_contents: SummarizeFileFn,
    spoken: bool = False,
) -> Optional[TurnResult]:
    """Try to handle this turn as a natural-language tool request.

    Returns a :class:`TurnResult` if handled, ``None`` to fall through.
    ``spoken`` marks a voice turn, where long file contents get summarized.
    """
    # Source-request fast path: "what was the source for that?" — answers
    # from the cached ``last_web_search_results`` without touching tools.
    if _is_source_request(text_for_brain):
        reply = _format_last_search_sources(
            query=state.last_web_search_query or "",
            results=state.last_web_search_results or [],
        )
        add_turn_to_history(text, reply)
        print("\n[NLU] name=web_source_request")
        return TurnResult(reply=reply)

    # Skip tool processing if NLU already detected hard control actions
    # (SLEEP, EXIT) — those win.
    has_hard_control = any(a.type in {"SLEEP", "EXIT"} for a in nlu.actions)

    # Truncated transcript guard: don't execute half a command.
    if (
        not has_hard_control
        and _TRUNCATED_TAIL_RE.search(text_for_brain.strip())
        and (_looks_like_tool_request(text_for_brain) or _looks_like_internet_request(text_for_brain))
    ):
        reply = "Sounds like that got cut off at the end — what was the rest?"
        add_turn_to_history(text, reply)
        print("\n[TOOLS] truncated_command_guard")
        return TurnResult(reply=reply)

    natural_tool = None if has_hard_control else _parse_natural_tool_request(text_for_brain)
    if (
        not natural_tool
        and not has_hard_control
        and TOOLS_LLM_FALLBACK
        and allow_tools_for_user(state.user_id)
        and _looks_like_tool_request(text_for_brain)
    ):
        natural_tool = _infer_tool_action_with_llm(text_for_brain, call_local)
    if (
        not natural_tool
        and not has_hard_control
        and _looks_like_internet_request(text_for_brain)
        and tool_executor
    ):
        if not allow_tools_for_user(state.user_id):
            reply = (
                "I'd open that for you, but I haven't verified your voice yet — "
                "tool actions are restricted until I do."
            )
        else:
            reply = (
                "I caught the gist but couldn't pull a clean tool action out of that. "
                "Try 'open <site>' or 'search the web for <query>'."
            )
        add_turn_to_history(text, reply)
        print("\n[TOOLS] natural_tool_request")
        return TurnResult(reply=reply)

    if not natural_tool:
        return None

    actions_executed: List[Dict[str, Any]] = []

    if not tool_executor:
        reply = "Tools are disabled right now."
    elif not allow_tools_for_user(state.user_id):
        reply = _tool_restricted_message(voice_store)
    else:
        # Resolve open_search_result -> open_url with the cached search hit.
        if natural_tool["name"] == "open_search_result":
            results = state.last_web_search_results or []
            idx = int(natural_tool["args"].get("index", 0))
            if idx < 0 or idx >= len(results):
                reply = "I don't have that search result. Ask me to search the web first."
                add_turn_to_history(text, reply)
                print("\n[TOOLS] natural_tool_request")
                return TurnResult(reply=reply)
            entry = results[idx] or {}
            url = (entry.get("url") or "").strip()
            if not url:
                reply = "That result doesn't have a URL I can open."
                add_turn_to_history(text, reply)
                print("\n[TOOLS] natural_tool_request")
                return TurnResult(reply=reply)
            title = (entry.get("title") or "").strip()
            natural_tool = {
                "name": "open_url",
                "args": {"url": url},
                "needs_confirm": True,
                "confirm_prompt": f"Open result {idx + 1}: {title or url}",
                "raw": natural_tool.get("raw", ""),
            }

        needs_confirm = bool(natural_tool.get("needs_confirm"))
        if natural_tool["name"] == "open_url" and not TOOLS_CONFIRM_OPEN_URL:
            needs_confirm = False

        if needs_confirm:
            if not allow_tools_for_user(state.user_id):
                reply = _tool_restricted_message(voice_store)
                add_turn_to_history(text, reply)
                print("\n[TOOLS] natural_tool_request")
                return TurnResult(reply=reply)
            state.pending_tool_call = {
                "staged_at": time.time(),
                "name": natural_tool["name"],
                "args": natural_tool["args"],
                "raw": natural_tool.get("raw", ""),
                "voice_score": state.recognized_voice_score,
                "voice_threshold": state.recognized_voice_threshold,
                "user_id": state.user_id,
                "surface": state.reminder_surface,
                "private": state.turn_private,
                "audit_private": not MEMORY_ENABLED or not state.memory_write_enabled,
            }
            preview = _format_tool_preview(natural_tool["name"], natural_tool["args"])
            confirm_text = natural_tool.get("confirm_prompt", "Do you want me to proceed?")
            if preview and re.match(
                r"^(write|append|delete|open)\b", confirm_text, re.IGNORECASE,
            ):
                confirm_text = "Proceed"
            if preview:
                reply = f"I can do that. {preview} {confirm_text}?"
            else:
                reply = f"I can do that. {confirm_text}?"
        else:
            if natural_tool["name"] == "read_file":
                resolved_path, suggestions, fuzzy = _resolve_read_path(
                    natural_tool["args"].get("path", ""),
                )
                if resolved_path is None and fuzzy:
                    suggestion = fuzzy[0]
                    state.pending_tool_call = {
                        "staged_at": time.time(),
                        "name": natural_tool["name"],
                        "args": {"path": suggestion},
                        "raw": natural_tool.get("raw", ""),
                        "voice_score": state.recognized_voice_score,
                        "voice_threshold": state.recognized_voice_threshold,
                        "user_id": state.user_id,
                        "surface": state.reminder_surface,
                        "private": state.turn_private,
                        "audit_private": not MEMORY_ENABLED or not state.memory_write_enabled,
                    }
                    reply = f"Did you mean {suggestion}? Please say yes or no."
                    add_turn_to_history(text, reply)
                    print("\n[TOOLS] natural_tool_request")
                    return TurnResult(reply=reply)
                if resolved_path is None and suggestions:
                    reply = f"Which folder? I see {', '.join(suggestions)}"
                    add_turn_to_history(text, reply)
                    print("\n[TOOLS] natural_tool_request")
                    return TurnResult(reply=reply)
                if resolved_path is not None:
                    natural_tool["args"]["path"] = resolved_path

            confirmed_flag = not needs_confirm
            call = ToolCall(
                name=natural_tool["name"],
                args=natural_tool["args"],
                confirmed=confirmed_flag,
                raw=natural_tool.get("raw", ""),
            )
            res = tool_executor.execute(
                call.name,
                call.args,
                user_prompt=text_for_brain,
                confirmed=call.confirmed,
                trace_id=trace_id,
                user_id=state.user_id,
                surface=state.reminder_surface,
                private=state.turn_private or not MEMORY_ENABLED or not state.memory_write_enabled,
            )
            actions_executed.append({
                "type": "TOOL_CALL",
                "payload": {"name": call.name, "args": call.args},
                "success": res.success,
                "error": res.error,
            })
            if res.success and call.name in {"read_file", "read_file_full"}:
                data = res.data or {}
                content = data.get("content", "") if isinstance(data, dict) else ""
                path = data.get("path", "") if isinstance(data, dict) else ""
                over_limit = bool(data.get("over_limit")) if isinstance(data, dict) else False
                if call.name == "read_file" and spoken and len(content) > SPOKEN_FILE_MAX_CHARS:
                    reply = f"Here's the gist of {path}: {summarize_file_contents(path, content)}"
                elif call.name == "read_file_full" or not over_limit:
                    reply = (
                        f"Here is {path}:\n{content}"
                        if content else
                        f"I couldn't read {path}."
                    )
                else:
                    summary = summarize_file_contents(path, content)
                    if allow_tools_for_user(state.user_id):
                        state.pending_tool_call = {
                            "staged_at": time.time(),
                            "name": "read_file_full",
                            "args": {"path": path},
                            "raw": natural_tool.get("raw", ""),
                            "voice_score": state.recognized_voice_score,
                            "voice_threshold": state.recognized_voice_threshold,
                            "user_id": state.user_id,
                            "surface": state.reminder_surface,
                            "private": state.turn_private,
                            "audit_private": not MEMORY_ENABLED or not state.memory_write_enabled,
                        }
                        reply = (
                            f"Summary of {path}:\n{summary}\n\n"
                            "Would you like me to read the full file?"
                        )
                    else:
                        reply = (
                            f"Summary of {path}:\n{summary}\n\n"
                            "Full file reading is restricted."
                        )
            elif res.success and call.name == "web_search":
                data = res.data or {}
                if isinstance(data, dict):
                    state.last_web_search_results = data.get("results") or []
                    state.last_web_search_query = data.get("query") or ""
                    state.last_web_search_at = time.time()
                reply = _summarize_web_results_with_brain(
                    query=state.last_web_search_query or "",
                    results=state.last_web_search_results or [],
                    call_local=call_local,
                    call_openai=call_openai,
                )
            elif res.success and call.name in {"analyze_screenshot", "analyze_image"}:
                reply = _summarize_vision_for_reply(
                    question=text_for_brain,
                    analysis=(res.data or {}).get("analysis", "") or res.summary,
                    call_local=call_local,
                    call_openai=call_openai,
                )
            elif res.success and call.name == "generate_image":
                data = res.data or {}
                path = data.get("path", "") if isinstance(data, dict) else ""
                reply = f"Generated image at {path}." if path else "Image generated."
            elif res.success:
                reply = "Done."
            else:
                reply = friendly_tool_error(call.name, res.error)

    add_turn_to_history(text, reply)
    print("\n[TOOLS] natural_tool_request")
    return TurnResult(reply=reply, actions_executed=actions_executed)


__all__ = ["try_natural_tool"]
