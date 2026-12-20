from __future__ import annotations

import base64
import html
import json
import os
import re
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from config import (
    BING_SEARCH_ENDPOINT,
    BING_SEARCH_KEY,
    BING_SEARCH_MARKET,
    IMAGE_GEN_MODEL,
    IMAGE_OUTPUT_DIR,
    SCREENSHOT_DIR,
    SERPER_SEARCH_ENDPOINT,
    SERPER_SEARCH_KEY,
    VISION_MODEL,
    VISION_BACKEND,
    WEB_SEARCH_PROVIDER,
)
from tools.permissions import is_path_allowed
from tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolSchema
from tools.video import unwrap_search_redirect

# Heavy / optional deps imported lazily on first use to keep tools/__init__
# (and therefore main.py / discord_bot.py) startup snappy. See audit LAT-8.
# ``OpenAI`` and ``mss`` are only needed by the image-gen / vision /
# screenshot tools, none of which run at startup.

OpenAI: Any = None
mss: Any = None
_OPENAI_LOAD_ATTEMPTED = False
_MSS_LOAD_ATTEMPTED = False


def _ensure_openai_loaded() -> None:
    global OpenAI, _OPENAI_LOAD_ATTEMPTED
    if _OPENAI_LOAD_ATTEMPTED:
        return
    _OPENAI_LOAD_ATTEMPTED = True
    try:
        from openai import OpenAI as _OpenAI  # type: ignore
        OpenAI = _OpenAI
    except Exception:
        OpenAI = None


def _ensure_mss_loaded() -> None:
    global mss, _MSS_LOAD_ATTEMPTED
    if _MSS_LOAD_ATTEMPTED:
        return
    _MSS_LOAD_ATTEMPTED = True
    try:
        import mss as _mss  # type: ignore
        import mss.tools  # noqa: F401  (registers .tools submodule)
        mss = _mss
    except Exception:
        mss = None


def build_default_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="web_search",
                description="Search the public web for recent information.",
                args_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What to search for."},
                        "max_results": {"type": "integer", "description": "1-10, default 5."},
                    },
                    "required": ["query"],
                },
                requires_confirmation=False,
                side_effects=False,
            ),
            handler=_web_search,
            summarize=_summarize_web_search,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="read_file",
                description=(
                    "Read a text file and see its contents — e.g. a file in the user's project "
                    "(config.py, main.py, notes) or one in your rin_workspace folder."
                ),
                args_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Path relative to the project folder or your rin_workspace folder.",
                        },
                        "find": {
                            "type": "string",
                            "description": "Only return lines containing these words, with line numbers. Use for big files.",
                        },
                        "max_chars": {"type": "integer"},
                    },
                    "required": ["path"],
                },
                requires_confirmation=False,
                side_effects=False,
            ),
            handler=_read_file,
            summarize=_summarize_read_file,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="read_file_full",
                description="Read a full text file from disk.",
                args_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                    "required": ["path"],
                },
                requires_confirmation=True,
                side_effects=False,
            ),
            handler=_read_file_full,
            summarize=_summarize_read_file,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="write_file",
                description="Create or overwrite a text file in your rin_workspace folder.",
                args_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File name, relative to rin_workspace."},
                        "content": {"type": "string"},
                        "append": {"type": "boolean", "description": "Add to the end instead of overwriting."},
                    },
                    "required": ["path", "content"],
                },
                requires_confirmation=True,
                side_effects=True,
            ),
            handler=_write_file,
            summarize=_summarize_write_file,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="write_file_chunk",
                description="Append a chunk of text to a file.",
                args_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "append": {"type": "boolean"},
                        "chunk_index": {"type": "integer"},
                        "offset": {"type": "integer"},
                    },
                    "required": ["path", "content"],
                },
                requires_confirmation=True,
                side_effects=True,
            ),
            handler=_write_file_chunk,
            summarize=_summarize_write_file_chunk,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="delete_file",
                description="Delete a file from your rin_workspace folder.",
                args_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File name, relative to rin_workspace."},
                    },
                    "required": ["path"],
                },
                requires_confirmation=True,
                side_effects=True,
            ),
            handler=_delete_file,
            summarize=_summarize_delete_file,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="open_url",
                description=(
                    "Open a URL in the default browser. "
                    "To search within a site, compose the full URL with query parameters. "
                    "Examples: 'https://www.youtube.com/results?search_query=dogs' for YouTube, "
                    "'https://www.google.com/search?q=dogs' for Google, "
                    "'https://en.wikipedia.org/wiki/Dogs' for Wikipedia."
                ),
                args_schema={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Full http(s) URL."},
                    },
                    "required": ["url"],
                },
                requires_confirmation=True,
                side_effects=True,
            ),
            handler=_open_url,
            summarize=_summarize_open_url,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="generate_image",
                description="Generate an image from a text prompt.",
                args_schema={
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string"},
                        "size": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["prompt"],
                },
                requires_confirmation=True,
                side_effects=True,
            ),
            handler=_generate_image,
            summarize=_summarize_generate_image,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="analyze_screenshot",
                description="Look at the user's screen right now and answer a question about it.",
                args_schema={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string", "description": "What to find out about the screen."},
                        "path": {"type": "string"},
                    },
                    "required": ["question"],
                },
                requires_confirmation=True,
                side_effects=True,
            ),
            handler=_analyze_screenshot,
            summarize=_summarize_analyze_screenshot,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="analyze_image",
                description="Analyze an image file with vision AI.",
                args_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "question": {"type": "string"},
                    },
                    "required": ["path", "question"],
                },
                requires_confirmation=True,
                side_effects=False,
            ),
            handler=_analyze_image,
            summarize=_summarize_analyze_screenshot,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="play_music",
                description=(
                    "Open music in the local browser, or prepare audio for the Discord voice channel. "
                    "Query can be a YouTube URL or a search term like 'lofi hip hop'. "
                    "For a video use play_video. Browser playback may need the user to press Play."
                ),
                args_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                    },
                    "required": ["query"],
                },
                requires_confirmation=False,
                side_effects=True,
            ),
            handler=_play_music,
            summarize=_summarize_play_music,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="play_video",
                description=(
                    "Find a YouTube video and open its actual watch page in the local browser. "
                    "Use a direct video URL from web_search when available, otherwise a search query. "
                    "On Discord, return a clickable video link instead. Opening does not confirm playback."
                ),
                args_schema={"type": "object", "additionalProperties": False,
                             "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 2000}},
                             "required": ["query"]},
                side_effects=True,
            ),
            handler=_play_video,
            summarize=_summarize_play_video,
        )
    )
    # Screen awareness tools
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="describe_screen",
                description=(
                    "Describe what is currently on the user's screen. "
                    "Uses cached screen awareness if available, otherwise captures fresh. "
                    "This is read-only and does not require confirmation."
                ),
                args_schema={
                    "type": "object",
                    "properties": {
                        "detail": {"type": "string"},
                    },
                    "required": [],
                },
                requires_confirmation=False,
                side_effects=False,
            ),
            handler=_describe_screen,
            summarize=_summarize_describe_screen,
        )
    )
    registry.register(
        ToolDefinition(
            schema=ToolSchema(
                name="analyze_game",
                description=(
                    "Analyze the current game on screen. Identifies the game, "
                    "describes what is happening, and suggests what the player should do."
                ),
                args_schema={
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                    },
                    "required": [],
                },
                requires_confirmation=False,
                side_effects=False,
            ),
            handler=_analyze_game,
            summarize=_summarize_analyze_screenshot,
        )
    )

    # Persistent reminders (set/list/cancel) — tools/assistant_tools.py.
    from tools.assistant_tools import register_assistant_tools
    register_assistant_tools(registry)

    # PC control (volume, media keys, app launch) — tools/system_control.py.
    from tools.system_control import register_system_tools
    register_system_tools(registry)

    from tools.filesystem import register_filesystem_tools
    register_filesystem_tools(registry)

    from tools.productivity import register_productivity_tools
    from tools.calculator import register_calculator_tool
    register_productivity_tools(registry)
    register_calculator_tool(registry)
    from tools.avatar_control import register_avatar_tools
    register_avatar_tools(registry)
    from tools.desktop_button import register_desktop_button
    register_desktop_button(registry)

    # Awareness of the world and this PC: weather, web pages, vitals, clipboard, windows.
    from tools.weather import register_weather_tool
    from tools.web_read import register_web_read_tool
    from tools.pc import register_pc_tools
    register_weather_tool(registry)
    register_web_read_tool(registry)
    register_pc_tools(registry)

    return registry


def _web_search(args: Dict[str, Any], _ctx: ToolContext) -> Dict[str, Any]:
    query = (args.get("query") or "").strip()
    if not query:
        raise ValueError("query_empty")
    max_results = int(args.get("max_results") or 5)
    max_results = max(1, min(max_results, 10))

    provider = (args.get("provider") or WEB_SEARCH_PROVIDER or "duckduckgo").strip().lower()
    if provider == "serper" and SERPER_SEARCH_KEY:
        try:
            results = _serper_web_search(query, max_results=max_results)
            return {"query": query, "provider": "serper", "results": results}
        except Exception:
            provider = "duckduckgo"

    if provider == "bing" and BING_SEARCH_KEY:
        try:
            results = _bing_web_search(query, max_results=max_results)
            return {"query": query, "provider": "bing", "results": results}
        except Exception:
            provider = "duckduckgo"

    url = "https://duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; RinBot/0.1)"},
    )

    with urllib.request.urlopen(req, timeout=12) as resp:
        raw = resp.read().decode("utf-8", errors="ignore")

    results = _parse_duckduckgo_html(raw, max_results=max_results)
    if not results:
        lite_url = "https://lite.duckduckgo.com/lite/?" + urllib.parse.urlencode({"q": query})
        lite_req = urllib.request.Request(
            lite_url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; RinBot/0.1)"},
        )
        with urllib.request.urlopen(lite_req, timeout=12) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
        results = _parse_duckduckgo_lite_html(raw, max_results=max_results)
    return {"query": query, "provider": provider, "results": results}


def _parse_duckduckgo_html(raw: str, *, max_results: int) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    pattern = re.compile(
        r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(raw):
        url = unwrap_search_redirect(html.unescape(match.group(1)))
        title = _strip_tags(match.group(2))
        title = html.unescape(title)
        snippet = ""
        window = raw[match.end(): match.end() + 1200]
        sm = re.search(r'class="result__snippet"[^>]*>(.*?)</', window, re.IGNORECASE | re.DOTALL)
        if sm:
            snippet = html.unescape(_strip_tags(sm.group(1)))
        results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _parse_duckduckgo_lite_html(raw: str, *, max_results: int) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    pattern = re.compile(
        r'<a[^>]*class="result-link"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(raw):
        url = unwrap_search_redirect(html.unescape(match.group(1)))
        title = _strip_tags(match.group(2))
        title = html.unescape(title)
        results.append({"title": title, "url": url})
        if len(results) >= max_results:
            break
    return results


def _bing_web_search(query: str, *, max_results: int) -> List[Dict[str, str]]:
    endpoint = (BING_SEARCH_ENDPOINT or "").strip()
    if not endpoint:
        raise ValueError("bing_endpoint_missing")
    params = {
        "q": query,
        "mkt": BING_SEARCH_MARKET or "en-US",
        "count": max_results,
    }
    url = endpoint + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "Ocp-Apim-Subscription-Key": BING_SEARCH_KEY,
            "User-Agent": "Mozilla/5.0 (compatible; RinBot/0.1)",
        },
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        raw = resp.read().decode("utf-8", errors="ignore")
    data = json.loads(raw or "{}")
    results: List[Dict[str, str]] = []
    for item in (data.get("webPages", {}).get("value") or []):
        title = (item.get("name") or "").strip()
        url = (item.get("url") or "").strip()
        snippet = (item.get("snippet") or "").strip()
        if title and url:
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _serper_web_search(query: str, *, max_results: int) -> List[Dict[str, str]]:
    endpoint = (SERPER_SEARCH_ENDPOINT or "").strip()
    if not endpoint:
        raise ValueError("serper_endpoint_missing")
    payload = json.dumps({"q": query, "num": max_results}).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={
            "X-API-KEY": SERPER_SEARCH_KEY,
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (compatible; RinBot/0.1)",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=12) as resp:
        raw = resp.read().decode("utf-8", errors="ignore")
    data = json.loads(raw or "{}")
    results: List[Dict[str, str]] = []
    for item in (data.get("organic") or []):
        title = (item.get("title") or "").strip()
        url = (item.get("link") or "").strip()
        snippet = (item.get("snippet") or "").strip()
        if title and url:
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _strip_tags(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def _summarize_web_search(data: Dict[str, Any]) -> str:
    results = data.get("results") or []
    if not results:
        return "no results"
    previews: List[str] = []
    for idx, r in enumerate(results[:2], start=1):
        snippet = (r.get("snippet") or "").strip()
        snippet = re.sub(r"\s+", " ", snippet).strip()
        if not snippet:
            snippet = (r.get("title") or "").strip()
        previews.append(f"Result {idx}: {snippet}")
    return "Here are the top results: " + "; ".join(previews)


def _require_openai() -> Any:
    _ensure_openai_loaded()
    if OpenAI is None:
        raise RuntimeError("openai package not installed. Run: pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set. Cannot call OpenAI.")
    return OpenAI()


def _extract_output_text(resp: Any) -> str:
    out = []
    for item in getattr(resp, "output", []) or []:
        for c in getattr(item, "content", []) or []:
            if getattr(c, "type", None) == "output_text":
                out.append(getattr(c, "text", "") or "")
    final = "".join(out).strip()
    if not final:
        final = (getattr(resp, "output_text", None) or "").strip()
    return final or str(resp)


def _default_image_path() -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return str(Path(IMAGE_OUTPUT_DIR) / f"image_{ts}.png")


def _default_screenshot_path() -> str:
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return str(Path(SCREENSHOT_DIR) / f"screenshot_{ts}.png")


def _ensure_write_path(path: Path, ctx: ToolContext) -> None:
    if not ctx.permissions:
        raise ValueError("permissions_missing")
    roots = set(ctx.permissions.allowed_write_roots) | set(ctx.permissions.media_write_roots)
    if not is_path_allowed(path, roots):
        raise ValueError("path_not_allowed")
    path.parent.mkdir(parents=True, exist_ok=True)


def _tool_path(raw: str, ctx: ToolContext, *, write: bool) -> Path:
    """Resolve a file-tool path; relative paths live in Rin's workspace folder."""
    p = Path(raw)
    ws = ctx.permissions.workspace_dir if ctx.permissions else None
    if p.is_absolute() or ws is None:
        return p
    if p.parts and p.parts[0].lower() == ws.name.lower():
        p = Path(*p.parts[1:]) if len(p.parts) > 1 else Path(".")
    in_ws = ws / p
    if write or in_ws.exists():
        return in_ws
    return p


def _display_path(path: Path, ctx: ToolContext) -> str:
    """Short path for replies — summaries of simple tools are spoken verbatim."""
    ws = ctx.permissions.workspace_dir if ctx.permissions else None
    for base in (ws, Path.cwd()):
        if base is None:
            continue
        try:
            return str(path.resolve().relative_to(base.resolve()))
        except ValueError:
            continue
    return str(path)


def _generate_image(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    prompt = (args.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt_empty")
    size = (args.get("size") or "1024x1024").strip()
    path = (args.get("path") or "").strip() or _default_image_path()
    out_path = Path(path)
    _ensure_write_path(out_path, ctx)
    client = _require_openai()
    resp = client.images.generate(
        model=IMAGE_GEN_MODEL,
        prompt=prompt,
        size=size,
    )
    data = getattr(resp, "data", None) or []
    if not data:
        raise RuntimeError("image_generation_failed")
    b64 = getattr(data[0], "b64_json", None)
    if not b64:
        raise RuntimeError("image_missing_data")
    out_path.write_bytes(base64.b64decode(b64))
    return {"path": str(out_path), "size": size, "model": IMAGE_GEN_MODEL}


def _summarize_generate_image(data: Dict[str, Any]) -> str:
    return f"generated {data.get('path')}"


def _analyze_screenshot(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    _ensure_mss_loaded()
    if mss is None:
        raise RuntimeError("mss_not_installed")
    question = (args.get("question") or "").strip()
    if not question:
        raise ValueError("question_empty")
    path = (args.get("path") or "").strip() or _default_screenshot_path()
    out_path = Path(path)
    _ensure_write_path(out_path, ctx)
    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(monitor)
        png = mss.tools.to_png(shot.rgb, shot.size)
    out_path.write_bytes(png)
    analysis = _analyze_image_bytes(png, question)
    return {"path": str(out_path), "analysis": analysis}


def _analyze_image(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    raw = (args.get("path") or "").strip()
    question = (args.get("question") or "").strip()
    if not raw:
        raise ValueError("path_empty")
    path = _tool_path(raw, ctx, write=False)
    if not question:
        raise ValueError("question_empty")
    if not ctx.permissions:
        raise ValueError("permissions_missing")
    if not is_path_allowed(path, ctx.permissions.allowed_read_roots):
        raise ValueError("path_not_allowed")
    if not path.exists() or not path.is_file():
        raise ValueError("not_found")
    data = path.read_bytes()
    analysis = _analyze_image_bytes(data, question)
    return {"path": _display_path(path, ctx), "analysis": analysis}


def _analyze_image_bytes(data: bytes, question: str) -> str:
    """Analyze image bytes using local or cloud vision based on VISION_BACKEND."""
    if VISION_BACKEND == "local":
        return _analyze_image_bytes_local(data, question)
    return _analyze_image_bytes_openai(data, question)


def _analyze_image_bytes_local(data: bytes, question: str) -> str:
    """Analyze image bytes via the local Ollama multimodal model.

    Writes a temp file and delegates to ``_local_vision_chat`` so the
    Ollama setup logic lives in exactly one place.
    """
    import tempfile
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            return _local_vision_chat(tmp_path, question)
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
    except Exception as e:
        return f"Local vision error: {e}"


def _local_vision_chat(image_path: str, question: str) -> str:
    """Run the local Ollama vision model against an image file."""
    try:
        from brains.bootstrap import vision_ollama_config
        from brains.local_brain import vision_chat, ensure_server_running
        cfg = vision_ollama_config()
        ensure_server_running(cfg)
        return vision_chat(cfg, image_path, question)
    except Exception as e:
        return f"Local vision error: {e}"


def _analyze_image_bytes_openai(data: bytes, question: str) -> str:
    """Analyze image bytes via the OpenAI vision API."""
    client = _require_openai()
    b64 = base64.b64encode(data).decode("utf-8")
    resp = client.responses.create(
        model=VISION_MODEL,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": question},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                ],
            }
        ],
    )
    return _extract_output_text(resp)


def _summarize_analyze_screenshot(data: Dict[str, Any]) -> str:
    analysis = (data.get("analysis") or "").strip()
    return analysis or "analysis complete"


_READ_FILE_CEILING_CHARS = 2_000_000


def _read_file(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    raw = (args.get("path") or "").strip()
    if not raw:
        raise ValueError("path_empty")
    path = _tool_path(raw, ctx, write=False)
    if not ctx.permissions:
        raise ValueError("permissions_missing")
    if not is_path_allowed(path, ctx.permissions.allowed_read_roots):
        raise ValueError("path_not_allowed")
    if not path.exists():
        raise ValueError("not_found")
    if path.is_dir():
        raise ValueError("is_directory")
    requested = args.get("max_chars")
    max_chars = max(200, min(int(requested or 2000), 20_000))
    size = path.stat().st_size
    # Never pull an arbitrarily large file into memory.
    with path.open(encoding="utf-8", errors="ignore") as handle:
        text = handle.read(_READ_FILE_CEILING_CHARS + 1)
    clipped = len(text) > _READ_FILE_CEILING_CHARS
    text = text[:_READ_FILE_CEILING_CHARS]
    find = str(args.get("find") or "").strip()
    if find:
        return {
            "path": _display_path(path, ctx),
            "content": _matching_lines(text, find) or f"No lines contain '{find}'.",
            "over_limit": False,
            "size_bytes": size,
            "find": find,
        }
    over_limit = size > max_chars or clipped
    if requested:
        # A limit the caller asked for caps what comes back. The default only
        # sets over_limit: callers pick the relevant lines out of the full text.
        text = text[:max_chars]
    return {
        "path": _display_path(path, ctx),
        "content": text,
        "over_limit": over_limit,
        "size_bytes": size,
        "max_chars": max_chars,
    }


def _matching_lines(text: str, find: str, *, limit: int = 40) -> str:
    """Numbered lines containing every word of ``find`` (underscores count as spaces)."""
    words = [w for w in re.split(r"\W+", find.lower().replace("_", " ")) if w]
    if not words:
        return ""
    hits: List[str] = []
    for n, line in enumerate(text.splitlines(), start=1):
        normalized = re.sub(r"[_\-]+", " ", line.lower())
        if all(w in normalized for w in words):
            hits.append(f"{n}: {line.strip()[:200]}")
            if len(hits) >= limit:
                break
    return "\n".join(hits)


def _read_file_full(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    raw = (args.get("path") or "").strip()
    if not raw:
        raise ValueError("path_empty")
    path = _tool_path(raw, ctx, write=False)
    if not ctx.permissions:
        raise ValueError("permissions_missing")
    if not is_path_allowed(path, ctx.permissions.allowed_read_roots):
        raise ValueError("path_not_allowed")
    if not path.exists():
        raise ValueError("not_found")
    if path.is_dir():
        raise ValueError("is_directory")
    text = path.read_text(encoding="utf-8", errors="ignore")
    return {"path": _display_path(path, ctx), "content": text, "over_limit": False}


def _summarize_read_file(data: Dict[str, Any]) -> str:
    content = (data.get("content") or "").strip()
    preview = content.splitlines()[0] if content else ""
    return f"read {data.get('path')}: {preview[:100]}"


def _write_file(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    raw = (args.get("path") or "").strip()
    content = args.get("content")
    if not raw:
        raise ValueError("path_empty")
    path = _tool_path(raw, ctx, write=True)
    if not isinstance(content, str):
        raise ValueError("content_invalid")
    if not ctx.permissions:
        raise ValueError("permissions_missing")
    if not is_path_allowed(path, ctx.permissions.allowed_write_roots):
        raise ValueError("path_not_allowed")
    append = bool(args.get("append", False))
    path.parent.mkdir(parents=True, exist_ok=True)
    if append:
        if path.exists():
            try:
                with path.open("rb") as fb:
                    fb.seek(-1, 2)
                    last = fb.read(1)
                if last != b"\n" and not content.startswith("\n"):
                    content = "\n" + content
            except OSError:
                pass
        with path.open("a", encoding="utf-8") as f:
            f.write(content)
    else:
        path.write_text(content, encoding="utf-8")
    return {"path": _display_path(path, ctx), "bytes": len(content.encode("utf-8")), "append": append}


def _summarize_write_file(data: Dict[str, Any]) -> str:
    return f"wrote {data.get('path')} ({data.get('bytes')} bytes)"


def _write_file_chunk(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    raw = (args.get("path") or "").strip()
    content = args.get("content")
    if not raw:
        raise ValueError("path_empty")
    path = _tool_path(raw, ctx, write=True)
    if not isinstance(content, str):
        raise ValueError("content_invalid")
    if not ctx.permissions:
        raise ValueError("permissions_missing")
    if not is_path_allowed(path, ctx.permissions.allowed_write_roots):
        raise ValueError("path_not_allowed")
    append = bool(args.get("append", True))
    offset = args.get("offset")
    path.parent.mkdir(parents=True, exist_ok=True)
    if offset is not None:
        data = content.encode("utf-8")
        mode = "r+b" if path.exists() else "wb+"
        with path.open(mode) as f:
            f.seek(int(offset))
            f.write(data)
        append = False
    else:
        mode = "a" if append else "w"
        if append and path.exists():
            try:
                with path.open("rb") as fb:
                    fb.seek(-1, 2)
                    last = fb.read(1)
                if last != b"\n" and not content.startswith("\n"):
                    content = "\n" + content
            except OSError:
                pass
        with path.open(mode, encoding="utf-8") as f:
            f.write(content)
    return {
        "path": _display_path(path, ctx),
        "bytes": len(content.encode("utf-8")),
        "append": append,
        "chunk_index": args.get("chunk_index"),
        "offset": offset,
    }


def _summarize_write_file_chunk(data: Dict[str, Any]) -> str:
    idx = data.get("chunk_index")
    offset = data.get("offset")
    suffix = f" chunk={idx}" if idx is not None else ""
    if offset is not None:
        suffix = f"{suffix} offset={offset}".strip()
    return f"wrote {data.get('path')} ({data.get('bytes')} bytes){suffix}"


def _delete_file(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    raw = (args.get("path") or "").strip()
    if not raw:
        raise ValueError("path_empty")
    path = _tool_path(raw, ctx, write=True)
    if not ctx.permissions:
        raise ValueError("permissions_missing")
    if not ctx.permissions.allow_delete:
        raise ValueError("delete_not_allowed")
    if not is_path_allowed(path, ctx.permissions.allowed_write_roots):
        raise ValueError("path_not_allowed")
    if not path.exists():
        raise ValueError("not_found")
    if path.is_dir():
        raise ValueError("is_directory")
    path.unlink()
    return {"path": _display_path(path, ctx)}


def _summarize_delete_file(data: Dict[str, Any]) -> str:
    return f"deleted {data.get('path')}"


def _open_url(args: Dict[str, Any], _ctx: ToolContext) -> Dict[str, Any]:
    url = (args.get("url") or "").strip()
    if not url:
        raise ValueError("url_empty")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("url_invalid_scheme")
    ok = webbrowser.open(url, new=2)
    if not ok:
        raise ValueError("open_failed")
    return {"url": url}


def _summarize_open_url(data: Dict[str, Any]) -> str:
    # Spoken verbatim on the fast path, so say the site, not the full URL.
    host = urllib.parse.urlparse(str(data.get("url") or "")).netloc
    return f"Opened {host.removeprefix('www.') or data.get('url')}."


def _play_music(args: Dict[str, Any], _ctx: ToolContext) -> Dict[str, Any]:
    query = (args.get("query") or "").strip()
    if not query:
        raise ValueError("query_empty")
    if not _ctx.surface.startswith("discord:"):
        return _play_video(args, _ctx)
    from tools.music import audio_download_available, search_and_download
    if not audio_download_available():
        raise ValueError("audio_dependencies_unavailable")
    result = search_and_download(query)
    if not result:
        raise ValueError("no_results_or_download_failed")
    return {
        "path": result["path"],
        "title": result["title"],
        "url": result.get("url", ""),
    }


def _summarize_play_music(data: Dict[str, Any]) -> str:
    if "path" not in data:
        return _summarize_play_video(data)
    return f"Prepared {data.get('title', 'audio')} for voice playback."


def _play_video(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    from tools.video import resolve_video
    query = str(args.get("query") or "").strip()
    info = resolve_video(query, lambda search_args: _web_search(search_args, ctx))
    if ctx.surface.startswith("discord:"):
        return {**info, "delivery": "link"}
    _open_url({"url": info["url"]}, ctx)
    return {**info, "delivery": "browser"}


def _summarize_play_video(data: Dict[str, Any]) -> str:
    if data.get("delivery") == "link":
        return f"Here's {data.get('title', 'the video')}: {data.get('url', '')}"
    return f"Opened {data.get('title', 'the video')} in your browser."


# ---------------------------------------------------------------------------
# Screen awareness tools
# ---------------------------------------------------------------------------

# Shared screen context reference (set by the entry point that starts the loop)
_screen_context = None


def set_screen_context(ctx) -> None:
    """Called by main.py / discord_bot.py to share the ScreenContext instance."""
    global _screen_context
    _screen_context = ctx


def _describe_screen(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    """Describe what is on screen, using cached awareness when available."""
    # Try cached context first
    if _screen_context is not None and not _screen_context.is_stale(max_age_sec=30):
        return {
            "app": _screen_context.current_app,
            "description": _screen_context.scene_description,
            "source": "cached",
        }
    # Fall back to fresh capture + analysis
    detail = (args.get("detail") or "").strip()
    prompt = detail or "Describe what is on screen in 2-3 sentences. What app or game is visible? What is the user doing?"
    path = _capture_screen()
    if not path:
        return {"description": "Unable to capture screen.", "source": "error"}
    analysis = _analyze_image_bytes_from_path(path, prompt)
    return {"app": "", "description": analysis, "source": "fresh"}


def _analyze_game(args: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    """Analyze the current game on screen."""
    question = (args.get("question") or "").strip()
    prompt = question or (
        "What game is this? Describe what is happening in 2-3 sentences. "
        "Focus on: game name, current scene, what the player is doing, "
        "and any important game state (health, score, objectives)."
    )
    path = _capture_screen()
    if not path:
        return {"analysis": "Unable to capture screen.", "source": "error"}
    analysis = _analyze_image_bytes_from_path(path, prompt)
    return {"analysis": analysis, "source": "fresh"}


def _capture_screen() -> str:
    """Capture the primary monitor and return the file path."""
    _ensure_mss_loaded()
    if mss is None:
        return ""
    try:
        import time as _time
        out = Path(SCREENSHOT_DIR)
        out.mkdir(parents=True, exist_ok=True)
        filename = f"screen_{int(_time.time() * 1000)}.png"
        filepath = out / filename
        with mss.mss() as sct:
            monitor = sct.monitors[1]
            img = sct.grab(monitor)
            mss.tools.to_png(img.rgb, img.size, output=str(filepath))
        return str(filepath)
    except Exception:
        return ""


def _analyze_image_bytes_from_path(image_path: str, prompt: str) -> str:
    """Send an image file to the vision model for analysis.

    Routes to local Ollama or OpenAI based on VISION_BACKEND config.
    """
    if VISION_BACKEND == "local":
        return _local_vision_chat(image_path, prompt)

    # OpenAI fallback
    _ensure_openai_loaded()
    if OpenAI is None or not os.environ.get("OPENAI_API_KEY"):
        return "Vision API not available."
    try:
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        client = OpenAI()
        resp = client.responses.create(
            model=VISION_MODEL,
            input=[{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{b64}"},
                ],
            }],
        )
        out = getattr(resp, "output_text", None) or ""
        if not out:
            for item in getattr(resp, "output", []) or []:
                for c in getattr(item, "content", []) or []:
                    if getattr(c, "type", None) == "output_text":
                        out = getattr(c, "text", "") or ""
                        break
                if out:
                    break
        return out.strip() or "No description available."
    except Exception as e:
        return f"Vision error: {e}"


def _summarize_describe_screen(data: Dict[str, Any]) -> str:
    desc = data.get("description", "")
    app = data.get("app", "")
    if app and desc:
        return f"{app}: {desc}"
    return desc or "screen analysis complete"
