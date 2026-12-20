# runtime/tool_dispatch.py
"""Natural language tool request parsing and formatting.

Converts spoken commands into structured tool calls via regex matching
and optional LLM fallback classification.
"""
from __future__ import annotations

import re
import json
import urllib.parse
from typing import Any, Dict, List, Optional

from config import VOICE_ID_ENABLED

from runtime.text_utils import (
    normalize_text,
    clean_url_text,
    clean_content_text,
    clean_path_text,
    strip_leading_filler,
    safe_json_loads,
)


def is_common_tld(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
    except Exception:
        return False
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in {"http", "https"} or parsed.username or parsed.password:
        return False
    if not host:
        return False
    tld = host.rsplit(".", 1)[-1]
    common_tlds = {
        "com", "net", "org", "io", "ai", "dev", "app", "co", "us", "uk",
        "ca", "de", "fr", "jp", "cn", "gg", "me", "info", "biz", "edu",
    }
    return tld in common_tlds


def build_site_search_url(raw_url: str, query: str) -> str:
    url = clean_url_text(raw_url)
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.netloc or "").lower()
    q = (query or "").strip()
    if not q:
        return url
    if "youtube." in host or host == "youtu.be":
        return "https://www.youtube.com/results?" + urllib.parse.urlencode({"search_query": q})
    if "google." in host:
        return "https://www.google.com/search?" + urllib.parse.urlencode({"q": q})
    if "duckduckgo." in host:
        return "https://duckduckgo.com/?" + urllib.parse.urlencode({"q": q})
    base = f"{parsed.scheme}://{parsed.netloc}".rstrip("/")
    return base + "/search?" + urllib.parse.urlencode({"q": q})


def looks_like_internet_request(text: str) -> bool:
    s = normalize_text(text or "").lower()
    return bool(re.search(r"\b(open|launch|go to|website|web|internet|search|google|youtube|weather)\b", s))


# Asking where an answer came from. The bare word "source" is not enough: "is Blender open
# source?" and "a good source of protein" are ordinary questions.
_SOURCE_REQUEST_RE = re.compile(
    r"\byour\s+sources?\b"
    r"|\b(?:what|which)(?:'s|\s+(?:is|was|are|were))\s+(?:the|your)\s+sources?\s*(?:$|[?.!]|(?:for|of|on)\s+(?:that|this|it|those)\b)"
    r"|\bsources?\s+(?:for|of|on)\s+(?:that|this|it|those)\b"
    r"|\bwhere\s+(?:did|do)\s+you\s+(?:get|find|hear|read|see)\b"
    r"|\b(?:which|what)\s+(?:specific\s+)?(?:site|website|page)s?\s+(?:did|was|were|is|are)\b"
    r"|^(?:(?:your\s+)?sources?(?:\s+please)?|cite\s+(?:that|it|your\s+sources?))[?.!]*$")


def is_source_request(text: str) -> bool:
    s = normalize_text(text or "").lower()
    return bool(_SOURCE_REQUEST_RE.search(s))


def is_search_followup(text: str) -> bool:
    """"Where'd you get that?" / "open the second result" — answered from the last search."""
    if is_source_request(text):
        return True
    parsed = parse_natural_tool_request(text)
    return bool(parsed and parsed.get("name") == "open_search_result")


def format_last_search_sources(query: str, results: List[Dict[str, Any]]) -> str:
    if not results:
        return "I don't have any recent web results. Ask me to search the web first."
    lines = []
    if query:
        lines.append(f"Here are the sources I used for '{query}':")
    else:
        lines.append("Here are the sources I used:")
    for entry in results[:5]:
        title = str(entry.get("title") or "").strip()
        url = str(entry.get("url") or "").strip()
        if url:
            lines.append(f"- {title}: {url}" if title else f"- {url}")
    return "\n".join(lines)


def infer_tool_action_with_llm(text: str, call_local) -> Optional[Dict[str, Any]]:
    system_prompt = (
        "You are a tool router. Return ONLY JSON with this schema:\n"
        '{"action":"open_url|web_search|analyze_screenshot|none","url":"...","query":"...","question":"..."}\n'
        "Rules:\n"
        "- If user is asking to open a site: action=open_url and url must be a full URL.\n"
        "- If user is asking to search the web or a site: action=web_search with a query.\n"
        "- If user is asking to see/capture/analyze/describe their screen, take a screenshot,\n"
        "  or asking what's on their screen: action=analyze_screenshot with a question.\n"
        "- If unclear: action=none.\n"
        "No extra text."
    )
    meta: Dict[str, Any] = {}
    try:
        raw = call_local(text, system_prompt, meta)
    except Exception as e:
        print(f"[TOOLS] LLM tool router failed: {e}")
        return None
    obj = safe_json_loads(raw or "")
    if not obj:
        return None
    action = str(obj.get("action", "")).strip().lower()
    if action == "open_url":
        url = clean_url_text(str(obj.get("url", "")))
        if url and is_common_tld(url):
            return {"name": "open_url", "args": {"url": url}, "needs_confirm": True, "raw": text}
    if action == "web_search":
        query = clean_content_text(str(obj.get("query", "")))
        if query:
            return {"name": "web_search", "args": {"query": query}, "needs_confirm": False, "raw": text}
    if action == "analyze_screenshot":
        question = clean_content_text(str(obj.get("question", "")))
        question = question or "Describe what is on my screen."
        return {"name": "analyze_screenshot", "args": {"question": question}, "needs_confirm": False, "raw": text}
    return None


def looks_like_tool_request(text: str) -> bool:
    """Broad check for whether text might be a tool request that regex missed.

    This gates the LLM fallback classifier so we don't waste an LLM call
    on every plain chat message, but also don't miss screen/tool requests
    that the regex didn't catch.
    """
    s = normalize_text(text or "").lower()
    return bool(re.search(
        r"\b(open|launch|go to|website|web|internet|search|google|youtube|weather"
        r"|screen|screenshot|picture|capture|photo|what(?:'s| is) on my"
        r"|show me|look at|see my|describe my|analyze my)\b",
        s,
    ))


def parse_natural_tool_request(text: str) -> Optional[Dict[str, Any]]:
    """Parse spoken text into a structured tool call via regex matching."""
    s = normalize_text(text)
    s = re.sub(r"^(?:hey\s+rin\s+)?please(?=open|launch|go\s+to)\b", "please ", s, flags=re.IGNORECASE)
    s = re.sub(r"[.?!]+$", "", s).strip()
    if not s:
        return None
    s = strip_leading_filler(s)
    s = re.sub(r"^open(?=[a-z0-9.-]+\.[a-z]{2,})", "open ", s, flags=re.IGNORECASE)
    s = re.sub(r"^pleaseopen(?=[a-z0-9.-]+\.[a-z]{2,})", "open ", s, flags=re.IGNORECASE)
    s = re.sub(r"^openup(?=[a-z0-9.-]+\.[a-z]{2,})", "open ", s, flags=re.IGNORECASE)
    s = re.sub(r"^open\s+up\b", "open", s, flags=re.IGNORECASE)
    if re.search(r"\b(index\s+state|rag\s+hits|rag\s+results|rag\s+matches)\b", s, re.IGNORECASE):
        return None

    # Open search result by index
    m = re.search(
        # "open the second result" / "open the first one" - not "open the first tab in chrome".
        r"\bopen\s+(?:the\s+)?(?:(?:top|first|second|third)(?:\s+(?:one|result|link|site|page|hit|source)\b|\s*$)"
        r"|(?:result\s+\d+|result\s+one|result\s+two|result\s+three|result\s+four|result\s+five|result\s+first|result\s+second|result\s+third)\b)",
        s, re.IGNORECASE,
    )
    if m:
        token = m.group(0).lower()
        num = re.search(r"\bresult\s+(\d+)\b", token)
        if num:
            result_number = int(num.group(1))
            if result_number < 1:
                return None
            idx = result_number - 1
        elif "top" in token or "first" in token:
            idx = 0
        elif "second" in token or "result two" in token:
            idx = 1
        elif "third" in token or "result three" in token:
            idx = 2
        elif "result four" in token:
            idx = 3
        elif "result five" in token:
            idx = 4
        else:
            idx = 0
        return {
            "name": "open_search_result",
            "args": {"index": idx},
            "needs_confirm": True,
            "confirm_prompt": f"Open result {idx + 1}",
            "raw": s,
        }

    # Screenshot / screen analysis
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:take\s+a\s+)?(?:screenshot|screen\s*shot|screen|picture\s+of\s+(?:my\s+)?screen|photo\s+of\s+(?:my\s+)?screen|capture\s+(?:my\s+)?screen)\s*(?:and\s+)?(?:analyze|describe|explain)?\s*(.*)$",
        s, re.IGNORECASE,
    )
    if m:
        question = clean_content_text(m.group(1))
        question = question or "Describe what is on my screen."
        return {"name": "analyze_screenshot", "args": {"question": question}, "needs_confirm": False, "raw": s}

    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:analyze|describe|explain|show\s+me)\s+(?:the\s+|my\s+|what(?:'s|\s+is)\s+on\s+(?:the\s+|my\s+)?)?(?:screenshot|screen\s*shot|screen)\s*(.*)$",
        s, re.IGNORECASE,
    )
    if m:
        question = clean_content_text(m.group(1))
        question = question or "Describe what is on my screen."
        return {"name": "analyze_screenshot", "args": {"question": question}, "needs_confirm": False, "raw": s}

    # "what's on my screen" / "what is on my screen" / "what do you see on my screen"
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:what(?:'s|\s+is|\s+do\s+you\s+see)\s+on\s+(?:the\s+|my\s+)?screen)\s*(.*)$",
        s, re.IGNORECASE,
    )
    if m:
        question = clean_content_text(m.group(1))
        question = question or "Describe what is on my screen."
        return {"name": "analyze_screenshot", "args": {"question": question}, "needs_confirm": False, "raw": s}

    # Open + search on site
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:open|launch|go\s+to)\s+(.+?)\s+(?:and\s+)?(?:search|find|look\s+up)\s+(.+)$",
        s, re.IGNORECASE,
    )
    if m:
        raw_url = clean_url_text(m.group(1))
        query = clean_content_text(m.group(2))
        if raw_url and is_common_tld(raw_url) and query:
            return {
                "name": "open_url",
                "args": {"url": build_site_search_url(raw_url, query)},
                "needs_confirm": True,
                "confirm_prompt": f"Search {raw_url} for '{query}'",
                "raw": s,
            }

    # Open URL
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:open|launch|go\s+to)\s+(.+)$",
        s, re.IGNORECASE,
    )
    if m:
        raw_url = clean_url_text(m.group(1))
        if raw_url and is_common_tld(raw_url):
            return {"name": "open_url", "args": {"url": raw_url}, "needs_confirm": True, "confirm_prompt": f"Open {raw_url}", "raw": s}

    # Web search
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:search\s+the\s+web\s+for|search\s+the\s+web|web\s+search|look\s+up|google)\s+(.+)$",
        s, re.IGNORECASE,
    )
    if m:
        query = clean_content_text(m.group(1))
        if not query:
            return None
        return {"name": "web_search", "args": {"query": query}, "needs_confirm": False, "raw": s}

    # Weather
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:what(?:'s| is)|tell me|can you tell me|do you know).*weather.*?(?:in|for)\s+(.+)$",
        s, re.IGNORECASE,
    )
    if m:
        location = clean_content_text(m.group(1))
        if location:
            return {"name": "web_search", "args": {"query": f"weather in {location}"}, "needs_confirm": False, "raw": s}

    # Create file
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:create|make|write)\s+(?:a\s+)?file\s+(?:called|named)\s+(.+?)(?:\s+with\s+content[:\s]+(.+))?$",
        s, re.IGNORECASE,
    )
    if m:
        filename = clean_path_text(m.group(1))
        content = clean_content_text(m.group(2) or "")
        if not filename:
            return None
        return {"name": "write_file", "args": {"path": filename, "content": content or ""}, "needs_confirm": True, "confirm_prompt": f"Write to {filename}", "raw": s}

    # Append file -> write_file with append=true (there is no standalone append_file tool;
    # write_file supports an `append` flag, so route natural-language "append" there.)
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:append)\s+(?:to\s+)?file\s+(.+?)(?:\s+with\s+content[:\s]+(.+))?$",
        s, re.IGNORECASE,
    )
    if m:
        filename = clean_path_text(m.group(1))
        content = clean_content_text(m.group(2) or "")
        if not filename:
            return None
        return {"name": "write_file", "args": {"path": filename, "content": content or "", "append": True}, "needs_confirm": True, "confirm_prompt": f"Append to {filename}", "raw": s}

    # Delete file
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:delete|remove)\s+file\s+(.+)$",
        s, re.IGNORECASE,
    )
    if m:
        filename = clean_path_text(m.group(1))
        if not filename:
            return None
        return {"name": "delete_file", "args": {"path": filename}, "needs_confirm": True, "confirm_prompt": f"Delete {filename}", "raw": s}

    # Read file
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:read|open|show)\s+file\s+(.+)$",
        s, re.IGNORECASE,
    )
    if m:
        filename = clean_path_text(m.group(1))
        if not filename:
            return None
        return {"name": "read_file", "args": {"path": filename}, "needs_confirm": False, "raw": s}

    # Search on site
    m = re.match(
        r"^(?:hey\s+rin\s+)?(?:please\s+)?(?:search|find)\s+(.+?)\s+on\s+(.+)$",
        s, re.IGNORECASE,
    )
    if m:
        query = clean_content_text(m.group(1))
        url = clean_url_text(m.group(2))
        if query and url:
            return {
                "name": "open_url",
                "args": {"url": build_site_search_url(url, query)},
                "needs_confirm": True,
                "confirm_prompt": f"Search {url} for '{query}'",
                "raw": s,
            }
    return None


def format_tool_preview(name: str, args: Dict[str, Any]) -> str:
    if name == "write_file":
        path = str(args.get("path", ""))
        content = str(args.get("content", ""))[:80]
        verb = "add to" if args.get("append") else "write"
        return f"{verb} {path} with: {content}" if content else f"{verb} {path}"
    if name == "delete_file":
        return f"delete {args.get('path', '')}"
    if name == "delete_saved_item":
        return f"delete saved {args.get('kind', 'item')} {args.get('id', '')}"
    if name == "open_url":
        return f"open {args.get('url', '')}"
    if name == "web_search":
        return f"search the web for: {str(args.get('query', ''))[:80]}"
    if name == "generate_image":
        return f"I'll generate an image of: {str(args.get('prompt', ''))[:80]}"
    if name in {"analyze_screenshot", "analyze_image"}:
        return f"I'll analyze the image: {str(args.get('question', ''))[:80]}"
    details = json.dumps(args, ensure_ascii=False, default=str)
    if len(details) > 500:
        details = details[:500] + "… (preview shortened)"
    return f"{name}: {details}"


def tool_restricted_message(voice_store) -> str:
    if VOICE_ID_ENABLED and voice_store is not None and not voice_store.has_any():
        return "Tool access is restricted until your voice is enrolled. Say 'enroll my voice' first."
    if VOICE_ID_ENABLED:
        return "Tool access is restricted because I couldn't verify your voice. Please speak a bit longer and try again."
    return "Tool access is restricted for this user."
