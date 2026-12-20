"""Resolve an actual YouTube video page without downloading media."""
from __future__ import annotations

import re
from typing import Callable
from urllib.parse import parse_qs, urlparse


_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_GENERIC_QUERY = re.compile(
    r"(?:please\s+)?(?:play\s+)?(?:(?:a|an|some|the)\s+)?(?:video|music|song|audio)(?:\s+please)?[.!?]*",
    re.IGNORECASE,
)


def unwrap_search_redirect(raw: str) -> str:
    """The page a DuckDuckGo result link leads to.

    Results arrive as ``//duckduckgo.com/l/?uddg=<encoded real url>&...``.
    Anything else is returned unchanged, apart from a missing ``https:``.
    """
    url = "https:" + raw if raw.startswith("//") else raw
    try:
        parsed = urlparse(url)
        if (parsed.hostname or "").lower() in {"duckduckgo.com", "www.duckduckgo.com"}:
            target = parse_qs(parsed.query).get("uddg", [""])[0]
            if urlparse(target).scheme in {"http", "https"}:
                return target
    except ValueError:
        pass
    return url


def youtube_video_url(raw: str) -> str | None:
    """Canonicalize supported direct links, including search redirect links."""
    try:
        if re.match(r"(?:(?:www|m|music)\.)?(?:youtube\.com|youtu\.be)/", raw, re.IGNORECASE):
            raw = "https://" + raw
        parsed = urlparse(unwrap_search_redirect(raw))
        if parsed.scheme not in {"http", "https"}:
            return None
        host = (parsed.hostname or "").lower()
        if host in {"youtu.be", "www.youtu.be"}:
            video_id = parsed.path.strip("/")
        elif host in {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}:
            if parsed.path == "/watch":
                video_id = parse_qs(parsed.query).get("v", [""])[0]
            else:
                parts = parsed.path.strip("/").split("/")
                video_id = parts[1] if len(parts) == 2 and parts[0] in {"shorts", "live", "embed"} else ""
        else:
            return None
        return f"https://www.youtube.com/watch?v={video_id}" if _VIDEO_ID.fullmatch(video_id) else None
    except ValueError:
        return None


def resolve_video(query: str, search: Callable) -> dict:
    """Use a supplied web-search function; never invent a watch URL."""
    query = query.strip()
    if _GENERIC_QUERY.fullmatch(query):
        raise ValueError("media_query_needed")
    direct = youtube_video_url(query)
    if direct:
        return {"url": direct, "title": "YouTube video"}
    # A colon in an artist/title is ordinary search text, not a URL scheme.
    looks_like_url = bool(re.match(r"(?:[A-Za-z][A-Za-z0-9+.-]*://|//|(?:www\.|m\.)?youtube\.com/|"
                                   r"(?:javascript|data|file|mailto):)", query, re.IGNORECASE))
    if looks_like_url:
        candidate = query if "://" in query else "https:" + query if query.startswith("//") else "https://" + query
        try:
            parsed = urlparse(candidate)
        except ValueError as exc:
            raise ValueError("video_url_not_supported") from exc
        if (parsed.hostname or "").lower() in {"youtube.com", "www.youtube.com", "m.youtube.com"} and parsed.path == "/results":
            query = parse_qs(parsed.query).get("search_query", [""])[0].strip()
        else:
            raise ValueError("video_url_not_supported")
    if not query:
        raise ValueError("query_empty")
    if _GENERIC_QUERY.fullmatch(query):
        raise ValueError("media_query_needed")
    response = search({"query": f"{query} site:youtube.com/watch", "max_results": 5})
    for result in response.get("results") or []:
        url = youtube_video_url(str(result.get("url") or ""))
        if url:
            return {"url": url, "title": str(result.get("title") or "YouTube video")}
    raise ValueError("video_not_found")
