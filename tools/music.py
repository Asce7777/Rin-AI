"""YouTube music search and download for Rin.

Uses yt-dlp to search YouTube and download audio for voice channel playback.
"""
from __future__ import annotations

import subprocess
import json
import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def _ytdlp_command() -> list[str]:
    # Entry points launched with a venv Python need not have its Scripts on PATH.
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    executable = shutil.which("yt-dlp")
    return [executable] if executable else []


def audio_download_available() -> bool:
    return bool(_ytdlp_command() and shutil.which("ffmpeg"))


def search_youtube(query: str, max_results: int = 1) -> Optional[Dict[str, Any]]:
    """Search YouTube and return the first result's info.

    Returns dict with keys: url, title, duration, uploader, or None.
    """
    try:
        command = _ytdlp_command()
        if not command:
            return None
        cmd = command + [
            "--dump-json",
            "--no-download",
            "--default-search", "ytsearch",
            f"ytsearch{max_results}:{query}",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        if result.returncode != 0:
            return None
        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue
            try:
                info = json.loads(line)
                return {
                    "url": info.get("webpage_url") or info.get("url", ""),
                    "title": info.get("title", "Unknown"),
                    "duration": info.get("duration", 0),
                    "uploader": info.get("uploader", ""),
                }
            except json.JSONDecodeError:
                continue
    except Exception:
        pass
    return None


def download_audio(url: str, output_dir: str = "music_cache") -> Optional[str]:
    """Download audio from a URL via yt-dlp.

    Returns the path to the downloaded audio file, or None on failure.
    """
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use a template that creates a predictable filename
    template = str(out_dir / "%(id)s.%(ext)s")
    try:
        command = _ytdlp_command()
        if not command:
            return None
        cmd = command + [
            "-x",  # extract audio
            "--audio-format", "opus",
            "--audio-quality", "5",
            "-o", template,
            "--no-playlist",
            "--max-filesize", "50M",
            "--encoding", "utf-8",
            "--print", "after_move:filepath",
            "--no-simulate",
            url,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        if result.returncode != 0:
            return None
        # yt-dlp reports the final postprocessed path even on cache hits.
        # Never guess from cache modification times: that can play an
        # unrelated song (or an unfinished .part file) after a skipped job.
        for line in reversed(result.stdout.splitlines()):
            if not line.strip():
                continue
            path = Path(line.strip()).resolve()
            if out_dir in path.parents and path.is_file() and path.suffix.lower() == ".opus":
                return str(path)
    except Exception:
        pass
    return None


def search_and_download(query: str) -> Optional[Dict[str, Any]]:
    """Search YouTube and download the first result.

    Returns {"path": str, "title": str, "url": str} or None.
    """
    from tools.video import youtube_video_url
    direct = youtube_video_url(query)
    info = {"url": direct, "title": "YouTube audio"} if direct else search_youtube(query)
    if not info:
        return None
    url = info.get("url", "")
    if not url:
        return None
    path = download_audio(url)
    if not path:
        return None
    return {
        "path": path,
        "title": info.get("title", "Unknown"),
        "url": url,
    }
