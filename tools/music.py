"""YouTube music search and download for Rin.

Uses yt-dlp to search YouTube and download audio for voice channel playback.
"""
from __future__ import annotations

import subprocess
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

MUSIC_CACHE_DIR = Path("music_cache")


def search_youtube(query: str, max_results: int = 1) -> Optional[Dict[str, Any]]:
    """Search YouTube and return the first result's info.

    Returns dict with keys: url, title, duration, uploader, or None.
    """
    try:
        cmd = [
            "yt-dlp",
            "--dump-json",
            "--no-download",
            "--default-search", "ytsearch",
            f"ytsearch{max_results}:{query}",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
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
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use a template that creates a predictable filename
    template = str(out_dir / "%(id)s.%(ext)s")
    try:
        cmd = [
            "yt-dlp",
            "-x",  # extract audio
            "--audio-format", "opus",
            "--audio-quality", "5",
            "-o", template,
            "--no-playlist",
            "--max-filesize", "50M",
            url,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            return None
        # Find the downloaded file
        for line in result.stdout.split("\n"):
            if "[ExtractAudio]" in line and "Destination:" in line:
                path = line.split("Destination:")[-1].strip()
                if os.path.exists(path):
                    return path
        # Fallback: find most recent file in output dir
        files = sorted(out_dir.glob("*.*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if files:
            return str(files[0])
    except Exception:
        pass
    return None


def search_and_download(query: str) -> Optional[Dict[str, Any]]:
    """Search YouTube and download the first result.

    Returns {"path": str, "title": str, "url": str} or None.
    """
    info = search_youtube(query)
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
