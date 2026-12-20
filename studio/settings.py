"""Your choices for the studio, the video models Rin can use, and what is still missing.

Choices live in ``.rin/studio/settings.json`` and are edited from the Studio page.
Keys stay in ``.env`` like every other credential of Rin's:

    FAL_KEY                  the video service (fal.ai)
    YOUTUBE_CLIENT_ID        the "Desktop app" OAuth client of your Google Cloud project
    YOUTUBE_CLIENT_SECRET
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

from studio.store import studio_dir

# Each entry is what the model's own API page documents (read 2026-12-04). ``usd_per_second``
# is an estimate used for the budget; the service's bill is the truth, so check the model
# page when you change model or resolution.
MODELS = {
    "fal-ai/veo3.1/lite": {
        "label": "Veo 3.1 Lite", "seconds": (4, 6, 8), "duration": "{seconds}s",
        "resolutions": ("720p", "1080p"), "audio_field": "generate_audio", "negative_prompt": True,
        "usd_per_second": {"720p": 0.05, "1080p": 0.08},
        # The same model started from a picture instead of from words (same price with sound).
        "image_to_video": "fal-ai/veo3.1/lite/image-to-video"},
    "fal-ai/pixverse/v6/text-to-video": {
        "label": "PixVerse v6", "seconds": (5, 8, 10), "duration": "int",
        "resolutions": ("720p", "1080p"), "audio_field": "generate_audio_switch", "negative_prompt": True,
        "usd_per_second": {"720p": 0.06, "1080p": 0.115}},
}
DEFAULT_MODEL = "fal-ai/veo3.1/lite"
# Keeping a character the same person in every clip: one reference picture of each character is
# drawn once per series, each clip's opening frame is drawn from those pictures, and the video
# model animates that frame. Prices are fal.ai's listed ones on 2026-12-05 (1K pictures).
PORTRAIT_MODEL = "fal-ai/nano-banana-2"
STILL_MODEL = "fal-ai/nano-banana-2/edit"
PICTURE_USD = 0.08
# Who writes the story. "local" is Rin's own Ollama model and costs nothing. Anything else is an
# OpenAI model id, used with the OPENAI_API_KEY already in .env; when it cannot be reached the
# local model writes instead. Prices are USD per million tokens (input, output) as listed in
# late November 2026, used only to show what a story cost.
WRITERS = {
    "local": {"label": "Rin's local model (free)", "usd_per_million": None},
    "gpt-6.2-astra": {"label": "GPT-6.2 Astra (best, about 10 cents a story)", "usd_per_million": (8.0, 40.0)},
    "gpt-6.2-sol": {"label": "GPT-6.2 Sol (about 3 cents a story)", "usd_per_million": (2.0, 10.0)},
}
# A model id that is not listed above is sent a plain {prompt, aspect_ratio, duration, resolution}
# request and budgeted at this rate unless "usd_per_second" is set in settings.json.
UNKNOWN_MODEL_USD_PER_SECOND = 0.25

DEFAULTS = {
    "auto": False,               # Rin starts videos on her own
    "videos_per_day": 1,         # how many she may start by herself each day
    "daily_budget_usd": 5.0,     # she never starts a clip that would pass this
    "ask_before_posting": True,  # a finished video waits for you
    "explore_share": 0.3,        # share of videos that try something untested
    "kind": "story",             # what Rin makes: story | explainer | both (the two in turn)
    "writer": "local",           # who writes the story: see WRITERS
    "model": DEFAULT_MODEL,
    "resolution": "720p",
    "shots": 4,                  # clips per video
    "shot_seconds": 8,
    "narration": True,           # Rin reads the story over the clips
    "same_characters": False,    # draw each clip's opening frame from a reference picture of each character
    "privacy": "public",         # public | unlisted | private
    "brief": "",                 # what the channel is about, in your words
    "usd_per_second": None,      # override the estimate for the chosen model
}
_LIMITS = {"videos_per_day": (1, 6), "daily_budget_usd": (0.0, 200.0), "explore_share": (0.0, 1.0), "shots": (2, 12)}


def _path(root) -> Path:
    return studio_dir(root) / "settings.json"


def _clean(values: dict) -> dict:
    settings = dict(DEFAULTS)
    for key, default in DEFAULTS.items():
        value = values.get(key, default)
        if isinstance(default, bool):
            value = bool(value)
        elif key in _LIMITS:
            low, high = _LIMITS[key]
            try:
                value = min(high, max(low, type(default)(value)))
            except (TypeError, ValueError):
                value = default
        elif key == "usd_per_second":
            try:
                value = max(0.0, float(value)) if value not in (None, "") else None
            except (TypeError, ValueError):
                value = None
        elif isinstance(default, str):
            value = str(value or "").strip()[:600] or default
        settings[key] = value
    if not all(ch.isalnum() or ch in "-._:" for ch in settings["writer"]):
        settings["writer"] = "local"
    if settings["kind"] not in {"story", "explainer", "both"}:
        settings["kind"] = "story"
    if settings["privacy"] not in {"public", "unlisted", "private"}:
        settings["privacy"] = "public"
    known = MODELS.get(settings["model"])
    if known:
        if settings["resolution"] not in known["resolutions"]:
            settings["resolution"] = known["resolutions"][0]
        try:
            wanted = int(values.get("shot_seconds", DEFAULTS["shot_seconds"]))
        except (TypeError, ValueError):
            wanted = DEFAULTS["shot_seconds"]
        settings["shot_seconds"] = min(known["seconds"], key=lambda seconds: (abs(seconds - wanted), -seconds))
    else:
        try:
            settings["shot_seconds"] = min(15, max(3, int(values.get("shot_seconds", DEFAULTS["shot_seconds"]))))
        except (TypeError, ValueError):
            settings["shot_seconds"] = DEFAULTS["shot_seconds"]
    return settings


def load(root) -> dict:
    try:
        saved = json.loads(_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    return _clean(saved if isinstance(saved, dict) else {})


def save(root, **changes) -> dict:
    settings = _clean({**load(root), **{key: value for key, value in changes.items() if key in DEFAULTS}})
    path = _path(root)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return settings


def clip_seconds(model: str) -> list[int]:
    """The clip lengths the chosen video model can make."""
    known = MODELS.get(model)
    return list(known["seconds"]) if known else list(range(3, 16))


def usd_per_second(settings: dict) -> float:
    if settings.get("usd_per_second") is not None:
        return float(settings["usd_per_second"])
    known = MODELS.get(settings["model"])
    if not known:
        return UNKNOWN_MODEL_USD_PER_SECOND
    return float(known["usd_per_second"].get(settings["resolution"], max(known["usd_per_second"].values())))


def shot_cost(settings: dict) -> float:
    """Filming one clip."""
    return round(usd_per_second(settings) * settings["shot_seconds"], 4)


def image_to_video(model: str) -> str:
    """The endpoint that animates a picture with this video model, or '' when it has none listed."""
    return (MODELS.get(model) or {}).get("image_to_video", "")


def keeps_characters(settings: dict) -> bool:
    """True when clips will start from pictures of the characters (the choice is on and the model can)."""
    return bool(settings.get("same_characters") and image_to_video(settings["model"]))


def still_cost(settings: dict) -> float:
    """Drawing one clip's opening frame; nothing when characters are described in words only."""
    return PICTURE_USD if keeps_characters(settings) else 0.0


def video_cost(settings: dict) -> float:
    """One whole video: its clips, plus the opening frames and two reference pictures (typically one
    character and one place) when those are on."""
    total = (shot_cost(settings) + still_cost(settings)) * settings["shots"]
    return round(total + (2 * PICTURE_USD if keeps_characters(settings) else 0.0), 2)


def secrets(root) -> dict:
    """Keys from the environment, then from ``.env`` (never written by Rin)."""
    values = {}
    if not os.getenv("PYTHON_DOTENV_DISABLED"):
        try:
            from dotenv import dotenv_values
            values = {key: value for key, value in dotenv_values(Path(root) / ".env").items() if value}
        except ImportError:
            values = {}
    values.update({key: value for key, value in os.environ.items() if value})
    return {"fal_key": (values.get("FAL_KEY") or "").strip(),
            "openai_key": (values.get("OPENAI_API_KEY") or "").strip(),
            "youtube_client_id": (values.get("YOUTUBE_CLIENT_ID") or "").strip(),
            "youtube_client_secret": (values.get("YOUTUBE_CLIENT_SECRET") or "").strip(),
            "azure_key": (values.get("AZURE_SPEECH_KEY") or "").strip(),
            "azure_region": (values.get("AZURE_SPEECH_REGION") or "").strip(),
            "azure_voice": (values.get("RIN_AZURE_VOICE") or "en-US-AvaNeural").strip()}


def find_ffmpeg() -> tuple[str, str] | None:
    """(ffmpeg, ffprobe) when both are installed."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    beside = Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix)
    ffprobe = str(beside) if beside.is_file() else shutil.which("ffprobe")
    return (ffmpeg, ffprobe) if ffprobe else None


def setup(root, *, youtube_connected: bool | None = None) -> list[dict]:
    """Everything still missing, each with the one step that fixes it. Empty when ready."""
    found, problems = secrets(root), []
    if not found["fal_key"]:
        problems.append({"key": "video_key", "blocks": "filming",
                         "text": "Filming needs a fal.ai key. Create one at fal.ai/dashboard/keys, add the line "
                                 "FAL_KEY=your-key to the .env file in Rin's folder, then press Check again."})
    if find_ffmpeg() is None:
        problems.append({"key": "ffmpeg", "blocks": "editing",
                         "text": "Editing needs ffmpeg and ffprobe on this computer's PATH."})
    if not (found["youtube_client_id"] and found["youtube_client_secret"]):
        problems.append({"key": "youtube_client", "blocks": "posting",
                         "text": "Posting needs a Google OAuth client. Add YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET "
                                 "to .env (docs/rin-studio.md walks through it), then press Check again."})
    elif youtube_connected is False:
        problems.append({"key": "youtube", "blocks": "posting",
                         "text": "Posting needs Rin's YouTube channel. Press Connect YouTube and choose her channel."})
    return problems
