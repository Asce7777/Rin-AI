"""Small, validated UI preferences; service credentials stay in the existing .env."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".rin"

PROFILES = {
    "small": {"label": "Fast · Small", "model": "small", "beam": 1,
              "description": "Lightest option. Useful baseline; more mistakes on difficult speech."},
    "turbo": {"label": "Balanced · Large v3 Turbo", "model": "large-v3-turbo", "beam": 5,
              "description": "Recommended quality/speed candidate. Local CUDA, float16."},
    "distil": {"label": "English · Distil Large v3.5", "model": "distil-whisper/distil-large-v3.5-ct2", "beam": 5,
               "description": "English specialist. Compare names and short replies in your room."},
    "quality": {"label": "Accuracy · Large v3", "model": "large-v3", "beam": 5,
                "description": "Full decoder, higher latency. Best used as a quality comparison."},
    "custom": {"label": "Existing configuration", "model": None, "beam": None,
               "description": "Keep the local recognizer configured in your existing environment."},
}

CHATTINESS = ("quiet", "normal", "chatty")

REPOSITORIES = {
    "small": "Systran/faster-whisper-small",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "distil-whisper/distil-large-v3.5-ct2": "distil-whisper/distil-large-v3.5-ct2",
}


def cached_model_path(model: str, root: Path = ROOT) -> str | None:
    """Inspect caches only; never download a model while opening the GUI."""
    if Path(model).is_dir() and (Path(model) / "model.bin").is_file():
        return str(Path(model).resolve())
    repository = REPOSITORIES.get(model)
    if not repository:
        return None
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.constants import HF_HUB_CACHE
    for cache in (root / ".models/stt", Path(HF_HUB_CACHE)):
        filename = try_to_load_from_cache(repository, "model.bin", cache_dir=str(cache))
        if isinstance(filename, str) and (Path(filename).parent / "config.json").is_file():
            return str(Path(filename).parent)
    return None


def environment_values(root: Path = ROOT) -> dict:
    from dotenv import dotenv_values
    values = dotenv_values(root / ".env") if not os.getenv("PYTHON_DOTENV_DISABLED") else {}
    return {**{k: v for k, v in values.items() if v is not None}, **os.environ}


LIVELINESS = ("calm", "lively", "playful")


@dataclass(frozen=True)
class AppSettings:
    input_device: str = ""
    output_device: str = ""
    stt_profile: str = "custom"
    show_avatar: bool = True
    allow_cloud_transcription: bool = False
    # How readily Rin speaks up on her own in a voice session: quiet | normal | chatty.
    chattiness: str = "normal"
    # Her desktop body: how much she does on her own (calm | lively | playful), whether she steps
    # aside for full-screen apps, and whether she comes out as soon as the app opens.
    liveliness: str = "lively"
    step_aside: bool = True
    desktop_on_launch: bool = False
    # Her room camera (only where RIN_PERCEPTION_HOME names one): on as soon as the app opens.
    camera_on_launch: bool = True

    @classmethod
    def from_mapping(cls, data: dict):
        if not isinstance(data, dict):
            raise ValueError("Settings must be an object")
        allowed = {field.name for field in fields(cls)}
        if set(data) - allowed:
            raise ValueError("Unknown application setting")
        values = asdict(cls()) | data
        for key in ("input_device", "output_device"):
            if not isinstance(values[key], str) or len(values[key]) > 500 or any(c in values[key] for c in "\r\n\0"):
                raise ValueError("Audio device must be a device name or index")
            values[key] = values[key].strip()
        if values["stt_profile"] not in PROFILES:
            raise ValueError("Unknown transcription profile")
        if values["chattiness"] not in CHATTINESS:
            raise ValueError("Chattiness must be quiet, normal, or chatty")
        if values["liveliness"] not in LIVELINESS:
            raise ValueError("Liveliness must be calm, lively, or playful")
        for key in ("show_avatar", "allow_cloud_transcription", "step_aside", "desktop_on_launch", "camera_on_launch"):
            if type(values[key]) is not bool:
                raise ValueError(f"{key} must be true or false")
        return cls(**values)

    @classmethod
    def from_saved(cls, data: dict):
        """Read a saved file leniently: a key this version does not know is ignored and a value it
        cannot use falls back to that one field's default, so every other preference is kept."""
        if not isinstance(data, dict):
            raise ValueError("Settings must be an object")
        kept = {}
        for field in fields(cls):
            if field.name in data:
                try:
                    kept[field.name] = getattr(cls.from_mapping({field.name: data[field.name]}), field.name)
                except ValueError:
                    pass
        return cls(**kept)


# What a voice session takes from the preferences when it starts (``runtime_environment`` below) and
# keeps until it is restarted. ``liveliness`` is passed at start too, but the app sends a change to
# her running body at once; ``desktop_on_launch`` and ``camera_on_launch`` are only read when the app opens.
VOICE_RESTART_FIELDS = ("input_device", "output_device", "stt_profile", "allow_cloud_transcription",
                        "show_avatar", "chattiness", "step_aside")


def needs_voice_restart(active: AppSettings, saved: AppSettings) -> bool:
    """True when the running voice session was started with something the saved preferences changed."""
    return any(getattr(active, name) != getattr(saved, name) for name in VOICE_RESTART_FIELDS)


def initial_settings(root: Path = ROOT) -> AppSettings:
    env = environment_values(root)
    # Respect an explicitly customized recognizer. Otherwise use the measured
    # local quality/speed candidate instead of inheriting the old small default.
    custom = bool(env.get("RIN_LOCAL_WHISPER_MODEL")) or env.get("RIN_LOCAL_WHISPER_DEVICE") == "cpu"
    return AppSettings(input_device=env.get("RIN_INPUT_DEVICE", ""),
                       output_device=env.get("RIN_OUTPUT_DEVICE", ""), stt_profile="custom" if custom else "turbo")


def load_settings(path: Path = DATA / "settings.json", root: Path = ROOT) -> AppSettings:
    if not path.exists():
        return initial_settings(root)
    return AppSettings.from_saved(json.loads(path.read_text(encoding="utf-8")))


def save_settings(settings: AppSettings, path: Path = DATA / "settings.json") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(asdict(settings), indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def effective_stt(settings: AppSettings, root: Path = ROOT) -> dict:
    env = environment_values(root)
    profile = PROFILES[settings.stt_profile]
    return {
        "model": profile["model"] or env.get("RIN_LOCAL_WHISPER_MODEL", "small"),
        "device": "cuda" if profile["model"] else env.get("RIN_LOCAL_WHISPER_DEVICE", "cuda"),
        "compute": "float16" if profile["model"] else env.get("RIN_LOCAL_WHISPER_COMPUTE", "float16"),
        "beam": profile["beam"] or env.get("RIN_LOCAL_WHISPER_BEAM", "1"),
        "mode": "Local, cloud fallback allowed" if settings.allow_cloud_transcription else "Local transcription",
    }


def runtime_environment(settings: AppSettings, *, root: Path = ROOT, stop_file: Path | None = None) -> dict:
    env = environment_values(root)
    env.update({
        "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
        "RIN_INPUT_DEVICE": settings.input_device, "RIN_OUTPUT_DEVICE": settings.output_device,
        "RIN_STT_MODE": "local", "RIN_ALLOW_CLOUD_FALLBACK": "1" if settings.allow_cloud_transcription else "0",
        "RIN_START_MODE": "wakeword", "RIN_AVATAR_ENABLED": "1" if settings.show_avatar else "0",
        "RIN_AVATAR_RENDERER": "native3d", "RIN_AVATAR_OVERLAY": "1",
        "RIN_AVATAR_ADOPT_EXISTING": "1", "RIN_CONTROL_PARENT_PID": str(os.getpid()),
        "RIN_CHATTINESS": settings.chattiness,
        "RIN_AVATAR_LIVELINESS": settings.liveliness, "RIN_AVATAR_STEP_ASIDE": "1" if settings.step_aside else "0",
    })
    if stop_file:
        env["RIN_CONTROL_STOP_FILE"] = str(stop_file)
    profile = PROFILES[settings.stt_profile]
    if profile["model"]:
        env.update({"RIN_LOCAL_WHISPER_MODEL": cached_model_path(profile["model"], root) or profile["model"], "RIN_LOCAL_WHISPER_BEAM": str(profile["beam"]),
                    "RIN_LOCAL_WHISPER_DEVICE": "cuda", "RIN_LOCAL_WHISPER_COMPUTE": "float16",
                    "RIN_LOCAL_WHISPER_CONDITION_ON_PREV": "0", "RIN_LOCAL_WHISPER_VAD_FILTER": "0"})
    return env
