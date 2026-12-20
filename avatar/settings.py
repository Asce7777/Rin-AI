"""Local-only avatar configuration. No renderer or audio imports here."""
from dataclasses import dataclass
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    enabled: bool = False
    url: str = "ws://127.0.0.1:8001"
    port: int = 8002
    fps: int = 60
    overlay: bool = True
    height: int = 440
    sender: str = "VTubeStudioSpout"
    directory: Path = ROOT / ".avatar"
    renderer: str = "vts"
    liveliness: str = "lively"   # calm | lively | playful: how much she does on her own
    step_aside: bool = True      # hide while a full-screen app (a game, a film) is in front

    @classmethod
    def from_env(cls):
        def flag(name, default):
            return os.getenv(name, default).lower() in {"1", "true", "yes"}
        return cls(
            enabled=flag("RIN_AVATAR_ENABLED", "0"),
            url=os.getenv("RIN_VTS_URL", "ws://127.0.0.1:8001"),
            port=int(os.getenv("RIN_AVATAR_PORT", "8002")),
            fps=max(15, min(60, int(os.getenv("RIN_AVATAR_FPS", "60")))),
            overlay=flag("RIN_AVATAR_OVERLAY", "1"),
            height=max(180, min(1000, int(os.getenv("RIN_AVATAR_HEIGHT", "440")))),
            sender=os.getenv("RIN_AVATAR_SPOUT_SENDER", "VTubeStudioSpout"),
            directory=Path(os.getenv("RIN_AVATAR_DIRECTORY", str(ROOT / ".avatar"))).expanduser(),
            renderer=os.getenv("RIN_AVATAR_RENDERER", "vts").lower(),
            liveliness=(lambda value: value if value in {"calm", "lively", "playful"} else "lively")(os.getenv("RIN_AVATAR_LIVELINESS", "lively").lower()),
            step_aside=flag("RIN_AVATAR_STEP_ASIDE", "1"),
        )
