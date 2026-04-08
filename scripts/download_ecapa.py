from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    repo_id = "speechbrain/spkrec-ecapa-voxceleb"
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "voice_models" / "ecapa"
    out_dir.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(out_dir),
        local_dir_use_symlinks=False,
        token=token,
        ignore_patterns=["*.md", "*.gitattributes"],
    )

    print(f"Downloaded ECAPA model to: {out_dir}")
    print("Set RIN_VOICE_EMBED_MODEL to this folder and restart.")


if __name__ == "__main__":
    main()
