r"""Rin's video studio from a terminal. The Studio page in the Control Center does the same things.

  .venv\Scripts\python.exe -m studio status          what exists and what is missing
  .venv\Scripts\python.exe -m studio make [premise]  ask for a video and start the worker
  .venv\Scripts\python.exe -m studio connect         sign Rin in to her YouTube channel
  .venv\Scripts\python.exe -m studio worker          do everything that is due, then exit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def _worker(root: Path) -> int:
    from studio.launch import record_pid, stop_requested, worker_lock
    from studio.pipeline import Studio
    with worker_lock(root) as held:
        if not held:
            print("[STUDIO] another worker is already running", flush=True)
            return 0
        record_pid(root)
        studio = Studio(root, stopping=lambda: stop_requested(root))
        print("[STUDIO] worker started", flush=True)
        while not stop_requested(root) and studio.step():
            pass
        stop_requested(root, clear=True)
        print("[STUDIO] worker finished: nothing left to do", flush=True)
    return 0


def _connect(root: Path) -> int:
    from studio import settings, youtube
    found = settings.secrets(root)
    if not (found["youtube_client_id"] and found["youtube_client_secret"]):
        print("Add YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET to .env first (see docs/rin-studio.md).")
        return 2
    try:
        channel = youtube.connect(root, found["youtube_client_id"], found["youtube_client_secret"])
    except (youtube.NotConnected, youtube.YouTubeError) as error:
        print(str(error))
        return 1
    print(f"Connected to the channel: {channel['title']}")
    return 0


def _status(root: Path) -> int:
    from studio import settings, youtube
    from studio.pipeline import Studio
    from studio.store import StudioStore
    store, chosen = StudioStore(root), settings.load(root)
    channel = youtube.connected(root)
    print(json.dumps({
        "counts": store.counts(), "spent_today_usd": round(Studio(root, store=store).spent_today(), 2),
        "daily_budget_usd": chosen["daily_budget_usd"], "cost_per_video_usd": settings.video_cost(chosen),
        "youtube_channel": (channel or {}).get("title"),
        "missing": [item["text"] for item in settings.setup(root, youtube_connected=channel is not None)],
        "episodes": [{"id": row["id"], "title": row["title"], "state": row["state"], "detail": row["detail"],
                      "score": row["score"]} for row in store.list(limit=15)]}, indent=2, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m studio", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("status", "make", "connect", "worker"))
    parser.add_argument("premise", nargs="*", help="for 'make': what the story should be about (optional)")
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "worker":
        return _worker(root)
    if args.command == "connect":
        return _connect(root)
    if args.command == "make":
        from studio.launch import ensure_worker
        from studio.store import StudioStore
        episode_id = StudioStore(root).request(" ".join(args.premise))
        ensure_worker(root)
        print(f"Video {episode_id} requested. Follow it on the Studio page or with: python -m studio status")
        return 0
    return _status(root)


if __name__ == "__main__":
    sys.exit(main())
