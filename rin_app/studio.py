"""Studio: the Control Center's bridge to Rin's video studio.

Everything the Studio page does goes through here: asking for a video, approving
or discarding one, changing the budget, connecting YouTube. The work itself runs
in the studio's own background worker (``python -m studio worker``), which this
controller starts whenever something is due and stops on shutdown.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import threading
import time

from PySide6.QtCore import QObject, QTimer, Signal, Slot

from studio import launch, learn, settings as choices, youtube
from studio.pipeline import Studio, next_kind
from studio.store import StudioStore, day_start

KICK_EVERY = 20.0          # seconds between attempts to start the worker for the same due work
BALANCE_EVERY = 300.0      # seconds between readings of the fal.ai balance while the app is open
BALANCE_REFUSED_EVERY = 3600.0
NO_DISCARD = ("posting", "posted", "scored", "discarded")


class StudioController(QObject):
    changed = Signal(dict)         # snapshot for the page
    notice = Signal(str, str)      # (tone: 'info' | 'good' | 'warn', message)
    _snapshot_read = Signal(dict)

    def __init__(self, root, parent=None):
        super().__init__(parent)
        self.root = Path(root).resolve()
        self._store = None
        self._busy = self._closing = False
        self._snapshot: dict = {}
        self._connecting = None        # process running the YouTube sign-in
        self._kicked_at = 0.0
        self._balance = None           # dollars left on fal.ai; None when the key may not read it
        self._balance_next = 0.0
        self._snapshot_read.connect(self._on_snapshot)
        self.timer = QTimer(self)
        self.timer.setInterval(15000)
        self.timer.timeout.connect(self.refresh)

    # ---- lifecycle --------------------------------------------------------------------

    def start(self):
        self.refresh()
        self.timer.start()

    def set_visible(self, visible: bool):
        self.timer.setInterval(3000 if visible else 15000)
        if visible:
            self.refresh()

    def shutdown(self):
        """Stop the worker. Whatever it was doing is saved and resumes next time."""
        if self._closing:
            return
        self._closing = True
        self.timer.stop()
        if self._connecting is not None and self._connecting.poll() is None:
            self._connecting.terminate()
        self._connecting = None
        try:
            launch.request_stop(self.root)
        except OSError:
            pass
        threading.Thread(target=self._stop_worker, name="rin-studio-stop", daemon=True).start()

    def _stop_worker(self):
        try:
            launch.stop_now(self.root)
        except Exception:  # noqa: BLE001 - shutting down must always finish
            pass

    @property
    def store(self) -> StudioStore:
        if self._store is None:
            self._store = StudioStore(self.root)
        return self._store

    # ---- reading ----------------------------------------------------------------------

    @Slot()
    def refresh(self):
        self._poll_connect()
        if self._busy or self._closing:
            return
        self._busy = True

        def work():
            try:
                store, chosen = self.store, choices.load(self.root)
                channel = youtube.connected(self.root)
                self._read_balance()
                posts: dict[int, list] = {}
                for post in store.posts():
                    readings = store.metrics(post["id"])
                    post["latest"] = readings[-1] if readings else None
                    posts.setdefault(post["episode_id"], []).append(post)
                episodes = store.list(limit=300)
                for episode in episodes:
                    episode["posts"] = posts.get(episode["id"], [])
                report = {
                    "episodes": episodes, "counts": store.counts(), "settings": chosen, "channel": channel,
                    "setup": choices.setup(self.root, youtube_connected=channel is not None),
                    "spent_today": round(store.spent(since=day_start()), 2), "video_cost": choices.video_cost(chosen),
                    "fal_balance": self._balance,
                    "models": [(key, value["label"], list(value["resolutions"])) for key, value in choices.MODELS.items()],
                    "writers": [(key, value["label"]) for key, value in choices.WRITERS.items()],
                    "clip_seconds": choices.clip_seconds(chosen["model"]),
                    "can_keep_characters": bool(choices.image_to_video(chosen["model"])),
                    "cloud_writer_ready": bool(choices.secrets(self.root)["openai_key"]),
                    "learned": learn.summary(episodes, "story") + learn.summary(episodes, "explainer"),
                    "learning_from": sum(row["score"] is not None for row in episodes),
                    "worker_running": launch.worker_running(self.root),
                    "due": Studio(self.root, store=store).has_work()}
            except Exception as error:  # noqa: BLE001 - a locked database must not kill the UI
                report = {"error": f"The studio's records could not be read ({type(error).__name__}). Retrying."}
            self._snapshot_read.emit(report)
        threading.Thread(target=work, name="rin-studio-read", daemon=True).start()

    def _read_balance(self):
        """Ask fal.ai for the real balance now and then (runs on the reading thread, never the UI's)."""
        now = time.time()
        if now < self._balance_next:
            return
        key = choices.secrets(self.root)["fal_key"]
        if not key:
            self._balance, self._balance_next = None, now + BALANCE_EVERY
            return
        from studio.video import FalClient
        self._balance = FalClient(key).balance()
        self._balance_next = now + (BALANCE_EVERY if self._balance is not None else BALANCE_REFUSED_EVERY)

    @Slot(dict)
    def _on_snapshot(self, report):
        self._busy = False
        if self._closing:
            return
        if "error" not in report:
            report["connecting"] = self._connecting is not None
            self._snapshot = report
            if report["due"] and not report["worker_running"] and time.time() - self._kicked_at >= KICK_EVERY:
                self._kick(refresh=False)
        self.changed.emit(report if "error" in report else self._snapshot)

    def snapshot(self) -> dict:
        return self._snapshot

    def events(self, episode_id: int) -> list[dict]:
        try:
            return self.store.events(episode_id)
        except Exception:  # noqa: BLE001
            return []

    def _kick(self, *, refresh: bool = True):
        self._kicked_at = time.time()
        try:
            launch.ensure_worker(self.root)
        except OSError as error:
            self.notice.emit("warn", f"Rin's studio worker could not start ({type(error).__name__}).")
        if refresh:
            self.refresh()

    # ---- asking for things ------------------------------------------------------------

    def make(self, premise: str = "") -> bool:
        """Ask for one video. Rin writes it, films it within today's budget, and shows it to you."""
        if self._closing:
            return False
        chosen = choices.load(self.root)
        kind = next_kind(self.store, chosen)
        self.store.request(premise, kind=kind)
        self.notice.emit("good", f"Rin is on it: {'script' if kind == 'explainer' else 'story'} first, then filming "
                                 f"(about ${choices.video_cost(chosen):.2f}). "
                                 + ("It will wait here for you before anything is posted." if chosen["ask_before_posting"]
                                    else "She posts it herself when it is done."))
        self._kick()
        return True

    def approve(self, episode_id: int) -> bool:
        """Post a finished video. This is the step that makes it public."""
        episode = self.store.get(episode_id)
        if not episode or episode["state"] != "review":
            self.notice.emit("info", "That video is not waiting for approval any more.")
            return False
        self.store.move(episode_id, "approved", "You approved it. Posting is next.")
        self._kick()
        return True

    def discard(self, episode_id: int) -> bool:
        episode = self.store.get(episode_id)
        if not episode or episode["state"] in NO_DISCARD:
            self.notice.emit("info", "That video can no longer be discarded here.")
            return False
        self.store.move(episode_id, "discarded", "You discarded it.")
        self.refresh()
        return True

    def retry(self, episode_id: int) -> bool:
        """Continue an episode that stopped, from the step it stopped at."""
        episode = self.store.get(episode_id)
        if not episode or episode["state"] not in ("failed", "waiting") or not episode["resume"]:
            self.notice.emit("info", "There is nothing to try again for that video.")
            return False
        self.store.move(episode_id, episode["resume"], "Trying again.")
        self._balance_next = 0.0           # a top-up shows straight away
        self._kick()
        return True

    def save_settings(self, **changes) -> dict:
        saved = choices.save(self.root, **changes)
        self.refresh()
        return saved

    # ---- YouTube ----------------------------------------------------------------------

    def connect_youtube(self) -> bool:
        """Open Google's sign-in in the browser; the result arrives with a later refresh."""
        if self._connecting is not None and self._connecting.poll() is None:
            self.notice.emit("info", "The sign-in page is already open in your browser. Finish it there.")
            return False
        try:
            self._connecting = subprocess.Popen(
                launch.command(self.root, "connect"), cwd=str(launch.CODE),
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace",       # it prints one line: the channel, or why not
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        except OSError as error:
            self.notice.emit("warn", f"The sign-in could not start ({type(error).__name__}).")
            return False
        self.notice.emit("info", "Google's sign-in opened in your browser. Choose the account and channel Rin should "
                                 "post to: her own channel, not your personal one.")
        self.refresh()
        return True

    def _poll_connect(self):
        if self._connecting is None:
            return
        code = self._connecting.poll()
        if code is None:
            return
        try:
            said = [line.strip() for line in (self._connecting.stdout.read() or "").splitlines() if line.strip()]
        except (OSError, ValueError, AttributeError):
            said = []
        self._connecting = None
        channel = youtube.connected(self.root)
        if code == 0 and channel:
            self.notice.emit("good", f"Rin is connected to the channel “{channel.get('title') or 'YouTube'}”. "
                                     "Videos you approve are posted there.")
            self._kick(refresh=False)
        elif code == 2:
            self.notice.emit("warn", "Add YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET to .env first "
                                     "(docs/rin-studio.md shows how), then connect again.")
        else:
            self.notice.emit("warn", "YouTube was not connected. "
                             + (said[-1][:400] if said else "The sign-in was cancelled or not finished."))

    def disconnect_youtube(self):
        youtube.disconnect(self.root)
        self.notice.emit("info", "Rin is signed out of YouTube on this computer. Posted videos stay where they are.")
        self.refresh()
