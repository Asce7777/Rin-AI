"""Rin's watch over the machine and the job hunt: things worth saying unasked.

The sentinel looks at this computer's vitals and the application queue about
once a minute and turns the few events that matter into one spoken line each:
a GPU running hot, a battery about to die, a disk or memory nearly full, an
application that went through, one that now needs the user, an employer
changing a status. Every alert has its own cooldown, so a condition is
announced when it starts and not again while it lasts.

The lines are templates filled from measurements, never model output: an
alert that invents a temperature is worse than none. The agenda loop asks
``pop_notice`` when Rin is free to speak; ``urgent_only`` limits that to
hardware trouble while she is asleep.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional, Tuple

CHECK_INTERVAL_SEC = 60.0
GPU_HOT_C = 87.0
GPU_HOT_COOLDOWN_SEC = 20 * 60.0
RAM_FULL_PERCENT = 95.0
RAM_COOLDOWN_SEC = 30 * 60.0
BATTERY_LOW_PERCENT = 20
DISK_LOW_PERCENT = 5.0
DISK_LOW_GB = 10.0
DISK_COOLDOWN_SEC = 24 * 3600.0
# A reading must hold for this many consecutive checks, so one spike says nothing.
SUSTAINED_CHECKS = 2
JOBS_META_KEY = "sentinel_jobs_seen_ts"
MAX_QUEUED = 6


class Sentinel:
    def __init__(
        self,
        *,
        root: Path,
        meta_store=None,
        vitals_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        personal_fn: Optional[Callable[[], bool]] = None,
        clock: Callable[[], float] = time.time,
        check_interval: float = CHECK_INTERVAL_SEC,
        watch_jobs: bool = True,
    ) -> None:
        self.root = Path(root)
        self._meta = meta_store
        self._vitals_fn = vitals_fn
        # Job news is personal: say it only to the owner, and hold it otherwise.
        self._personal_fn = personal_fn or (lambda: True)
        self._clock = clock
        self._interval = float(check_interval)
        self._watch_jobs = watch_jobs
        self._lock = threading.Lock()
        self._queue: Deque[Tuple[str, bool]] = deque()
        self._last_popped: Tuple[str, bool] = ("", False)
        self._last_check = 0.0
        self._last_alert: Dict[str, float] = {}
        self._streak: Dict[str, int] = {}
        self._battery_warned = False
        self._jobs_seen = 0.0

    # -- queue ---------------------------------------------------------------

    def _say(self, text: str, *, urgent: bool = False) -> None:
        with self._lock:
            if any(text == queued for queued, _ in self._queue):
                return
            self._queue.append((text, urgent))
            while len(self._queue) > MAX_QUEUED:
                self._queue.popleft()

    def pop_notice(self, *, urgent_only: bool = False) -> Optional[str]:
        """Run a due check, then hand back the oldest line that may be spoken now."""
        self.check()
        with self._lock:
            for index, (text, urgent) in enumerate(self._queue):
                if urgent or not urgent_only:
                    del self._queue[index]
                    self._last_popped = (text, urgent)
                    return text
        return None

    def requeue(self, text: str, *, urgent: Optional[bool] = None) -> None:
        """Put back a line that could not be spoken, so it is tried again.

        Without ``urgent`` the line keeps the urgency it had when it was handed out.
        """
        if urgent is None:
            urgent = self._last_popped[1] if self._last_popped[0] == text else False
        with self._lock:
            self._queue.appendleft((text, bool(urgent)))

    # -- checks --------------------------------------------------------------

    def check(self, *, force: bool = False) -> None:
        now = self._clock()
        if not force and now - self._last_check < self._interval:
            return
        self._last_check = now
        try:
            self._check_vitals(now)
        except Exception as error:
            print(f"[SENTINEL] vitals check failed: {type(error).__name__}")
        if self._watch_jobs:
            try:
                self._check_jobs(now)
            except Exception as error:
                print(f"[SENTINEL] job check failed: {type(error).__name__}")

    def _ready(self, key: str, now: float, cooldown: float) -> bool:
        return now - self._last_alert.get(key, -1e18) >= cooldown

    def _sustained(self, key: str, active: bool) -> bool:
        self._streak[key] = self._streak.get(key, 0) + 1 if active else 0
        return self._streak[key] >= SUSTAINED_CHECKS

    def _check_vitals(self, now: float) -> None:
        if self._vitals_fn is not None:
            vitals = self._vitals_fn()
        else:
            from runtime.vitals import read_vitals
            vitals = read_vitals(processes=3)

        hottest = max((gpu for gpu in vitals.get("gpus") or [] if gpu.get("temperature_c") is not None),
                      key=lambda gpu: gpu["temperature_c"], default=None)
        if self._sustained("gpu", bool(hottest and hottest["temperature_c"] >= GPU_HOT_C)) \
                and self._ready("gpu", now, GPU_HOT_COOLDOWN_SEC):
            self._last_alert["gpu"] = now
            self._say(f"Heads up — the GPU is running hot, {hottest['temperature_c']:.0f} degrees. "
                      "Might be worth checking the fans or easing off.", urgent=True)

        ram = vitals.get("ram_percent")
        if self._sustained("ram", ram is not None and ram >= RAM_FULL_PERCENT) \
                and self._ready("ram", now, RAM_COOLDOWN_SEC):
            self._last_alert["ram"] = now
            hogs = vitals.get("top_processes") or []
            culprit = f" {hogs[0]['name']} is the biggest chunk at {hogs[0]['memory_gb']:.0f} gigs." if hogs else ""
            self._say(f"Memory's almost full — {ram:.0f} percent.{culprit}")

        battery = vitals.get("battery")
        if battery:
            low = not battery["plugged_in"] and battery["percent"] <= BATTERY_LOW_PERCENT
            if low and not self._battery_warned:
                self._battery_warned = True
                self._say(f"Battery's at {battery['percent']} percent and you're not plugged in.", urgent=True)
            elif battery["plugged_in"] or battery["percent"] > BATTERY_LOW_PERCENT + 5:
                self._battery_warned = False

        for disk in vitals.get("disks") or []:
            key = f"disk:{disk['drive']}"
            if (disk["free_percent"] <= DISK_LOW_PERCENT or disk["free_gb"] <= DISK_LOW_GB) \
                    and self._ready(key, now, DISK_COOLDOWN_SEC):
                self._last_alert[key] = now
                self._say(f"You're down to {disk['free_gb']:.0f} gigabytes free on {disk['drive']}")

    def _seen(self) -> float:
        if self._jobs_seen:
            return self._jobs_seen
        if self._meta is not None:
            try:
                self._jobs_seen = float(self._meta.get_meta(JOBS_META_KEY) or 0.0)
            except (TypeError, ValueError):
                self._jobs_seen = 0.0
        return self._jobs_seen

    def _mark_seen(self, when: float) -> None:
        self._jobs_seen = when
        if self._meta is not None:
            self._meta.set_meta(JOBS_META_KEY, str(when))

    def _check_jobs(self, now: float) -> None:
        database = self.root / ".rin" / "apply" / "apply.sqlite3"
        if not database.is_file():
            return
        seen = self._seen()
        if not seen:
            # First run: start watching from now instead of reciting history.
            self._mark_seen(now)
            return
        if not self._personal_fn():
            return  # Keep the window open until the owner is the one listening.
        from autonomy.eightfold.store import ApplyStore
        # A closed window (seen, now]: each change falls in exactly one check.
        news = ApplyStore(self.root).news_since(seen, until=now)
        self._mark_seen(now)

        sent = news["sent"]
        if sent:
            first = sent[0]
            extra = len(sent) - 1
            self._say(
                f"Good news — your application for {first['title'] or 'that role'} at {first['employer']} went through"
                + (f", and {extra} more with it." if extra else "."))
        needs = news["needs_you"]
        if needs:
            first = needs[0]
            extra = len(needs) - 1
            self._say(
                f"One of your applications needs you: {first['title'] or 'a role'} at {first['employer']}"
                + (f", plus {extra} more" if extra else "")
                + ". It's a one-step fix on the Jobs page.")
        for row in news["status_changed"][:3]:
            self._say(f"{row['employer']} updated your {row['title'] or 'job'} application. It now says: {row['status']}")
