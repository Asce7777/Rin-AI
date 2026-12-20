"""Deferred post-turn work: memory extraction and the rolling session summary.

Both used to start LLM calls right after every reply, on the same GPU the
user's next turn needs. Turns are now queued per user and processed in one
batch when Rin is idle — no turn in progress and BACKGROUND_IDLE_SEC since the
last one ended — or at the next gap between turns once BACKGROUND_BATCH_TURNS
turns have piled up or the oldest has waited BACKGROUND_MAX_DELAY_SEC.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set


@dataclass
class MemoryTurn:
    user_text: str
    assistant_text: str
    draft_source: str
    actions_executed: List[Dict[str, Any]] = field(default_factory=list)


MemoryRunner = Callable[[List[MemoryTurn]], None]


@dataclass
class _UserWork:
    memory_turns: List[MemoryTurn] = field(default_factory=list)
    memory_runner: Optional[MemoryRunner] = None
    summary_job: Optional[Callable[[], None]] = None
    turn_ids: Set[str] = field(default_factory=set)
    first_queued_at: float = 0.0
    last_queued_at: float = 0.0


class BackgroundScheduler:
    """Per-user queue of post-turn work, drained by one daemon thread.

    ``coordinator`` (an ``OllamaCoordinator``) tells it when a user turn is in
    progress; without one, only the queue's own timestamps are used.
    """

    def __init__(
        self,
        *,
        idle_sec: float,
        batch_turns: int,
        max_delay_sec: float,
        coordinator: Any = None,
        start_thread: bool = True,
    ) -> None:
        self._idle_sec = float(idle_sec)
        self._batch_turns = max(1, int(batch_turns))
        self._max_delay_sec = float(max_delay_sec)
        self._coordinator = coordinator
        self._start_thread = start_thread
        self._pending: Dict[str, _UserWork] = {}
        self._running = 0
        self._cond = threading.Condition()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def set_coordinator(self, coordinator: Any) -> None:
        self._coordinator = coordinator

    def submit(
        self,
        user_id: str,
        *,
        turn_id: str,
        memory_turn: Optional[MemoryTurn] = None,
        memory_runner: Optional[MemoryRunner] = None,
        summary_job: Optional[Callable[[], None]] = None,
    ) -> None:
        """Queue one turn's work. A newer summary job replaces the older one,
        since each summary pass reads the whole recent history anyway."""
        if memory_turn is None and summary_job is None:
            return
        now = time.time()
        with self._cond:
            work = self._pending.get(user_id)
            if work is None:
                work = self._pending[user_id] = _UserWork(first_queued_at=now)
            if memory_turn is not None:
                work.memory_turns.append(memory_turn)
                work.memory_runner = memory_runner
            if summary_job is not None:
                work.summary_job = summary_job
            work.turn_ids.add(turn_id)
            work.last_queued_at = now
            self._cond.notify_all()
        self._ensure_thread()
        self._wake.set()

    def pending_turns(self, user_id: str) -> int:
        with self._cond:
            work = self._pending.get(user_id)
            return len(work.turn_ids) if work else 0

    def run_ready(self, now: Optional[float] = None, *, force: bool = False,
                  deadline: Optional[float] = None) -> int:
        """Process every user whose work is due (all of them with ``force``).

        Returns how many users were processed.
        """
        done = 0
        while deadline is None or time.monotonic() < deadline:
            with self._cond:
                # Shutdown flushes and the daemon can both reach this method.
                # Keep one batch in flight, including successive work for the
                # same user, so summaries and memory writes stay ordered.
                if self._running:
                    break
                t = time.time() if now is None else now
                uid = next((u for u, w in self._pending.items() if force or self._is_due(w, t)), None)
                if uid is None:
                    break
                work = self._pending.pop(uid)
                self._running += 1
            try:
                self._run(uid, work)
            finally:
                with self._cond:
                    self._running -= 1
                    self._cond.notify_all()
            done += 1
        return done

    def flush(self, timeout: float = 15.0) -> None:
        """Drain queued work, waiting at most ``timeout`` for slow model calls.

        An in-flight call cannot be cancelled; it may finish in the daemon
        after the timeout. No additional batch is started by this flush then.
        """
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            if not self._pending and not self._running:
                return
        threading.Thread(
            target=self._flush_until, args=(deadline,),
            daemon=True, name="background-post-turn-flush",
        ).start()
        with self._cond:
            while self._pending or self._running:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)

    def _flush_until(self, deadline: float) -> None:
        while time.monotonic() < deadline:
            self.run_ready(force=True, deadline=deadline)
            with self._cond:
                if not self._pending and not self._running:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                # Another worker owns the in-flight batch. It notifies us
                # when the next queued batch can safely start.
                if self._running:
                    self._cond.wait(timeout=remaining)

    def _is_due(self, work: _UserWork, now: float) -> bool:
        coord = self._coordinator
        if coord is not None and (coord.user_interacting or coord.chat_active):
            return False
        last_turn = work.last_queued_at
        if coord is not None and coord.last_turn_end:
            last_turn = max(last_turn, coord.last_turn_end)
        if now - last_turn >= self._idle_sec:
            return True
        return len(work.turn_ids) >= self._batch_turns or now - work.first_queued_at >= self._max_delay_sec

    def _run(self, user_id: str, work: _UserWork) -> None:
        t0 = time.perf_counter()
        if work.memory_turns and work.memory_runner is not None:
            try:
                work.memory_runner(list(work.memory_turns))
            except Exception as e:
                print(f"[BACKGROUND] memory pass failed for {user_id}: {e}")
        if work.summary_job is not None:
            try:
                work.summary_job()
            except Exception as e:
                print(f"[BACKGROUND] summary pass failed for {user_id}: {e}")
        print(f"[BACKGROUND] {user_id}: {len(work.turn_ids)} turn(s) processed in {time.perf_counter() - t0:.1f}s")

    def _ensure_thread(self) -> None:
        if not self._start_thread or (self._thread is not None and self._thread.is_alive()):
            return
        with self._cond:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._loop, daemon=True, name="background-post-turn")
            self._thread.start()

    def _loop(self) -> None:
        while True:
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            try:
                self.run_ready()
            except Exception as e:
                print(f"[BACKGROUND] scheduler error: {e}")


_scheduler: Optional[BackgroundScheduler] = None
_scheduler_lock = threading.Lock()


def get_background_scheduler() -> BackgroundScheduler:
    global _scheduler
    with _scheduler_lock:
        if _scheduler is None:
            from config import BACKGROUND_BATCH_TURNS, BACKGROUND_IDLE_SEC, BACKGROUND_MAX_DELAY_SEC
            _scheduler = BackgroundScheduler(
                idle_sec=BACKGROUND_IDLE_SEC,
                batch_turns=BACKGROUND_BATCH_TURNS,
                max_delay_sec=BACKGROUND_MAX_DELAY_SEC,
            )
        return _scheduler


__all__ = ["BackgroundScheduler", "MemoryTurn", "get_background_scheduler"]
