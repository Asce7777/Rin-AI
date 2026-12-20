import threading
import time

from runtime.background import BackgroundScheduler


def _scheduler():
    return BackgroundScheduler(idle_sec=5, batch_turns=3, max_delay_sec=60, start_thread=False)


def test_flush_does_not_run_second_batch_while_first_is_in_flight():
    scheduler = _scheduler()
    started, release = threading.Event(), threading.Event()
    ran = []

    def first():
        started.set()
        assert release.wait(timeout=3)
        ran.append("first")

    scheduler.submit("alice", turn_id="1", summary_job=first)
    worker = threading.Thread(target=scheduler.run_ready, kwargs={"force": True}, daemon=True)
    worker.start()
    assert started.wait(timeout=3)
    scheduler.submit("alice", turn_id="2", summary_job=lambda: ran.append("second"))
    try:
        assert scheduler.run_ready(force=True) == 0
        scheduler.flush(timeout=0.05)
        assert ran == []
    finally:
        release.set()
        worker.join(timeout=3)
    scheduler.flush(timeout=3)
    assert ran == ["first", "second"]


def test_flush_timeout_bounds_a_slow_queued_job():
    scheduler = _scheduler()
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def slow_job():
        started.set()
        release.wait(timeout=3)
        finished.set()

    scheduler.submit("alice", turn_id="1", summary_job=slow_job)
    before = time.monotonic()
    try:
        scheduler.flush(timeout=0.1)
        elapsed = time.monotonic() - before
        assert started.is_set()
        assert not finished.is_set()
        assert elapsed < 1.0
    finally:
        release.set()
        assert finished.wait(timeout=3)
