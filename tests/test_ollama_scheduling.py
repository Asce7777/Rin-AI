import threading

import pytest

from brains import bootstrap, local_brain
from brains.ollama_coordinator import OllamaCoordinator
from runtime.ollama_warmup import make_ollama_warmup
from runtime import screen_awareness


def test_failed_warmup_can_retry_and_does_not_mark_model_loaded():
    coord = OllamaCoordinator()
    calls = []

    def generate(*args):
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError("runner failed")
        return "ok"

    warm = make_ollama_warmup(coordinator=coord, warm_lock=threading.Lock(), call_local=generate, enabled=True)
    warm()
    assert not coord.model_loaded
    assert not coord.chat_active
    warm()
    assert len(calls) == 2
    assert coord.model_loaded
    warm()
    assert len(calls) == 2


def test_waking_during_startup_does_not_queue_another_warmup():
    lock = threading.Lock()
    lock.acquire()
    calls = []
    warm = make_ollama_warmup(
        coordinator=OllamaCoordinator(), warm_lock=lock,
        call_local=lambda *args: calls.append(args), enabled=True,
    )
    finished = threading.Event()
    thread = threading.Thread(target=lambda: (warm(reason="wake"), finished.set()), daemon=True)
    thread.start()
    try:
        assert finished.wait(1), "Warmup blocked on another warmup"
        assert calls == []
    finally:
        lock.release()
        thread.join(1)


def test_overlapping_sessions_keep_screen_analysis_deferred():
    coord = OllamaCoordinator()
    with coord.chat_session():
        with coord.chat_session():
            assert coord.chat_active
        assert coord.chat_active
        assert coord.should_screen_defer()
        assert not coord.wait_for_chat_done(timeout=0)
    assert coord.wait_for_chat_done(timeout=0)


def test_session_failure_does_not_leave_warmup_marked_loaded():
    coord = OllamaCoordinator()
    with pytest.raises(RuntimeError):
        with coord.chat_session():
            raise RuntimeError("runner crashed")
    assert not coord.model_loaded
    assert not coord.chat_active


def test_shared_vision_model_keeps_chat_context_and_residency(monkeypatch):
    monkeypatch.setattr(bootstrap, "LOCAL_MODEL_NAME", "shared")
    monkeypatch.setattr(bootstrap, "OLLAMA_NUM_CTX", 8192)
    monkeypatch.setattr(bootstrap, "OLLAMA_KEEP_ALIVE", "-1")
    monkeypatch.setattr(bootstrap, "OLLAMA_VISION_NUM_CTX", 4096)
    monkeypatch.setattr(bootstrap, "OLLAMA_VISION_KEEP_ALIVE", "5m")
    shared = bootstrap.vision_ollama_config(model="shared")
    separate = bootstrap.vision_ollama_config(model="vision")
    assert (shared.num_ctx, shared.keep_alive) == (8192, "-1")
    assert (separate.num_ctx, separate.keep_alive) == (4096, "5m")


def test_screen_cancellation_reaches_the_actual_vision_request(monkeypatch):
    cancel, stop, started, finished = (threading.Event() for _ in range(4))
    monkeypatch.setattr(local_brain, "ensure_server_running", lambda cfg: None)

    def vision(*args, cancel_event, stop_event, **kwargs):
        assert cancel_event is cancel
        assert stop_event is stop
        started.set()
        assert cancel_event.wait(1)
        finished.set()
        return "obsolete result"

    monkeypatch.setattr(local_brain, "vision_chat", vision)
    result = []
    worker = threading.Thread(target=lambda: result.append(screen_awareness._analyze_local(
        "unused.png", prompt="p", model="m", host="http://127.0.0.1:11434",
        cancel_event=cancel, stop_event=stop,
    )))
    worker.start()
    assert started.wait(1)
    cancel.set()
    worker.join(2)
    assert finished.is_set()
    assert not worker.is_alive()
    assert result == [""]


def test_user_turn_hooks_observe_interaction_before_they_cancel_background_work():
    coord = OllamaCoordinator()
    observed = []
    coord.register_user_turn_start_hook(lambda: observed.append((coord.user_interacting, coord.should_screen_defer())))
    coord.user_turn_start()
    assert observed == [(True, True)]


@pytest.mark.parametrize("turn_start_phase", ["capture", "hash"])
def test_user_speaking_during_screenshot_preparation_prevents_vision_submission(monkeypatch, turn_start_phase):
    coord = OllamaCoordinator()
    captures, analyses = [], []

    class TwoIterationStop:
        """One work cycle, then stop without using a real timer or thread."""
        waits = 0

        def is_set(self):
            return self.waits >= 2

        def wait(self, _timeout):
            self.waits += 1
            return self.is_set()

    def capture(_directory):
        captures.append(True)
        if turn_start_phase == "capture":
            coord.user_turn_start()
        return "synthetic-unused.png"

    def image_hash(_path):
        if turn_start_phase == "hash":
            coord.user_turn_start()
        return None

    monkeypatch.setattr(screen_awareness, "_get_foreground_window_title", lambda: "Synthetic editor")
    monkeypatch.setattr(screen_awareness, "_capture_screenshot", capture)
    monkeypatch.setattr(screen_awareness, "_compute_phash", image_hash)
    monkeypatch.setattr(screen_awareness, "_analyze_screenshot", lambda *a, **k: analyses.append(True))
    screen_awareness.screen_awareness_loop(
        context=screen_awareness.ScreenContext(), ollama_coordinator=coord,
        stop_event=TwoIterationStop(), vision_backend="local",
    )
    assert captures == [True]
    assert analyses == []
    assert coord.user_interacting


def test_cancelled_screen_request_does_not_start_or_probe_ollama(monkeypatch):
    cancel = threading.Event()
    cancel.set()
    monkeypatch.setattr(local_brain, "ensure_server_running", lambda cfg: pytest.fail("Cancelled request must not probe or launch Ollama"))
    assert screen_awareness._analyze_local(
        "unused.png", prompt="p", model="m", host="http://127.0.0.1:11434", cancel_event=cancel,
    ) == ""
