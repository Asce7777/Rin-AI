"""Warmup shutdown must prevent late model reloads without live Ollama calls."""
import ast
import io
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from brains import local_brain, orchestrator
from brains.ollama_coordinator import OllamaCoordinator
from brains.ollama_http import OllamaRequestCancelled
from runtime.ollama_warmup import make_ollama_warmup


def knobs():
    return orchestrator.BrainKnobs(
        force_openai_words=[], local_max_chars=10000,
        ollama_host="http://127.0.0.1:12435", local_model_name="synthetic-chat",
        local_vision_model="synthetic-vision", ollama_auto_start=False,
        ollama_auto_pull=False, ollama_keep_alive=None,
        openai_chat_model="unused-test-model", openai_store=False,
    )


def test_shutdown_before_warmup_does_not_acquire_lock_or_call_brain():
    stop = threading.Event()
    stop.set()
    warm = make_ollama_warmup(
        coordinator=OllamaCoordinator(), enabled=True, stop_event=stop,
        warm_lock=SimpleNamespace(acquire=lambda **_kw: pytest.fail("Stopped warmup must not acquire a lock")),
        call_local=lambda *_args: pytest.fail("Stopped warmup must not call Ollama"),
    )
    warm(reason="startup")


def test_shutdown_racing_lock_acquisition_skips_request_and_releases_lock():
    stop, released = threading.Event(), threading.Event()

    def acquire(**_kwargs):
        stop.set()
        return True

    warm = make_ollama_warmup(
        coordinator=OllamaCoordinator(), enabled=True, stop_event=stop,
        warm_lock=SimpleNamespace(acquire=acquire, release=released.set),
        call_local=lambda *_args: pytest.fail("Shutdown won the race"),
    )
    warm()
    assert released.is_set()


def test_shutdown_cancels_active_warmup_without_failure_log_or_loaded_state(capsys):
    stop, started = threading.Event(), threading.Event()
    coordinator = OllamaCoordinator()

    def generate(_text, _prompt, meta):
        assert meta["cancel_event"] is stop
        started.set()
        assert stop.wait(timeout=1)
        raise OllamaRequestCancelled("Synthetic transport cancellation")

    lock = threading.Lock()
    warm = make_ollama_warmup(coordinator=coordinator, warm_lock=lock, call_local=generate,
                              enabled=True, stop_event=stop)
    worker = threading.Thread(target=warm, daemon=True)
    worker.start()
    try:
        assert started.wait(timeout=1)
        assert coordinator.chat_active
    finally:
        stop.set()
        worker.join(timeout=2)
    assert not worker.is_alive()
    assert not coordinator.chat_active and not coordinator.model_loaded
    assert not lock.locked()
    assert "warmup failed" not in capsys.readouterr().out


def test_shutdown_during_successful_backend_return_does_not_mark_warmup_complete(capsys):
    stop = threading.Event()
    coordinator = OllamaCoordinator()

    def generate(*_args):
        stop.set()
        return "ok"

    make_ollama_warmup(coordinator=coordinator, warm_lock=threading.Lock(), call_local=generate,
                       enabled=True, stop_event=stop)()
    assert not coordinator.model_loaded and not coordinator.chat_active
    assert "warmup complete" not in capsys.readouterr().out


@pytest.mark.parametrize("cancel_phase,expected", [
    ("before", []), ("server", ["server"]), ("model", ["server", "model"]),
])
def test_caller_rechecks_shutdown_after_startup_before_sending_chat(monkeypatch, cancel_phase, expected):
    stop, calls = threading.Event(), []
    if cancel_phase == "before":
        stop.set()

    def ensure(phase):
        calls.append(phase)
        if phase == cancel_phase:
            stop.set()

    monkeypatch.setattr(orchestrator, "ensure_server_running", lambda _cfg: ensure("server"))
    monkeypatch.setattr(orchestrator, "ensure_model_pulled", lambda _cfg: ensure("model"))
    monkeypatch.setattr(orchestrator, "ollama_chat", lambda *_a, **_k: pytest.fail("Cancelled warmup must not send HTTP"))
    caller = orchestrator.build_brain_callers(knobs=knobs())[0]
    with pytest.raises(OllamaRequestCancelled):
        caller("ping", "system", {"cancel_event": stop})
    assert calls == expected


def test_warmup_cancellation_signal_reaches_actual_chat_transport(monkeypatch):
    stop, seen = threading.Event(), []
    monkeypatch.setattr(orchestrator, "ensure_server_running", lambda _cfg: None)
    monkeypatch.setattr(orchestrator, "ensure_model_pulled", lambda _cfg: None)
    monkeypatch.setattr(local_brain, "touch_server_alive", lambda _cfg: None)

    @contextmanager
    def transport(request, *, timeout, cancel_events):
        seen.append((request.full_url, cancel_events))
        with io.BytesIO(b'{"message":{"content":"ok"}}') as response:
            yield response

    monkeypatch.setattr(local_brain, "open_ollama", transport)
    caller = orchestrator.build_brain_callers(knobs=knobs())[0]
    make_ollama_warmup(coordinator=OllamaCoordinator(), warm_lock=threading.Lock(),
                       call_local=caller, enabled=True, stop_event=stop)()
    assert seen == [("http://127.0.0.1:12435/api/chat", (stop,))]


def test_ordinary_brain_calls_keep_existing_signature_without_cancel_metadata(monkeypatch):
    monkeypatch.setattr(orchestrator, "ensure_server_running", lambda _cfg: None)
    monkeypatch.setattr(orchestrator, "ensure_model_pulled", lambda _cfg: None)
    monkeypatch.setattr(orchestrator, "ollama_chat", lambda _cfg, _text, _system: "ordinary answer")
    meta = {}
    caller = orchestrator.build_brain_callers(knobs=knobs())[0]
    assert caller("hello", "system", meta) == "ordinary answer"
    assert isinstance(meta["local_s"], float)


def test_cli_actual_shutdown_block_cancels_and_joins_warmup_before_unloading(monkeypatch):
    # Execute the real finally block with inert dependencies; importing main
    # would initialize voice/audio backends that this lifecycle test never needs.
    path = Path(__file__).resolve().parents[1] / "main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_run_main")
    final = next(node.finalbody for node in main.body if isinstance(node, ast.Try) and any(
        isinstance(child, ast.Attribute) and child.attr == "unload_all"
        for statement in node.finalbody for child in ast.walk(statement)
    ))
    stop, order = threading.Event(), []

    def join(*, timeout):
        assert stop.is_set()
        assert 0 < timeout <= 3
        order.append("warmup joined")

    def unload():
        assert stop.is_set() and "warmup joined" in order
        order.append("unloaded")

    import runtime.retention
    monkeypatch.setattr(runtime.retention, "stop_daily_sweep_thread", lambda **_kwargs: None)
    namespace = {
        "ux": {}, "_stop_active_runtime": lambda _ux: None, "_close_active_stt": lambda _ux: None,
        "os": SimpleNamespace(environ={}),
        "_warmup_stop": stop, "_startup_warmup_thread": SimpleNamespace(join=join),
        "_screen_stop": threading.Event(), "_agenda_stop": threading.Event(),
        "_spontaneous_stop": threading.Event(), "_screen_thread": None, "stt": None,
        "get_background_scheduler": lambda: SimpleNamespace(flush=lambda **_kwargs: None),
        "session_log": SimpleNamespace(flush_session_log=lambda: None),
        "_ollama_coord": SimpleNamespace(unload_all=unload),
    }
    function = ast.parse("def shutdown(): pass").body[0]
    function.body = final
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    exec(compile(module, str(path), "exec"), namespace)
    namespace["shutdown"]()
    assert order == ["warmup joined", "unloaded"]
