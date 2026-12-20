"""Ollama recovery and CLI routing with scripted responses and no real model."""
import io
import json
import threading
import time
import urllib.error
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from brains import local_brain


CUDA_STARTUP_ERROR = "CUDA error: shared object initialization failed"


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch):
    monkeypatch.setattr(local_brain, "_health_cache", {})
    monkeypatch.setattr(local_brain, "_UNLOADED_MODELS", set())
    # Retry tests need not spend real time backing off. Keep other threads'
    # shared time module untouched, especially the startup concurrency test.
    monkeypatch.setattr(local_brain, "time", SimpleNamespace(
        time=time.time, perf_counter=time.perf_counter, sleep=lambda _seconds: None,
    ))


def install_responses(monkeypatch, *responses):
    remaining, requests = list(responses), []

    @contextmanager
    def open_response(request, **kwargs):
        requests.append((request.full_url, json.loads(request.data), kwargs))
        assert remaining, "Unexpected extra HTTP attempt"
        response = remaining.pop(0)
        if isinstance(response, Exception):
            raise response
        with io.BytesIO(response) as stream:
            yield stream

    monkeypatch.setattr(local_brain, "open_ollama", open_response)
    return requests


def http_error(message, code=500):
    return urllib.error.HTTPError("http://127.0.0.1:12345/api/chat", code, "error", {}, io.BytesIO(json.dumps({"error": message}).encode()))


def stream_bytes(*chunks):
    return b"".join(json.dumps(chunk).encode() + b"\n" for chunk in chunks)


@pytest.mark.parametrize("reason", ["length", "stop"])
def test_native_chat_preserves_completion_reason_and_token_counts(monkeypatch, reason):
    install_responses(monkeypatch, stream_bytes({
        "message": {"content": "An answer"}, "done": True, "done_reason": reason,
        "prompt_eval_count": 8038, "eval_count": 154,
    }))
    result = local_brain.chat_messages(local_brain.OllamaConfig(host="localhost", model="test"), [])
    assert result.finish_reason == reason
    assert result.usage == {"prompt_eval_count": 8038, "eval_count": 154}


def test_native_chat_detects_eof_without_done_record(monkeypatch):
    install_responses(monkeypatch, stream_bytes({"message": {"content": "An unfinished response"}}))
    result = local_brain.chat_messages(local_brain.OllamaConfig(host="localhost", model="test"), [])
    assert result.finish_reason == "incomplete"


def invoke(kind, cfg, monkeypatch, on_sentence=None):
    if kind == "chat":
        return local_brain.chat(cfg, "hello", "system")
    if kind == "stream":
        return local_brain.chat_stream(cfg, "hello", "system", on_sentence=on_sentence)
    if kind == "messages":
        return local_brain.chat_messages(cfg, [{"role": "user", "content": "hello"}], on_sentence=on_sentence).content
    monkeypatch.setattr(local_brain, "encode_image_b64", lambda *_args: "synthetic-image")
    return local_brain.vision_chat(cfg, "unused-synthetic-image.png", "describe")


@pytest.mark.parametrize("kind", ["chat", "stream", "messages", "vision"])
def test_cuda_runner_initialization_retries_once_without_switching_endpoint_or_model(monkeypatch, kind):
    cfg = local_brain.OllamaConfig(host="localhost:12345", model="synthetic-model", num_ctx=4096, think=False)
    success = stream_bytes({"message": {"content": "Recovered."}, "done": True})
    requests = install_responses(monkeypatch, http_error(CUDA_STARTUP_ERROR), success)
    local_brain._health_cache_set(cfg.host)
    assert invoke(kind, cfg, monkeypatch) == "Recovered."
    assert len(requests) == 2
    assert requests[0][0] == requests[1][0] == "http://127.0.0.1:12345/api/chat"
    assert requests[0][1] == requests[1][1]
    assert requests[1][1]["model"] == "synthetic-model"
    assert requests[1][1]["options"] == {"num_ctx": 4096}
    assert local_brain._health_cache_hit(cfg.host)


@pytest.mark.parametrize("kind", ["chat", "stream", "messages", "vision"])
def test_second_cuda_startup_failure_is_not_retried_again(monkeypatch, kind):
    cfg = local_brain.OllamaConfig(host="localhost:12345", model="synthetic-model")
    requests = install_responses(monkeypatch, http_error(CUDA_STARTUP_ERROR), http_error(CUDA_STARTUP_ERROR))
    with pytest.raises(RuntimeError, match="shared object initialization failed"):
        invoke(kind, cfg, monkeypatch)
    assert len(requests) == 2
    assert not local_brain._health_cache_hit(cfg.host)


@pytest.mark.parametrize("message,code", [("CUDA out of memory", 500), ("model not found", 404),
                                         ("internal server error", 500), (CUDA_STARTUP_ERROR, 503)])
def test_unrelated_errors_are_not_retried(monkeypatch, message, code):
    cfg = local_brain.OllamaConfig(host="localhost:12345", model="synthetic-model")
    requests = install_responses(monkeypatch, http_error(message, code))
    with pytest.raises(RuntimeError):
        local_brain.chat(cfg, "hello", "system")
    assert len(requests) == 1


@pytest.mark.parametrize("kind", ["stream", "messages"])
def test_runner_failure_after_a_spoken_sentence_never_replays_speech(monkeypatch, kind):
    cfg = local_brain.OllamaConfig(host="localhost:12345", model="synthetic-model")
    opening = "This complete sentence has already reached the speaker. "
    broken = stream_bytes({"message": {"content": opening}}, {"error": CUDA_STARTUP_ERROR})
    requests = install_responses(monkeypatch, broken)
    spoken = []
    with pytest.raises(RuntimeError, match="shared object initialization failed"):
        invoke(kind, cfg, monkeypatch, on_sentence=spoken.append)
    assert spoken == [opening.strip()]
    assert len(requests) == 1


@pytest.mark.parametrize("kind", ["stream", "messages"])
def test_runner_failure_before_sentence_emission_discards_partial_text_and_retries(monkeypatch, kind):
    cfg = local_brain.OllamaConfig(host="localhost:12345", model="synthetic-model")
    partial = stream_bytes({"message": {"content": "Unspoken unfinished"}}, {"error": CUDA_STARTUP_ERROR})
    success = stream_bytes({"message": {"content": "The recovered answer is complete."}, "done": True})
    requests = install_responses(monkeypatch, partial, success)
    spoken = []
    assert invoke(kind, cfg, monkeypatch, on_sentence=spoken.append) == "The recovered answer is complete."
    assert spoken == ["The recovered answer is complete."]
    assert len(requests) == 2


def test_serve_list_pull_and_stop_cli_commands_receive_configured_host(monkeypatch):
    cfg = local_brain.OllamaConfig(host="localhost:12435", model="synthetic-model", auto_pull=True)
    processes, commands = [], []
    checks = iter([False, False, True, True])
    monkeypatch.setattr(local_brain, "_healthcheck", lambda *_args, **_kwargs: next(checks, True))
    monkeypatch.setattr(local_brain.subprocess, "Popen", lambda argv, **kwargs: processes.append((argv, kwargs)))
    monkeypatch.setattr(local_brain.subprocess, "check_output", lambda argv, **kwargs: commands.append((argv, kwargs)) or "NAME ID\nother-model id")
    monkeypatch.setattr(local_brain.subprocess, "check_call", lambda argv, **kwargs: commands.append((argv, kwargs)))
    local_brain.ensure_server_running(cfg)
    local_brain.ensure_model_pulled(cfg)
    local_brain.unload_model(cfg)
    assert [argv for argv, _kwargs in processes + commands] == [
        ["ollama", "serve"], ["ollama", "list"], ["ollama", "pull", cfg.model], ["ollama", "stop", cfg.model],
    ]
    assert all(kwargs["env"]["OLLAMA_HOST"] == "http://127.0.0.1:12435" for _argv, kwargs in processes + commands)


def test_remote_unavailable_endpoint_never_spawns_a_local_server(monkeypatch):
    cfg = local_brain.OllamaConfig(host="http://remote.example:11435", model="synthetic-model")
    monkeypatch.setattr(local_brain, "_healthcheck", lambda *_a, **_k: False)
    monkeypatch.setattr(local_brain.subprocess, "Popen", lambda *_a, **_k: pytest.fail("Remote endpoint must not start local Ollama"))
    with pytest.raises(RuntimeError, match="loopback"):
        local_brain.ensure_server_running(cfg)


@pytest.mark.parametrize("model,installed,should_pull", [
    ("synthetic:8b", "synthetic:8b-other", True),
    ("synthetic:8b", "synthetic:8b", False),
    ("synthetic", "synthetic:latest", False),
])
def test_model_list_matching_uses_exact_tag_or_implicit_latest(monkeypatch, model, installed, should_pull):
    cfg = local_brain.OllamaConfig(host="localhost:12435", model=model, auto_pull=True)
    pulls = []
    monkeypatch.setattr(local_brain.subprocess, "check_output", lambda *_a, **_k: f"NAME ID SIZE\n{installed} id 1GB")
    monkeypatch.setattr(local_brain.subprocess, "check_call", lambda argv, **kwargs: pulls.append(argv))
    local_brain.ensure_model_pulled(cfg)
    assert pulls == ([["ollama", "pull", model]] if should_pull else [])


def test_unload_cache_is_per_endpoint_and_successful_chat_reenables_that_pair(monkeypatch):
    first = local_brain.OllamaConfig(host="localhost:11434", model="same-model")
    second = local_brain.OllamaConfig(host="localhost:11435", model="same-model")
    different = local_brain.OllamaConfig(host="localhost:11434", model="different-model")
    calls = []
    monkeypatch.setattr(local_brain.subprocess, "check_call", lambda argv, **kwargs: calls.append((kwargs["env"]["OLLAMA_HOST"], argv[-1])))
    for cfg in (first, first, second, different):
        local_brain.unload_model(cfg)
    assert calls == [(first.host, first.model), (second.host, second.model), (different.host, different.model)]
    local_brain.touch_server_alive(first)
    for cfg in (second, different, first):
        local_brain.unload_model(cfg)
    assert calls[-1] == (first.host, first.model) and len(calls) == 4


def test_failed_unload_is_not_cached(monkeypatch):
    cfg = local_brain.OllamaConfig(host="localhost:11435", model="synthetic-model")
    calls = []

    def stop(*_args, **_kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise OSError("simulated CLI failure")

    monkeypatch.setattr(local_brain.subprocess, "check_call", stop)
    local_brain.unload_model(cfg)
    local_brain.unload_model(cfg)
    local_brain.unload_model(cfg)
    assert len(calls) == 2


def test_cancelled_load_invalidates_the_previous_unload_cache(monkeypatch):
    from brains.ollama_http import OllamaRequestCancelled
    cfg = local_brain.OllamaConfig(host="localhost:11435", model="synthetic-model")
    stops = []
    monkeypatch.setattr(local_brain.subprocess, "check_call", lambda *a, **k: stops.append(k))
    monkeypatch.setattr(local_brain, "encode_image_b64", lambda *a: "synthetic-image")
    local_brain.unload_model(cfg)
    install_responses(monkeypatch, OllamaRequestCancelled("cancelled after loading"))
    with pytest.raises(OllamaRequestCancelled):
        local_brain.vision_chat(cfg, "unused.png", "test")
    local_brain.unload_model(cfg)
    assert len(stops) == 2
    assert all(stop["timeout"] == 10.0 for stop in stops)


def test_concurrent_startup_launches_only_one_server_for_the_endpoint(monkeypatch):
    cfg = local_brain.OllamaConfig(host="localhost:12435", model="synthetic-model")
    launching, release_launch, ready = threading.Event(), threading.Event(), threading.Event()
    calls, errors = [], []

    def launch(*_args, **_kwargs):
        calls.append(True)
        launching.set()
        assert release_launch.wait(timeout=2)
        ready.set()

    monkeypatch.setattr(local_brain, "_healthcheck", lambda *_a, **_k: ready.is_set())
    monkeypatch.setattr(local_brain.subprocess, "Popen", launch)

    def ensure():
        try:
            local_brain.ensure_server_running(cfg)
        except Exception as error:
            errors.append(error)

    first, second = threading.Thread(target=ensure, daemon=True), threading.Thread(target=ensure, daemon=True)
    first.start()
    try:
        assert launching.wait(timeout=2)
        second.start()
        second.join(timeout=0.1)
        assert second.is_alive(), "The other caller should wait for startup to finish"
        assert calls == [True], "Concurrent startup must not spawn another server"
    finally:
        release_launch.set()
        first.join(timeout=2)
        if second.ident is not None:
            second.join(timeout=2)
    assert not first.is_alive() and not second.is_alive()
    assert errors == [] and calls == [True]
