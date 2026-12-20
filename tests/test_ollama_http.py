"""Ollama HTTP behavior against a local fake server, never a model service."""
import io
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from brains import ollama_http


@pytest.fixture
def serve():
    servers = []

    def start(respond, protocol="HTTP/1.0"):
        class Handler(BaseHTTPRequestHandler):
            protocol_version = protocol

            def handle(self):
                try:
                    super().handle()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass  # Expected when the cancellation test closes its socket.

            def do_GET(self):
                respond(self)

            do_POST = do_GET

            def log_message(self, *_args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
        thread.start()
        servers.append((server, thread))
        return SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}")

    yield start
    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def respond(handler, body=b"ok", status=200):
    handler.send_response(status)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
    handler.wfile.flush()


@pytest.mark.parametrize("raw,expected", [
    ("localhost", "http://127.0.0.1:11434"),
    (" http://LOCALHOST/ ", "http://127.0.0.1:11434"),
    ("localhost:12345", "http://127.0.0.1:12345"),
    ("http://localhost:11435/proxy/", "http://127.0.0.1:11435/proxy"),
    ("https://localhost:11435", "https://127.0.0.1:11435"),
    ("127.0.0.1", "http://127.0.0.1:11434"),
    ("http://[::1]", "http://[::1]:11434"),
    ("http://[::1]:12345/", "http://[::1]:12345"),
    ("https://model.example:443/ollama/", "https://model.example:443/ollama"),
    ("model.internal:11435", "http://model.internal:11435"),
    ("http://localhost.example:8080", "http://localhost.example:8080"),
    ("http://my-localhost:8080", "http://my-localhost:8080"),
    ("http://localhost.:8080", "http://localhost.:8080"),
    ("http://10.0.0.12:11435", "http://10.0.0.12:11435"),
])
def test_host_normalization_preserves_remote_endpoint_and_explicit_port(raw, expected):
    assert ollama_http.normalize_ollama_host(raw) == expected


@pytest.mark.parametrize("host", [
    "", "   ", "ftp://localhost", "http://", "http://localhost:abc", "http://localhost:65536",
    "http://user:password@localhost:11434", "http://@localhost:11434",
    "http://localhost:11434?token=secret", "http://localhost:11434#fragment",
])
def test_invalid_or_credential_bearing_hosts_are_rejected(host):
    with pytest.raises(ValueError):
        ollama_http.normalize_ollama_host(host)


@pytest.mark.parametrize("host,expected", [
    ("http://localhost:11434", True), ("http://127.0.0.1:12345", True),
    ("http://127.0.0.2", True), ("http://[::1]:11434", True),
    ("http://localhost.example:11434", False), ("http://192.168.1.5:11434", False),
    ("https://model.example", False),
])
def test_loopback_detection_is_not_a_substring_match(host, expected):
    assert ollama_http.is_loopback_host(host) is expected


def test_loopback_requests_bypass_configured_proxy(serve, monkeypatch):
    proxy_hits, target_hits = [], []

    def proxy(handler):
        proxy_hits.append(handler.path)
        respond(handler, b"proxy should not receive this request", 502)

    def target(handler):
        target_hits.append((handler.path, handler.headers.get("X-Test")))
        respond(handler, b"local response")

    proxy_server, target_server = serve(proxy), serve(target)
    monkeypatch.setenv("HTTP_PROXY", proxy_server.url)
    monkeypatch.setenv("http_proxy", proxy_server.url)
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda _host: False)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy_server.url}))
    monkeypatch.setattr(urllib.request, "_opener", opener)
    request = urllib.request.Request(target_server.url + "/api/tags?test=1", headers={"X-Test": "preserved"})
    with ollama_http.open_ollama(request, timeout=2) as response:
        assert response.read() == b"local response"
    assert target_hits == [("/api/tags?test=1", "preserved")]
    assert proxy_hits == []


def test_remote_request_without_cancellation_uses_normal_urlopen(monkeypatch):
    requests = []

    def urlopen(request, *, timeout):
        requests.append((request.full_url, timeout))
        return io.BytesIO(b"remote placeholder")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    request = urllib.request.Request("https://remote.example:12345/api/tags")
    with ollama_http.open_ollama(request, timeout=7) as response:
        assert response.read() == b"remote placeholder"
    assert requests == [(request.full_url, 7)]


def test_app_shutdown_unwinds_active_local_request_instead_of_triggering_provider_fallback(serve, monkeypatch):
    from runtime.lifecycle import RuntimeLifecycle, RuntimeStopping
    monkeypatch.delenv("RIN_CONTROL_PARENT_PID", raising=False)
    monkeypatch.delenv("RIN_CONTROL_STOP_FILE", raising=False)
    started, release = threading.Event(), threading.Event()
    outcome = []
    def delayed(handler):
        started.set()
        release.wait(3)
    server = serve(delayed)
    def call():
        try:
            with ollama_http.open_ollama(urllib.request.Request(server.url), timeout=3) as response:
                response.read()
        except RuntimeStopping:
            outcome.append("shutdown")
        except Exception:
            outcome.append("would attempt provider fallback")
    with RuntimeLifecycle(lambda: None) as active:
        worker = threading.Thread(target=call)
        worker.start()
        try:
            assert started.wait(1)
            active.request_stop()
            worker.join(2)
            assert not worker.is_alive()
            assert outcome == ["shutdown"]
        finally:
            release.set()
            worker.join(3)


@pytest.mark.parametrize("protocol", ["HTTP/1.0", "HTTP/1.1"])
@pytest.mark.parametrize("phase", ["headers", "body"])
def test_cancellation_interrupts_socket_wait_before_headers_and_during_body(serve, protocol, phase):
    reached_wait = threading.Event()
    release_server = threading.Event()
    cancel = threading.Event()
    response_entered = threading.Event()
    outcome = []

    def delayed(handler):
        if phase == "body":
            handler.send_response(200)
            handler.send_header("Content-Length", "100")
            handler.end_headers()
            handler.wfile.write(b"prefix")
            handler.wfile.flush()
        reached_wait.set()
        release_server.wait(timeout=4)
        if phase == "headers":
            respond(handler, b"late response")
        else:
            handler.wfile.write(b"x" * 94)
            handler.wfile.flush()

    endpoint = serve(delayed, protocol)

    def request():
        try:
            with ollama_http.open_ollama(urllib.request.Request(endpoint.url), timeout=5, cancel_events=(None, cancel)) as response:
                response_entered.set()
                outcome.append(response.read())
        except Exception as error:
            outcome.append(error)

    client = threading.Thread(target=request, daemon=True)
    client.start()
    cancelled_promptly = False
    try:
        assert reached_wait.wait(timeout=2)
        if phase == "body":
            assert response_entered.wait(timeout=2)
        cancel.set()
        client.join(timeout=1.5)
        cancelled_promptly = not client.is_alive()
    finally:
        release_server.set()
        client.join(timeout=2)
    assert cancelled_promptly, "Cancellation must close the request, not wait for server output or the HTTP timeout"
    assert any(isinstance(value, ollama_http.OllamaRequestCancelled) for value in outcome), outcome


def test_already_cancelled_request_never_opens_a_connection(monkeypatch):
    cancel = threading.Event()
    cancel.set()
    monkeypatch.setattr(ollama_http.http.client, "HTTPConnection", lambda *_a, **_k: pytest.fail("Must not connect"))
    with pytest.raises(ollama_http.OllamaRequestCancelled):
        with ollama_http.open_ollama(urllib.request.Request("http://127.0.0.1:11434/api/chat"), timeout=1, cancel_events=(cancel,)):
            pytest.fail("Must not yield a response")


def test_http_error_keeps_status_and_original_response_body(serve):
    endpoint = serve(lambda handler: respond(handler, b'{"error":"CUDA failure"}', 500))
    with pytest.raises(urllib.error.HTTPError) as raised:
        with ollama_http.open_ollama(urllib.request.Request(endpoint.url), timeout=2):
            pytest.fail("An HTTP error must not be reported as success")
    assert raised.value.code == 500
    assert raised.value.read() == b'{"error":"CUDA failure"}'


@pytest.mark.parametrize("protocol", ["HTTP/1.0", "HTTP/1.1"])
@pytest.mark.parametrize("phase", ["headers", "body"])
def test_uncancelled_slow_response_survives_multiple_poll_timeouts(serve, protocol, phase):
    body = b"a valid slow response"

    def delayed(handler):
        if phase == "body":
            handler.send_response(200)
            handler.send_header("Content-Length", str(len(body)))
            handler.end_headers()
            handler.wfile.write(body[:2])
            handler.wfile.flush()
        threading.Event().wait(0.25)
        if phase == "body":
            handler.wfile.write(body[2:])
            handler.wfile.flush()
        else:
            respond(handler, body)

    endpoint = serve(delayed, protocol)
    with ollama_http.open_ollama(urllib.request.Request(endpoint.url), timeout=2, cancel_events=(threading.Event(),)) as response:
        assert response.read() == body
    assert response.isclosed()


@pytest.mark.parametrize("phase", ["headers", "body"])
def test_uncancelled_socket_still_obeys_configured_read_timeout(serve, phase):
    release_server = threading.Event()

    def stalled(handler):
        if phase == "body":
            handler.send_response(200)
            handler.send_header("Content-Length", "20")
            handler.end_headers()
            handler.wfile.write(b"prefix")
            handler.wfile.flush()
        release_server.wait(timeout=3)

    endpoint = serve(stalled)
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            with ollama_http.open_ollama(urllib.request.Request(endpoint.url), timeout=0.3, cancel_events=(threading.Event(),)) as response:
                response.read()
        elapsed = time.monotonic() - started
        assert 0.25 <= elapsed < 1.5, "Polling must neither shorten the read timeout nor retry it indefinitely"
    finally:
        release_server.set()


@pytest.mark.parametrize("with_cancellation", [False, True])
@pytest.mark.parametrize("protocol", ["HTTP/1.0", "HTTP/1.1"])
def test_response_resources_close_when_caller_stops_reading_early(serve, protocol, with_cancellation):
    endpoint = serve(lambda handler: respond(handler, b"x" * 100), protocol)
    events = (threading.Event(),) if with_cancellation else ()
    with ollama_http.open_ollama(urllib.request.Request(endpoint.url), timeout=2, cancel_events=events) as response:
        assert response.read(1) == b"x"
    assert response.isclosed()
