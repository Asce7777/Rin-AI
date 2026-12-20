"""Ollama endpoint normalization and cancellable local HTTP requests."""
from __future__ import annotations

from contextlib import contextmanager
import http.client
import io
import ipaddress
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request


class OllamaRequestCancelled(RuntimeError):
    pass


class _CancellableReader(io.RawIOBase):
    """Poll a socket without poisoning SocketIO's buffer on a read timeout.

    Windows can leave a timed recv blocked after shutdown from another thread.
    A short socket timeout lets the reading thread observe cancellation itself.
    """
    def __init__(self, sock, cancelled, timeout):
        super().__init__()
        self._socket = sock
        self._cancelled = cancelled
        self._timeout = timeout
        # Retain the socket's makefile reference: HTTP/1.0 detaches/closes the
        # HTTPConnection while its response body is still being read.
        self._keepalive = sock.makefile("rb", buffering=0)
        sock.settimeout(min(0.1, timeout))

    def readable(self):
        return True

    def readinto(self, buffer):
        deadline = time.monotonic() + self._timeout
        while True:
            if self._cancelled():
                raise OllamaRequestCancelled("Ollama request cancelled.")
            try:
                return self._socket.recv_into(buffer)
            except socket.timeout:
                if time.monotonic() >= deadline:
                    raise

    def close(self):
        try:
            self._keepalive.close()
        finally:
            super().close()


class _ResponseSocket:
    def __init__(self, sock, cancelled, timeout):
        self.sock, self.cancelled, self.timeout = sock, cancelled, timeout

    def makefile(self, mode):
        return io.BufferedReader(_CancellableReader(self.sock, self.cancelled, self.timeout))


def normalize_ollama_host(host: str) -> str:
    raw = str(host or "").strip()
    if not raw:
        raise ValueError("Ollama host must not be empty.")
    if "://" not in raw:
        raw = "http://" + raw
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Ollama host must be an HTTP or HTTPS endpoint.")
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("Ollama host must not contain credentials, a query, or a fragment.")
    hostname = parsed.hostname
    if hostname.lower() == "localhost":
        hostname = "127.0.0.1"
    port = parsed.port  # Validate malformed ports.
    if port is None and hostname in {"127.0.0.1", "::1"}:
        port = 11434
    authority = f"[{hostname}]" if ":" in hostname else hostname
    if port is not None:
        authority += f":{port}"
    return urllib.parse.urlunsplit((parsed.scheme, authority, parsed.path.rstrip("/"), "", ""))


def is_loopback_host(host: str) -> bool:
    hostname = urllib.parse.urlsplit(host).hostname or ""
    if hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        return False


@contextmanager
def open_ollama(request: urllib.request.Request, *, timeout: float, cancel_events=()):
    """Bypass proxies for loopback and close the socket when vision is cancelled.

    Closing a background worker's result box alone leaves its GPU request alive.
    This closes the actual HTTP connection, including while waiting for headers.
    """
    from runtime.lifecycle import RuntimeStopping, stop_event
    shutdown = stop_event()
    # Preserve remote urllib proxy routing unless a caller explicitly requested
    # socket cancellation. The local app's loopback requests can be cancelled
    # directly without changing endpoint/proxy behavior.
    runtime_cancel = shutdown if is_loopback_host(request.full_url) else None
    events = tuple(event for event in (*cancel_events, runtime_cancel) if event is not None)
    cancelled = lambda: any(event.is_set() for event in events)
    def cancelled_error():
        if shutdown is not None and shutdown.is_set():
            return RuntimeStopping("Rin shutdown requested")
        return OllamaRequestCancelled("Ollama request cancelled.")
    if cancelled() or (shutdown is not None and shutdown.is_set()):
        raise cancelled_error()
    if not is_loopback_host(request.full_url) and not events:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            yield response
            if shutdown is not None and shutdown.is_set():
                raise cancelled_error()
        return

    url = urllib.parse.urlsplit(request.full_url)
    connection_cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = connection_cls(url.hostname, url.port, timeout=timeout)
    if events:
        def cancellable_response(sock, *args, **kwargs):
            return http.client.HTTPResponse(_ResponseSocket(sock, cancelled, timeout), *args, **kwargs)
        connection.response_class = cancellable_response
    done = threading.Event()
    connected_socket = None
    response = None

    def watch_cancel():
        while not done.wait(0.05):
            if cancelled():
                # HTTP/1.0 responses detach the socket from the connection.
                # Keep our reference so cancellation also interrupts body reads.
                sock = connected_socket
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                connection.close()
                return

    watcher = threading.Thread(target=watch_cancel, daemon=True, name="ollama-cancel") if events else None
    try:
        connection.connect()
        connected_socket = connection.sock
        if cancelled():
            raise cancelled_error()
        if watcher is not None:
            watcher.start()
        target = urllib.parse.urlunsplit(("", "", url.path or "/", url.query, ""))
        connection.request(request.get_method(), target, body=request.data, headers=dict(request.header_items()))
        response = connection.getresponse()
        if response.status >= 400:
            body = response.read()
            raise urllib.error.HTTPError(request.full_url, response.status, response.reason, response.headers, io.BytesIO(body))
        yield response
        if cancelled():
            raise cancelled_error()
    except (OSError, http.client.HTTPException, OllamaRequestCancelled) as error:
        if cancelled():
            raise cancelled_error() from error
        raise
    finally:
        done.set()
        if response is not None:
            response.close()
        connection.close()

