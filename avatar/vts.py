"""Small synchronous VTube Studio RPC client; owned by the avatar worker."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from urllib.parse import urlsplit
import uuid

PLUGIN_NAME = "Rin Avatar Bridge"
PLUGIN_DEVELOPER = "Rin Project"


class VTSAPIError(RuntimeError):
    def __init__(self, data):
        self.error_id = data.get("errorID")
        super().__init__(f"VTube Studio error {self.error_id}: {data.get('message', 'Unknown error')}")


class TokenStore:
    """DPAPI-protected on Windows; never log authentication tokens."""
    def __init__(self, path):
        self.path = Path(path)

    def load(self):
        try:
            data = self.path.read_bytes()
            if os.name == "nt":
                import win32crypt
                data = win32crypt.CryptUnprotectData(data, None, None, None, 0)[1]
            value = json.loads(data.decode("utf-8"))
            return value.get("token") if value.get("plugin") == PLUGIN_NAME else None
        except Exception:
            # Windows DPAPI raises pywintypes.error (not an OSError) if the
            # token belongs to another Windows identity or profile.
            return None

    def save(self, token):
        data = json.dumps({"plugin": PLUGIN_NAME, "token": token}).encode("utf-8")
        if os.name == "nt":
            import win32crypt
            data = win32crypt.CryptProtectData(data, PLUGIN_NAME, None, None, None, 0)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_bytes(data)
        if os.name != "nt":
            temporary.chmod(0o600)
        temporary.replace(self.path)


class VTSClient:
    def __init__(self, url="ws://127.0.0.1:8001", *, timeout=2.0, socket_factory=None):
        parsed = urlsplit(url)
        if parsed.scheme != "ws" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username:
            raise ValueError("VTube Studio must use a local ws:// endpoint")
        self.url, self.timeout = url, timeout
        self._factory = socket_factory
        self._socket = None

    def connect(self):
        if self._factory is None:
            import websocket
            self._factory = websocket.create_connection
        self._socket = self._factory(self.url, timeout=self.timeout, http_no_proxy=["127.0.0.1", "localhost", "::1"])
        return self.request("APIStateRequest")

    def close(self):
        sock, self._socket = self._socket, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def request(self, message_type, data=None, *, timeout=None):
        if self._socket is None:
            raise ConnectionError("VTube Studio is disconnected")
        request_id = uuid.uuid4().hex
        payload = {"apiName": "VTubeStudioPublicAPI", "apiVersion": "1.0", "requestID": request_id,
                   "messageType": message_type}
        if data is not None:
            payload["data"] = data
        self._socket.settimeout(timeout or self.timeout)
        self._socket.send(json.dumps(payload))
        deadline = time.monotonic() + (timeout or self.timeout)
        while time.monotonic() < deadline:
            self._socket.settimeout(max(0.05, deadline - time.monotonic()))
            reply = json.loads(self._socket.recv())
            if reply.get("requestID") != request_id:
                continue
            if reply.get("messageType") == "APIError":
                raise VTSAPIError(reply.get("data") or {})
            return reply.get("data") or {}
        raise TimeoutError(f"VTube Studio timed out: {message_type}")

    def authenticate(self, store, *, allow_prompt=False, prompt_timeout=120):
        token = store.load()
        if token:
            try:
                result = self.request("AuthenticationRequest", {
                    "pluginName": PLUGIN_NAME, "pluginDeveloper": PLUGIN_DEVELOPER, "authenticationToken": token})
            except VTSAPIError:
                result = {}
            if result.get("authenticated"):
                return True
        if not allow_prompt:
            return False
        print("[AVATAR] Please allow 'Rin Avatar Bridge' in VTube Studio's plugin popup.", flush=True)
        result = self.request("AuthenticationTokenRequest", {
            "pluginName": PLUGIN_NAME, "pluginDeveloper": PLUGIN_DEVELOPER}, timeout=prompt_timeout)
        token = result.get("authenticationToken")
        if not token:
            return False
        store.save(token)
        result = self.request("AuthenticationRequest", {
            "pluginName": PLUGIN_NAME, "pluginDeveloper": PLUGIN_DEVELOPER, "authenticationToken": token})
        return bool(result.get("authenticated"))
