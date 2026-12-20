"""Authenticated loopback JSON datagrams; never pickle or raw audio/text.

The host is a separate process so Qt and VTube Studio can restart independently
of the voice runtime. Packets carry latest state and short scheduled envelopes,
not an unbounded stream of events to replay on reconnection.
"""
import json
import os
import secrets
import socket
import threading
import time
import uuid

from avatar.vts import TokenStore

MAX_PACKET = 16384


def request_shutdown(settings, stop_event):
    # Distinguish a deliberate tray/CLI quit from a crashed host. A running
    # voice client must not immediately undo the user's decision to quit.
    settings.directory.mkdir(parents=True, exist_ok=True)
    (settings.directory / "paused").touch()
    stop_event.set()


class AvatarClient:
    def __init__(self, settings):
        self.settings = settings
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.lock = threading.Lock()
        self.key = None
        self.client_id = uuid.uuid4().hex
        self.sequence = 0
        self.last_load = 0.0
        self.phase = "idle"
        self.closed = False
        self.refresh_key()

    def refresh_key(self):
        key = TokenStore(self.settings.directory / "host.bin").load()
        self.key = key
        self.last_load = time.monotonic()

    def _packet(self, kind, data, request_id=None):
        now = time.monotonic()
        if not self.key:
            return None
        self.sequence += 1
        return json.dumps({"key": self.key, "client": self.client_id, "seq": self.sequence,
                           "at": now, "kind": kind, "data": data, "id": request_id},
                          separators=(",", ":"), allow_nan=False).encode()

    def send(self, kind, data):
        # Nonblocking, drop-on-contention: no socket/file work can stall playback.
        if self.closed or not self.lock.acquire(blocking=False):
            return False
        try:
            packet = self._packet(kind, data)
            if packet and len(packet) <= MAX_PACKET:
                self.socket.sendto(packet, ("127.0.0.1", self.settings.port))
                return True
        except (OSError, ValueError):
            pass
        finally:
            self.lock.release()
        return False

    def set_phase(self, phase):
        self.phase = phase
        self.send("phase", {"phase": phase})

    def audio(self, frames):
        self.send("audio", {"frames": frames})

    def cancel_audio(self):
        self.send("cancel", {})

    def request(self, action="status", **args):
        # Use a separate socket: waiting for a human command never locks audio.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(2.5)
            with self.lock:
                request_id = uuid.uuid4().hex
                packet = self._packet("control", {"action": action, **args}, request_id)
                if not packet:
                    raise ConnectionError("Avatar host is not running; start python -m avatar run")
                # Sequence assignment and send must be atomic across both
                # sockets, or an audio packet can overtake this command and
                # make the host correctly reject it as stale.
                sock.sendto(packet, ("127.0.0.1", self.settings.port))
            reply = json.loads(sock.recv(MAX_PACKET))
            if reply.get("id") != request_id:
                raise ConnectionError("Unexpected avatar reply")
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error", "Avatar control failed"))
            return reply["data"]

    def close(self):
        if not self.closed:
            self.cancel_audio()
            self.set_phase("idle")
            self.closed = True
            self.socket.close()

    def disconnect(self):
        """Close a control-only client without altering the active speaker."""
        self.closed = True
        self.socket.close()


class HostTransport:
    def __init__(self, settings, service, presentation, stop_event):
        self.settings, self.service = settings, service
        self.presentation, self.stop_event = presentation, stop_event
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        self.socket.bind(("127.0.0.1", settings.port))
        self.socket.settimeout(0.2)
        self.key = secrets.token_hex(32)
        TokenStore(settings.directory / "host.bin").save(self.key)
        self.clients = {}
        self.thread = None
        self.owner_pid = None
        self.owner_watch = None
        self.owner_lock = threading.Lock()
        self.closed = threading.Event()

    def adopt_owner(self, pid, *, inherited_handle=None):
        from runtime.lifecycle import OwnerWatch
        pid = int(pid)
        if pid <= 0 or pid == os.getpid():
            raise ValueError("Avatar owner must be another running process")
        if pid == self.owner_pid:
            return
        def owner_exited():
            with self.owner_lock:
                if self.owner_watch is not watch:
                    return
                self.stop_event.set()
            # A hung Qt/render loop cannot orphan this host after its exact
            # owner has died. Give ordinary cleanup time, then exit only this
            # avatar process; no external process enumeration or termination.
            if not self.closed.wait(3):
                os._exit(0)
        watch = OwnerWatch(pid, owner_exited, inherited_handle=inherited_handle)
        with self.owner_lock:
            previous = self.owner_watch
            self.owner_pid, self.owner_watch = pid, watch
        if previous is not None:
            previous.close()
        watch.start()

    def start(self):
        self.thread = threading.Thread(target=self._run, name="avatar-events", daemon=True)
        self.thread.start()

    def dispatch(self, packet):
        if not isinstance(packet, dict) or not isinstance(packet.get("key"), str) or not secrets.compare_digest(packet["key"], self.key):
            return None
        now = time.monotonic()
        stamp = float(packet.get("at", 0))
        if not now - 3 <= stamp <= now + 0.5:
            return None
        client, seq = str(packet.get("client", ""))[:64], int(packet.get("seq", 0))
        if seq <= self.clients.get(client, 0):
            return None
        if len(self.clients) >= 16 and client not in self.clients:
            self.clients.pop(next(iter(self.clients)))
        self.clients[client] = seq
        kind, data = packet.get("kind"), packet.get("data") or {}
        motion = self.service.motion
        if kind == "audio":
            motion.audio(data.get("frames", []))
        elif kind == "cancel":
            motion.cancel_audio()
        elif kind == "phase":
            motion.set_phase(data.get("phase"))
            with motion.lock:
                motion.phase_time = now
        elif kind == "reaction":
            motion.set_expression(data.get("expression", "neutral"), 6, manual=False)
            if data.get("gesture"):
                motion.set_gesture(data["gesture"], manual=False)
        elif kind == "engagement" and hasattr(self.service, "engage"):
            self.service.engage(bool(data.get("active", True)))
        elif kind == "scene" and hasattr(self.service, "commands"):
            self.service.submit("notice", {"expression": data.get("expression", "curious")})
        elif kind == "control":
            action = data.get("action")
            if action == "status":
                return {**self.service.status(), "desktop": self.presentation.status(), **motion.status(),
                        "host_pid": os.getpid(), "owner_pid": getattr(self, "owner_pid", None)}
            if action == "adopt_owner":
                self.adopt_owner(data.get("pid"))
                return {"owner_pid": self.owner_pid, "host_pid": os.getpid()}
            if action == "expression":
                motion.set_expression(data.get("name"), data.get("duration", 6))
            elif action == "gesture":
                motion.set_gesture(data.get("name"))
            elif action in {"move", "show", "hide", "resize", "roam"}:
                self.presentation.command(action, data)
            elif action in {"hotkey", "model_expression", "animate", "perch", "surfaces", "reach", "workshop", "interaction", "activity", "liveliness"}:
                if not self.service.status()["connected"]:
                    raise ConnectionError("Avatar renderer is disconnected")
                future = self.service.submit(action, data)
                try:
                    return future.result(timeout=2)
                except TimeoutError:
                    future.cancel()
                    raise
            elif action == "stop":
                expected_owner = data.get("owner_pid")
                if expected_owner is not None and int(expected_owner) != self.owner_pid:
                    raise PermissionError("Avatar ownership has changed; refusing stale owner stop")
                request_shutdown(self.settings, self.stop_event)
            else:
                raise ValueError("Unknown avatar action")
            return {"ok": True, "action": action, "desktop": self.presentation.status()}
        return None

    def _run(self):
        while not self.stop_event.is_set():
            try:
                raw, address = self.socket.recvfrom(MAX_PACKET + 1)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(raw) > MAX_PACKET or address[0] != "127.0.0.1":
                continue
            packet = None
            try:
                packet = json.loads(raw)
                result = self.dispatch(packet)
                response = {"id": packet.get("id"), "ok": True, "data": result} if result is not None else None
            except Exception as exc:
                # Only authenticated clients receive diagnostics.
                response = None
                if isinstance(packet, dict) and packet.get("key") == self.key:
                    response = {"id": packet.get("id"), "ok": False, "error": str(exc)}
            if response and packet.get("id"):
                try:
                    self.socket.sendto(json.dumps(response).encode(), address)
                except OSError:
                    pass

    def close(self):
        self.stop_event.set()
        self.closed.set()
        if self.owner_watch is not None:
            self.owner_watch.close()
        if self.thread:
            self.thread.join(timeout=3)
        self.socket.close()
