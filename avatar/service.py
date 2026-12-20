"""Single WebSocket owner. Renderer failure cannot block speech or chat."""
from concurrent.futures import Future
import queue
import threading
import time

from avatar.motion import Motion, bounded
from avatar.vts import TokenStore, VTSClient


class AvatarService:
    def __init__(self, settings, *, client_factory=VTSClient, motion=None):
        self.settings = settings
        self.motion = motion or Motion()
        self.client_factory = client_factory
        self.stop_event = threading.Event()
        self.commands = queue.Queue(maxsize=16)
        self.lock = threading.Lock()
        self.info = {"connected": False, "model": None, "error": None, "hotkeys": [], "expressions": []}
        self.parameters = {}
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name="avatar-vts", daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.motion.cancel_audio()
        if self.thread:
            self.thread.join(timeout=3)

    def status(self):
        with self.lock:
            return dict(self.info)

    def submit(self, action, args):
        future = Future()
        try:
            self.commands.put_nowait((action, args, future, time.monotonic()))
        except queue.Full:
            future.set_exception(RuntimeError("Avatar control queue is busy"))
        return future

    def _discover(self, client):
        model = client.request("CurrentModelRequest")
        inputs = client.request("InputParameterListRequest")
        self.parameters = {p["name"]: p for p in inputs.get("defaultParameters", []) + inputs.get("customParameters", [])}
        expressions = client.request("ExpressionStateRequest") if model.get("modelLoaded") else {}
        hotkeys = client.request("HotkeysInCurrentModelRequest") if model.get("modelLoaded") else {}
        self.motion.configure_model(model.get("modelName"))
        with self.lock:
            self.info.update(connected=True, model=model.get("modelName") or None,
                             model_id=model.get("modelID"), error=None,
                             expressions=[x["file"] for x in expressions.get("expressions", [])],
                             hotkeys=[{"name": x["name"], "id": x["hotkeyID"], "type": x["type"]}
                                      for x in hotkeys.get("availableHotkeys", [])])

    def _command(self, client, action, args):
        if action == "hotkey":
            selected = next((h for h in self.status()["hotkeys"] if args.get("name") in (h["name"], h["id"])), None)
            if selected is None:
                raise ValueError("Choose a hotkey returned by avatar status")
            # Do not expose arbitrary app controls (screenshots, other plugins, etc.).
            if selected["type"] not in {"TriggerAnimation", "ToggleExpression"}:
                raise ValueError("Only animation and expression hotkeys are supported")
            client.request("HotkeyTriggerRequest", {"hotkeyID": selected["id"]})
            return {"ok": True, "hotkey": selected["name"]}
        if action == "model_expression":
            filename = args.get("name")
            if filename not in self.status()["expressions"]:
                raise ValueError("Choose an expression returned by avatar status")
            client.request("ExpressionActivationRequest", {"expressionFile": filename, "active": bool(args.get("active", True)), "fadeTime": 0.4})
            return {"ok": True, "expression": filename}
        raise ValueError("Unsupported renderer command")

    def _drain_commands(self, client):
        for _ in range(4):
            try:
                action, args, future, stamp = self.commands.get_nowait()
            except queue.Empty:
                return
            if future.cancelled():
                continue
            try:
                if time.monotonic() - stamp > 2:
                    raise TimeoutError("Avatar command expired")
                result = self._command(client, action, args)
            except Exception as exc:
                if not future.done():
                    future.set_exception(exc)
            else:
                if not future.done():
                    future.set_result(result)

    def _run(self):
        delay = 0.5
        previous_error = None
        while not self.stop_event.is_set():
            client = self.client_factory(self.settings.url, timeout=1.5)
            try:
                client.connect()
                if not client.authenticate(TokenStore(self.settings.directory / "token.bin")):
                    raise RuntimeError("Plugin authorization required: python -m avatar authorize")
                self._discover(client)
                print(f"[AVATAR] Connected to VTube Studio ({self.status()['model'] or 'no model loaded'}).", flush=True)
                delay, previous_error = 0.5, None
                next_discovery = time.monotonic() + 3
                while not self.stop_event.is_set():
                    started = time.monotonic()
                    self._drain_commands(client)
                    if started >= next_discovery:
                        model = client.request("CurrentModelRequest")
                        if model.get("modelID") != self.status().get("model_id"):
                            self._discover(client)
                        next_discovery = started + 3
                    if self.status().get("model"):
                        frame = self.motion.sample()
                        values = [{"id": name, "value": bounded(value, self.parameters[name]["min"], self.parameters[name]["max"]), "weight": 1}
                                  for name, value in frame.items() if name in self.parameters]
                        if values:
                            client.request("InjectParameterDataRequest", {"faceFound": True, "mode": "set", "parameterValues": values})
                    self.stop_event.wait(max(0, 1 / self.settings.fps - (time.monotonic() - started)))
            except Exception as exc:
                error = str(exc)
                with self.lock:
                    self.info.update(connected=False, error=error)
                self.motion.cancel_audio()
                if error != previous_error:
                    print(f"[AVATAR] {error}; voice remains available. Reconnecting.", flush=True)
                    previous_error = error
                self.stop_event.wait(delay)
                delay = min(15, delay * 2)
            finally:
                client.close()
        with self.lock:
            self.info["connected"] = False
        while not self.commands.empty():
            _, _, future, _ = self.commands.get_nowait()
            if not future.done():
                future.set_exception(RuntimeError("Avatar stopped"))
