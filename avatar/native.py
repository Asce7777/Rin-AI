"""Renderer-independent state for Rin's imported, articulated 3D body."""
from concurrent.futures import Future
from queue import Queue, Empty, Full
import threading
import time
from avatar.motion import Motion, EXPRESSIONS
from avatar.behavior import ANIMATIONS


class NativeService:
    def __init__(self, settings):
        self.settings = settings
        self.motion = Motion()
        self.commands = Queue(maxsize=16)
        self.lock = threading.Lock()
        self.engaged_until = 0
        self.info = {"connected": False, "renderer": "native3d", "model": "Rin Observatory Technician",
                     "error": "Preparing 3D renderer", "hotkeys": [], "expressions": sorted(EXPRESSIONS),
                     "animations": sorted(ANIMATIONS | {"reach"})}

    def start(self):
        pass

    def stop(self):
        while True:
            try:
                _, _, future, _ = self.commands.get_nowait()
                if not future.done():
                    future.set_exception(ConnectionError("3D renderer stopped"))
            except Empty:
                return

    def status(self):
        with self.lock:
            return dict(self.info)

    def report(self, **data):
        with self.lock:
            self.info.update(data)

    def engage(self, active=True):
        with self.lock:
            self.engaged_until = time.monotonic()+120 if active else 0

    def submit(self, action, data):
        future = Future()
        try:
            self.commands.put_nowait((action, dict(data), future, time.monotonic()+2))
        except Full:
            future.set_exception(RuntimeError("Avatar command queue is full"))
        return future
