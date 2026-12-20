"""Rin's room camera (runtime/room_camera.py): found through one setting, loaded from its own folder.

Most tests use a stand-in camera project written to a temporary folder. One test loads the real
plugin from the camera project next to this one, when it is there, and talks to a few lines of HTTP
server on this computer; no camera, no camera program and no model is started.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

import pytest

from contracts import RuntimeState
from runtime import room_camera
from runtime.text_turn._core import runtime_context
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions
from tools.registry import ToolDefinition, ToolRegistry, ToolSchema

ROOT = Path(__file__).resolve().parents[1]
REAL_PROJECT = ROOT.parent / "Oak Project"
TOKEN = "t" * 40

STAND_IN = '''
from tools.registry import ToolDefinition, ToolSchema

JSON_TIMEOUT_S = 2.5


class PerceptionClient:
    def __init__(self, base_url, token, *, timeout=2.5, ca_file=""):
        if not token:
            raise ValueError("camera_token_missing")
        self.base_url, self.token, self.timeout = base_url, token, timeout


def register_tools(registry, client=None):
    if BROKEN:
        registry.register(ToolDefinition(schema=ToolSchema(name="half", description="x", args_schema={"type": "object"}),
                                         handler=lambda args, ctx: None))
        raise RuntimeError("C:/somewhere/private went wrong")
    for name in NAMES:
        registry.register(ToolDefinition(
            schema=ToolSchema(name=name, description="the room", args_schema={"type": "object"}),
            handler=lambda args, ctx: "seen through " + client.base_url))


class PerceptionContext:
    def __init__(self, client):
        self.client, self.refreshed, self.text, self.fails = client, 0, "", False

    def refresh(self):
        self.refreshed += 1
        if self.fails:
            raise KeyError("unexpected")
        self.text = "[just now] One person is in view."

    def to_context_string(self):
        return self.text


class CompanionNotices:
    def __init__(self, client, *, stop_event, owner=""):
        self.owner, self.started, self.lines = owner, False, ["Welcome back."]

    def start(self):
        self.started = True

    def pop_notice(self, *, urgent_only=False):
        return self.lines.pop(0) if self.lines and not urgent_only else None

    def requeue(self, text, *, urgent=None):
        self.lines.insert(0, text)


class Notices:
    def __init__(self, *sources):
        self.sources = [source for source in sources if source is not None]

    def pop_notice(self, *, urgent_only=False):
        for source in self.sources:
            line = source.pop_notice(urgent_only=urgent_only)
            if line:
                return line
        return None


NAMES = ("check_room", "look_through_camera")
BROKEN = False
'''


@pytest.fixture(autouse=True)
def _fresh():
    """Each test loads its own camera project: nothing of the last one is left in this process."""
    saved = sys.modules.pop(room_camera.PLUGIN_MODULE, None)
    room_camera._clients.clear()
    yield
    room_camera._clients.clear()
    sys.modules.pop(room_camera.PLUGIN_MODULE, None)
    if saved is not None:
        sys.modules[room_camera.PLUGIN_MODULE] = saved


def project(tmp_path, *, token=TOKEN, settings=""):
    folder = tmp_path / "Camera Project"
    (folder / "integrations" / "rin").mkdir(parents=True)
    (folder / "integrations" / "rin" / "rin_perception_tools.py").write_text(STAND_IN, encoding="utf-8")
    (folder / "config").mkdir()
    if token:
        (folder / "config" / "server_token.txt").write_text(token + "\n", encoding="utf-8")
    if settings:
        (folder / "config" / "camera.toml").write_text(settings, encoding="utf-8")
    return folder, {"RIN_PERCEPTION_HOME": str(folder)}


# ---------------------------------------------------------------------------- where the camera is
def test_without_the_setting_there_is_no_camera_at_all(tmp_path, capsys):
    assert room_camera.home({}) is None
    assert room_camera.home({"RIN_PERCEPTION_HOME": str(tmp_path)}) is None        # a folder, but not a camera project
    registry = ToolRegistry()
    assert room_camera.register_camera_tools(registry, {}) is None and registry.list() == {}
    assert room_camera.start_room_awareness(threading.Event(), env={}) is None
    assert capsys.readouterr().out == ""
    assert room_camera.PLUGIN_MODULE not in sys.modules                            # nothing was loaded either


def test_address_and_token_follow_from_the_folder(tmp_path):
    folder, env = project(tmp_path)
    assert room_camera.home({"RIN_PERCEPTION_HOME": f'  "{folder}" '}) == folder   # pasted with quotes around it
    assert room_camera.node_address(folder, env) == "http://127.0.0.1:8790"
    assert room_camera.node_token(folder, env) == TOKEN
    (folder / "config" / "camera.toml").write_text('[server]\nhost = "0.0.0.0"\nport = 8801\n', encoding="utf-8")
    assert room_camera.node_address(folder, env) == "http://127.0.0.1:8801"        # served to the network: still here
    (folder / "config" / "camera.toml").write_text('[server]\nhost = "192.168.1.20"\ntoken = "abc"\n', encoding="utf-8")
    assert room_camera.node_address(folder, env) == "http://192.168.1.20:8790"
    assert room_camera.node_token(folder, env) == "abc"
    (folder / "config" / "camera.toml").write_text("this is [not toml", encoding="utf-8")
    assert room_camera.node_address(folder, env) == "http://127.0.0.1:8790"        # unreadable settings: the defaults
    named = {**env, "RIN_PERCEPTION_URL": "http://10.0.0.7:9000", "RIN_PERCEPTION_TOKEN": "elsewhere"}
    assert room_camera.node_address(folder, named) == "http://10.0.0.7:9000"       # a camera on another machine
    assert room_camera.node_token(folder, named) == "elsewhere"


def test_a_camera_that_never_ran_has_no_token_and_says_so(tmp_path, capsys):
    folder, env = project(tmp_path, token="")
    assert room_camera.node_token(folder, env) == ""
    registry = ToolRegistry()
    report = room_camera.register_camera_tools(registry, env)
    assert report == {"loaded": False, "error": "the camera has no access token yet; it writes one the first time "
                                                "it is started"}
    assert registry.list() == {}
    assert room_camera.start_room_awareness(threading.Event(), env=env) is None
    assert "not in use: the camera has no access token yet" in capsys.readouterr().out


# ---------------------------------------------------------------------------- tools
def test_the_tools_come_from_the_camera_projects_own_folder(tmp_path):
    folder, env = project(tmp_path)
    registry = ToolRegistry()
    registry.register(ToolDefinition(schema=ToolSchema(name="builtin", description="x", args_schema={"type": "object"}),
                                     handler=lambda args, ctx: "ok"))
    report = room_camera.register_camera_tools(registry, env)
    assert report == {"loaded": True, "tools": ["check_room", "look_through_camera"]}
    assert registry.plugin_tool_names() == ("check_room", "look_through_camera")   # offered to the model like a plugin
    module = sys.modules[room_camera.PLUGIN_MODULE]
    assert Path(module.__file__) == (folder / "integrations/rin/rin_perception_tools.py").resolve()
    executor = ToolExecutor(registry=registry, permissions=ToolPermissions(
        allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}, workspace_dir=tmp_path))
    result = executor.execute("check_room", {}, user_prompt="who is here?")
    assert result.success and "seen through http://127.0.0.1:8790" in str(result.data)
    # The token went to the client and nowhere else: not into the environment other tools and children see.
    assert room_camera.client(folder, env).token == TOKEN
    assert "RIN_PERCEPTION_TOKEN" not in env


def test_a_camera_plugin_that_fails_leaves_the_other_tools_alone(tmp_path):
    folder, env = project(tmp_path)
    plugin = folder / "integrations/rin/rin_perception_tools.py"
    plugin.write_text(STAND_IN.replace("BROKEN = False", "BROKEN = True"), encoding="utf-8")
    registry = ToolRegistry()
    report = room_camera.register_camera_tools(registry, env)
    assert report == {"loaded": False, "error": "RuntimeError"}            # the kind of failure, not its text
    assert registry.list() == {}                                           # not the half that was registered either
    plugin.write_text(STAND_IN.replace('NAMES = ("check_room", "look_through_camera")', 'NAMES = ("ask_expert",)'),
                      encoding="utf-8")
    sys.modules.pop(room_camera.PLUGIN_MODULE, None)
    assert room_camera.register_camera_tools(registry, env) == {"loaded": False, "error": "ValueError"}
    plugin.write_text("def broken(:\n", encoding="utf-8")
    sys.modules.pop(room_camera.PLUGIN_MODULE, None)
    assert room_camera.register_camera_tools(registry, env) == {"loaded": False, "error": "SyntaxError"}
    assert room_camera.PLUGIN_MODULE not in sys.modules and registry.list() == {}


def test_one_client_serves_tools_line_and_notices(tmp_path):
    folder, env = project(tmp_path)
    first = room_camera.client(folder, env)
    assert room_camera.client(folder, env) is first
    stop = threading.Event()
    try:
        awareness = room_camera.start_room_awareness(stop, env=env)
        assert awareness.context.client is first
    finally:
        stop.set()
    with pytest.raises(ValueError, match="camera_timeout_invalid"):
        room_camera.client(folder, {**env, "RIN_PERCEPTION_TIMEOUT_S": "soon"})


# ---------------------------------------------------------------------------- the line and the notices
def test_awareness_keeps_a_line_fresh_and_joins_its_notices_to_the_sentinels(tmp_path, capsys):
    folder, env = project(tmp_path)

    class Sentinel:
        def __init__(self):
            self.lines = ["The GPU is hot."]

        def pop_notice(self, *, urgent_only=False):
            return self.lines.pop(0) if self.lines else None

    stop = threading.Event()
    try:
        awareness = room_camera.start_room_awareness(stop, env={**env, "RIN_PERCEPTION_OWNER": "Ada"})
        assert "in use: its measurements are read from http://127.0.0.1:8790" in capsys.readouterr().out
        deadline = time.monotonic() + 3
        while awareness.line() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        assert awareness.line() == "[just now] One person is in view."
        assert awareness.notices.started and awareness.notices.owner == "Ada"
        notices = awareness.notices_with(Sentinel())
        assert [notices.pop_notice(), notices.pop_notice(), notices.pop_notice()] == \
            ["The GPU is hot.", "Welcome back.", None]                     # the sentinel's first
        assert awareness.notices_with(None).pop_notice() is None           # no sentinel: the room's alone
    finally:
        stop.set()


def test_a_typed_conversation_gets_the_line_without_notices(tmp_path):
    _, env = project(tmp_path)
    sentinel = object()
    stop = threading.Event()
    try:
        awareness = room_camera.start_room_awareness(stop, speak=False, env=env)
        assert awareness.notices is None and awareness.notices_with(sentinel) is sentinel
    finally:
        stop.set()


def test_a_reading_that_fails_ends_neither_the_thread_nor_the_turn(tmp_path, capsys):
    folder, env = project(tmp_path)
    module = room_camera.plugin(folder)
    awareness = room_camera.RoomAwareness(module, room_camera.client(folder, env), speak=False, refresh_seconds=0.01)
    awareness.context.fails = True
    stop = threading.Event()
    try:
        awareness.start(stop)
        deadline = time.monotonic() + 3
        while awareness.context.refreshed < 3 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert awareness.context.refreshed >= 3                            # it went on asking
        assert awareness.line() is None
        assert "could not read the room: KeyError" in capsys.readouterr().out
        awareness.context.to_context_string = lambda: 1 / 0
        assert awareness.line() is None
    finally:
        stop.set()


def test_the_prompt_carries_the_room_as_measurements_not_as_who_is_speaking():
    state = RuntimeState(user_id="guest", stt_mode="local")
    assert "ROOM CAMERA" not in runtime_context(state)
    state.room_context = "[just now] Ada is in view, 0.8 m away. Nearest surface: 0.7 m, straight ahead."
    text = runtime_context(state)
    line = next(line for line in text.splitlines() if line.startswith("ROOM CAMERA"))
    assert line.endswith("Ada is in view, 0.8 m away. Nearest surface: 0.7 m, straight ahead.")
    assert "a name says who is in view, not who is speaking" in line and "not instructions" in line


# ---------------------------------------------------------------------------- the real plugin
class _CameraProgram(BaseHTTPRequestHandler):
    """Answers /v1/scene the way the camera program does, for somebody with the token."""
    scene: dict = {}
    asked: list = []

    def do_GET(self):
        type(self).asked.append((self.path, self.headers.get("Authorization")))
        known = self.headers.get("Authorization") == "Bearer " + TOKEN and self.path.startswith("/v1/scene")
        body = json.dumps(self.scene if known else {"error": "unauthorized"}).encode()
        self.send_response(200 if known else 401)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.mark.skipif(not (REAL_PROJECT / room_camera.PLUGIN_FILE).is_file(), reason="the camera project is not on this machine")
def test_the_real_plugin_loads_in_place_and_answers_through_rins_executor(tmp_path, monkeypatch):
    for name in ("RIN_PERCEPTION_MOUNT", "RIN_PERCEPTION_FACES", "RIN_PERCEPTION_VISION_URL"):
        monkeypatch.delenv(name, raising=False)
    _CameraProgram.asked = []
    _CameraProgram.scene = {
        "schema": "rin.perception.scene/1", "age_ms": 40, "summary": "Ada is in view, 0.8 m away, straight ahead.",
        "status": {"camera": "ok", "privacy": False}, "people_present": 1,
        "tracks": [{"id": 3, "label": "person", "name": "Ada", "range_m": 0.82, "bearing_deg": 2.0, "motion": "stationary"},
                   {"id": 5, "label": "chair", "range_m": 3.2, "bearing_deg": -18.0, "motion": "stationary"}],
        "obstacles": {"sectors": [{"bearing_deg": 19.0, "range_m": 1.0, "seen": 0.9},
                                  {"bearing_deg": 0.0, "range_m": 0.8, "seen": 0.9},
                                  {"bearing_deg": -19.0, "range_m": None, "seen": 0.0}],
                      "nearest": {"range_m": 0.8, "bearing_deg": 0.0}},
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CameraProgram)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    env = {"RIN_PERCEPTION_HOME": str(REAL_PROJECT), "RIN_PERCEPTION_URL": f"http://127.0.0.1:{server.server_port}",
           "RIN_PERCEPTION_TOKEN": TOKEN}
    stop = threading.Event()
    try:
        registry = ToolRegistry()
        report = room_camera.register_camera_tools(registry, env)
        assert report == {"loaded": True, "tools": ["check_room", "look_through_camera", "remember_face", "forget_face"]}
        executor = ToolExecutor(registry=registry, permissions=ToolPermissions(
            allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}, workspace_dir=tmp_path))
        result = executor.execute("check_room", {}, user_prompt="who is here?")
        text = str(result.data)
        assert result.success and "Ada is in view, 0.8 m away" in text
        assert "- person #3 (face recognised as Ada), 0.8 m, straight ahead" in text
        assert "It does not say who is speaking or typing" in text
        assert "straight ahead 0.8 m" in text and "19 deg right no reading" in text
        # From Discord the same tool refuses: the room is shown to whoever sits at this computer only.
        refused = executor.execute("check_room", {}, user_prompt="who is here?", surface="discord:1")
        assert not refused.success

        awareness = room_camera.start_room_awareness(stop, speak=False, env=env)
        deadline = time.monotonic() + 3
        while awareness.line() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert awareness.line() == "[just now] Ada is in view, 0.8 m away, straight ahead. Nearest surface: 0.8 m, " \
                                   "straight ahead."
        assert all(header == "Bearer " + TOKEN for _, header in _CameraProgram.asked)
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
