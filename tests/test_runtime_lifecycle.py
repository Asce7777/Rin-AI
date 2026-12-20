"""Shutdown without microphones, model calls, or a visible desktop window."""
import __future__
import ast
from concurrent.futures import Future
from dataclasses import replace
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from runtime import lifecycle
from runtime.python_process import interpreter_launch
from avatar import runtime as avatar_runtime
from avatar.settings import ROOT, Settings
from avatar.transport import AvatarClient, HostTransport
from avatar.motion import Motion
from avatar.presentation import Presentation


@pytest.fixture(autouse=True)
def isolated_control_environment(monkeypatch):
    for key in ("RIN_CONTROL_PARENT_PID", "RIN_CONTROL_STOP_FILE", "RIN_AVATAR_PARENT_PID", "RIN_AVATAR_PARENT_HANDLE"):
        monkeypatch.delenv(key, raising=False)
    assert lifecycle.stop_event() is None


def test_existing_stop_file_prevents_runtime_start(tmp_path, monkeypatch):
    stop = tmp_path / "stop"
    stop.touch()
    monkeypatch.setenv("RIN_CONTROL_STOP_FILE", str(stop))
    on_stop = Mock()
    with lifecycle.RuntimeLifecycle(on_stop) as active:
        with pytest.raises(lifecycle.RuntimeStopping):
            lifecycle.check_stop()
        active.request_stop()
    on_stop.assert_called_once_with()
    assert lifecycle.stop_event() is None


def test_stop_file_interrupts_transcription_wait_without_waiting_for_native_worker(tmp_path, monkeypatch):
    stop = tmp_path / "stop"
    monkeypatch.setenv("RIN_CONTROL_STOP_FILE", str(stop))
    future = Future()
    with lifecycle.RuntimeLifecycle(lambda: None):
        stop.touch()
        with pytest.raises(lifecycle.RuntimeStopping):
            lifecycle.wait_future(future)
    assert not future.done()


def test_completed_future_timeout_error_is_not_retried_forever():
    future = Future()
    future.set_exception(TimeoutError("provider timeout"))
    with pytest.raises(TimeoutError, match="provider timeout"):
        lifecycle.wait_future(future)


def test_stt_status_reports_actual_cpu_fallback_and_cloud_backend(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RIN_CONTROL_STOP_FILE", str(tmp_path / "stop"))
    lifecycle.report_stt_backend(SimpleNamespace(model_size="small", _active_device="cpu"), "local")
    lifecycle.report_stt_backend(SimpleNamespace(model="transcription-model"), "cloud")
    lines = capsys.readouterr().out.splitlines()
    values = [json.loads(line.removeprefix("[CONTROL] stt=")) for line in lines]
    assert values == [{"mode": "local", "model": "small", "device": "cpu"},
                      {"mode": "cloud", "model": "transcription-model", "device": "cloud"}]


def test_console_wait_can_be_cancelled_without_interrupting_an_unrelated_thread(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    def blocked_input(_prompt):
        entered.set()
        assert release.wait(2)
        return "late"
    monkeypatch.setattr("builtins.input", blocked_input)
    result = []
    with lifecycle.RuntimeLifecycle(lambda: None) as active:
        def read():
            try:
                lifecycle.read_console("test")
            except lifecycle.RuntimeStopping:
                result.append("cancelled")
        reader = threading.Thread(target=read)
        reader.start()
        try:
            assert entered.wait(1)
            active.request_stop()
            reader.join(1)
            assert not reader.is_alive()
            assert result == ["cancelled"]
        finally:
            release.set()
            reader.join(2)


def test_owner_watch_observes_exact_process_exit():
    python, env = interpreter_launch(os.environ)
    child = subprocess.Popen([str(python), "-c", "import sys; sys.stdin.readline()"], stdin=subprocess.PIPE, env=env)
    exited = threading.Event()
    watch = lifecycle.OwnerWatch(child.pid, exited.set, interval=0.02).start()
    try:
        assert not exited.is_set()
        child.communicate(b"done\n", timeout=3)
        assert exited.wait(2)
        assert watch.lifetime.exited()
    finally:
        watch.close()
        if child.poll() is None:
            child.kill()
            child.wait(3)


@pytest.mark.skipif(os.name != "nt", reason="Windows inherited process handles")
def test_inherited_owner_handle_survives_parent_crash_before_child_initializes(tmp_path):
    ready, release, result = [tmp_path / name for name in ("child.json", "release", "result")]
    child_code = r'''
import os, time
from pathlib import Path
deadline = time.monotonic() + 5
while not Path(os.environ["TEST_RELEASE"]).exists() and time.monotonic() < deadline:
    time.sleep(.02)
from runtime.lifecycle import ProcessLifetime
owner = ProcessLifetime(int(os.environ["TEST_OWNER"]), inherited_handle=int(os.environ["RIN_AVATAR_PARENT_HANDLE"]))
try:
    Path(os.environ["TEST_RESULT"]).write_text(str(owner.exited()))
finally:
    owner.close()
'''
    owner_code = r'''
import os, subprocess, sys
from pathlib import Path
from runtime.lifecycle import inherited_process_owner
from runtime.python_process import interpreter_launch
python, env = interpreter_launch(os.environ)
env["TEST_OWNER"] = str(os.getpid())
with inherited_process_owner() as (owner_env, options):
    child = subprocess.Popen([python, "-c", os.environ["TEST_CHILD_CODE"]], env={**env, **owner_env}, **options)
Path(os.environ["TEST_READY"]).write_text(str(child.pid))
sys.stdin.readline()
os._exit(19)
'''
    python, env = interpreter_launch({**os.environ, "TEST_READY": str(ready), "TEST_RELEASE": str(release),
        "TEST_RESULT": str(result), "TEST_CHILD_CODE": child_code})
    owner = subprocess.Popen([python, "-c", owner_code], cwd=ROOT, env=env, stdin=subprocess.PIPE)
    child_lifetime = None
    try:
        assert _wait_until(ready.exists, timeout=3)
        child_lifetime = lifecycle.ProcessLifetime(int(ready.read_text()))
        owner.communicate(b"crash\n", timeout=3)
        assert owner.returncode == 19
        assert not child_lifetime.exited()
        release.touch()
        assert _wait_until(result.exists, timeout=3)
        assert result.read_text() == "True"
        assert _wait_until(child_lifetime.exited, timeout=3)
    finally:
        release.touch()
        if owner.poll() is None:
            owner.kill()
            owner.wait(3)
        if child_lifetime is not None:
            _wait_until(child_lifetime.exited, timeout=6)
            child_lifetime.close()


def _main_functions(*names, **namespace):
    path = ROOT / "main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace


def test_main_initialization_failure_closes_avatar_stt_and_background(monkeypatch):
    import runtime.retention
    avatar_close, retention_close, stt_close = Mock(), Mock(), Mock()
    monkeypatch.setattr(avatar_runtime, "close", avatar_close)
    monkeypatch.setattr(runtime.retention, "stop_daily_sweep_thread", retention_close)
    stopped = threading.Event()
    def startup(ux):
        ux["_stt"] = SimpleNamespace(close=stt_close)
        ux["_shutdown_events"].append(stopped)
        raise RuntimeError("TTS configuration failed")
    namespace = _main_functions("main", "_stop_active_runtime", "_close_active_stt",
        RuntimeLifecycle=lifecycle.RuntimeLifecycle, check_stop=lifecycle.check_stop,
        UXState=SimpleNamespace(IDLE="idle"), SpeechGate=lambda: None,
        _run_main=startup, queue=queue, SENTINEL_CANCEL="CANCEL")
    with pytest.raises(RuntimeError, match="TTS configuration failed"):
        namespace["main"]()
    avatar_close.assert_called_once_with()
    stt_close.assert_called_once_with()
    retention_close.assert_called_once_with(timeout=1)
    assert stopped.is_set()


def test_shutdown_cancels_playback_even_if_synthesis_callback_failed():
    events = [threading.Event() for _ in range(4)]
    audio = queue.Queue()
    tts = SimpleNamespace(stop=Mock())
    ux = dict(_shutdown_events=[events[0]], _stream_cancel=events[1], _speech_cancel=events[2],
              _barge_stop=events[3], _stream_callback=SimpleNamespace(cancel=Mock(side_effect=RuntimeError("late"))),
              _audio_q=audio, _tts=tts)
    namespace = _main_functions("_stop_active_runtime", queue=queue, SENTINEL_CANCEL="CANCEL")
    namespace["_stop_active_runtime"](ux)
    assert all(event.is_set() for event in events)
    assert audio.get_nowait() == "CANCEL"
    tts.stop.assert_called_once_with()


@pytest.mark.parametrize("owned,owner,expect_stop", [(None, None, False), (901, 42, False), (901, os.getpid(), True)])
def test_avatar_close_stops_only_owned_host(monkeypatch, owned, owner, expect_stop):
    client = Mock()
    client.request.return_value = {"host_pid": 901, "owner_pid": owner}
    monkeypatch.setattr(avatar_runtime, "_client", client)
    monkeypatch.setattr(avatar_runtime, "_owned_host_pid", owned)
    monkeypatch.setattr(avatar_runtime, "_host_process", None)
    monkeypatch.setattr(avatar_runtime, "_thread", None)
    monkeypatch.setattr(avatar_runtime, "_stop", threading.Event())
    avatar_runtime.close()
    assert (("stop",) in [call.args for call in client.request.call_args_list]) == expect_stop
    client.close.assert_called_once_with()
    avatar_runtime.close()
    client.close.assert_called_once_with()


def test_prior_owner_does_not_terminate_host_after_authenticated_handoff(monkeypatch):
    client, process = Mock(), Mock()
    client.request.return_value = {"host_pid": 901, "owner_pid": os.getpid() + 100}
    for name, value in (("_client", client), ("_host_process", process), ("_owned_host_pid", 901), ("_thread", None), ("_stop", None)):
        monkeypatch.setattr(avatar_runtime, name, value)
    avatar_runtime.close()
    process.wait.assert_not_called()
    process.terminate.assert_not_called()
    process.kill.assert_not_called()


def test_stale_owner_stop_cannot_close_an_adopted_avatar(tmp_path):
    host = object.__new__(HostTransport)
    host.key, host.clients, host.owner_pid = "test-key", {}, 222
    host.service = SimpleNamespace(motion=Motion())
    host.presentation, host.stop_event = Presentation(), threading.Event()
    host.settings = replace(Settings(), directory=tmp_path)
    packet = dict(key=host.key, client="test", seq=1, at=time.monotonic(), kind="control",
                  data=dict(action="stop", owner_pid=111))
    with pytest.raises(PermissionError, match="ownership has changed"):
        host.dispatch(packet)
    assert not host.stop_event.is_set()
    packet.update(seq=2, data=dict(action="stop", owner_pid=222))
    host.dispatch(packet)
    assert host.stop_event.is_set()


def test_old_owner_callback_cannot_stop_host_after_handoff(monkeypatch):
    watches = []
    class Watch:
        def __init__(self, pid, callback, **kwargs):
            self.callback, self.closed = callback, False
            watches.append(self)
        def start(self): pass
        def close(self): self.closed = True
    monkeypatch.setattr(lifecycle, "OwnerWatch", Watch)
    host = object.__new__(HostTransport)
    host.owner_pid, host.owner_watch, host.owner_lock = None, None, threading.Lock()
    host.stop_event = threading.Event()
    host.closed = threading.Event()
    host.closed.set()  # This unit fixture represents an already-unwound host.
    host.adopt_owner(111)
    host.adopt_owner(222)
    watches[0].callback()
    assert watches[0].closed and not host.stop_event.is_set()
    watches[1].callback()
    assert host.stop_event.is_set()


def test_avatar_dead_owner_watchdog_exits_only_current_host_when_renderer_is_stuck(monkeypatch):
    watches = []
    class Watch:
        def __init__(self, pid, callback, **kwargs): watches.append(callback)
        def start(self): pass
    monkeypatch.setattr(lifecycle, "OwnerWatch", Watch)
    force_exit = Mock()
    monkeypatch.setattr("avatar.transport.os._exit", force_exit)
    host = object.__new__(HostTransport)
    host.owner_pid, host.owner_watch, host.owner_lock = None, None, threading.Lock()
    host.stop_event = threading.Event()
    host.closed = SimpleNamespace(wait=Mock(return_value=False))
    host.adopt_owner(111)
    watches[0]()
    assert host.stop_event.is_set()
    host.closed.wait.assert_called_once_with(3)
    force_exit.assert_called_once_with(0)


def test_avatar_directory_override_is_independent_of_default_auth_store(tmp_path, monkeypatch):
    monkeypatch.setenv("RIN_AVATAR_DIRECTORY", str(tmp_path))
    assert Settings.from_env().directory == tmp_path
    monkeypatch.delenv("RIN_AVATAR_DIRECTORY")
    assert Settings.from_env().directory == ROOT / ".avatar"


OWNER_PROBE = r'''
import json, os, sys, time
from pathlib import Path
from avatar import runtime
from avatar.settings import Settings
from avatar.transport import AvatarClient
runtime.start()
client = AvatarClient(Settings.from_env())
try:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            client.refresh_key()
            status = client.request()
            if status.get("owner_pid") == os.getpid():
                # Written beside the target and moved into place: the test polls for this file,
                # and must never see it created but still empty.
                target = Path(os.environ["RIN_TEST_READY"])
                draft = target.with_suffix(".tmp")
                draft.write_text(json.dumps(status))
                os.replace(draft, target)
                break
        except Exception:
            pass
        time.sleep(.05)
    else:
        raise RuntimeError("Headless avatar did not establish ownership")
    command = sys.stdin.readline().strip()
    if command == "crash":
        os._exit(19)
finally:
    client.disconnect()
    runtime.close()
'''


def _wait_until(predicate, *, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.04)
    return bool(predicate())


@pytest.mark.parametrize("adopt,command", [(False, "stop"), (False, "crash"), (True, "stop"), (True, "crash")])
def test_real_headless_avatar_exits_after_owner_stop_or_crash(tmp_path, adopt, command):
    """Actual authenticated host/parent processes; isolated key, port and logs."""
    if os.name == "nt":
        import win32crypt
        try:
            win32crypt.CryptProtectData(b"isolated-lifecycle-test", "Rin test", None, None, None, 0)
        except Exception as exc:
            if getattr(exc, "winerror", None) == 2:
                pytest.skip("Windows sandbox has no DPAPI profile; run this integration test in the user session")
            raise
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    ready = tmp_path / "ready.json"
    env = {**os.environ, "PYTHON_DOTENV_DISABLED": "1", "PYTHONIOENCODING": "utf-8",
           "RIN_AVATAR_ENABLED": "1", "RIN_AVATAR_RENDERER": "native3d", "RIN_AVATAR_OVERLAY": "0",
           "RIN_AVATAR_DIRECTORY": str(tmp_path / "auth"), "RIN_AVATAR_PORT": str(port),
           "RIN_AVATAR_ADOPT_EXISTING": "1" if adopt else "0", "RIN_TEST_READY": str(ready)}
    python, env = interpreter_launch(env)
    settings = replace(Settings(), directory=tmp_path / "auth", port=port)
    existing = owner = lifetime = None
    client = AvatarClient(settings)
    with (tmp_path / "processes.log").open("w", encoding="utf-8") as log:
        try:
            if adopt:
                existing = subprocess.Popen([str(python), "-m", "avatar", "run", "--headless"],
                    cwd=ROOT, env=env, stdout=log, stderr=log)
                assert _wait_until(lambda: (settings.directory / "host.bin").exists() or existing.poll() is not None)
                assert existing.poll() is None, (tmp_path / "processes.log").read_text()
            owner = subprocess.Popen([str(python), "-c", OWNER_PROBE], cwd=ROOT, env=env,
                stdin=subprocess.PIPE, stdout=log, stderr=log)
            assert _wait_until(lambda: ready.exists() or owner.poll() is not None, timeout=18)
            assert ready.exists(), (tmp_path / "processes.log").read_text() + (settings.directory / "host.log").read_text() if (settings.directory / "host.log").exists() else "No ready signal"
            status = json.loads(ready.read_text())
            assert status["owner_pid"] == owner.pid
            if existing:
                assert status["host_pid"] == existing.pid
            lifetime = lifecycle.ProcessLifetime(status["host_pid"])
            assert not lifetime.exited()
            owner.communicate((command + "\n").encode(), timeout=12)
            assert owner.returncode == (19 if command == "crash" else 0)
            assert _wait_until(lifetime.exited, timeout=5), "Owned avatar survived assistant exit"
            if existing:
                assert existing.wait(3) == 0
        finally:
            if owner is not None and owner.poll() is None:
                owner.kill()
                owner.wait(3)
            if lifetime is not None:
                if not lifetime.exited():
                    client.refresh_key()
                    try:
                        client.request("stop")
                    except (OSError, RuntimeError):
                        pass
                    _wait_until(lifetime.exited, timeout=3)
                lifetime.close()
            if existing is not None and existing.poll() is None:
                existing.kill()  # Exact test-created process; never a shared host.
                existing.wait(3)
            client.disconnect()
