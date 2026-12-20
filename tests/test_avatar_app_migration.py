"""Managed avatar upgrades use authenticated commands, never unknown-PID kills."""
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from avatar import model, runtime
from avatar.settings import Settings
from runtime import lifecycle, python_process


@pytest.fixture
def host(tmp_path, monkeypatch):
    """Deterministic connection loop: no threads, sockets, subprocesses or host contact."""
    settings = replace(Settings(), enabled=True, renderer="native3d", directory=tmp_path / "avatar")
    new_asset = "../blender/current/rin-current.glb"
    current_status = {"host_pid": 700, "owner_pid": None, "renderer": "native3d", "connected": True,
                      "model_asset": new_asset, "model": "Current Rin", "desktop": {"receiving": True}}
    h = SimpleNamespace(now=0.0, until=2.0, calls=[], launches=[], threads=[], pause_times=[],
                        settings=settings, status=deepcopy(current_status), current_status=current_status,
                        port_available=True, on_wait=lambda: None, on_launch=lambda process: None)

    def pause():
        settings.directory.mkdir(parents=True, exist_ok=True)
        path = settings.directory / "paused"
        path.touch()
        stamp = int((1000 + h.now) * 1_000_000_000)
        os.utime(path, ns=(stamp, stamp))
        h.pause_times.append(stamp)

    h.pause = pause

    class Stop:
        def __init__(self): self.stopped = False
        def is_set(self): return self.stopped
        def set(self): self.stopped = True
        def wait(self, seconds):
            h.now += seconds
            h.on_wait()
            if h.now >= h.until:
                self.set()
            return self.stopped

    class Thread:
        def __init__(self, *, target, **kwargs):
            self.target = target
            h.threads.append(self)
        def start(self): pass
        def join(self, timeout): pass

    class Client:
        def __init__(self, settings):
            self.key, self.last_load, self.phase, self.closed = "test-authenticated-key", 0.0, "idle", False
        def refresh_key(self): self.last_load = h.now
        def set_phase(self, phase): self.phase = phase
        def request(self, action="status", **kwargs):
            h.calls.append((h.now, action, kwargs))
            return h.request(action, kwargs)
        def close(self): self.closed = True

    def request(action, kwargs):
        if action == "status":
            if h.status is None:
                raise ConnectionError("Isolated host is absent")
            return deepcopy(h.status)
        if action == "adopt_owner":
            h.status["owner_pid"] = kwargs["pid"]
            return {"host_pid": h.status["host_pid"], "owner_pid": kwargs["pid"]}
        if action == "stop":
            pause()
            h.status = None
            return {"ok": True}
        pytest.fail(f"Unexpected control action {action}")

    h.request = request

    class Process:
        def __init__(self, command, **kwargs):
            self.pid, self.returncode = 800 + len(h.launches), None
            self.command, self.options = command, kwargs
            self.terminated = self.killed = 0
            h.launches.append((h.now, self))
            h.on_launch(self)
        def poll(self): return self.returncode
        def wait(self, timeout): return self.returncode
        def terminate(self): self.terminated += 1
        def kill(self): self.killed += 1

    monkeypatch.setenv("RIN_AVATAR_ADOPT_EXISTING", "1")
    monkeypatch.setattr(runtime.Settings, "from_env", lambda: settings)
    monkeypatch.setattr(runtime, "AvatarClient", Client)
    monkeypatch.setattr(runtime, "threading", SimpleNamespace(Event=Stop, Thread=Thread, current_thread=lambda: None))
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: h.now, time=lambda: 1000 + h.now))
    monkeypatch.setattr(runtime, "subprocess", SimpleNamespace(Popen=Process, TimeoutExpired=TimeoutError, CREATE_NO_WINDOW=0))
    monkeypatch.setattr(runtime, "_host_port_available", lambda port: h.port_available)
    monkeypatch.setattr(python_process, "interpreter_launch", lambda env, **kwargs: ("isolated-pythonw.exe", {}))
    monkeypatch.setattr(lifecycle, "inherited_process_owner", lambda: nullcontext(({"RIN_AVATAR_PARENT_HANDLE": "123"}, {})))
    expected = (runtime.ROOT / "assets/rin/web" / new_asset).resolve()
    monkeypatch.setattr(model, "current_model", lambda: ({"url": new_asset}, expected))
    for name in ("_client", "_stop", "_thread", "_host_process", "_owned_host_pid"):
        monkeypatch.setattr(runtime, name, None)

    def run(seconds=2):
        h.until = seconds
        h.client = runtime.start()
        h.threads[-1].target()

    h.run = run
    return h


def legacy_status():
    return {"renderer": "native3d", "connected": True, "model": "Older Rin", "desktop": {"receiving": True}}


def replacement_on_launch(host):
    def launched(process):
        host.status = host.current_status | {"host_pid": process.pid, "owner_pid": os.getpid()}
    return launched


def test_app_gracefully_replaces_legacy_host_and_does_not_treat_migration_as_user_pause(host):
    host.status = legacy_status()
    host.on_launch = replacement_on_launch(host)
    host.run()
    actions = [action for _, action, _ in host.calls]
    assert actions[:3] == ["status", "stop", "status"]
    assert "adopt_owner" not in actions  # Old protocol cannot adopt, but can authenticate STOP.
    assert len(host.launches) == 1 and host.launches[0][0] == 0.5
    process = host.launches[0][1]
    assert runtime._owned_host_pid == process.pid
    assert process.options["env"]["RIN_AVATAR_PARENT_PID"] == str(os.getpid())
    assert process.options["env"]["RIN_AVATAR_PARENT_HANDLE"] == "123"
    assert host.pause_times and (host.settings.directory / "paused").is_file()
    assert process.terminated == process.killed == 0


def test_current_host_is_adopted_without_stop_or_respawn(host):
    host.run()
    assert [action for _, action, _ in host.calls] == ["status", "adopt_owner"]
    assert runtime._owned_host_pid == 700 and not host.launches
    assert runtime.start() is host.client and len(host.threads) == 1


def test_outdated_native_asset_is_replaced_after_scoped_owner_adoption(host):
    host.status["model_asset"] = "../blender/previous/rin-old.glb"
    host.on_launch = replacement_on_launch(host)
    host.run()
    assert [action for _, action, _ in host.calls][:4] == ["status", "adopt_owner", "stop", "status"]
    stop_calls = [kwargs for _, action, kwargs in host.calls if action == "stop"]
    assert stop_calls == [{"owner_pid": os.getpid()}]
    assert len(host.launches) == 1 and runtime._owned_host_pid == host.launches[0][1].pid


@pytest.mark.parametrize("legacy", [True, False])
def test_cli_default_does_not_migrate_adopt_or_stop_an_external_host(host, monkeypatch, legacy):
    monkeypatch.delenv("RIN_AVATAR_ADOPT_EXISTING")
    if legacy:
        host.status = legacy_status()
    else:
        host.status["model_asset"] = "../blender/previous/rin-old.glb"
    host.run()
    runtime.close()
    assert [action for _, action, _ in host.calls] == ["status"]
    assert not host.launches and runtime._owned_host_pid is None
    assert host.client.closed


def test_migration_waits_for_old_host_to_stop_and_release_its_port(host):
    host.status = legacy_status()
    request = host.request

    def slow_stop(action, kwargs):
        if action == "stop":
            host.pause()
            return {"ok": True}  # Existing Qt window still unwinding.
        return request(action, kwargs)

    def advance():
        if host.now >= 1 and not host.launches:
            host.status = None
        host.port_available = host.now >= 2

    host.request, host.on_wait = slow_stop, advance
    host.port_available = False
    host.on_launch = replacement_on_launch(host)
    host.run(3)
    assert [action for _, action, _ in host.calls].count("stop") == 1
    assert len(host.launches) == 1 and host.launches[0][0] == 2


def test_failed_adoption_of_reachable_host_never_launches_duplicate(host):
    request = host.request

    def failed_adoption(action, kwargs):
        if action == "adopt_owner":
            raise RuntimeError("Owner adoption rejected")
        return request(action, kwargs)

    host.request = failed_adoption
    host.run(3)
    assert not host.launches and runtime._owned_host_pid is None
    assert "stop" not in [action for _, action, _ in host.calls]


def test_adoption_reply_for_different_host_does_not_claim_or_stop_it(host):
    request = host.request
    host.request = lambda action, kwargs: {"host_pid": 999, "owner_pid": os.getpid()} if action == "adopt_owner" else request(action, kwargs)
    host.run()
    assert runtime._owned_host_pid is None and not host.launches
    assert "stop" not in [action for _, action, _ in host.calls]


def test_nonresponsive_bound_port_does_not_spawn_another_host(host):
    host.status, host.port_available = None, False
    host.run(31)
    assert not host.launches


def test_alive_child_prevents_duplicate_spawn_even_if_status_never_becomes_ready(host):
    host.status = None
    host.run(61)
    assert len(host.launches) == 1


def test_failed_child_relaunch_retains_thirty_second_backoff(host):
    host.status = None
    host.on_launch = lambda process: setattr(process, "returncode", 1)
    host.run(31)
    assert [stamp for stamp, _ in host.launches] == [0, 30]


def test_fast_startup_polling_slows_after_first_desktop_ready(host):
    host.status["connected"] = False
    host.status["desktop"]["receiving"] = False

    def ready():
        if host.now >= 1:
            host.status["connected"] = True
            host.status["desktop"]["receiving"] = True

    host.on_wait = ready
    host.run(12)
    assert [stamp for stamp, action, _ in host.calls if action == "status"] == [0, 0.5, 1, 11]
    assert not host.launches


def test_app_close_during_pending_status_cannot_migrate_or_launch(host):
    host.status = legacy_status()
    request = host.request

    def closing(action, kwargs):
        runtime._stop.set()
        return request(action, kwargs)

    host.request = closing
    host.run()
    assert [action for _, action, _ in host.calls] == ["status"]
    assert not host.launches


def test_app_close_during_legacy_stop_cannot_launch_replacement(host):
    host.status = legacy_status()
    request = host.request

    def closing(action, kwargs):
        response = request(action, kwargs)
        if action == "stop":
            runtime._stop.set()
        return response

    host.request = closing
    host.run()
    assert [action for _, action, _ in host.calls] == ["status", "stop"]
    assert not host.launches


def test_later_user_pause_is_respected_after_intentional_migration_pause(host):
    host.status = legacy_status()

    def user_quits():
        if host.now == 1:
            host.pause()

    host.on_wait = user_quits
    host.run(5)
    assert len(host.launches) == 1 and host.now == 1
    assert len(host.pause_times) == 2 and host.pause_times[0] != host.pause_times[1]


def test_missing_model_asset_while_loading_does_not_restart_current_host(host):
    host.status.pop("model_asset")
    host.status["connected"] = False
    host.run()
    assert not host.launches and "stop" not in [action for _, action, _ in host.calls]


def test_port_probe_checks_loopback_bind_without_sending_packets(monkeypatch):
    calls = []

    class Socket:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def setsockopt(self, *args): calls.append(("option", args))
        def bind(self, address): calls.append(("bind", address))

    monkeypatch.setattr(runtime.socket, "socket", lambda *args: Socket())
    assert runtime._host_port_available(12345)
    assert ("bind", ("127.0.0.1", 12345)) in calls

    def bound(self, address):
        raise OSError("Already bound")

    monkeypatch.setattr(Socket, "bind", bound)
    assert not runtime._host_port_available(12345)
