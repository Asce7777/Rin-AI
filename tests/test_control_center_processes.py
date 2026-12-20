"""Real scoped worker jobs and startup gates. No Rin, audio, GPU or network."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import pytest

from rin_app.processes import ManagedProcess, WindowsJob
from rin_app.settings import ROOT
from runtime.lifecycle import ProcessLifetime
from runtime.python_process import interpreter_launch


def wait_until(predicate, timeout=5):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.02)
    return bool(predicate())


def environment(tmp_path):
    return {**os.environ, "PYTHON_DOTENV_DISABLED": "1", "RIN_CONTROL_STOP_FILE": str(tmp_path / "stop")}


def test_direct_interpreter_pid_and_virtual_environment_are_preserved(tmp_path):
    python, env = interpreter_launch(environment(tmp_path))
    code = "import json,os,sys; import PySide6; print(json.dumps(dict(pid=os.getpid(),prefix=sys.prefix)),flush=True)"
    child = subprocess.Popen([python, "-c", code], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        output, errors = child.communicate(timeout=5)
        assert child.returncode == 0, errors.decode(errors="replace")
        data = json.loads(output)
        assert data["pid"] == child.pid
        assert Path(data["prefix"]).resolve() == Path(sys.prefix).resolve()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(3)


@pytest.mark.parametrize("gate", [b"", b"WRONG\n"])
def test_worker_without_start_gate_exits_before_mode_side_effects(tmp_path, gate):
    python, env = interpreter_launch(environment(tmp_path))
    descendant = tmp_path / "must-not-exist"
    child = subprocess.Popen([python, "-m", "rin_app.worker", "lifecycle-probe", "--descendant-pid-file", str(descendant)],
        cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        output, errors = child.communicate(gate, timeout=5)
        assert child.returncode == 2, errors.decode(errors="replace")
        assert not descendant.exists()
        assert output == b""
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(3)


@pytest.mark.skipif(os.name != "nt", reason="Windows job tree lifecycle")
@pytest.mark.parametrize("graceful", [True, False])
def test_managed_worker_stop_and_forced_termination_reap_owned_descendants(tmp_path, graceful):
    lines, ready = [], threading.Event()
    def on_line(line):
        lines.append(line)
        if line == "[CONTROL] lifecycle probe ready":
            ready.set()
    descendant_file = tmp_path / "descendant"
    worker = ManagedProcess("lifecycle-probe", env=environment(tmp_path), on_line=on_line,
                            extra_args=("--descendant-pid-file", str(descendant_file)))
    descendant = None
    try:
        assert ready.wait(5), lines
        descendant = ProcessLifetime(int(descendant_file.read_text()))
        assert not descendant.exited()
        if graceful:
            (tmp_path / "stop").touch()
            assert worker.process.wait(timeout=3) == 0
            worker.release()
        else:
            worker.terminate()
        assert worker.poll() is not None
        assert wait_until(descendant.exited), "Owned descendant outlived its job"
        worker.reader.join(2)
        assert not worker.reader.is_alive()
        if graceful:
            assert "[CONTROL] lifecycle probe stopped" in lines
    finally:
        worker.terminate()
        if descendant is not None:
            assert wait_until(descendant.exited)
            descendant.close()


SUPERVISOR_PROBE = r'''
import json, os, sys, threading
from pathlib import Path
from rin_app.processes import ManagedProcess
ready = threading.Event()
def on_line(line):
    if line == "[CONTROL] lifecycle probe ready": ready.set()
descendant_file = Path(os.environ["TEST_DESCENDANT"])
worker = ManagedProcess("lifecycle-probe", env=os.environ, on_line=on_line,
    extra_args=("--descendant-pid-file", str(descendant_file)))
if not ready.wait(5):
    worker.terminate()
    raise RuntimeError("Probe failed to start")
Path(os.environ["TEST_READY"]).write_text(json.dumps(dict(worker=worker.pid, descendant=int(descendant_file.read_text()))))
sys.stdin.readline()
os._exit(23)
'''


@pytest.mark.skipif(os.name != "nt", reason="Windows kernel job close-on-owner-crash")
def test_supervisor_crash_closes_its_owned_job_tree(tmp_path):
    ready = tmp_path / "ready"
    python, env = interpreter_launch({**environment(tmp_path), "TEST_READY": str(ready), "TEST_DESCENDANT": str(tmp_path / "descendant")})
    supervisor = subprocess.Popen([python, "-c", SUPERVISOR_PROBE], cwd=ROOT, env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    handles = []
    try:
        assert wait_until(lambda: ready.exists() or supervisor.poll() is not None)
        assert ready.exists()
        pids = json.loads(ready.read_text())
        handles = [ProcessLifetime(pid) for pid in pids.values()]
        assert all(not handle.exited() for handle in handles)
        _, errors = supervisor.communicate(b"crash\n", timeout=3)
        assert supervisor.returncode == 23, errors.decode(errors="replace")
        assert wait_until(lambda: all(handle.exited() for handle in handles))
    finally:
        if supervisor.poll() is None:
            supervisor.kill()
            supervisor.wait(3)
        for handle in handles:
            assert wait_until(handle.exited)
            handle.close()


USER_APP_OWNER = r'''
import os, subprocess, sys
from pathlib import Path
from runtime.python_process import interpreter_launch
if sys.stdin.readline().strip() != "START": raise SystemExit(2)
python, env = interpreter_launch(os.environ)
child = subprocess.Popen([python, "-c", os.environ["TEST_USER_APP"]], env=env,
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
Path(os.environ["TEST_READY"]).write_text(str(child.pid))
sys.stdin.readline()
'''


@pytest.mark.skipif(os.name != "nt", reason="Windows silent breakaway ownership")
def test_assistant_job_preserves_user_started_app_but_kills_owned_assistant(tmp_path):
    ready, release, heartbeat = [tmp_path / name for name in ("ready", "release", "heartbeat")]
    user_app = r'''
import os, time
from pathlib import Path
deadline = time.monotonic() + 8
while not Path(os.environ["TEST_RELEASE"]).exists() and time.monotonic() < deadline:
    Path(os.environ["TEST_HEARTBEAT"]).write_text(str(time.monotonic()))
    time.sleep(.03)
'''
    python, env = interpreter_launch({**environment(tmp_path), "TEST_READY": str(ready), "TEST_RELEASE": str(release),
                                     "TEST_HEARTBEAT": str(heartbeat), "TEST_USER_APP": user_app})
    job = WindowsJob(include_descendants=False)
    owner = subprocess.Popen([python, "-c", USER_APP_OWNER], cwd=ROOT, env=env, stdin=subprocess.PIPE)
    user_handle = None
    try:
        job.assign(owner)
        owner.stdin.write(b"START\n")
        owner.stdin.flush()
        assert wait_until(lambda: ready.exists() and heartbeat.exists())
        user_handle = ProcessLifetime(int(ready.read_text()))
        job.close()
        owner.wait(timeout=3)
        assert not user_handle.exited(), "Quitting Rin must preserve the app the user opened"
        first = heartbeat.read_text()
        assert wait_until(lambda: heartbeat.read_text() != first, timeout=1), "Preserved dummy app must still run"
        release.touch()
        assert wait_until(user_handle.exited, timeout=3)
    finally:
        release.touch()
        job.close()
        if owner.poll() is None:
            owner.kill()
            owner.wait(3)
        owner.stdin.close()
        if user_handle is not None:
            assert wait_until(user_handle.exited, timeout=9)
            user_handle.close()


@pytest.mark.parametrize("mode,kills_descendants", [
    ("assistant", False), ("chat", False),
    ("tasks", False),      # a job application queued from Discord is this worker's child and must outlive it
    ("body", True), ("workshop", True), ("calibrate", True), ("audio-check", True)])
def test_only_workers_that_start_things_for_the_user_let_their_children_outlive_them(monkeypatch, tmp_path, mode, kills_descendants):
    from unittest.mock import Mock
    from rin_app import processes
    from runtime import python_process
    jobs = []
    monkeypatch.setattr(processes, "WindowsJob", lambda **kwargs: jobs.append(kwargs) or Mock())
    def stop_before_launch(_env):
        raise FileNotFoundError("nothing is started by this test")
    monkeypatch.setattr(python_process, "interpreter_launch", stop_before_launch)
    with pytest.raises(FileNotFoundError):
        ManagedProcess(mode, env=environment(tmp_path), on_line=lambda _line: None)
    assert jobs == [{"include_descendants": kills_descendants}]


def test_interpreter_resolution_failure_closes_new_job(monkeypatch, tmp_path):
    from unittest.mock import Mock
    from rin_app import processes
    from runtime import python_process
    job = Mock()
    monkeypatch.setattr(processes, "WindowsJob", lambda **_kwargs: job)
    def missing(_env):
        raise FileNotFoundError("missing interpreter")
    monkeypatch.setattr(python_process, "interpreter_launch", missing)
    with pytest.raises(FileNotFoundError, match="missing interpreter"):
        ManagedProcess("lifecycle-probe", env=environment(tmp_path), on_line=lambda _line: None)
    job.close.assert_called_once_with()
