from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import threading
import time

import pytest

from autonomy import JobService
from autonomy.engine import OUTPUT_BYTES


def configure(root, code="print('task completed')", timeout=10):
    directory = root / ".rin"
    directory.mkdir(exist_ok=True)
    config = {"version": 1, "recipes": {"check": {
        "description": "Run local checks", "argv": [sys.executable, "-u", "-c", code],
        "cwd": str(root), "timeout_seconds": timeout}}}
    (directory / "automation.json").write_text(json.dumps(config), encoding="utf-8")
    return config


def run_job(service, job):
    with service.worker():
        assert service.run_once()
    return service.get(job["id"], "owner")


def wait_for(check, timeout=5):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        value = check()
        if value:
            return value
        time.sleep(0.03)
    raise AssertionError("Timed out waiting for condition")


def test_real_completion_and_immutable_queued_recipe(tmp_path):
    configure(tmp_path)
    service = JobService(tmp_path)
    job = service.submit("check", "owner", "turn-1")
    configure(tmp_path, "raise RuntimeError('changed recipe should not run')")
    result = run_job(service, job)
    assert result["state"] == "succeeded"
    assert result["exit_code"] == 0
    assert "task completed" in result["output"]
    assert result["started_at"] <= result["finished_at"]
    assert service.submit("check", "owner", "turn-1")["id"] == job["id"]
    assert len(service.list_jobs("owner")) == 1
    assert "specification" not in result


def test_failure_exit_code_and_bounded_output_are_persisted(tmp_path):
    configure(tmp_path, "import sys; print('x' * 100000); print('final marker'); sys.exit(7)")
    service = JobService(tmp_path)
    result = run_job(service, service.submit("check", "owner"))
    assert result["state"] == "failed"
    assert result["exit_code"] == 7
    assert len(result["output"]) <= OUTPUT_BYTES + 100
    assert result["output"].startswith("[Earlier output truncated]")
    assert "final marker" in result["output"]
    assert JobService(tmp_path).get(result["id"], "owner") == result


@pytest.mark.parametrize("prefix,expected_updates", [("", 0), ("print('one update', flush=True); ", 1)])
def test_quiet_running_job_reuses_connection_and_avoids_rewriting_output(tmp_path, monkeypatch, prefix, expected_updates):
    configure(tmp_path, prefix + "import time; time.sleep(1.3)")
    service = JobService(tmp_path)
    job = service.submit("check", "owner")
    original_connect = sqlite3.connect
    connections, statements = [], []

    def traced_connect(*args, **kwargs):
        db = original_connect(*args, **kwargs)
        db.set_trace_callback(statements.append)
        connections.append(db)
        return db

    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    result = run_job(service, job)
    assert result["state"] == "succeeded"
    # Connection count is independent of how long the program runs.
    assert len(connections) <= 6
    updates = [sql for sql in statements if sql.startswith("UPDATE jobs SET output=")]
    assert len(updates) == expected_updates
    if prefix:
        assert result["output"].strip() == "one update"


def test_late_cancellation_does_not_relabel_a_completed_program(tmp_path, monkeypatch):
    import autonomy.engine as engine

    configure(tmp_path)
    service = JobService(tmp_path)
    client = JobService(tmp_path)
    job = service.submit("check", "owner")
    original_process = engine.RecipeProcess

    def completed_before_worker_observes_exit(recipe):
        process = original_process(recipe)
        process.process.wait(timeout=5)
        client.cancel(job["id"], "owner")
        return process

    monkeypatch.setattr(engine, "RecipeProcess", completed_before_worker_observes_exit)
    result = run_job(service, job)
    assert result["state"] == "succeeded"
    assert result["cancel_requested"]
    assert "task completed" in result["output"]


def test_idle_worker_does_not_request_database_write_lock(tmp_path):
    service = JobService(tmp_path)
    results = []
    with service.worker():
        with sqlite3.connect(service.database) as db:
            db.execute("BEGIN IMMEDIATE")
            runner = threading.Thread(target=lambda: results.append(service.run_once()))
            runner.start()
            try:
                runner.join(timeout=1)
                assert not runner.is_alive()
                assert results == [False]
            finally:
                db.rollback()
                runner.join(timeout=5)


def test_cleanup_failure_is_recorded_and_stops_further_execution(tmp_path, monkeypatch):
    from autonomy.process import RecipeProcess

    configure(tmp_path)
    service = JobService(tmp_path)
    job = service.submit("check", "owner")
    queued = service.submit("check", "owner")
    original_close = RecipeProcess.close

    def cleanup_failure(process):
        original_close(process)
        raise OSError("cleanup-canary")

    monkeypatch.setattr(RecipeProcess, "close", cleanup_failure)
    with service.worker():
        with pytest.raises(RuntimeError, match="cleanup could not be confirmed"):
            service.run_once()
        assert not service.run_once()
    result = service.get(job["id"], "owner")
    assert result["state"] == "interrupted"
    assert result["finished_at"] is not None
    assert "cleanup-canary" in result["error"]
    assert "task completed" in result["output"]
    assert service.get(queued["id"], "owner")["state"] == "queued"


def test_no_secret_environment_or_dotenv_inheritance(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-canary")
    monkeypatch.setenv("DISCORD_TOKEN", "secret-canary")
    monkeypatch.setenv("PYTHONPATH", "secret-canary")
    configure(tmp_path, "import os; print(os.getenv('OPENAI_API_KEY')); print(os.getenv('DISCORD_TOKEN')); print(os.getenv('PYTHONPATH')); print(os.getenv('PYTHON_DOTENV_DISABLED'))")
    service = JobService(tmp_path)
    result = run_job(service, service.submit("check", "owner"))
    assert result["state"] == "succeeded"
    assert "secret-canary" not in result["output"]
    assert result["output"].splitlines() == ["None", "None", "None", "1"]


def test_owner_isolation_and_queued_cancellation(tmp_path):
    configure(tmp_path)
    service = JobService(tmp_path)
    job = service.submit("check", "owner")
    assert service.list_jobs("someone-else") == []
    with pytest.raises(ValueError, match="not found"):
        service.get(job["id"], "someone-else")
    with pytest.raises(ValueError, match="not found"):
        service.cancel(job["id"], "someone-else")
    assert service.cancel(job["id"], "owner")["state"] == "cancelled"
    with service.worker():
        assert not service.run_once()


def test_timeout_kills_descendant_before_side_effect(tmp_path):
    marker = tmp_path / "escaped.txt"
    child = f"import time; from pathlib import Path; time.sleep(2.5); Path({str(marker)!r}).write_text('escaped')"
    parent = f"import subprocess,sys,time; subprocess.Popen([sys.executable,'-c',{child!r}]); print('child started',flush=True); time.sleep(30)"
    configure(tmp_path, parent, timeout=1)
    service = JobService(tmp_path)
    result = run_job(service, service.submit("check", "owner"))
    assert result["state"] == "timed_out"
    assert "child started" in result["output"]
    time.sleep(2)
    assert not marker.exists()


@pytest.mark.parametrize("action,expected", [("cancel", "cancelled"), ("stop", "interrupted")])
def test_running_task_can_be_stopped_by_separate_client(tmp_path, action, expected):
    configure(tmp_path, "import time; print('running',flush=True); time.sleep(30)")
    service = JobService(tmp_path)
    client = JobService(tmp_path)
    job = client.submit("check", "owner")
    with service.worker():
        runner = threading.Thread(target=service.run_once)
        runner.start()
        wait_for(lambda: "running" in client.get(job["id"], "owner")["output"])
        if action == "cancel":
            assert client.cancel(job["id"], "owner")["cancel_requested"]
        else:
            service.stop()
        runner.join(timeout=5)
        assert not runner.is_alive()
    assert client.get(job["id"], "owner")["state"] == expected


def test_only_worker_owner_recovers_uncertain_jobs_and_queue_survives(tmp_path):
    configure(tmp_path)
    service = JobService(tmp_path)
    old = service.submit("check", "owner")
    queued = service.submit("check", "owner")
    with sqlite3.connect(service.database) as db:
        db.execute("UPDATE jobs SET state='running' WHERE id=?", (old["id"],))
    second = JobService(tmp_path)
    assert second.get(old["id"], "owner")["state"] == "running"
    with service.worker():
        assert second.get(old["id"], "owner")["state"] == "interrupted"
        with pytest.raises(RuntimeError, match="already running"):
            with second.worker():
                pass
        assert service.run_once()
        assert not service.run_once()
    assert second.get(queued["id"], "owner")["state"] == "succeeded"
    assert second.get(old["id"], "owner")["state"] == "interrupted"


def test_worker_lock_is_cross_process(tmp_path):
    service = JobService(tmp_path)
    code = ("from pathlib import Path; from autonomy import JobService; "
            f"s=JobService(Path({str(tmp_path)!r})); "
            "\nwith s.worker(): pass")
    with service.worker():
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
        assert result.returncode != 0
        assert "already running" in result.stderr
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_requires_worker_and_config_validation(tmp_path):
    service = JobService(tmp_path)
    assert service.recipes() == []
    with pytest.raises(ValueError, match="Unknown"):
        service.submit("anything", "owner")
    with pytest.raises(RuntimeError, match="worker"):
        service.run_once()
    config = configure(tmp_path)
    config["recipes"]["check"]["argv"] = ["python", "-c", "print(1)"]
    (tmp_path / ".rin" / "automation.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="absolute"):
        service.submit("check", "owner")
    config = configure(tmp_path)
    config["recipes"]["check"]["timeout_seconds"] = True
    (tmp_path / ".rin" / "automation.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="integer"):
        service.recipes()


def test_queue_limit(tmp_path):
    configure(tmp_path)
    service = JobService(tmp_path)
    for number in range(100):
        service.submit("check", "owner", str(number))
    with pytest.raises(ValueError, match="full"):
        service.submit("check", "owner")


def test_concurrent_delivery_of_same_request_creates_only_one_job(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    configure(tmp_path)
    service = JobService(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = list(pool.map(lambda _: service.submit("check", "owner", "same-delivery"), range(20)))
    assert len({job["id"] for job in jobs}) == 1
    assert len(service.list_jobs("owner")) == 1


def test_recipe_rejects_direct_model_writable_sources_and_custom_roots(tmp_path):
    writable = tmp_path / "rin_workspace"
    writable.mkdir()
    script = writable / "check.py"
    script.write_text("print('not trusted')")
    config = configure(tmp_path)
    config["recipes"]["check"]["argv"] = [sys.executable, str(script)]
    path = tmp_path / ".rin" / "automation.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="model-writable"):
        JobService(tmp_path).submit("check", "owner")
    config["recipes"]["check"]["argv"] = [sys.executable, "rin_workspace/check.py"]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="model-writable"):
        JobService(tmp_path).recipes()
    custom = tmp_path / "custom-output"
    custom.mkdir()
    config["recipes"]["check"]["cwd"] = str(custom)
    config["recipes"]["check"]["argv"] = [sys.executable, "-c", "print(1)"]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="model-writable"):
        JobService(tmp_path, additional_writable_roots=[custom]).recipes()


def test_recovery_failure_releases_worker_ownership(tmp_path, monkeypatch):
    service = JobService(tmp_path)
    def fail():
        raise sqlite3.OperationalError("unavailable")
    monkeypatch.setattr(service, "_connect", fail)
    with pytest.raises(sqlite3.OperationalError):
        with service.worker():
            pass
    assert service._worker_lock is None
    with pytest.raises(RuntimeError, match="worker"):
        service.run_once()
    with JobService(tmp_path).worker():
        pass


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Objects own descendants through supervisor crash")
def test_worker_crash_kills_entire_owned_tree_and_never_replays(tmp_path):
    import ctypes
    from ctypes import wintypes

    marker = tmp_path / "pids.json"
    code = ("import subprocess,sys,time,os,json; from pathlib import Path; "
            "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            f"Path({str(marker)!r}).write_text(json.dumps([os.getpid(),child.pid])); time.sleep(60)")
    configure(tmp_path, code, timeout=60)
    service = JobService(tmp_path)
    job = service.submit("check", "owner")
    worker_code = ("from autonomy import JobService; from pathlib import Path; "
                   f"s=JobService(Path({str(tmp_path)!r}));\nwith s.worker(): s.run_once()")
    worker = subprocess.Popen([sys.executable, "-c", worker_code],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handles = []
    try:
        wait_for(lambda: marker.exists() and marker.stat().st_size > 0)
        for pid in json.loads(marker.read_text()):
            handle = kernel.OpenProcess(0x100000, False, pid)
            assert handle
            handles.append(handle)
        worker.kill()
        worker.wait(timeout=5)
        assert all(kernel.WaitForSingleObject(handle, 5000) == 0 for handle in handles)
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=5)
        for handle in handles:
            kernel.CloseHandle(handle)
    assert service.get(job["id"], "owner")["state"] == "running"
    with service.worker():
        assert not service.run_once()
    assert service.get(job["id"], "owner")["state"] == "interrupted"
