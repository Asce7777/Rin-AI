from contextlib import contextmanager
import os

import pytest

from autonomy import runtime_status as runtime


@contextmanager
def held_lock(path):
    """Hold only a synthetic test lock; no worker or process is started."""
    with path.open("r+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def lock_file(tmp_path, contents=b"existing worker marker"):
    directory = tmp_path / ".rin"
    directory.mkdir()
    path = directory / "worker.lock"
    path.write_bytes(contents)
    return path


def test_absent_lock_means_no_worker_and_does_not_initialize_storage(tmp_path):
    result = runtime.runtime_status(tmp_path, clock=lambda: 1000)
    assert result["worker_running"] is False
    assert result["worker_status"] == "stopped"
    assert result["worker_evidence"] == "lock_absent"
    assert result["worker_lock_exists"] is False
    assert result["phone_process_running"] is None
    assert result["discord_connection"] == "unverified"
    assert not (tmp_path / ".rin").exists()


@pytest.mark.parametrize("contents", [b"", b"stale worker marker including old PID 12345"])
def test_stale_file_never_proves_worker_is_running_and_probe_does_not_write(tmp_path, contents):
    path = lock_file(tmp_path, contents)
    before = path.stat()
    result = runtime.runtime_status(tmp_path)
    after = path.stat()
    assert result["worker_running"] is False
    assert result["worker_lock_exists"] is True
    assert result["worker_evidence"] == "lock_available"
    assert path.read_bytes() == contents
    assert after.st_mtime_ns == before.st_mtime_ns and after.st_mode == before.st_mode
    # A status probe cannot leave a lock behind that prevents the real worker.
    with held_lock(path):
        pass


def test_live_held_lock_is_distinguished_from_stale_configuration(tmp_path):
    path = lock_file(tmp_path)
    with held_lock(path):
        result = runtime.runtime_status(tmp_path)
        assert result["worker_running"] is True
        assert result["worker_status"] == "running"
        assert result["worker_evidence"] == "lock_held"
        assert result["phone_process_running"] is None
        assert result["discord_connection"] == "unverified"
    assert runtime.runtime_status(tmp_path)["worker_running"] is False


def test_probe_errors_are_unknown_not_false_running_or_stopped(tmp_path, monkeypatch):
    path = lock_file(tmp_path)
    before = path.read_bytes()
    def unavailable(stream):
        raise OSError("PRIVATE PROCESS OR PATH DETAILS")
    monkeypatch.setattr(runtime, "_probe_lock", unavailable)
    result = runtime.runtime_status(tmp_path)
    assert result["worker_running"] is None
    assert result["worker_status"] == "unknown"
    assert result["worker_evidence"] == "status_unavailable"
    assert "PRIVATE" not in str(result)
    assert path.read_bytes() == before


def test_nonfile_lock_path_is_unknown_and_preserved(tmp_path):
    target = tmp_path / ".rin" / "worker.lock"
    target.mkdir(parents=True)
    result = runtime.runtime_status(tmp_path)
    assert result["worker_running"] is None
    assert result["worker_evidence"] == "invalid_lock_path"
    assert target.is_dir()


def test_redirected_lock_is_not_opened_or_modified(tmp_path):
    outside = tmp_path / "other-lock"
    outside.write_bytes(b"leave unchanged")
    directory = tmp_path / ".rin"
    directory.mkdir()
    try:
        (directory / "worker.lock").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks unavailable")
    result = runtime.runtime_status(tmp_path)
    assert result["worker_running"] is None
    assert result["worker_evidence"] == "storage_redirected"
    assert outside.read_bytes() == b"leave unchanged"


def test_doctor_reports_runtime_separately_from_configuration(tmp_path, monkeypatch):
    from autonomy import __main__ as cli
    monkeypatch.setattr(cli, "load_environment", lambda root: None)
    result = cli.doctor(tmp_path)
    assert result["runtime"]["worker_running"] is False
    assert result["connection_tested"] is False
    assert "runtime" in result and "phone_configuration_ready" in result
    assert not (tmp_path / ".rin").exists()
