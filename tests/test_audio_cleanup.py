import errno
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from runtime import audio_cleanup


@pytest.mark.parametrize("error,alive", [(ProcessLookupError(errno.ESRCH, "gone"), False),
                                       (PermissionError(errno.EPERM, "denied"), True),
                                       (OSError(errno.EIO, "unknown"), True)])
def test_posix_only_reaps_known_dead_processes(monkeypatch, error, alive):
    monkeypatch.setattr(audio_cleanup, "os", SimpleNamespace(name="posix", kill=Mock(side_effect=error)))
    assert audio_cleanup._pid_is_alive(123) is alive


@pytest.mark.parametrize("last_error,alive", [(87, False), (5, True), (123, True)])
def test_windows_inaccessible_process_is_preserved(monkeypatch, last_error, alive):
    import ctypes
    api = SimpleNamespace(OpenProcess=Mock(return_value=0), GetExitCodeProcess=Mock(), CloseHandle=Mock())
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=api), raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: last_error, raising=False)
    monkeypatch.setattr(audio_cleanup, "os", SimpleNamespace(name="nt"))
    assert audio_cleanup._pid_is_alive(123) is alive
    assert ctypes.sizeof(api.OpenProcess.restype) == ctypes.sizeof(ctypes.c_void_p)


@pytest.mark.parametrize("query_ok,exit_code,alive", [(1, 259, True), (1, 0, False), (0, 0, True)])
def test_windows_handle_is_closed_and_query_failure_preserves_audio(monkeypatch, query_ok, exit_code, alive):
    import ctypes
    handle = 0x123456789
    def query(received, out):
        assert received == handle
        out._obj.value = exit_code
        return query_ok
    api = SimpleNamespace(OpenProcess=Mock(return_value=handle), GetExitCodeProcess=Mock(side_effect=query), CloseHandle=Mock())
    monkeypatch.setattr(ctypes, "WinDLL", Mock(return_value=api), raising=False)
    monkeypatch.setattr(audio_cleanup, "os", SimpleNamespace(name="nt"))
    assert audio_cleanup._pid_is_alive(123) is alive
    api.CloseHandle.assert_called_once_with(handle)


def test_cleanup_preserves_live_audio_and_removes_stale_audio(monkeypatch, tmp_path):
    for pid in (111, 222):
        folder = tmp_path / f"pid_{pid}"
        folder.mkdir()
        (folder / "tts_clip.wav").write_bytes(b"audio")
    monkeypatch.setattr(audio_cleanup, "_pid_is_alive", lambda pid: pid == 111)
    assert audio_cleanup.cleanup_pid_tts_dirs(tmp_path, my_pid=333) == 1
    assert (tmp_path / "pid_111/tts_clip.wav").read_bytes() == b"audio"
    assert not (tmp_path / "pid_222").exists()


def test_current_process_is_alive():
    assert audio_cleanup._pid_is_alive(os.getpid())
