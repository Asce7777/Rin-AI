"""Stale TTS wav cleanup helpers (audit REF-3).

Both ``main.py`` and ``discord_bot.py`` had near-identical sweep logic for
deleting wav files left behind by previous runs (CLI: per-PID subdir; Discord:
flat ``discord_tts/tts_*.wav``). They now share this module.
"""
from __future__ import annotations

import os
import shutil
import errno
from pathlib import Path


def _pid_is_alive(pid: int) -> bool:
    """Best-effort check whether a PID is still running.

    Cross-platform: on POSIX uses ``os.kill(pid, 0)``; on Windows uses
    ``OpenProcess`` + ``GetExitCodeProcess``. Unknown/inaccessible processes
    are treated as alive: cleanup must not delete another process's audio.
    """
    if pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = wintypes.HANDLE
            kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if not h:
                # ERROR_INVALID_PARAMETER is returned for a nonexistent PID.
                # Access denied and other failures do not establish death.
                return ctypes.get_last_error() != 87
            try:
                exit_code = wintypes.DWORD()
                if not kernel32.GetExitCodeProcess(h, ctypes.byref(exit_code)):
                    return True
                return exit_code.value == STILL_ACTIVE
            finally:
                kernel32.CloseHandle(h)
        else:
            os.kill(pid, 0)
            return True
    except OSError as exc:
        return exc.errno != errno.ESRCH
    except Exception:
        return True


def cleanup_flat_tts_dir(
    dir_path: Path | str,
    *,
    glob_pattern: str = "tts_*.wav",
    label: str = "discord_tts",
) -> int:
    """Delete every file in ``dir_path`` matching ``glob_pattern``.

    Returns the number of files removed. Used by the Discord path where
    only one process writes to ``discord_tts/`` — no per-PID isolation
    needed.
    """
    dir_path = Path(dir_path)
    if not dir_path.is_dir():
        return 0
    stale = list(dir_path.glob(glob_pattern))
    removed = 0
    for f in stale:
        try:
            f.unlink()
            removed += 1
        except Exception:
            pass
    if removed:
        print(f"[TTS] cleaned up {removed} stale wav files from {label}/")
    return removed


def cleanup_pid_tts_dirs(
    root_dir: Path | str,
    *,
    my_pid: int | None = None,
    legacy_file_prefix: str = "tts_",
    legacy_file_suffix: str = ".wav",
    label: str = "cli_tts",
) -> int:
    """Sweep per-PID TTS subdirectories under ``root_dir``.

    The CLI writes to ``cli_tts/pid_<pid>/`` (audit LAT-12). On startup we:
      * Sweep the *current* PID's dir (in case a previous run crashed
        without cleanup and the OS recycled our pid).
      * Reap any sibling ``pid_*`` dir whose owning process is no longer
        alive.
      * Tidy up any legacy ``tts_*.wav`` files that older builds wrote
        directly under ``root_dir``.

    Sibling dirs whose process is still running are *never* touched, which
    means two CLI instances launched from the same workspace can't trample
    each other.
    """
    root_dir = Path(root_dir)
    if not root_dir.is_dir():
        return 0
    if my_pid is None:
        my_pid = os.getpid()

    removed = 0
    for entry in root_dir.iterdir():
        # Do not follow junctions/symlinks into audio owned outside this root.
        if entry.is_symlink() or (hasattr(entry, "is_junction") and entry.is_junction()):
            continue
        if not entry.is_dir() or not entry.name.startswith("pid_"):
            if (
                entry.is_file()
                and entry.name.startswith(legacy_file_prefix)
                and entry.suffix == legacy_file_suffix
            ):
                try:
                    entry.unlink()
                    removed += 1
                except Exception:
                    pass
            continue
        try:
            pid = int(entry.name.split("_", 1)[1])
        except (ValueError, IndexError):
            continue
        if pid != my_pid and _pid_is_alive(pid):
            continue
        try:
            shutil.rmtree(entry)
            removed += 1
        except Exception:
            pass

    if removed:
        print(f"[TTS] cleaned up {removed} stale TTS dir(s) from {label}/")
    return removed


__all__ = (
    "cleanup_flat_tts_dir",
    "cleanup_pid_tts_dirs",
    "_pid_is_alive",
)
