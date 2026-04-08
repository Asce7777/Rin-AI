# audio/playback.py
"""Queue-based WAV playback for the streaming TTS pipeline.

The streaming pipeline works as:
    LLM streams tokens -> sentence callback -> TTS synthesize_to_file -> WAV path -> queue -> this worker

This module provides a worker thread that reads WAV file paths from a queue
and plays them back-to-back through the default audio output device.  It
supports cancellation for barge-in: when cancelled, current playback stops
and queued files are discarded.
"""
from __future__ import annotations

import os
import queue
import threading
import time
from typing import Optional

import sounddevice as sd
import soundfile as sf

SENTINEL_DONE = "DONE"
SENTINEL_CANCEL = "CANCEL"


def play_wav(path: str, cancel_event: Optional[threading.Event] = None) -> None:
    """Play a single WAV file through the default speaker, interruptible."""
    try:
        data, samplerate = sf.read(path, dtype="float32")
    except Exception as e:
        print(f"[PLAYBACK] failed to read {path}: {e}")
        return

    finished = threading.Event()

    def _callback(outdata, frames, time_info, status):
        pass

    try:
        sd.play(data, samplerate)
        duration = len(data) / samplerate
        poll_interval = 0.05
        elapsed = 0.0
        while elapsed < duration + 0.5:
            if cancel_event and cancel_event.is_set():
                sd.stop()
                return
            time.sleep(poll_interval)
            elapsed += poll_interval
        sd.wait()
    except Exception as e:
        print(f"[PLAYBACK] error playing {path}: {e}")


def playback_worker(
    audio_queue: queue.Queue,
    cancel_event: threading.Event,
    cleanup: bool = True,
) -> None:
    """Worker loop: pull WAV paths from queue, play them, repeat.

    Stops when it receives SENTINEL_DONE or when cancel_event is set.
    Discards remaining queue items on cancel.

    Args:
        audio_queue: Queue of WAV file paths (strings).
        cancel_event: Set to interrupt playback and drain the queue.
        cleanup: If True, delete WAV files after playing them.
    """
    while True:
        try:
            path = audio_queue.get(timeout=0.2)
        except queue.Empty:
            if cancel_event.is_set():
                break
            continue

        if path == SENTINEL_DONE:
            break

        if path == SENTINEL_CANCEL or cancel_event.is_set():
            _drain_and_cleanup(audio_queue, cleanup)
            break

        play_wav(path, cancel_event=cancel_event)

        if cleanup:
            try:
                os.remove(path)
            except Exception:
                pass

        if cancel_event.is_set():
            _drain_and_cleanup(audio_queue, cleanup)
            break


def start_playback_worker(
    audio_queue: queue.Queue,
    cancel_event: threading.Event,
    cleanup: bool = True,
) -> threading.Thread:
    """Start a playback worker thread and return it.

    The caller should ``thread.join()`` after putting SENTINEL_DONE on the queue
    to wait for all audio to finish playing.
    """
    t = threading.Thread(
        target=playback_worker,
        args=(audio_queue, cancel_event, cleanup),
        daemon=True,
    )
    t.start()
    return t


def _drain_and_cleanup(q: queue.Queue, cleanup: bool) -> None:
    """Discard all remaining items from the queue, optionally deleting files."""
    while True:
        try:
            path = q.get_nowait()
        except queue.Empty:
            break
        if cleanup and path not in (SENTINEL_DONE, SENTINEL_CANCEL) and isinstance(path, str):
            try:
                os.remove(path)
            except Exception:
                pass
