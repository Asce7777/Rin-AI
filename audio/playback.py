# audio/playback.py
"""Queue-based WAV playback for the streaming TTS pipeline.

The streaming pipeline works as:
    LLM streams tokens -> sentence callback -> TTS synthesize_to_file -> WAV path -> queue -> this worker

This module provides a worker thread that reads WAV file paths from a queue
and plays them back-to-back through the configured audio output device. It
supports cancellation for barge-in: when cancelled, current playback stops
and queued files are discarded.
"""
from __future__ import annotations

import os
import queue
import threading
import time
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import sounddevice as sd
import soundfile as sf

from audio.reactions import is_reaction_clip
from audio.trim import sentence_pause_s, trim_silence

SENTINEL_DONE = "DONE"
SENTINEL_CANCEL = "CANCEL"

# Clips are written in slices this long so a barge-in can cut playback mid-clip.
_WRITE_SLICE_S = 0.02


class PlaybackMeter:
    """Recent playback loudness, so barge-in can tell her voice from the user's.

    The mic hears the speakers. Comparing mic energy to this reference is what
    stops her from interrupting herself. Values are linear RMS of the float
    samples actually written to the device (0..~1).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: Deque[Tuple[float, float]] = deque(maxlen=80)
        self.active = False

    def note(self, rms: float) -> None:
        with self._lock:
            self._samples.append((time.monotonic(), float(rms)))
            self.active = True

    def stop(self) -> None:
        with self._lock:
            self.active = False
            self._samples.clear()

    def recent(self, *, delay_s: float = 0.10, window_s: float = 0.25) -> float:
        """Median playback RMS from a short window slightly in the past.

        The delay lines the reference up with speaker-to-mic latency.
        """
        now = time.monotonic()
        lo = now - delay_s - window_s
        hi = now - delay_s
        with self._lock:
            if not self.active:
                return 0.0
            vals = [rms for t, rms in self._samples if lo <= t <= hi]
        if not vals:
            return 0.0
        return float(np.median(vals))


playback_meter = PlaybackMeter()


def _slice_rms(samples: np.ndarray) -> float:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


class _ClipPlayer:
    """Plays clips back-to-back on one output stream.

    Opening a device per clip (``sd.play``) put a fresh output-latency gap in
    front of every sentence; one stream per reply plays them seamlessly.
    """

    def __init__(self) -> None:
        self._stream: Optional[sd.OutputStream] = None
        self._format: Tuple[int, int] = (0, 0)
        self._audio_cursor = 0.0
        self.visemes = ()

    def play(self, samples: np.ndarray, sample_rate: int, cancel_event: Optional[threading.Event]) -> bool:
        """Queue ``samples`` (frames x channels) for playback; False if cancelled."""
        if cancel_event is not None and cancel_event.is_set():
            self.abort()
            return False
        fmt = (sample_rate, samples.shape[1])
        if self._stream is None or fmt != self._format:
            self.finish()
            from audio.devices import configured_output_device
            self._stream = sd.OutputStream(device=configured_output_device(), samplerate=sample_rate,
                                           channels=samples.shape[1], dtype="float32")
            self._stream.start()
            self._format = fmt
            self._audio_cursor = 0.0
        step = max(1, int(sample_rate * _WRITE_SLICE_S))
        for i in range(0, len(samples), step):
            if cancel_event is not None and cancel_event.is_set():
                self.abort()
                return False
            chunk = samples[i:i + step]
            try:
                playback_meter.note(_slice_rms(chunk))
            except Exception:
                pass
            self._animate(chunk, sample_rate, i / sample_rate)
            self._stream.write(chunk)
        return True

    def _animate(self, chunk, sample_rate, clip_seconds):
        from avatar.runtime import current
        avatar = current()
        if avatar is None:
            return
        try:
            from audio.visemes import shape_at
            latency = float(getattr(self._stream, "latency", 0.04))
            start = max(self._audio_cursor, time.monotonic() + max(0, latency))
            frames = []
            step = max(1, sample_rate // 100)
            for offset in range(0, len(chunk), step):
                rms = _slice_rms(chunk[offset:offset + step])
                opening = min(0.90, max(0.0, (rms - 0.003) * 5.5) ** 0.65)
                shape = shape_at(self.visemes, clip_seconds + offset / sample_rate)
                form = 0.0
                if shape is not None:
                    phoneme_opening, form = shape
                    opening = 0.0 if phoneme_opening == 0 else min(0.95, opening * 0.45 + phoneme_opening * 0.55) if rms > 0.003 else 0.0
                frames.append((start + offset / sample_rate, opening, form))
            avatar.audio(frames)
            self._audio_cursor = start + len(chunk) / sample_rate
        except Exception:
            # Presentation must never turn an otherwise playable clip into an error.
            pass

    def finish(self) -> None:
        """Let buffered audio play out, then close the device."""
        self._close(drain=True)

    def abort(self) -> None:
        """Drop buffered audio immediately (barge-in)."""
        from avatar.runtime import cancel_audio
        cancel_audio()
        self._close(drain=False)

    def _close(self, *, drain: bool) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        try:
            if drain:
                stream.stop()
            else:
                stream.abort()
        except Exception as e:
            print(f"[PLAYBACK] stream close error: {e}")
        finally:
            try:
                stream.close()
            except Exception as e:
                print(f"[PLAYBACK] device close error: {e}")
            from avatar.runtime import cancel_audio
            cancel_audio()


def _load_clip(path: str) -> Optional[Tuple[np.ndarray, int]]:
    try:
        samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:
        print(f"[PLAYBACK] failed to read {path}: {e}")
        return None
    # TTS clips are trimmed at synthesis; this catches cached reaction clips.
    return trim_silence(samples, sample_rate, pause_s=sentence_pause_s()), sample_rate


def play_wav(path: str, cancel_event: Optional[threading.Event] = None) -> None:
    """Play a single WAV file through the configured speaker, interruptible."""
    clip = _load_clip(path)
    if clip is None:
        return
    player = _ClipPlayer()
    try:
        from audio.visemes import get
        player.visemes = get(path)
        if player.play(*clip, cancel_event):
            player.finish()
    except Exception as e:
        player.abort()
        print(f"[PLAYBACK] error playing {path}: {e}")
    finally:
        playback_meter.stop()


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
    player = _ClipPlayer()
    try:
        while True:
            try:
                path = audio_queue.get(timeout=0.2)
            except queue.Empty:
                if cancel_event.is_set():
                    break
                continue

            if path == SENTINEL_CANCEL:
                cancel_event.set()
            if cancel_event.is_set():
                _cleanup_path(path, cleanup)
                _drain_and_cleanup(audio_queue, cleanup)
                break
            if path == SENTINEL_DONE:
                break

            clip = _load_clip(path)
            if clip is not None:
                try:
                    from audio.visemes import get
                    player.visemes = get(path)
                    player.play(*clip, cancel_event)
                except Exception as e:
                    player.abort()
                    print(f"[PLAYBACK] error playing {path}: {e}")

            _cleanup_path(path, cleanup)

            if cancel_event.is_set():
                _drain_and_cleanup(audio_queue, cleanup)
                break
    finally:
        try:
            if cancel_event.is_set():
                player.abort()
            else:
                player.finish()
        finally:
            # Keep the reference active until the output buffer has drained.
            playback_meter.stop()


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


def _cleanup_path(path, cleanup: bool) -> None:
    if isinstance(path, str):
        from audio.visemes import forget
        forget(path)
    if (
        cleanup
        and isinstance(path, str)
        and path not in (SENTINEL_DONE, SENTINEL_CANCEL)
        and not is_reaction_clip(path)
    ):
        try:
            os.remove(path)
        except OSError:
            pass


def _drain_and_cleanup(q: queue.Queue, cleanup: bool) -> None:
    """Discard all remaining items from the queue, optionally deleting files."""
    while True:
        try:
            path = q.get_nowait()
        except queue.Empty:
            break
        _cleanup_path(path, cleanup)
