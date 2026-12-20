"""Coordinate idle background speech with the CLI microphone.

The UI may be LISTENING for minutes before a user speaks. This gate claims
the floor at actual VAD onset, and suppresses speaker bleed during background
playback and its short acoustic tail. It has no audio/model dependencies.
"""
from __future__ import annotations

import threading
import time
from typing import Callable


class SpeechGate:
    def __init__(self, *, tail_seconds: float = 0.25, clock: Callable[[], float] = time.monotonic):
        self._condition = threading.Condition(threading.RLock())
        self._clock = clock
        self._tail_seconds = max(0.0, tail_seconds)
        self._background = False
        self._user_speaking = False
        self._mute_until = 0.0

    def mic_blocked(self) -> bool:
        with self._condition:
            return self._background or self._clock() < self._mute_until

    def try_user_speech(self) -> bool:
        """Atomically choose between a VAD speech start and background audio."""
        with self._condition:
            if self._background or self._clock() < self._mute_until:
                return False
            self._user_speaking = True
            return True

    def background_busy(self, foreground_busy: Callable[[], bool]) -> bool:
        with self._condition:
            return self._user_speaking or self._background or foreground_busy()

    def foreground_transition(self, transition: Callable[[], None], *, end_capture: bool = False) -> None:
        """Hand capture back to processing without racing an idle announcement."""
        with self._condition:
            while self._background:
                self._condition.wait()
            try:
                transition()
            finally:
                if end_capture:
                    self._user_speaking = False

    def run_background(
        self,
        speak: Callable[[], object],
        *,
        foreground_busy: Callable[[], bool],
        on_start: Callable[[], None],
        on_finish: Callable[[], None],
    ) -> bool:
        """Speak only if the floor is free; always restore state after failure."""
        with self._condition:
            if self._user_speaking or self._background or foreground_busy():
                return False
            self._background = True
            try:
                on_start()
            except BaseException:
                self._background = False
                self._condition.notify_all()
                raise
        try:
            return speak() is not False
        finally:
            with self._condition:
                self._mute_until = self._clock() + self._tail_seconds
                try:
                    on_finish()
                finally:
                    self._background = False
                    self._condition.notify_all()
