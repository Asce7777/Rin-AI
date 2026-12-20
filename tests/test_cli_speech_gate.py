"""Background announcements versus real microphone speech, without audio/models."""
import __future__
import ast
from enum import Enum, auto
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from runtime.speech_gate import SpeechGate


def _announce(gate, speak=lambda: None, busy=lambda: False):
    return gate.run_background(
        speak, foreground_busy=busy, on_start=lambda: None, on_finish=lambda: None,
    )


def test_quiet_listening_is_eligible_but_actual_speech_has_priority():
    gate = SpeechGate(tail_seconds=0)
    assert _announce(gate)
    assert gate.try_user_speech()
    assert gate.background_busy(lambda: False)
    assert not _announce(gate, lambda: pytest.fail("talked over the user"))
    gate.foreground_transition(lambda: None, end_capture=True)
    assert _announce(gate)


def test_background_audio_and_its_tail_cannot_start_a_user_turn():
    clock = [10.0]
    gate = SpeechGate(clock=lambda: clock[0], tail_seconds=0.25)

    def speak():
        assert gate.mic_blocked()
        assert not gate.try_user_speech()
        assert not _announce(gate)

    assert _announce(gate, speak)
    clock[0] += 0.2
    assert gate.mic_blocked()
    assert not gate.try_user_speech()
    clock[0] += 0.1
    assert not gate.mic_blocked()
    assert gate.try_user_speech()


def test_processing_blocks_background_and_audio_failure_restores_state():
    state = ["processing"]
    clock = [10.0]
    gate = SpeechGate(clock=lambda: clock[0])
    assert not _announce(gate, busy=lambda: state[0] == "processing")
    state[0] = "listening"

    def fail():
        raise RuntimeError("speaker unavailable")

    with pytest.raises(RuntimeError, match="speaker unavailable"):
        gate.run_background(
            fail, foreground_busy=lambda: False,
            on_start=lambda: state.__setitem__(0, "speaking"),
            on_finish=lambda: state.__setitem__(0, "listening"),
        )
    assert state == ["listening"]
    assert not gate.background_busy(lambda: False)
    clock[0] += 0.3
    assert gate.try_user_speech()


def test_foreground_handoff_waits_for_background_then_blocks_another_announcement():
    gate = SpeechGate(tail_seconds=0)
    speaking = threading.Event()
    release = threading.Event()
    processing = threading.Event()

    def speak():
        speaking.set()
        assert release.wait(2)

    speaker = threading.Thread(target=lambda: _announce(gate, speak))
    speaker.start()
    assert speaking.wait(1)
    foreground = threading.Thread(target=lambda: gate.foreground_transition(processing.set, end_capture=True))
    foreground.start()
    try:
        assert not processing.wait(0.02)
    finally:
        release.set()
        speaker.join(2)
        foreground.join(2)
    assert not speaker.is_alive() and not foreground.is_alive()
    assert processing.is_set()
    assert not _announce(gate, busy=processing.is_set)


def test_simultaneous_user_and_background_claims_have_only_one_winner():
    gate = SpeechGate(tail_seconds=0)
    start = threading.Barrier(3)
    user_done = threading.Event()
    result = {}

    def user():
        start.wait()
        result["user"] = gate.try_user_speech()
        user_done.set()

    def background():
        start.wait()
        result["background"] = _announce(gate, lambda: user_done.wait(1))

    threads = [threading.Thread(target=user), threading.Thread(target=background)]
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join(2)
        assert not thread.is_alive()
    assert sum(result.values()) == 1


def test_capture_ignores_announcement_frames_but_transcribes_the_next_real_turn():
    # Load only capture_one_turn's AST. Importing main would initialize audio
    # and model dependencies, which this regression deliberately does not need.
    source = Path(__file__).resolve().parents[1] / "main.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "capture_one_turn")
    clock = [100.0]
    gate = SpeechGate(clock=lambda: clock[0])

    class UXState(Enum):
        IDLE = auto()
        LISTENING = auto()
        PROCESSING = auto()
        SPEAKING = auto()

    ux = {"state": UXState.IDLE, "speech_gate": gate}

    class CallbackStop(Exception):
        pass

    class STT:
        def __init__(self):
            self.begun = 0
            self.frames = []

        def begin_turn(self):
            self.begun += 1

        def append_frame_16k(self, frame):
            self.frames.append(frame.copy())

        def commit_and_wait_final(self):
            assert ux["state"] == UXState.PROCESSING
            assert not _announce(gate, busy=lambda: ux["state"] == UXState.PROCESSING)
            return "real user words"

    stt = STT()

    class InputStream:
        active = False

        def __init__(self, *, callback, **_kwargs):
            self.callback = callback

        def emit(self, value):
            self.callback(np.full((160, 1), value, dtype=np.int16), 160, None, None)

        def __enter__(self):
            # Mic remains open during an idle reminder. Its audio and the
            # immediate speaker tail must never reach begin_turn/append.
            assert _announce(gate, lambda: [self.emit(1200) for _ in range(6)])
            self.emit(1200)
            assert stt.begun == 0 and stt.frames == []
            clock[0] += 0.3
            try:
                self.emit(700)
                self.emit(700)  # VAD onset claims the shared floor.
                assert not _announce(gate)
                self.emit(700)
                self.emit(700)
                self.emit(0)
                self.emit(0)  # Normal end-of-turn silence.
            except CallbackStop:
                pass
            return self

        def __exit__(self, *_args):
            pass

    namespace = {
        "np": np, "threading": threading, "UXState": UXState,
        "time": SimpleNamespace(time=lambda: clock[0], perf_counter=lambda: clock[0], sleep=lambda _n: None),
        "sd": SimpleNamespace(CallbackStop=CallbackStop, InputStream=InputStream),
        "webrtcvad": SimpleNamespace(Vad=lambda _mode: SimpleNamespace(is_speech=lambda data, _rate: bool(np.frombuffer(data, dtype=np.int16).max()))),
        "_set_state": lambda holder, state: holder.update(state=state),
        "_rms_int": lambda frame: int(np.sqrt(np.mean(frame.astype(np.float32) ** 2))),
        "normalize_text": lambda text: text,
        "POST_WAKE_IGNORE_MS": 0, "VAD_MODE": 0, "RMS_PRINT_HZ": 1,
        "VOICE_ID_ENABLED": False, "STT_DEBUG_SAVE_WAV": False,
        "START_RMS_THRESHOLD": 100, "VAD_ADAPTIVE_ENABLED": False,
        "END_RMS_SILENCE": 50, "SAMPLE_RATE": 16000, "START_SPEECH_FRAMES": 2,
        "MIN_TURN_FRAMES": 2, "EOT_MIN_SILENCE_FRAMES": 2,
        "EOT_SCORE_THRESHOLD": 1.0, "EOT_CONSECUTIVE_FRAMES": 2,
        "END_SILENCE_FRAMES": 2, "MAX_TURN_SECONDS": 60,
        "AUDIO_INPUT_GAIN": 1.0, "AGC_ENABLED": False, "FRAME_SAMPLES": 160,
    }
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(source), "exec", flags=__future__.annotations.compiler_flag), namespace)
    text, _audio = namespace["capture_one_turn"](stt, ux, allow_continuation=False)
    assert text == "real user words"
    assert stt.begun == 1
    assert [int(frame[0]) for frame in stt.frames] == [700, 700, 700, 700, 0, 0]
    assert not gate.background_busy(lambda: False)
