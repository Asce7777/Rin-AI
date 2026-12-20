import __future__
import ast
from enum import Enum, auto
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np


def capture(values, *, overrides=None, stream_options=None):
    path = Path(__file__).resolve().parents[1] / "main.py"
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == "capture_one_turn")
    clock = [100.0]

    class UXState(Enum):
        LISTENING = auto()
        PROCESSING = auto()

    class CallbackStop(Exception):
        pass

    class InputStream:
        active = False

        def __init__(self, *, callback, **kwargs):
            self.callback = callback
            if stream_options is not None:
                stream_options.append(kwargs)

        def __enter__(self):
            for value in values:
                frame_samples = namespace["FRAME_SAMPLES"]
                clock[0] += frame_samples / namespace["SAMPLE_RATE"]
                try:
                    self.callback(np.full((frame_samples, 1), value, dtype=np.int16), frame_samples, None, None)
                except CallbackStop:
                    break
            return self

        def __exit__(self, *args):
            pass

    frames, starts = [], []
    stt = SimpleNamespace(begin_turn=lambda: starts.append(True),
                          append_frame_16k=lambda fr: frames.append(fr.copy()),
                          commit_and_wait_final=lambda: "recognized")
    namespace = {
        "np": np, "threading": threading, "UXState": UXState,
        "time": SimpleNamespace(time=lambda: clock[0], perf_counter=lambda: clock[0], sleep=lambda _: None),
        "sd": SimpleNamespace(CallbackStop=CallbackStop, InputStream=InputStream),
        "webrtcvad": SimpleNamespace(Vad=lambda _: SimpleNamespace(is_speech=lambda data, rate: np.frombuffer(data, dtype=np.int16)[0] > 100)),
        "_set_state": lambda ux, value: ux.update(state=value),
        "_rms_int": lambda frame: int(np.sqrt(np.mean(frame.astype(np.float32) ** 2))),
        "normalize_text": lambda text: text,
        "POST_WAKE_IGNORE_MS": 0, "VAD_MODE": 0, "RMS_PRINT_HZ": 1,
        "VOICE_ID_ENABLED": True, "STT_DEBUG_SAVE_WAV": False,
        "START_RMS_THRESHOLD": 100, "VAD_ADAPTIVE_ENABLED": False,
        "END_RMS_SILENCE": 50, "SAMPLE_RATE": 16000, "START_SPEECH_FRAMES": 3,
        "MIN_TURN_FRAMES": 3, "EOT_MIN_SILENCE_FRAMES": 2,
        "EOT_SCORE_THRESHOLD": 1.0, "EOT_CONSECUTIVE_FRAMES": 2,
        "END_SILENCE_FRAMES": 2, "MAX_TURN_SECONDS": 60,
        "AUDIO_INPUT_GAIN": 1.0, "AGC_ENABLED": False, "FRAME_SAMPLES": 160,
        "VAD_BG_WINDOW": 50, "VAD_BG_RMS_MAX": 250, "VAD_BG_MULTIPLIER": 1.5,
    }
    namespace.update(overrides or {})
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    result, captured = namespace["capture_one_turn"](stt, {}, allow_continuation=False)
    return result, frames, captured, starts


def test_capture_retains_all_onset_frames_for_transcription_and_voice_identification():
    text, frames, recorded, starts = capture([11, 12, 201, 202, 203, 204, 0, 0])
    assert text == "recognized" and starts == [True]
    assert [int(fr[0]) for fr in frames] == [11, 12, 201, 202, 203, 204, 0, 0]
    assert np.array_equal(recorded, np.concatenate(frames))


def test_capture_routes_selected_external_microphone(monkeypatch):
    import config
    monkeypatch.setattr(config, "AUDIO_INPUT_DEVICE", "Speakerphone microphone, MME")
    opened = []
    capture([201] * 8 + [0] * 2, stream_options=opened)
    assert opened[0]["device"] == "Speakerphone microphone, MME"


def test_idle_pre_roll_is_bounded():
    _, frames, _, _ = capture([10] * 100 + [201, 202, 203, 204, 0, 0])
    assert len(frames) == 33  # 300ms onset history + subsequent speech/end silence.
    assert [int(fr[0]) for fr in frames[-6:]] == [201, 202, 203, 204, 0, 0]


def test_adaptive_background_does_not_learn_pending_onset_as_noise():
    _, frames, _, starts = capture([120] * 8 + [0, 0], overrides={
        "VAD_ADAPTIVE_ENABLED": True, "START_SPEECH_FRAMES": 8,
    })
    assert starts == [True]
    assert len(frames) == 10


def test_capture_survives_sentence_pause_then_honors_configured_endpoint(capsys):
    # Reproduce the live log's 30 ms frames and old pseudo-score defaults.
    # A 450 ms thinking pause must not truncate the rest of this sentence.
    values = [201] * 15 + [0] * 15 + [202] * 15 + [0] * 40
    _, frames, _, starts = capture(values, overrides={
        "FRAME_SAMPLES": 480, "END_SILENCE_FRAMES": 27, "MIN_TURN_FRAMES": 10,
        "EOT_SCORE_THRESHOLD": 0.75, "EOT_CONSECUTIVE_FRAMES": 3,
        "EOT_MIN_SILENCE_FRAMES": 5,
    })
    assert starts == [True]
    assert [int(fr[0]) for fr in frames] == values[:72]
    output = capsys.readouterr().out
    assert "pause_ms=810 endpoint_ms=810" in output
    assert "last-voiced-frame→final: 0.810s" in output
    assert "turn-end→final: 0.000s" in output


def test_capture_stops_at_a_real_pause_and_does_not_wait_for_more_speech():
    _, frames, _, _ = capture([201] * 15 + [0] * 27 + [202] * 15, overrides={
        "FRAME_SAMPLES": 480, "END_SILENCE_FRAMES": 27, "MIN_TURN_FRAMES": 10,
    })
    assert len(frames) == 42
    assert not any(int(fr[0]) == 202 for fr in frames)


def test_quiet_word_boundary_survives_adaptive_energy_gate():
    # VAD detects the soft syllables, but their 130 RMS is below the adaptive
    # 132 RMS endpoint threshold. The full grace period preserves the word.
    values = [120] * 10 + [201] * 8 + [130] * 12 + [220] * 8 + [0] * 27
    _, frames, _, _ = capture(values, overrides={
        "FRAME_SAMPLES": 480, "END_SILENCE_FRAMES": 27, "MIN_TURN_FRAMES": 10,
        "END_RMS_SILENCE": 80, "VAD_ADAPTIVE_ENABLED": True,
        "webrtcvad": SimpleNamespace(Vad=lambda _: SimpleNamespace(
            is_speech=lambda data, rate: int(np.frombuffer(data, dtype=np.int16)[0]) in {130, 201, 220},
        )),
    })
    recorded_values = [int(fr[0]) for fr in frames]
    assert recorded_values.count(130) == 12
    assert recorded_values.count(220) == 8
    assert recorded_values[-27:] == [0] * 27


def test_loud_non_speech_does_not_extend_endpoint():
    _, frames, _, _ = capture([201] * 15 + [250] * 40, overrides={
        "FRAME_SAMPLES": 480, "END_SILENCE_FRAMES": 27, "MIN_TURN_FRAMES": 10,
        "webrtcvad": SimpleNamespace(Vad=lambda _: SimpleNamespace(
            is_speech=lambda data, rate: int(np.frombuffer(data, dtype=np.int16)[0]) == 201,
        )),
    })
    assert len(frames) == 42


def test_endpoint_configuration_uses_actual_frame_duration(capsys):
    _, frames, _, _ = capture([201] * 5 + [0] * 40, overrides={"END_SILENCE_FRAMES": 12})
    assert len(frames) == 17
    assert "pause_ms=120 endpoint_ms=120" in capsys.readouterr().out


def test_agc_does_not_turn_background_noise_into_endpoint_speech():
    values = [201] * 8 + [80] * 40
    _, frames, _, starts = capture(values, overrides={
        "AGC_ENABLED": True, "AGC_TARGET_RMS": 120, "AGC_ADAPT_RATE": 1.0,
    })
    assert starts == [True]
    assert len(frames) == 10  # 8 speech frames + configured 2-frame pause.
    # STT gets normalized audio; VAD must have used the original frames.
    assert all(119 <= int(frame[0]) <= 120 for frame in frames)


def test_capture_cleans_microphone_frames_before_vad_and_transcription(monkeypatch):
    from audio import microphone
    calls = []
    def process(frame):
        calls.append(frame.copy())
        return np.clip(frame.astype(float) - 50, 0, 32767).astype(np.int16)
    monkeypatch.setattr(microphone, 'create_microphone_processor', lambda _ux: SimpleNamespace(process=process))
    _, frames, _, starts = capture([201] * 8 + [50] * 2)
    assert starts == [True] and len(calls) == 10
    assert [int(frame[0]) for frame in frames] == [151] * 8 + [0] * 2


def test_listening_prompt_reports_configured_pause(capsys):
    path = Path(__file__).resolve().parents[1] / "main.py"
    node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(n, ast.FunctionDef) and n.name == "_set_state")
    namespace = {
        "UXState": SimpleNamespace(LISTENING="listening"),
        "END_SILENCE_FRAMES": 40, "FRAME_SAMPLES": 480, "SAMPLE_RATE": 16000,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    namespace["_set_state"]({}, "listening")
    assert "pause to end (~1.20s)" in capsys.readouterr().out


def test_capture_readiness_is_emitted_only_after_input_stream_opens(monkeypatch, tmp_path, capsys):
    import pytest
    monkeypatch.setenv("RIN_CONTROL_STOP_FILE", str(tmp_path / "stop"))
    capture([201] * 8 + [0] * 2)
    assert "[CONTROL] capture_ready" in capsys.readouterr().out

    class FailedInput:
        def __init__(self, **kwargs): pass
        def __enter__(self): raise RuntimeError("Microphone unavailable")
        def __exit__(self, *args): pass
    with pytest.raises(RuntimeError, match="Microphone unavailable"):
        capture([], overrides={"sd": SimpleNamespace(InputStream=FailedInput)})
    assert "[CONTROL] capture_ready" not in capsys.readouterr().out
