import __future__
import ast
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import config


@pytest.fixture
def capture_router(monkeypatch):
    # Isolate the microphone packet handler without importing a live bot or
    # initializing audio/model/network clients.
    path = Path(__file__).resolve().parents[1] / "discord_bot.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    router_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DiscordVoiceRouter")
    write = next(n for n in router_node.body if isinstance(n, ast.FunctionDef) and n.name == "write")
    namespace = {
        "np": np, "time": time, "_discord_user_label": lambda user: str(user.id),
        "_FLAGS": SimpleNamespace(sleep_log_enabled=False), "PRINT_ROUTER_DEBUG": False,
        "DISCORD_VOICE_SAMPLE_RATE": 48000, "DISCORD_VOICE_RMS_THRESHOLD": 100,
        "DISCORD_BARGE_RMS_THRESHOLD": 1000, "DISCORD_BARGE_HOLD_WRITES": 3,
        "DISCORD_EOT_SILENCE_WRITES": 2, "DISCORD_VOICE_MIN_SECONDS": 0.01,
        "VoiceSegment": lambda **kwargs: SimpleNamespace(**kwargs),
    }
    exec(compile(ast.Module(body=[write], type_ignores=[]), str(path), "exec",
                 flags=__future__.annotations.compiler_flag), namespace)
    router = SimpleNamespace(
        _rin_speaking=False, _rin_speaking_since=0, _user_labels={}, _lock=threading.Lock(),
        _single_turn_mode=False, _sleeping=False, _processing_user=None, _processing=False,
        _queued_count=0, _buffers={}, _buffer_sample_counts={}, _silence_frames={},
        _in_speech={}, _barge_run=0, _queue=queue.PriorityQueue(), _last_drop_log=0,
    )
    monkeypatch.setattr(config, "MAX_TURN_SECONDS", 15)

    def emit(value, user_id=1):
        samples = np.full(1920, value, dtype=np.int16)  # 20ms stereo packet.
        namespace["write"](router, SimpleNamespace(id=user_id, bot=False),
                           SimpleNamespace(pcm=samples.tobytes()))

    return router, emit


def test_discord_idle_buffer_is_bounded_and_speech_onset_is_retained(capture_router):
    router, emit = capture_router
    for _ in range(1000):
        emit(10)
    assert router._buffer_sample_counts["1"] == 28800  # 300ms stereo.
    assert sum(fr.size for fr in router._buffers["1"]) == 28800
    for value in [201, 202, 203, 0, 0]:
        emit(value)
    segment = router._queue.get_nowait()[2]
    assert segment.audio_i16.size == 20 * 1920
    assert [int(fr[0]) for fr in segment.audio_i16.reshape(-1, 1920)][-5:] == [201, 202, 203, 0, 0]
    assert segment.rms > 0  # Final silent packet is not the utterance's RMS.
    assert router._buffer_sample_counts["1"] == 0


def test_discord_continuous_speech_is_cut_at_configured_maximum(capture_router, monkeypatch):
    router, emit = capture_router
    monkeypatch.setattr(config, "MAX_TURN_SECONDS", 0.1)
    for _ in range(5):
        emit(300)
    segment = router._queue.get_nowait()[2]
    assert segment.audio_i16.size == 9600
    assert router._buffers["1"] == [] and not router._in_speech["1"]
    assert router._buffer_sample_counts["1"] == 0


def test_discord_packet_buffers_remain_separate_per_speaker(capture_router):
    router, emit = capture_router
    for value in [301, 302, 0, 0]:
        emit(value, user_id=1)
        emit(value + 100 if value else 0, user_id=2)
    segments = [router._queue.get_nowait()[2] for _ in range(2)]
    assert [segment.user_id for segment in segments] == ["1", "2"]
    assert [int(segment.audio_i16[0]) for segment in segments] == [301, 401]


def test_single_turn_drop_resets_audio_and_sample_counter(capture_router):
    router, emit = capture_router
    emit(300)
    router._single_turn_mode = True
    router._processing_user = "1"
    router._processing = True
    emit(300)
    assert router._buffers["1"] == []
    assert router._buffer_sample_counts["1"] == 0
    assert not router._in_speech["1"]
