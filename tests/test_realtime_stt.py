import json
import threading

import numpy as np
import pytest

import realtime_stream_stt as realtime


class FakeWebSocket:
    """In-process protocol peer; never opens a socket or sees a real key."""
    def __init__(self, url, *, header, **callbacks):
        self.header = header
        self.callbacks = callbacks
        self.sent = []
        self.stopped = threading.Event()
        self.on_commit = None

    def run_forever(self, **_kwargs):
        self.callbacks["on_open"](self)
        self.stopped.wait(2)
        self.callbacks["on_close"](self, 1000, "closed")

    def send(self, payload):
        message = json.loads(payload)
        self.sent.append(message)
        if message["type"] == "input_audio_buffer.commit" and self.on_commit:
            self.on_commit(self)

    def emit(self, kind, **kwargs):
        self.callbacks["on_message"](self, json.dumps({"type": kind, **kwargs}))

    def close(self):
        self.stopped.set()


@pytest.fixture
def streamer(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(realtime.websocket, "WebSocketApp", FakeWebSocket)
    stt = realtime.RealtimeSTTStreamer("en", "test-model", timeout_s=0.05)
    stt.start()
    yield stt
    stt.close()


def test_ga_session_uses_manual_pcm24k_and_no_retired_beta_header(streamer):
    ws = streamer._ws
    streamer.start()
    assert streamer._ws is ws
    assert not any("OpenAI-Beta" in item for item in ws.header)
    config = ws.sent[0]["session"]["audio"]["input"]
    assert config["format"] == {"type": "audio/pcm", "rate": 24000}
    assert config["turn_detection"] is None


def test_completed_empty_transcript_does_not_execute_partial_text(streamer):
    streamer.begin_turn()
    streamer._ws.emit("conversation.item.input_audio_transcription.delta", delta="delete something")
    streamer._ws.on_commit = lambda ws: ws.emit("conversation.item.input_audio_transcription.completed", transcript="")
    assert streamer.commit_and_wait_final() == ""


def test_disconnect_fails_turn_and_next_turn_reconnects_without_stale_audio(streamer):
    streamer.begin_turn()
    old = streamer._ws
    old.emit("conversation.item.input_audio_transcription.delta", delta="partial command")
    old.callbacks["on_close"](old, 1006, "network lost")
    assert not streamer._is_connected
    with pytest.raises(ConnectionError, match="disconnected"):
        streamer.commit_and_wait_final()
    streamer.begin_turn()
    assert streamer._ws is not old
    old.emit("conversation.item.input_audio_transcription.completed", transcript="stale command")
    assert not streamer._done.is_set()
    streamer._ws.on_commit = lambda ws: ws.emit("conversation.item.input_audio_transcription.completed", transcript="new command")
    assert streamer.commit_and_wait_final() == "new command"


def test_timeout_retires_socket_and_late_completion_cannot_finish_next_turn(streamer):
    streamer.begin_turn()
    old = streamer._ws
    with pytest.raises(TimeoutError):
        streamer.commit_and_wait_final()
    assert streamer._ws is None and not streamer._is_connected
    streamer.begin_turn()
    old.emit("conversation.item.input_audio_transcription.completed", transcript="too late")
    assert not streamer._done.is_set()
    streamer._ws.on_commit = lambda ws: ws.emit("conversation.item.input_audio_transcription.completed", transcript="current")
    assert streamer.commit_and_wait_final() == "current"


def test_failure_event_surfaces_immediately_instead_of_timing_out(streamer):
    streamer.begin_turn()
    streamer._ws.on_commit = lambda ws: ws.emit("conversation.item.input_audio_transcription.failed", error={"message": "audio failed"})
    with pytest.raises(RuntimeError, match="audio failed"):
        streamer.commit_and_wait_final()
    assert not streamer._is_connected


def test_wrong_item_completion_cannot_replace_the_committed_turn(streamer):
    streamer.begin_turn()

    def complete(ws):
        ws.emit("input_audio_buffer.committed", item_id="current")
        ws.emit("conversation.item.input_audio_transcription.completed", item_id="old", transcript="wrong")
        assert not streamer._done.is_set()
        ws.emit("conversation.item.input_audio_transcription.completed", item_id="current", transcript="right")

    streamer._ws.on_commit = complete
    assert streamer.commit_and_wait_final() == "right"


def test_send_after_disconnect_fails_without_queueing_audio(streamer):
    streamer.begin_turn()
    streamer._ws.callbacks["on_error"](streamer._ws, OSError("lost"))
    before = streamer._send_q.qsize()
    with pytest.raises(ConnectionError):
        streamer.append_frame_16k(np.ones(480, dtype=np.int16))
    assert streamer._send_q.qsize() == before
    streamer.begin_turn()
    assert streamer._is_connected


def test_abandoned_uncommitted_turn_is_not_mixed_into_next_turn(streamer):
    streamer.begin_turn()
    old = streamer._ws
    streamer.append_frame_16k(np.ones(480, dtype=np.int16))
    streamer.begin_turn()
    assert streamer._ws is not old
    old.emit("conversation.item.input_audio_transcription.completed", transcript="abandoned")
    assert not streamer._done.is_set()


def test_close_joins_sender_and_prevents_reuse_of_opened_flag(streamer):
    sender = streamer._sender_thread
    streamer.close()
    assert not streamer._is_connected
    assert not sender.is_alive()
