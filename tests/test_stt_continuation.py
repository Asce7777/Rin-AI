"""Deterministic microphone/STT scheduling without audio devices or models."""
import __future__
import ast
from enum import Enum, auto
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from runtime.turn_transcription import SerialTranscriber, join_transcripts, thinking_pause_seconds


class _Backend:
    def __init__(self, texts, *, blocked=()):
        self.texts = texts
        self.started = [threading.Event() for _ in texts]
        self.releases = [threading.Event() for _ in texts]
        for index, event in enumerate(self.releases):
            if index not in blocked:
                event.set()
        self.begun = [threading.Event() for _ in texts]
        self.segments = []
        self.committed = 0
        self.in_commit = False
        self.calls = []
        self.harness = None

    def begin_turn(self):
        assert not self.in_commit, "begin_turn reset an in-flight transcription"
        self.calls.append(("begin", threading.get_ident()))
        self.segments.append([])
        self.begun[len(self.segments) - 1].set()

    def append_frame_16k(self, frame):
        assert not self.in_commit, "audio touched the backend during commit"
        self.calls.append(("audio", threading.get_ident()))
        self.segments[-1].append(frame.copy())

    def commit_and_wait_final(self):
        assert not self.in_commit
        self.in_commit = True
        index = self.committed
        self.committed += 1
        self.calls.append(("commit", threading.get_ident()))
        if self.harness is not None:
            assert self.harness.stream_open, "microphone closed before STT finalized"
        self.started[index].set()
        try:
            assert self.releases[index].wait(2), "test did not release STT commit"
            return self.texts[index]
        finally:
            self.in_commit = False


class _CaptureHarness:
    def __init__(self, monkeypatch, backend, *, values, after_frame=None, overrides=None):
        import config
        import runtime.turn_transcription as transcription

        monkeypatch.setattr(config, "TURN_CONTINUATION_ENABLED", True)
        monkeypatch.setattr(config, "THINKING_PAUSE_SECONDS", 2.0)
        self.backend = backend
        backend.harness = self
        self.values = values
        self.after_frame = after_frame
        self.clock = 100.0
        self.stream_open = False
        self.stream_count = 0
        self.stopped_at = None
        self.callback_error = None
        self.transcribers = []
        self.ux = {}
        self.onsets = []

        harness = self
        class TrackingTranscriber(SerialTranscriber):
            def __init__(self, backend):
                super().__init__(backend)
                harness.transcribers.append(self)
        monkeypatch.setattr(transcription, "SerialTranscriber", TrackingTranscriber)

        class UXState(Enum):
            LISTENING = auto()
            PROCESSING = auto()

        class CallbackStop(Exception):
            pass

        class InputStream:
            active = False
            def __init__(self, *, callback, **kwargs):
                self.callback = callback
                harness.stream_count += 1

            def __enter__(self):
                harness.stream_open = True
                for index, value in enumerate(harness.values):
                    count = namespace["FRAME_SAMPLES"]
                    harness.clock += count / namespace["SAMPLE_RATE"]
                    try:
                        self.callback(np.full((count, 1), value, dtype=np.int16), count, None, None)
                    except CallbackStop:
                        harness.stopped_at = index
                        break
                    except Exception as exc:
                        # PortAudio/sounddevice prints callback errors and
                        # stops its stream; it does not re-raise in the caller.
                        harness.callback_error = exc
                        harness.stopped_at = index
                        break
                    if harness.after_frame:
                        harness.after_frame(index, harness)
                return self

            def __exit__(self, *args):
                harness.stream_open = False

        namespace = {
            "np": np, "threading": threading, "UXState": UXState,
            "time": SimpleNamespace(time=lambda: self.clock, perf_counter=lambda: self.clock, sleep=lambda _: None),
            "sd": SimpleNamespace(CallbackStop=CallbackStop, InputStream=InputStream),
            "webrtcvad": SimpleNamespace(Vad=lambda _: SimpleNamespace(
                is_speech=lambda data, rate: np.frombuffer(data, dtype=np.int16)[0] > 100)),
            "_set_state": lambda ux, value: ux.update(state=value),
            "_rms_int": lambda frame: int(np.sqrt(np.mean(frame.astype(np.float32) ** 2))),
            "normalize_text": lambda text: " ".join(text.split()),
            "POST_WAKE_IGNORE_MS": 0, "VAD_MODE": 0, "RMS_PRINT_HZ": 0.1,
            "VOICE_ID_ENABLED": True, "STT_DEBUG_SAVE_WAV": False,
            "START_RMS_THRESHOLD": 100, "VAD_ADAPTIVE_ENABLED": False,
            "END_RMS_SILENCE": 50, "SAMPLE_RATE": 16000, "START_SPEECH_FRAMES": 3,
            "MIN_TURN_FRAMES": 3, "END_SILENCE_FRAMES": 3, "MAX_TURN_SECONDS": 60,
            "AUDIO_INPUT_GAIN": 1.0, "AGC_ENABLED": False, "FRAME_SAMPLES": 480,
            "VAD_BG_WINDOW": 50, "VAD_BG_RMS_MAX": 250, "VAD_BG_MULTIPLIER": 1.5,
            "process_text_turn": lambda **kw: pytest.fail("A provisional transcript must not dispatch tools"),
        }
        namespace.update(overrides or {})
        path = Path(__file__).resolve().parents[1] / "main.py"
        node = next(n for n in ast.parse(path.read_text(encoding="utf-8")).body
                    if isinstance(n, ast.FunctionDef) and n.name == "capture_one_turn")
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec",
                     flags=__future__.annotations.compiler_flag), namespace)
        self.capture = namespace["capture_one_turn"]

    def finish_segment(self, index):
        return self.transcribers[0].finals[index].result(timeout=2)

    def run(self):
        try:
            return self.capture(self.backend, self.ux, on_speech_start=lambda: self.onsets.append(True))
        finally:
            for event in self.backend.releases:
                event.set()
            for transcriber in self.transcribers:
                transcriber.close()


@pytest.mark.parametrize("segment_count", [2, 3])
def test_resumed_speech_joins_once_without_reopening_mic_or_resetting_busy_stt(monkeypatch, segment_count):
    backend = _Backend(["very,"] * (segment_count - 1) + ["very useful."], blocked=range(segment_count - 1))
    values = [value for segment in range(segment_count)
              for value in [201 + 10 * segment, 202 + 10 * segment, 203 + 10 * segment, 204 + 10 * segment, 0, 0, 0]] + [0] * 5
    dispatched = []

    def after_frame(index, harness):
        assert dispatched == []
        segment, offset = divmod(index, 7)
        if segment < segment_count and offset == 6:
            assert backend.started[segment].wait(2)
            if segment == segment_count - 1:
                harness.finish_segment(segment)
        if 0 < segment < segment_count and offset == 2:
            # Continuation is queued while the preceding backend commit is
            # still blocked. Its first three speech frames must survive.
            assert len(backend.segments) == segment
            assert backend.in_commit
            backend.releases[segment - 1].set()
            assert backend.begun[segment].wait(2)

    harness = _CaptureHarness(monkeypatch, backend, values=values, after_frame=after_frame)
    text, audio = harness.run()
    dispatched.append(text)  # represents the single downstream logical turn
    assert dispatched == [" ".join(backend.texts)]
    assert harness.stream_count == 1
    assert harness.onsets == [True]
    assert harness.ux["capture_segments"] == segment_count
    samples = np.concatenate([frame for segment in backend.segments for frame in segment])
    assert np.array_equal(audio, samples)
    assert [int(frame[0]) for segment in backend.segments for frame in segment if frame[0] > 100] == [v for v in values if v > 100]
    assert len({thread for _, thread in backend.calls}) == 1


def test_complete_transcript_keeps_normal_endpoint_without_thinking_delay(monkeypatch):
    backend = _Backend(["Open the weather page."])
    def after_frame(index, harness):
        if index == 30:  # 4 voiced frames plus 27 silence frames
            harness.finish_segment(0)
    harness = _CaptureHarness(monkeypatch, backend, values=[201] * 4 + [0] * 100,
                              after_frame=after_frame, overrides={"END_SILENCE_FRAMES": 27})
    text, _ = harness.run()
    assert text == "Open the weather page."
    assert harness.stopped_at == 31  # only the next 30 ms callback is needed
    assert backend.committed == 1


@pytest.mark.parametrize("text", ["Open the page and...", "Let me think."])
def test_only_dangling_thought_gets_bounded_grace(monkeypatch, text):
    backend = _Backend([text])
    def after_frame(index, harness):
        if index == 30:
            harness.finish_segment(0)
    harness = _CaptureHarness(monkeypatch, backend, values=[201] * 4 + [0] * 120,
                              after_frame=after_frame, overrides={"END_SILENCE_FRAMES": 27})
    assert harness.run()[0] == text
    pause = (harness.stopped_at + 1 - 4) * 0.03
    assert 2.0 <= pause <= 2.04
    assert backend.committed == 1


def test_pending_onset_at_commit_completion_gets_its_remaining_frames(monkeypatch):
    backend = _Backend(["Start", "and continue."], blocked=[0])
    values = [201] * 4 + [0] * 3 + [211, 212, 213, 214] + [0] * 5
    def after_frame(index, harness):
        if index == 6:
            assert backend.started[0].wait(2)
        if index == 7:  # commit completes after just one resumed VAD hit
            backend.releases[0].set()
            harness.finish_segment(0)
        if index == 13:
            harness.finish_segment(1)
    harness = _CaptureHarness(monkeypatch, backend, values=values, after_frame=after_frame)
    assert harness.run()[0] == "Start and continue."
    assert [int(frame[0]) for frame in backend.segments[1]][:3] == [211, 212, 213]


def test_continuous_speech_longer_than_fifteen_seconds_is_not_cut(monkeypatch):
    backend = _Backend(["A whole twenty-second utterance."])
    voiced = 670
    def after_frame(index, harness):
        if index == voiced + 2:
            harness.finish_segment(0)
    harness = _CaptureHarness(monkeypatch, backend, values=[201] * voiced + [0] * 8, after_frame=after_frame)
    assert harness.run()[0] == "A whole twenty-second utterance."
    assert sum(int(frame[0]) > 100 for frame in backend.segments[0]) == voiced
    assert backend.committed == 1


def test_continuous_speech_is_bounded_by_hard_capture_limit(monkeypatch):
    backend = _Backend(["Bounded utterance."])
    # Finish the real worker before __exit__ closes the fake microphone.
    def after_frame(index, harness):
        if harness.transcribers and harness.transcribers[0].finals:
            harness.finish_segment(0)
    # At hard stop, the callback queues commit then raises CallbackStop. This
    # test checks the bounded audio, not the relative backend scheduling.
    backend.harness = None
    harness = _CaptureHarness(monkeypatch, backend, values=[201] * 2500, after_frame=after_frame)
    backend.harness = None
    assert harness.run()[0] == "Bounded utterance."
    assert 2000 <= len(backend.segments[0]) <= 2005
    assert harness.stopped_at < 2100


def test_unexpected_microphone_closure_discards_unfinished_initial_speech(monkeypatch):
    backend = _Backend(["Delete the file."])
    harness = _CaptureHarness(monkeypatch, backend, values=[201, 202, 203, 204])
    dispatched = []
    with pytest.raises(RuntimeError, match="Microphone stopped.*partial turn was not submitted"):
        text, _ = harness.run()
        dispatched.append(text)
    assert dispatched == []
    assert backend.committed == 0
    assert harness.stopped_at is None  # Device closed without a normal endpoint.
    assert harness.onsets == [True]
    assert not harness.transcribers[0]._thread.is_alive()


def test_unexpected_microphone_closure_discards_prefix_after_speech_resumes(monkeypatch):
    backend = _Backend(["Delete the file", "except the backup."], blocked=[0])
    values = [201] * 4 + [0] * 3 + [211, 212, 213, 214]

    def after_frame(index, harness):
        if index == 6:
            assert backend.started[0].wait(2)
        if index == 7:
            backend.releases[0].set()
            assert harness.finish_segment(0).text == "Delete the file"
        if index == 9:
            assert backend.begun[1].wait(2)

    harness = _CaptureHarness(monkeypatch, backend, values=values, after_frame=after_frame)
    dispatched = []
    with pytest.raises(RuntimeError, match="Microphone stopped.*partial turn was not submitted"):
        text, _ = harness.run()
        dispatched.append(text)
    assert dispatched == []
    assert backend.committed == 1  # A transcribed prefix must not become the request.
    assert harness.stopped_at is None
    assert harness.stream_count == 1
    assert harness.onsets == [True]
    assert not harness.transcribers[0]._thread.is_alive()


def test_preloaded_interruption_preserves_live_onset_during_wake_ignore_window(monkeypatch):
    backend = _Backend(["Actually, keep the backup."])

    def after_frame(index, harness):
        if index == 6:
            harness.finish_segment(0)

    harness = _CaptureHarness(monkeypatch, backend,
                              values=[211, 212, 213, 214, 0, 0, 0, 0],
                              after_frame=after_frame,
                              overrides={"POST_WAKE_IGNORE_MS": 300})
    harness.ux["barge_utterance"] = [np.full(480, value, dtype=np.int16)
                                       for value in [201, 202, 203]]
    text, audio = harness.run()
    assert text == "Actually, keep the backup."
    assert [int(frame[0]) for frame in backend.segments[0]] == [201, 202, 203, 211, 212, 213, 214, 0, 0, 0]
    assert np.array_equal(audio, np.concatenate(backend.segments[0]))
    assert harness.stream_count == 1
    assert harness.onsets == [True]
    assert backend.committed == 1
    assert "barge_utterance" not in harness.ux


def test_callback_error_is_reported_instead_of_returning_partial_command(monkeypatch):
    backend = _Backend(["Delete the file."])
    def is_speech(data, rate):
        if np.frombuffer(data, dtype=np.int16)[0] == 999:
            raise RuntimeError("microphone callback failed")
        return True
    harness = _CaptureHarness(monkeypatch, backend, values=[201] * 4 + [999], overrides={
        "webrtcvad": SimpleNamespace(Vad=lambda _: SimpleNamespace(is_speech=is_speech)),
    })
    backend.harness = None
    with pytest.raises(RuntimeError, match="microphone callback failed"):
        harness.run()
    assert backend.committed == 0


def test_stt_failure_observed_in_callback_is_raised_on_capture_thread(monkeypatch):
    backend = _Backend(["unused"])
    def fail():
        raise RuntimeError("transcription failed")
    backend.commit_and_wait_final = fail
    def after_frame(index, harness):
        if index == 6:
            complete = threading.Event()
            harness.transcribers[0].finals[0].add_done_callback(lambda future: complete.set())
            assert complete.wait(2)
    harness = _CaptureHarness(monkeypatch, backend, values=[201] * 4 + [0] * 8, after_frame=after_frame)
    with pytest.raises(RuntimeError, match="transcription failed"):
        harness.run()


def test_transcriber_owns_all_backend_calls_and_copies_queued_audio():
    backend = _Backend(["first", "second"], blocked=[0])
    worker = SerialTranscriber(backend)
    try:
        worker.begin_turn()
        worker.append_frame_16k(np.array([1], dtype=np.int16))
        first = worker.commit()
        assert backend.started[0].wait(2)
        worker.begin_turn()
        frame = np.array([2], dtype=np.int16)
        worker.append_frame_16k(frame)
        frame[:] = 99
        second = worker.commit()
        assert len(backend.segments) == 1
        backend.releases[0].set()
        assert first.result(timeout=2).text == "first"
        assert second.result(timeout=2).text == "second"
        assert backend.segments[1][0].tolist() == [2]
        assert len({thread for _, thread in backend.calls}) == 1
    finally:
        backend.releases[0].set()
        worker.close()
    assert not worker._thread.is_alive()


@pytest.mark.parametrize("phase", ["begin_turn", "append_frame_16k", "commit_and_wait_final"])
def test_backend_error_resolves_all_queued_futures(phase):
    backend = _Backend(["ignored", "ignored"])
    def fail(*args):
        raise RuntimeError("backend failed")
    setattr(backend, phase, fail)
    worker = SerialTranscriber(backend)
    try:
        worker.begin_turn()
        worker.append_frame_16k(np.array([1], dtype=np.int16))
        first = worker.commit()
        worker.begin_turn()
        second = worker.commit()
        for future in (first, second):
            with pytest.raises(RuntimeError, match="backend failed"):
                future.result(timeout=2)
    finally:
        worker.close()
    assert not worker._thread.is_alive()


def test_aborted_capture_drops_queued_audio_and_next_capture_waits_for_backend(monkeypatch):
    import runtime.turn_transcription as transcription
    backend = _Backend(["old", "new"], blocked=[0])
    previous = SerialTranscriber(backend)
    following = SerialTranscriber(backend)
    second_waiting = threading.Event()
    original_wait = transcription._backend_condition.wait_for
    wait_calls = []
    def wait_for(predicate, timeout=None):
        wait_calls.append(threading.get_ident())
        if len(wait_calls) == 2:
            second_waiting.set()
        return original_wait(predicate, timeout)
    monkeypatch.setattr(transcription._backend_condition, "wait_for", wait_for)
    try:
        previous.begin_turn()
        previous.append_frame_16k(np.array([1], dtype=np.int16))
        old = previous.commit()
        assert backend.started[0].wait(2)
        previous.begin_turn()
        previous.append_frame_16k(np.array([2], dtype=np.int16))
        abandoned = previous.commit()
        previous.close(abort=True)

        following.begin_turn()
        following.append_frame_16k(np.array([3], dtype=np.int16))
        new = following.commit()
        assert second_waiting.wait(2)
        assert len(backend.segments) == 1
        assert backend.in_commit and not new.done()

        backend.releases[0].set()
        assert old.result(timeout=2).text == "old"
        assert new.result(timeout=2).text == "new"
        assert abandoned.cancelled()
        assert [[int(frame[0]) for frame in segment] for segment in backend.segments] == [[1], [3]]
    finally:
        backend.releases[0].set()
        previous.close(abort=True)
        following.close(abort=True)
    assert not previous._thread.is_alive()
    assert not following._thread.is_alive()


def test_aborting_a_backend_waiter_does_not_wait_for_previous_inference(monkeypatch):
    import runtime.turn_transcription as transcription
    backend = _Backend(["old"], blocked=[0])
    previous = SerialTranscriber(backend)
    waiting = SerialTranscriber(backend)
    waiter_entered = threading.Event()
    original_wait = transcription._backend_condition.wait_for
    wait_calls = []
    def wait_for(predicate, timeout=None):
        wait_calls.append(threading.get_ident())
        if len(wait_calls) == 2:
            waiter_entered.set()
        return original_wait(predicate, timeout)
    monkeypatch.setattr(transcription._backend_condition, "wait_for", wait_for)
    try:
        previous.begin_turn()
        previous.append_frame_16k(np.array([1], dtype=np.int16))
        previous.commit()
        assert backend.started[0].wait(2)
        waiting.begin_turn()
        waiting.append_frame_16k(np.array([2], dtype=np.int16))
        canceled = waiting.commit()
        assert waiter_entered.wait(2)
        waiting.close(abort=True)
        waiting._thread.join(timeout=0.5)
        assert not waiting._thread.is_alive(), "aborted waiter leaked until unrelated inference finishes"
        assert canceled.cancelled()
        assert backend.in_commit
        assert len(backend.segments) == 1
    finally:
        backend.releases[0].set()
        previous.close(abort=True)
        waiting.close(abort=True)


@pytest.mark.parametrize("method", ["begin_turn", "append_frame_16k", "commit"])
def test_closed_transcriber_rejects_new_work(method):
    worker = SerialTranscriber(_Backend(["unused"]))
    worker.close()
    with pytest.raises(RuntimeError, match="closed"):
        getattr(worker, method)(*([np.array([1], dtype=np.int16)] if method == "append_frame_16k" else []))


@pytest.mark.parametrize("text,expected", [("Let me think...", 2.0), ("Open it and.", 2.0),
    ("Open the page.", 0.81), ("Yes.", 0.81), ("", 0.81), ("I already considered that.", 0.81),
    # A question is finished even when it ends on a small word.
    ("What are you up to?", 0.81), ("Who is it for?", 0.81), ("What is it about?", 0.81), ("What is it for.", 2.0)])
def test_thinking_grace_is_text_specific(text, expected):
    assert thinking_pause_seconds(text, ordinary=0.81, extended=2.0) == expected


def test_segment_join_preserves_legitimate_repetition_and_skips_empty_results():
    assert join_transcripts(["very,", "", " very useful. ", None]) == "very, very useful."
