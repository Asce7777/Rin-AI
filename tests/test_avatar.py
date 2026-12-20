"""Avatar reliability: playback clocks, interruption, stale events and reconnects.

No GUI, microphone, Azure, VTube Studio or personal configuration required.
"""
import io
import json
import math
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from avatar.commands import parse_command
from avatar.motion import Motion
from avatar.presentation import Presentation
from avatar.service import AvatarService
from avatar.settings import Settings
from avatar.transport import HostTransport
from avatar.vts import VTSClient, VTSAPIError, TokenStore
from audio import visemes


def test_mouth_uses_playback_time_and_never_the_speaking_label():
    clock = [100.0]
    motion = Motion(clock=lambda: clock[0], seed=2)
    motion.set_phase("speaking")
    assert motion.sample()["MouthOpen"] == 0
    motion.audio([(100.10, .7, -.4), (100.12, .5, .2)])
    clock[0] = 100.05
    assert motion.sample()["MouthOpen"] == 0  # synthesis/buffer runs ahead
    clock[0] = 100.11
    assert motion.sample()["MouthOpen"] > .2
    motion.cancel_audio()
    assert motion.sample()["MouthOpen"] == 0
    clock[0] = 100.13
    assert motion.sample()["MouthOpen"] == 0  # no interrupted vowel replay


def test_lost_audio_and_crashed_runtime_do_not_leave_a_talking_face():
    clock = [50.0]
    motion = Motion(clock=lambda: clock[0])
    motion.set_phase("processing")
    motion.audio([(50.0, .9, 0)])
    clock[0] += .03
    assert motion.sample()["MouthOpen"] > .1
    clock[0] += .1
    assert motion.sample()["MouthOpen"] == 0
    motion.audio([(49.0, .9, 0), (60, .9, 0)])
    assert not motion.frames
    motion.set_expression("amused", 1)
    clock[0] += 2
    for _ in range(10):
        clock[0] += .1
        frame = motion.sample()
    assert frame["MouthSmile"] < .6


def test_motion_stays_finite_smooth_and_blinks_without_unbounded_history():
    clock = [0.0]
    motion = Motion(clock=lambda: clock[0], seed=1)
    eye_values, max_step, previous = [], 0, None
    for _ in range(3600):
        clock[0] += 1 / 60
        frame = motion.sample()
        assert all(math.isfinite(value) for value in frame.values())
        eye_values.append(frame["EyeOpenLeft"])
        if previous:
            max_step = max(max_step, abs(frame["FaceAngleX"] - previous["FaceAngleX"]))
        previous = frame
    assert min(eye_values) < .2 and max(eye_values) > .8
    assert max_step < .15
    for i in range(1000):
        motion.audio([(clock[0] + i / 1000, .2, 0)])
    assert len(motion.frames) <= 240
    with pytest.raises(ValueError):
        motion.audio([(clock[0], float("nan"), 0)])


def test_hiyori_gain_compensates_for_the_bundled_rig_without_modifying_it():
    clock = [1.0]
    motion = Motion(clock=lambda: clock[0])
    motion.configure_model("hiyori")
    motion.audio([(1.0, 1.0, 0)])
    clock[0] += .06
    frame = motion.sample()
    assert frame["MouthOpen"] <= .4
    assert frame["EyeOpenLeft"] <= .61
    motion.configure_model("another-model")
    assert motion.eye_rest == .92 and motion.mouth_gain == 1


def test_spoken_acknowledgment_does_not_undo_the_expression_or_gesture_the_user_requested():
    clock = [1.0]
    motion = Motion(clock=lambda: clock[0])
    motion.set_expression("amused", 5)
    motion.set_gesture("shake")
    motion.set_expression("neutral", manual=False)
    motion.set_gesture("nod", manual=False)
    assert motion.expression == "amused" and motion.gesture == "shake"
    clock[0] += 6
    motion.set_expression("concerned", manual=False)
    motion.set_gesture("nod", manual=False)
    assert motion.expression == "concerned" and motion.gesture == "nod"


@pytest.mark.parametrize("text,expected", [
    ("Rin, please move to the bottom left.", {"action":"move", "position":"bottom-left"}),
    ("Could you move to the top right?", {"action":"move", "position":"top-right"}),
    ("Hide your avatar", {"action":"hide"}),
    ("come here", {"action":"activity", "name":"come"}),
    ("make your avatar 600 pixels tall", {"action":"resize", "height":600}),
    ("Why would you move to the bottom left?", None),
    ('Say "hide your avatar"', None),
    ("Move the browser to the bottom left", None),
    ("Move to bottom left and delete my files", None),
    ("make your avatar 9000 pixels tall", None),
])
def test_desktop_commands_are_explicit_and_do_not_capture_other_tasks(text, expected):
    assert parse_command(text) == expected


def test_rpc_correlates_requests_and_surfaces_renderer_errors():
    class Socket:
        def settimeout(self, timeout): pass
        def send(self, message): self.message = json.loads(message)
        def recv(self):
            if not hasattr(self, "skipped"):
                self.skipped = True
                return json.dumps({"requestID":"unrelated-event", "data":{"wrong": True}})
            return json.dumps({"requestID":self.message["requestID"], "data":{"active":True}})
        def close(self): pass
    socket = Socket()
    client = VTSClient(socket_factory=lambda *_a, **_k: socket)
    assert client.connect() == {"active":True}
    socket.recv = lambda: json.dumps({"requestID":socket.message["requestID"], "messageType":"APIError", "data":{"errorID":8,"message":"No model"}})
    with pytest.raises(VTSAPIError, match="No model"):
        client.request("CurrentModelRequest")
    client.close()


@pytest.mark.parametrize("url", ["ws://example.com:8001", "wss://127.0.0.1", "ws://user@localhost:8001", "http://127.0.0.1"])
def test_avatar_does_not_connect_to_remote_or_credentialed_endpoints(url):
    with pytest.raises(ValueError):
        VTSClient(url)


def test_tokens_use_windows_encryption_and_are_not_logged(tmp_path, monkeypatch, capsys):
    import win32crypt
    monkeypatch.setattr(win32crypt, "CryptProtectData", lambda data, *_: b"protected:" + data[::-1])
    monkeypatch.setattr(win32crypt, "CryptUnprotectData", lambda data, *_: ("", data[len(b"protected:"):][::-1]))
    store = TokenStore(tmp_path / "token.bin")
    store.save("very-secret-token")
    assert b"very-secret-token" not in store.path.read_bytes()
    assert store.load() == "very-secret-token"
    assert not capsys.readouterr().out
    store.path.write_bytes(b"corrupt")
    assert store.load() is None


def test_encrypted_token_from_another_windows_profile_is_treated_as_unavailable(tmp_path, monkeypatch):
    import win32crypt
    def reject(*_):
        raise Exception("Windows profile unavailable")
    monkeypatch.setattr(win32crypt, "CryptUnprotectData", reject)
    store = TokenStore(tmp_path / "token.bin")
    store.path.write_bytes(b"encrypted")
    assert store.load() is None


def test_ipc_rejects_unauthenticated_stale_and_reordered_animation():
    host = object.__new__(HostTransport)
    host.key, host.clients = "secret", {}
    host.service = SimpleNamespace(motion=Motion(), status=lambda:{"connected":True})
    host.presentation = Presentation()
    host.stop_event = threading.Event()
    packet = {"key":"wrong", "client":"one", "seq":1, "at":time.monotonic(), "kind":"phase", "data":{"phase":"processing"}}
    assert host.dispatch(packet) is None
    assert host.service.motion.phase == "idle"
    packet["key"] = "secret"
    packet["at"] -= 10
    host.dispatch(packet)
    assert host.service.motion.phase == "idle"
    packet["at"] = time.monotonic()
    host.dispatch(packet)
    assert host.service.motion.phase == "processing"
    packet["data"]["phase"] = "listening"
    host.dispatch(packet)
    assert host.service.motion.phase == "processing"  # duplicate rejected
    packet["seq"] = 2
    host.dispatch(packet)
    assert host.service.motion.phase == "listening"


def test_audio_cannot_overtake_a_control_request_while_its_socket_is_created(tmp_path, monkeypatch):
    from avatar import transport
    client = transport.AvatarClient(replace(Settings(), directory=tmp_path))
    client.socket.close()
    client.key = "test-key"
    sent = []
    class AudioSocket:
        def sendto(self, raw, address): sent.append(json.loads(raw))
        def close(self): pass
    client.socket = AudioSocket()
    class RPCSocket:
        def __init__(self):
            # Simulate a scheduler handoff to playback during socket creation.
            client.send("audio", {"frames":[]})
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def settimeout(self, timeout): pass
        def sendto(self, raw, address):
            self.packet = json.loads(raw)
            sent.append(self.packet)
        def recv(self, _): return json.dumps({"id":self.packet["id"],"ok":True,"data":{"connected":True}}).encode()
    monkeypatch.setattr(transport.socket, "socket", lambda *_a, **_k:RPCSocket())
    assert client.request()["connected"]
    assert [packet["seq"] for packet in sent] == sorted(packet["seq"] for packet in sent)
    assert sent[-1]["kind"] == "control"
    client.disconnect()


def test_renderer_reconnects_with_current_state_and_releases_sockets(tmp_path):
    clients, frames = [], []
    ready = threading.Event()
    class Client:
        def __init__(self, *_a, **_k):
            self.closed = False
            clients.append(self)
        def connect(self):
            if len(clients) == 1:
                raise ConnectionError("simulated disconnect")
        def authenticate(self, store): return True
        def close(self): self.closed = True
        def request(self, name, data=None):
            if name == "CurrentModelRequest": return {"modelLoaded":True, "modelName":"hiyori", "modelID":"m1"}
            if name == "InputParameterListRequest": return {"defaultParameters":[{"name":"MouthOpen", "min":0, "max":1}, {"name":"EyeOpenLeft","min":0,"max":1}]}
            if name == "InjectParameterDataRequest":
                frames.append(data)
                ready.set()
            return {}
    service = AvatarService(replace(Settings(), directory=tmp_path), client_factory=Client)
    service.motion.set_phase("listening")
    service.start()
    try:
        assert ready.wait(2)
        assert service.status()["connected"] and service.status()["model"] == "hiyori"
        assert service.motion.phase == "listening"
        assert all(p["id"] in {"MouthOpen","EyeOpenLeft"} and 0 <= p["value"] <= 1 for p in frames[-1]["parameterValues"])
    finally:
        service.stop()
    assert len(clients) == 2 and all(c.closed for c in clients)
    assert not service.thread.is_alive()


def test_azure_visemes_are_shifted_by_the_exact_trimmed_lead_and_cache_is_bounded(tmp_path):
    from audio.azure_tts import _write_trimmed_wav
    rate = 16000
    samples = np.concatenate((np.zeros(3200), np.ones(3200) * .1, np.zeros(8000)))
    data = io.BytesIO()
    sf.write(data, samples, rate, format="WAV", subtype="PCM_16")
    removed = _write_trimmed_wav(data.getvalue(), tmp_path / "clip.wav")
    assert removed == pytest.approx(.16)
    visemes.remember("clip", [(0.2, 2), (.3, 21)], removed)
    events = visemes.get("clip")
    assert events[0][0] == pytest.approx(.04)
    assert visemes.shape_at(events, .05)[0] > .5
    assert visemes.shape_at(events, .16)[0] == 0
    for i in range(200):
        visemes.remember(f"clip{i}", [(0, 1)])
    assert len(visemes._clips) <= visemes.MAX_CLIPS
    assert not visemes.get("clip")


def test_synthesizer_callbacks_disconnect_before_the_pool_can_reuse_it(tmp_path, monkeypatch):
    import azure.cognitiveservices.speech as sdk
    from audio import azure_tts
    class Signal:
        handler = None
        def connect(self, handler): self.handler = handler
        def disconnect(self, handler):
            assert handler == self.handler
            self.handler = None
    data = io.BytesIO()
    sf.write(data, np.ones(1600) * .1, 16000, format="WAV")
    signal = Signal()
    class Synth:
        viseme_received = signal
        def speak_text_async(self, text):
            signal.handler(SimpleNamespace(audio_offset=100000, viseme_id=2))
            return SimpleNamespace(get=lambda:SimpleNamespace(reason=sdk.ResultReason.SynthesizingAudioCompleted, audio_data=data.getvalue()))
    synth, cfg, releases = Synth(), object(), []
    monkeypatch.setattr(azure_tts, "_acquire_synthesizer", lambda _:synth)
    def release(config, synthesizer):
        assert signal.handler is None
        releases.append(synthesizer)
    monkeypatch.setattr(azure_tts, "_release_synthesizer", release)
    path = azure_tts.synthesize_to_wav_file(cfg, "Hello", tmp_path, voice="test")
    assert len(visemes.get(path)) == 1
    assert releases == [synth]


def test_playback_schedules_mouth_at_output_latency_and_closes_after_device_drain(monkeypatch):
    from audio import playback
    from avatar import runtime
    frames, events = [], []
    avatar = SimpleNamespace(audio=lambda values:frames.extend(values), cancel_audio=lambda:events.append("mouth_closed"))
    monkeypatch.setattr(runtime, "_client", avatar)
    monkeypatch.setattr(playback.time, "monotonic", lambda:100.0)
    class Stream:
        latency = .08
        def __init__(self, **_): pass
        def start(self): pass
        def write(self, samples): events.append("write")
        def stop(self): events.append("device_drained")
        def close(self): events.append("device_closed")
        def abort(self): events.append("device_aborted")
    monkeypatch.setattr(playback.sd, "OutputStream", Stream)
    player = playback._ClipPlayer()
    assert player.play(np.ones((640,1), dtype=np.float32) * .1, 16000, None)
    player.finish()
    assert frames[0][0] == pytest.approx(100.08)
    assert [x[0] for x in frames] == sorted(x[0] for x in frames)
    assert events[-3:] == ["device_drained", "device_closed", "mouth_closed"]


def test_local_presentation_tool_rejects_discord_and_secret_files_stay_unreadable(tmp_path, monkeypatch):
    from tools.avatar_control import control
    from tools.registry import ToolContext
    from tools.permissions import is_path_allowed
    with pytest.raises(ValueError, match="local conversation"):
        control({"action":"hide"}, ToolContext(user_prompt="hide", surface="discord"))
    assert not is_path_allowed(tmp_path / ".avatar" / "host.bin", {tmp_path})
    assert not is_path_allowed(tmp_path / ".avatar" / "token.bin", {tmp_path})


def test_desktop_placement_handles_negative_monitor_coordinates_and_small_screens():
    from avatar.presentation import placement
    assert placement((-1920,0,0,1080), 300, 440, "bottom-left") == (-1904,640)
    assert placement((0,0,200,150), 300, 440, "cursor", (999,999)) == (0,0)


def test_briefings_and_reminders_use_shared_interruptible_playback(tmp_path, monkeypatch):
    from tts_backend import TTS
    from audio import playback
    tts = TTS.__new__(TTS)
    tts._lock = threading.Lock()
    tts._synth, tts._playback_cancel = None, None
    path = tmp_path / "reminder.wav"
    seen = []
    def synthesize(text, tone_name=None):
        path.write_bytes(b"wav")
        return str(path)
    tts.synthesize_to_file = synthesize
    def play(filename, cancel_event=None):
        assert filename == str(path)
        seen.append(filename)
        assert not cancel_event.is_set()
        tts.stop()
        assert cancel_event.is_set()
    monkeypatch.setattr(playback, "play_wav", play)
    tts.speak("Reminder: take a break.")
    assert seen == [str(path)] and not path.exists()
    assert tts._playback_cancel is None


def test_cancelled_direct_synthesis_discards_its_late_clip_without_blocking_next_turn(tmp_path, monkeypatch):
    from tts_backend import TTS
    from audio import playback
    tts = TTS.__new__(TTS)
    tts._lock = threading.Lock()
    tts._synth, tts._playback_cancel = None, None
    started, release, cleaned = threading.Event(), threading.Event(), threading.Event()
    path = tmp_path / "late.wav"
    def synthesize(text, tone_name=None):
        started.set()
        assert release.wait(2)
        path.write_bytes(b"late")
        return str(path)
    tts.synthesize_to_file = synthesize
    monkeypatch.setattr(playback, "play_wav", lambda *_a, **_k:pytest.fail("Cancelled reminder spoke"))
    thread = threading.Thread(target=tts.speak, args=("Wait for synthesis",))
    thread.start()
    try:
        assert started.wait(1)
        tts.stop()
        thread.join(.3)
        assert not thread.is_alive()
    finally:
        release.set()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        if path.exists():
            break
        time.sleep(.001)
    # Give the synthesizer's finally path a chance to remove its cancelled output.
    time.sleep(.02)
    assert not path.exists()
