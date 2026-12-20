"""Typed chat with Rin, her persona prompt, and speaking up unasked — no model, mic or worker process."""
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from brains import prompts
from brains.prompts import PERSONA_BRIEF, rin_system_prompt, rin_system_prompt_native
from rin_app import chat as chat_module
from rin_app import settings as preferences
from rin_app.chat import ChatController
from runtime import chat_session, spontaneous
from runtime.conversation_manager import GroupConversationContext
from runtime.mood import MoodState
from runtime.screen_awareness import ScreenContext


# ---------------------------------------------------------------------------
# Chat controller (the app side)
# ---------------------------------------------------------------------------

class FakeChatWorker:
    def __init__(self, mode, *, env, root, on_line, interactive=False):
        self.mode, self.env, self.interactive, self.on_line = mode, dict(env), interactive, on_line
        self.sent, self.returncode = [], None
        self.terminated = self.released = 0
        self.accepting = True

    def send(self, line):
        if not self.accepting or self.returncode is not None:
            return False
        self.sent.append(json.loads(line))
        return True

    def emit(self, kind, payload=None):
        self.on_line(chat_module.PREFIX + kind + " " + json.dumps(payload or {}))

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated += 1
        self.returncode = -9

    def release(self):
        self.released += 1


@pytest.fixture(scope="module")
def app():
    instance = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    instance.setQuitOnLastWindowClosed(False)
    return instance


@pytest.fixture
def chat(app, tmp_path, monkeypatch):
    monkeypatch.setattr(preferences, "environment_values", lambda root: {"OPENAI_API_KEY": "fake-key-for-test"})
    workers, voice = [], {"running": False}

    def factory(mode, **kwargs):
        workers.append(FakeChatWorker(mode, **kwargs))
        return workers[-1]
    controller = ChatController(tmp_path, process_factory=factory, voice_running=lambda: voice["running"])
    harness = SimpleNamespace(controller=controller, workers=workers, voice=voice, app=app,
                              messages=[], states=[], logs=[], stopped=[])
    controller.message.connect(harness.messages.append)
    controller.changed.connect(harness.states.append)
    controller.log_line.connect(harness.logs.append)
    controller.stopped.connect(lambda: harness.stopped.append(True))
    yield harness
    controller.emergency_close()
    controller.deleteLater()
    app.processEvents()


def test_nothing_starts_until_a_message_is_sent_and_early_messages_wait_in_order(chat):
    controller = chat.controller
    assert not chat.workers and controller.snapshot()["status"] == "off"
    assert not controller.send("   ")                       # whitespace is not a message
    assert not chat.workers

    assert controller.send("first") and controller.send("second")
    worker = chat.workers[0]
    assert len(chat.workers) == 1 and worker.mode == "chat" and worker.interactive
    assert worker.env["RIN_SCREEN_AWARENESS_ENABLED"] == "0"   # typed chat never captures the screen on its own
    assert worker.sent == [] and controller.snapshot() == {**controller.snapshot(), "status": "starting", "waiting": 2}

    worker.emit("ready", {"user": "nathan"})
    chat.app.processEvents()
    assert [m for m in worker.sent if "text" in m] == [{"text": "first"}, {"text": "second"}]
    assert worker.sent[0] == {"cmd": "voice", "running": False}
    assert controller.snapshot()["status"] == "thinking"

    worker.emit("reply", {"text": "one", "source": "local"})
    chat.app.processEvents()
    assert controller.snapshot()["status"] == "thinking"    # the second answer is still owed
    worker.emit("reply", {"text": "two", "source": "local"})
    chat.app.processEvents()
    assert chat.messages == [{"role": "rin", "text": "one"}, {"role": "rin", "text": "two"}]
    assert controller.snapshot()["status"] == "ready" and controller.snapshot()["waiting"] == 0


def test_notices_errors_and_ordinary_log_lines_are_told_apart(chat):
    chat.controller.send("hello")
    worker = chat.workers[0]
    worker.emit("ready")
    worker.emit("notice", {"text": "Hey, reminder: stretch"})
    worker.emit("error", {"text": "That message hit an error on my side."})
    worker.on_line("[TOOLS] pc_status -> ok")
    worker.on_line("[CHAT_EVENT] reply not-json")            # malformed: logged, never shown as a reply
    chat.app.processEvents()
    assert chat.messages == [{"role": "notice", "text": "Hey, reminder: stretch"},
                             {"role": "error", "text": "That message hit an error on my side."}]
    assert "[Chat] [TOOLS] pc_status -> ok" in chat.logs and "[Chat] [CHAT_EVENT] reply not-json" in chat.logs
    assert chat.controller.snapshot()["status"] == "ready"


def test_ending_chat_frees_the_model_only_when_voice_is_not_using_it(chat):
    controller = chat.controller
    controller.send("hello")
    worker = chat.workers[0]
    worker.emit("ready")
    chat.app.processEvents()

    chat.voice["running"] = True
    controller.voice_changed(True)
    assert worker.sent[-1] == {"cmd": "voice", "running": True}
    assert controller.stop()
    assert worker.sent[-1] == {"cmd": "stop", "unload": False}   # voice still needs the model
    assert controller.snapshot()["status"] == "stopping" and not controller.send("too late")
    worker.returncode = 0
    controller._poll()
    assert controller.snapshot()["status"] == "off" and not controller.active
    assert worker.released == 1 and chat.stopped == [True]

    chat.voice["running"] = False
    controller.send("again")
    second = chat.workers[1]
    second.emit("ready")
    chat.app.processEvents()
    controller.stop()
    assert second.sent[-1] == {"cmd": "stop", "unload": True}


def test_a_worker_that_ignores_stop_is_terminated_after_the_grace_period(chat, monkeypatch):
    controller = chat.controller
    controller.send("hello")
    worker = chat.workers[0]
    worker.emit("ready")
    chat.app.processEvents()
    controller.stop()
    controller._poll()
    assert worker.terminated == 0 and controller.active
    monkeypatch.setattr(chat_module.time, "monotonic", lambda: controller._stop_deadline + 1)
    controller._poll()
    assert worker.terminated == 1 and not controller.active and controller.snapshot()["status"] == "off"


def test_a_crashed_worker_is_reported_and_the_next_message_restarts_it(chat):
    controller = chat.controller
    controller.send("are you there")
    worker = chat.workers[0]
    worker.emit("ready")
    chat.app.processEvents()
    worker.returncode = 3
    controller._poll()
    assert controller.snapshot()["status"] == "error" and "exit 3" in controller.snapshot()["detail"]
    assert chat.messages[-1]["role"] == "error" and "Send it again" in chat.messages[-1]["text"]
    assert controller.send("hello again") and len(chat.workers) == 2


def test_a_worker_that_cannot_start_is_an_error_not_a_hang(app, tmp_path, monkeypatch):
    monkeypatch.setattr(preferences, "environment_values", lambda root: {})

    def broken(mode, **kwargs):
        raise OSError("no interpreter")
    controller = ChatController(tmp_path, process_factory=broken)
    assert not controller.send("hello")
    assert controller.snapshot()["status"] == "error" and controller.snapshot()["waiting"] == 0
    controller.deleteLater()


# ---------------------------------------------------------------------------
# Chat session (the worker side)
# ---------------------------------------------------------------------------

def bare_session(replies=None):
    """A ChatSession with its message handling but none of the stores or models."""
    session = object.__new__(chat_session.ChatSession)
    session.events, session.shutdowns = [], []
    session.emit = lambda kind, payload: session.events.append((kind, payload))
    session.voice_running = False
    session.reply_to = lambda text: (replies or {}).get(text) or {"text": f"echo {text}", "source": "local"}
    session.shutdown = lambda *, unload: session.shutdowns.append(unload)
    return session


def test_session_answers_messages_tracks_voice_and_stops_on_request():
    session = bare_session()
    assert session.handle({"text": "hi"})
    assert session.events == [("thinking", {}), ("reply", {"text": "echo hi", "source": "local"})]
    assert session.handle({"text": "   "}) and session.handle({"unknown": 1}) and len(session.events) == 2
    assert session.handle({"cmd": "voice", "running": True}) and session.voice_running is True
    assert session.handle({"cmd": "stop", "unload": False}) is False
    assert session.shutdowns == [False]


def test_a_due_reminder_is_left_for_the_voice_session_to_say_and_shown_in_chat_once_voice_is_off(tmp_path, monkeypatch):
    from runtime import agenda
    store = agenda.ReminderStore(str(tmp_path / "reminders.db"))
    store.add_reminder(user_id="nathan", text="stretch", due_ts=10)
    monkeypatch.setattr(agenda, "CHECK_INTERVAL_SEC", 0.01)
    session = bare_session()
    session.reminders, session.sentinel = store, None
    session.state = SimpleNamespace(user_id="nathan")
    session.config = SimpleNamespace(OLLAMA_IDLE_UNLOAD_SECONDS=0)
    session.stop_event, session.busy = threading.Event(), threading.Event()
    session._warm = lambda reason: None
    session.busy.set()
    assert session._agenda_should_wait()                     # never in the middle of a reply
    session.busy.clear()
    assert not session._agenda_should_wait()
    session.handle({"cmd": "voice", "running": True})
    try:
        session.start_background()
        time.sleep(0.3)                                      # dozens of checks while voice is running
        assert session.events == [] and len(store.list_pending(user_id="nathan")) == 1
        session.handle({"cmd": "voice", "running": False})   # voice ended without saying it
        deadline = time.monotonic() + 5
        while not session.events and time.monotonic() < deadline:
            time.sleep(0.01)
        assert session.events == [("notice", {"text": "Hey, reminder: stretch"})]
    finally:
        session.stop_event.set()
        for thread in threading.enumerate():
            if thread.name == "chat-agenda":
                thread.join(3)
        store._conn.close()


def test_a_failed_turn_is_reported_without_ending_the_session(capsys):
    session = bare_session()

    def boom(text):
        raise RuntimeError("model fell over")
    session.reply_to = boom
    assert session.handle({"text": "hi"}) is True
    assert session.events[-1][0] == "error" and "Activity" in session.events[-1][1]["text"]
    assert "model fell over" in capsys.readouterr().out      # the detail goes to the log, not the bubble


def test_serving_reads_json_lines_and_releases_the_gpu_when_the_app_disappears(monkeypatch, capsys):
    created = []

    class Stub:
        def __init__(self):
            self.state = SimpleNamespace(user_id="nathan")
            self.config = SimpleNamespace(LOCAL_MODEL_NAME="rin-test")
            self.handled, self.shutdowns, self.background = [], [], 0
            created.append(self)

        def start_background(self):
            self.background += 1

        def handle(self, message):
            self.handled.append(message)
            return message.get("cmd") != "stop"

        def shutdown(self, *, unload):
            self.shutdowns.append(unload)

    monkeypatch.setattr(chat_session, "ChatSession", Stub)

    def until_answered(lines, count):
        """A pipe that stays open until the session has answered ``count`` messages."""
        yield from lines
        deadline = time.monotonic() + 5
        while len(created[-1].handled) < count and time.monotonic() < deadline:
            time.sleep(0.005)

    lines = ['{"text": "hi"}\n', "\n", "not json\n", "[1, 2]\n", '{"text": "again"}\n']
    assert chat_session.main(until_answered(lines, 2)) == 0
    session = created[0]
    assert session.background == 1 and session.handled == [{"text": "hi"}, {"text": "again"}]
    assert session.shutdowns == [True]                       # pipe closed without a stop: free the model
    ready = [line for line in capsys.readouterr().out.splitlines() if line.startswith(chat_session.PREFIX + "ready")]
    assert json.loads(ready[0].split(" ", 2)[2]) == {"user": "nathan", "model": "rin-test"}

    assert chat_session.main(iter(['{"cmd": "stop", "unload": false}\n', '{"text": "never read"}\n'])) == 0
    assert created[1].handled == [{"cmd": "stop", "unload": False}] and created[1].shutdowns == []


def test_stop_is_obeyed_at_once_even_while_a_reply_is_being_generated(monkeypatch):
    release, started, sessions = threading.Event(), threading.Event(), []

    class Slow:
        def __init__(self):
            self.state = SimpleNamespace(user_id="nathan")
            self.config = SimpleNamespace(LOCAL_MODEL_NAME="rin-test")
            self.stopped = []
            sessions.append(self)

        def start_background(self):
            pass

        def handle(self, message):
            if message.get("cmd") == "stop":
                self.stopped.append(message["unload"])
                return False
            started.set()
            release.wait(10)                                  # a long model reply
            return True

    monkeypatch.setattr(chat_session, "ChatSession", Slow)

    def pipe():
        yield '{"text": "write me an essay"}\n'
        assert started.wait(5)
        yield '{"cmd": "stop", "unload": true}\n'

    began = time.perf_counter()
    assert chat_session.main(pipe()) == 0
    assert time.perf_counter() - began < 3 and sessions[0].stopped == [True]
    release.set()


def test_the_real_worker_process_starts_answers_a_typed_message_and_stops_cleanly(tmp_path):
    """Launch ``rin_app.worker chat`` exactly as the app does. No model is contacted: the
    question is one Rin answers from her own runtime state."""
    import queue
    import subprocess
    import sys
    from pathlib import Path

    root = Path(chat_session.__file__).resolve().parents[1]
    env = {**os.environ, "PYTHON_DOTENV_DISABLED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
           "RIN_MEMORY_DB_DIR": str(tmp_path / "memory"), "RIN_MEMORY_SQLITE_PATH": str(tmp_path / "memory.db"),
           "RIN_TOOLS_AUDIT_DIR": str(tmp_path / "logs"), "RIN_IDENTITY_MAP_PATH": str(tmp_path / "identity.json"),
           "RIN_OLLAMA_WARMUP": "0", "RIN_OLLAMA_AUTO_START": "0", "RIN_OLLAMA_IDLE_UNLOAD_SECONDS": "0",
           "RIN_SENTINEL_ENABLED": "0", "RIN_CHAT_MODE": "local", "RIN_BRAIN_FALLBACK_TO_CLOUD": "0",
           "RIN_EXPERT_BACKEND": "off", "RIN_LOCAL_LLM": "rin-test-model", "RIN_TOOLS_ENABLED": "0"}
    process = subprocess.Popen([sys.executable, "-u", "-m", "rin_app.worker", "chat"], cwd=root, env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    lines: "queue.Queue[str]" = queue.Queue()
    seen = []

    def read():
        for raw in process.stdout:
            lines.put(raw.decode("utf-8", errors="replace").rstrip())
    threading.Thread(target=read, daemon=True).start()

    def event(kind, timeout=90):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                line = lines.get(timeout=0.2)
            except queue.Empty:
                assert process.poll() is None, "chat worker exited early:\n" + "\n".join(seen[-25:])
                continue
            seen.append(line)
            if line.startswith(chat_session.PREFIX + kind + " "):
                return json.loads(line[len(chat_session.PREFIX + kind) + 1:])
        raise AssertionError(f"no '{kind}' event from the chat worker:\n" + "\n".join(seen[-25:]))

    def send(message):
        process.stdin.write(json.dumps(message).encode("ascii") + b"\n")
        process.stdin.flush()

    try:
        process.stdin.write(b"START\n")
        process.stdin.flush()
        assert event("ready")["model"] == "rin-test-model"
        send({"cmd": "voice", "running": True})
        send({"text": "Which chat model are you using right now? ✓ café"})   # non-ASCII survives the pipe
        event("thinking")
        assert "rin-test-model" in event("reply")["text"]
        send({"cmd": "stop", "unload": False})
        assert process.wait(timeout=30) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.stdin.close()


def test_a_real_session_runs_a_typed_turn_as_the_owner_in_text_mode(monkeypatch, tmp_path):
    import config
    monkeypatch.setattr(config, "SENTINEL_ENABLED", False)
    monkeypatch.setattr(config, "NATIVE_TOOLS_ENABLED", False)
    session = chat_session.ChatSession(root=tmp_path, emit=lambda *_a: None)
    seen = {}

    def local(user_text, system_prompt, meta, **_kw):
        seen["system"], seen["user"] = system_prompt, user_text
        return "Typed and answered."
    session.call_local = session.call_openai = local
    session.call_local_stream = session.call_openai_stream = None
    session.state.chat_mode = "local"
    reply = session.reply_to("  what are you up to?  ")
    assert reply == {"text": "Typed and answered.", "source": "local"}
    assert "OUTPUT MODE: TEXT" in seen["system"] and "OUTPUT MODE: VOICE" not in seen["system"]
    assert session.state.response_mode == "text" and session.state.reminder_surface == "local"
    assert not session.busy.is_set() and not session.coordinator.user_interacting
    with pytest.raises(ValueError):
        session.reply_to("   ")
    session.shutdown(unload=False)


# ---------------------------------------------------------------------------
# Persona
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("builder", [rin_system_prompt, rin_system_prompt_native])
def test_persona_is_a_defined_character_who_is_also_a_capable_right_hand(builder, monkeypatch, tmp_path):
    monkeypatch.setenv("RIN_PERSONA_FILE", str(tmp_path / "absent.md"))
    prompt = builder()
    for trait in ("deadpan", "Self-aware about being an AI", "YOUR OWN TASTES", "WHEN THERE IS WORK TO DO",
                  "Anticipate", "BEING PRESENT"):
        assert trait in prompt
    # The character never licenses invention: grounding and truthful tool reporting stay.
    assert "Do NOT invent activities for yourself" in prompt
    assert "A pending confirmation is not success" in prompt
    assert "CREATOR'S NOTES" not in prompt


@pytest.mark.parametrize("builder", [rin_system_prompt, rin_system_prompt_native])
def test_owner_notes_refine_the_character_and_take_effect_without_a_restart(builder, monkeypatch, tmp_path):
    notes = tmp_path / "persona.md"
    monkeypatch.setenv("RIN_PERSONA_FILE", str(notes))
    before = builder()
    notes.write_text("Call me Captain. You are obsessed with lighthouses.\n", encoding="utf-8")
    after = builder()
    assert "YOUR CREATOR'S NOTES ON YOUR CHARACTER" in after and "obsessed with lighthouses" in after
    assert after.index("obsessed with lighthouses") < after.index("CONVERSATION AWARENESS")   # inside the persona layer
    notes.write_text("", encoding="utf-8")
    assert builder() == before


def test_native_prompt_teaches_the_new_abilities_without_listing_tools_that_do_not_exist():
    prompt = rin_system_prompt_native()
    for name in ("get_weather", "read_webpage", "pc_status", "window_control", "clipboard", "pc_power", "daily_briefing"):
        assert name in prompt
    assert "don't web-search the weather" in prompt


def test_side_prompts_share_the_same_voice():
    for side in (spontaneous._SYSTEM_PROMPT_SPONTANEOUS, spontaneous._SYSTEM_PROMPT_TOPIC_CALLBACK,
                 spontaneous._SYSTEM_PROMPT_MOMENT, spontaneous._SYSTEM_PROMPT_SCREEN,
                 spontaneous._SYSTEM_PROMPT_INNER_THOUGHT):
        assert side.startswith(PERSONA_BRIEF) and "Do NOT use ACTION lines" in side
    from runtime.conversation_manager import _continue_topic_prompt
    assert _continue_topic_prompt(0, pending_question=False).startswith(PERSONA_BRIEF)


# ---------------------------------------------------------------------------
# Presence: speaking up unasked
# ---------------------------------------------------------------------------

def run_spontaneous(monkeypatch, *, pick=lambda *_a, **_kw: None, ticks=3, silence=120.0, **kwargs):
    """Drive the loop for a few checks with the cooldown already elapsed."""
    monkeypatch.setattr(spontaneous, "_pick_remark", pick)
    context = GroupConversationContext()
    context.add_participant("nathan")
    context.record_speech("nathan", "ok")
    context.last_user_speech_at = context.last_rin_speech_at = time.time() - silence
    spoken, stop, remaining = [], threading.Event(), [ticks]

    def wait(_seconds):
        remaining[0] -= 1
        if remaining[0] < 0:
            stop.set()
        return stop.is_set()
    stop.wait = wait
    real_time = time.time
    monkeypatch.setattr(spontaneous.time, "time", lambda: real_time() + 10_000 * (ticks - remaining[0] + 1))
    monkeypatch.setattr(context, "silence_since_anyone", lambda: silence)
    spontaneous.spontaneous_loop(
        group_ctx=context, mood=MoodState(), call_local=kwargs.pop("call_local", lambda *a: ""),
        speak_fn=lambda text, tone: spoken.append(text) or True,
        is_sleeping_fn=lambda: False, is_speaking_fn=lambda: False, stop_event=stop, **kwargs)
    return spoken


def test_she_reacts_to_a_new_screen_once_and_says_nothing_about_a_stale_or_repeated_one(monkeypatch):
    monkeypatch.setattr(spontaneous.random, "random", lambda: 0.0)
    screen = ScreenContext(current_app="Blender", scene_description="A sculpt of a dragon head.",
                           last_analysis_time=time.time())
    monkeypatch.setattr(screen, "is_stale", lambda max_age_sec=60.0: False)
    asked = []

    def model(user_text, system_prompt, meta):
        asked.append((user_text, system_prompt))
        return "That dragon has seen things."
    spoken = run_spontaneous(monkeypatch, screen_fn=spontaneous.screen_source(screen), call_local=model, ticks=3,
                             pacing=spontaneous.Pacing(60.0, 0.0, 5))
    assert spoken == ["That dragon has seen things."]        # one analysis, one remark
    assert len(asked) == 1 and "A sculpt of a dragon head." in asked[0][0]
    assert asked[0][1] == spontaneous._SYSTEM_PROMPT_SCREEN and "private" in asked[0][1]

    stale = ScreenContext(scene_description="Old news", last_analysis_time=time.time() - 3600)
    assert spontaneous.screen_source(stale)() is None
    assert spontaneous.screen_source(ScreenContext())() is None


def test_an_empty_screen_reaction_falls_back_to_her_other_remarks(monkeypatch):
    monkeypatch.setattr(spontaneous.random, "random", lambda: 0.0)
    spoken = run_spontaneous(monkeypatch, pick=lambda *_a, **_kw: "So about that boss fight.",
                             screen_fn=lambda: "A banking page.", call_local=lambda *a: "", ticks=1)
    assert spoken == ["So about that boss fight."]


def test_pacing_sets_how_long_she_waits_and_how_much_she_says(monkeypatch):
    assert spontaneous.pacing_for("quiet") is None and spontaneous.pacing_for("nonsense") is None
    normal, chatty = spontaneous.pacing_for("normal"), spontaneous.pacing_for(" Chatty ")
    assert (normal.min_silence_sec, normal.cooldown_sec, normal.max_remarks_per_lull) == (60.0, 120.0, 2)
    assert chatty.min_silence_sec < normal.min_silence_sec and chatty.max_remarks_per_lull > normal.max_remarks_per_lull

    lines = iter(f"Remark {index}." for index in range(20))
    many = run_spontaneous(monkeypatch, pick=lambda *_a, **_kw: next(lines), ticks=8, pacing=chatty)
    assert len(many) == chatty.max_remarks_per_lull          # then she lets the lull be
    too_soon = run_spontaneous(monkeypatch, pick=lambda *_a, **_kw: "Hello?", ticks=4, silence=40.0, pacing=normal)
    assert too_soon == []
    assert run_spontaneous(monkeypatch, pick=lambda *_a, **_kw: "Hello?", ticks=2, silence=40.0, pacing=chatty) == ["Hello?"]


def test_chattiness_preference_is_validated_saved_and_passed_to_the_voice_session(tmp_path, monkeypatch):
    monkeypatch.setattr(preferences, "environment_values", lambda root: {"RIN_CHATTINESS": "quiet"})
    assert preferences.AppSettings().chattiness == "normal"
    assert preferences.AppSettings.from_mapping({"input_device": "", "stt_profile": "custom"}).chattiness == "normal"
    with pytest.raises(ValueError, match="Chattiness"):
        preferences.AppSettings.from_mapping({"chattiness": "loud"})
    chosen = preferences.AppSettings(chattiness="chatty")
    path = tmp_path / "settings.json"
    preferences.save_settings(chosen, path)
    assert preferences.load_settings(path, tmp_path) == chosen
    # The app's choice wins over a stale value in the environment file.
    assert preferences.runtime_environment(chosen, root=tmp_path)["RIN_CHATTINESS"] == "chatty"
