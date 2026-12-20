"""A typed conversation with Rin on this computer: her brain, memory and tools, no microphone.

The Control Center's Chat page starts this as a worker process and talks to it
over its standard streams. Each line in is one JSON message; each line out
that starts with ``[CHAT_EVENT] `` is one event for the page, and everything else is
ordinary log output for the Activity view.

    in:   {"text": "what's the weather"}        a message from the user
          {"cmd": "voice", "running": true}     the voice session started/stopped
          {"cmd": "stop", "unload": true}       finish up and exit
    out:  [CHAT_EVENT] ready {}
          [CHAT_EVENT] thinking {}
          [CHAT_EVENT] reply {"text": "...", "source": "local"}
          [CHAT_EVENT] notice {"text": "Hey, reminder: ..."}
          [CHAT_EVENT] error {"text": "..."}

The person typing is the owner of this computer, so the same turn pipeline as
voice and Discord runs with the owner's identity, written (not spoken) output,
and reminders that are delivered on this computer.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "[CHAT_EVENT] "
MAX_MESSAGE_CHARS = 8000


def _print_event(kind: str, payload: Dict[str, Any]) -> None:
    print(PREFIX + kind + " " + json.dumps(payload, ensure_ascii=False), flush=True)


class ChatSession:
    """One process-long typed conversation. ``emit(kind, payload)`` reports to the page."""

    def __init__(self, *, root: Path = ROOT, emit: Callable[[str, Dict[str, Any]], None] = _print_event) -> None:
        import config
        from brains.bootstrap import build_brain_knobs_from_config, vision_ollama_config
        from brains.local_brain import OllamaConfig
        from brains.ollama_coordinator import OllamaCoordinator
        from brains.orchestrator import build_brain_callers, build_chat_callers
        from contracts import RuntimeState
        from memory import get_memory_store
        from runtime.agenda import get_reminder_store
        from runtime.background import get_background_scheduler
        from runtime.briefing import set_briefing_sources
        from runtime.identity import IdentityMap
        from runtime.mood import MoodState, load_mood
        from runtime.ollama_warmup import make_ollama_warmup
        from tools.bootstrap import build_tool_executor

        self.root = Path(root)
        self.emit = emit
        self.config = config
        self.stop_event = threading.Event()
        self.voice_running = False
        self.busy = threading.Event()

        identity = IdentityMap(config.MEMORY_SQLITE_PATH, legacy_json_path=config.IDENTITY_MAP_PATH)
        self.state = RuntimeState(
            user_id=identity.resolve(transport="local", local_voice_id=config.DEFAULT_USER_ID),
            stt_mode=config.DEFAULT_STT_MODE,
            chat_mode=config.DEFAULT_CHAT_MODE,
            memory_write_enabled=config.MEMORY_WRITE_ENABLED,
            memory_read_enabled=config.MEMORY_READ_ENABLED,
            response_mode="text",
        )
        self.mem_store = get_memory_store(
            backend=config.MEMORY_BACKEND, root_dir=config.MEMORY_DB_DIR, sqlite_path=config.MEMORY_SQLITE_PATH)
        self.reminders = get_reminder_store()
        set_briefing_sources(mem_store=self.mem_store)
        try:
            self.mood = load_mood(self.mem_store._conn)  # type: ignore[attr-defined]
        except Exception:
            self.mood = MoodState(last_updated=time.time())

        self.tool_executor = build_tool_executor(workspace_root=self.root)
        self.knobs = build_brain_knobs_from_config()
        (self.call_local, self.call_openai, self.call_local_stream,
         self.call_openai_stream, _vision) = build_brain_callers(knobs=self.knobs)
        self.chat_callers = build_chat_callers(knobs=self.knobs) if config.NATIVE_TOOLS_ENABLED else None

        # Voice may be using the same local model. This process therefore never
        # unloads it at exit on its own: the app says whether that is safe.
        self.coordinator = OllamaCoordinator()
        self._chat_cfg = OllamaConfig(
            host=config.OLLAMA_HOST, model=config.LOCAL_MODEL_NAME, auto_start=config.OLLAMA_AUTO_START,
            auto_pull=config.OLLAMA_AUTO_PULL, keep_alive=config.OLLAMA_KEEP_ALIVE or None,
            num_ctx=config.OLLAMA_NUM_CTX)
        self.coordinator.register_process_lifecycle(
            self._chat_cfg, extra_unload_configs=[vision_ollama_config()], register_atexit=False)
        get_background_scheduler().set_coordinator(self.coordinator)
        self._warm_lock = threading.Lock()
        self._warm = make_ollama_warmup(
            coordinator=self.coordinator, warm_lock=self._warm_lock,
            call_local=self.call_local, stop_event=self.stop_event)

        self.sentinel = None
        if config.SENTINEL_ENABLED:
            from runtime.sentinel import Sentinel
            self.sentinel = Sentinel(root=self.root, meta_store=self.reminders)
        self.room = None                # her room camera's measurements, once start_background has run

    # -- background ----------------------------------------------------------

    def start_background(self) -> None:
        """Warm the model, deliver reminders and alerts as notices, and free the GPU when idle."""
        from runtime.agenda import agenda_loop
        from runtime.room_camera import start_room_awareness
        # A typed conversation gets the line about the room. What the camera notices is said aloud
        # by the voice session; here it would be a taskbar flash each time somebody walks in.
        self.room = start_room_awareness(self.stop_event, speak=False)
        threading.Thread(target=self._warm, kwargs={"reason": "chat"}, daemon=True, name="chat-warmup").start()
        threading.Thread(
            target=agenda_loop,
            kwargs=dict(
                reminder_store=self.reminders, mem_store=None,
                get_user_id_fn=lambda: self.state.user_id,
                speak_fn=self._notice,
                is_sleeping_fn=lambda: False,
                is_speaking_fn=self._agenda_should_wait,
                stop_event=self.stop_event,
                sentinel=self.sentinel,
            ),
            daemon=True, name="chat-agenda",
        ).start()
        idle = int(self.config.OLLAMA_IDLE_UNLOAD_SECONDS)
        if idle > 0:
            threading.Thread(target=self._idle_unload_loop, args=(float(idle),), daemon=True, name="chat-idle").start()

    def _agenda_should_wait(self) -> bool:
        """Hold reminders and alerts back mid-reply, and for as long as a voice session is running.

        Voice polls the same reminders and says them aloud; if this process took one first it
        would only be a line in the Chat transcript and never be spoken. Whatever is due stays
        due, so it is delivered here if the voice session ends without having said it.
        """
        return self.busy.is_set() or self.voice_running

    def _notice(self, text: str) -> bool:
        if self.stop_event.is_set():
            return False
        self.emit("notice", {"text": text})
        from runtime import unprompted
        unprompted.note(text)           # so a typed reply to it makes sense to the model
        return True

    def _idle_unload_loop(self, idle_seconds: float) -> None:
        from brains.local_brain import unload_model
        while not self.stop_event.wait(10.0):
            if (self.voice_running or self.busy.is_set() or self._warm_lock.locked()
                    or not self.coordinator.model_loaded or self.coordinator.idle_seconds < idle_seconds):
                continue
            try:
                unload_model(self._chat_cfg)
                print("[CHAT] local model unloaded after idle time", flush=True)
            except Exception as error:
                print(f"[CHAT] idle unload failed: {error}", flush=True)
            finally:
                self.coordinator.mark_unloaded()

    # -- turns ---------------------------------------------------------------

    def reply_to(self, text: str) -> Dict[str, Any]:
        """Run one typed turn and return ``{"text", "source"}``."""
        from nlu.parser import nlu_parse
        from runtime.identity import is_protected_user
        from runtime.mood import save_mood
        from runtime.conversation_manager import detect_emotional_tone
        from runtime.text_turn import process_text_turn

        text = (text or "").strip()[:MAX_MESSAGE_CHARS]
        if not text:
            raise ValueError("empty message")
        self.busy.set()
        self.coordinator.user_turn_start()
        try:
            try:
                self.state.mood_hint = self.mood.get_mood_instruction() or None
            except Exception:
                self.state.mood_hint = None
            self.state.room_context = self.room.line() if self.room is not None else None
            result = process_text_turn(
                text=text,
                state=self.state,
                mem_store=self.mem_store,
                tool_executor=self.tool_executor,
                voice_store=None,
                voice_recognizer=None,
                brain_knobs=self.knobs,
                call_local=self.call_local,
                call_openai=self.call_openai,
                call_local_stream=self.call_local_stream,
                call_openai_stream=self.call_openai_stream,
                stt=None,
                tts=None,
                allow_tools_for_user=is_protected_user,
                set_stt_callback=None,
                allow_voice_enroll=False,
                nlu_parse_fn=nlu_parse,
                chat_callers=self.chat_callers,
                response_mode="text",
                reminder_surface="local",
            )
            try:
                self.mood.update_from_interaction(detect_emotional_tone(text))
                if result.allow_persistence:
                    save_mood(self.mem_store._conn, self.mood)  # type: ignore[attr-defined]
            except Exception:
                pass
            return {"text": result.reply, "source": result.brain_source or "local"}
        finally:
            self.coordinator.user_turn_end()
            self.busy.clear()

    def handle(self, message: Dict[str, Any]) -> bool:
        """Act on one message from the page. Returns False when the session should end."""
        command = message.get("cmd")
        if command == "stop":
            self.shutdown(unload=bool(message.get("unload", True)))
            return False
        if command == "voice":
            self.voice_running = bool(message.get("running"))
            return True
        text = message.get("text")
        if not isinstance(text, str) or not text.strip():
            return True
        self.emit("thinking", {})
        try:
            self.emit("reply", self.reply_to(text))
        except Exception as error:
            print(f"[CHAT] turn failed: {type(error).__name__}: {error}", flush=True)
            self.emit("error", {"text": "That message hit an error on my side. The details are in Activity."})
        return True

    def shutdown(self, *, unload: bool) -> None:
        """Stop background work and, when asked, release the model from the GPU.

        Safe to call while a reply is still being generated: that reply is
        abandoned, and the unload request takes effect once Ollama finishes it.
        """
        from runtime.background import get_background_scheduler
        self.stop_event.set()
        if not self.busy.is_set():
            try:
                get_background_scheduler().flush(timeout=8.0)
            except Exception as error:
                print(f"[CHAT] background flush failed: {error}", flush=True)
        if unload and not self.voice_running:
            self.coordinator.unload_all()


def main(stream=None) -> int:
    """Serve the Chat page until its pipe closes or it asks to stop.

    Typed messages are answered one at a time on their own thread, so a stop
    request (or the app disappearing) is acted on at once even mid-reply.
    """
    import os
    import queue
    stream = stream if stream is not None else sys.stdin
    if not os.getenv("PYTHON_DOTENV_DISABLED"):
        try:
            from dotenv import load_dotenv
            load_dotenv(ROOT / ".env")
        except ImportError:
            pass
    session = ChatSession()
    session.start_background()
    turns: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()

    def answer_in_order() -> None:
        while True:
            message = turns.get()
            if message is None:
                return
            session.handle(message)

    threading.Thread(target=answer_in_order, daemon=True, name="chat-turns").start()
    _print_event("ready", {"user": session.state.user_id, "model": session.config.LOCAL_MODEL_NAME})
    for line in stream:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict):
            continue
        if message.get("cmd"):
            if not session.handle(message):
                return 0
        else:
            turns.put(message)
    # The pipe closed without a stop message: the app is gone, so release the GPU.
    session.shutdown(unload=True)
    return 0
