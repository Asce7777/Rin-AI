import base64
import io
import threading
import time

from PIL import Image

import config
from audio import reactions
from brains import local_brain
from brains.bootstrap import vision_ollama_config
from brains.local_brain import OllamaConfig, encode_image_b64
from brains.ollama_coordinator import OllamaCoordinator
from runtime import screen_awareness
from runtime.conversation_manager import EmotionalTone


def test_vision_model_loads_with_capped_context_and_finite_keep_alive():
    cfg = vision_ollama_config()
    assert cfg.model == config.LOCAL_VISION_MODEL
    assert cfg.num_ctx == config.OLLAMA_VISION_NUM_CTX > 0
    assert cfg.keep_alive == config.OLLAMA_VISION_KEEP_ALIVE
    assert cfg.keep_alive not in (None, "", "-1", -1)
    assert cfg.max_image_side == config.VISION_MAX_IMAGE_SIDE > 0


def test_4k_screenshot_is_downscaled_before_vision(tmp_path):
    big = tmp_path / "4k.png"
    Image.new("RGB", (3840, 2160), (10, 20, 30)).save(big)
    sent = Image.open(io.BytesIO(base64.b64decode(encode_image_b64(str(big), 1920))))
    assert sent.size == (1920, 1080)

    small = tmp_path / "small.png"
    Image.new("RGB", (800, 600)).save(small)
    assert base64.b64decode(encode_image_b64(str(small), 1920)) == small.read_bytes()


def test_unload_all_unloads_vision_even_after_chat_model_idle_unload(monkeypatch):
    unloaded = []
    monkeypatch.setattr(local_brain, "unload_model", lambda c: unloaded.append(c.model))
    coord = OllamaCoordinator()
    host = "http://127.0.0.1:11434"
    coord.register_process_lifecycle(
        OllamaConfig(host=host, model="chat-model"),
        extra_unload_configs=[OllamaConfig(host=host, model="vision-model")],
        register_atexit=False,
    )
    coord.mark_unloaded()  # idle monitor already dropped the chat model
    coord.unload_all()
    assert unloaded == ["chat-model", "vision-model"]
    assert not coord.model_loaded


def test_in_flight_screen_vision_call_is_abandoned_on_shutdown(monkeypatch):
    monkeypatch.setattr(local_brain, "ensure_server_running", lambda cfg: None)
    monkeypatch.setattr(local_brain, "vision_chat", lambda *a, **k: time.sleep(5) or "late")
    stop = threading.Event()
    out = {}

    def _run():
        out["text"] = screen_awareness._analyze_local(
            "unused.png", prompt="p", model="m", host="http://127.0.0.1:11434",
            cancel_event=threading.Event(), stop_event=stop,
        )

    t = threading.Thread(target=_run)
    t.start()
    time.sleep(0.2)
    stop.set()
    t.join(timeout=2.0)
    assert not t.is_alive()
    assert out["text"] == ""


def test_reactions_never_sound_confused_or_annoyed(monkeypatch):
    phrases = {p for ps in reactions.REACTIONS.values() for p in ps}
    assert not phrases & {"wait what?", "huh", "no way!", "ugh", "oh come on", "yikes"}
    assert reactions.REACTIONS[EmotionalTone.CURIOUS] == ["hmm"]
    assert reactions.REACTION_CHANCE[EmotionalTone.CURIOUS] < 0.2

    monkeypatch.setattr(reactions.random, "random", lambda: 0.0)  # would always play
    for tone in (EmotionalTone.FRUSTRATED, EmotionalTone.NEUTRAL, EmotionalTone.SERIOUS):
        assert reactions.get_reaction_sound(tone) is None
