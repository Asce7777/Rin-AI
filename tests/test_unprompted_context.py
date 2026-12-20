"""What Rin says unasked reaches the model with the next turn, and a dead Ollama is noticed at once."""
import urllib.error

import pytest

from contracts import RuntimeState
from runtime import unprompted
from runtime.text_turn._core import runtime_context


@pytest.fixture(autouse=True)
def fresh():
    unprompted.clear()
    yield
    unprompted.clear()


def test_a_line_she_said_unasked_is_shown_to_the_model_on_the_next_turn():
    state = RuntimeState(user_id="nathan", stt_mode="local")
    assert "unprompted" not in runtime_context(state)
    unprompted.note("By the way - how did the interview go?")
    context = runtime_context(state)
    assert "You said these unprompted" in context and '(just now) "By the way - how did the interview go?"' in context


def test_old_remarks_fade_and_only_the_last_few_are_kept():
    for number in range(6):
        unprompted.note(f"remark {number}")
    assert [text for _, text in unprompted.recent()] == ["remark 2", "remark 3", "remark 4", "remark 5"]
    later = __import__("time").time() + unprompted.KEEP_SECONDS + 1
    assert unprompted.recent(now=later) == []


def test_a_discord_conversation_is_not_told_what_was_said_aloud_at_the_desk():
    unprompted.note("Your GPU is running hot.")
    state = RuntimeState(user_id="nathan", stt_mode="local")
    state.reminder_surface = "discord:123"
    assert "unprompted" not in runtime_context(state)


def test_a_refused_connection_forgets_that_ollama_was_alive(monkeypatch):
    from brains import local_brain
    cfg = local_brain.OllamaConfig(host="http://127.0.0.1:11434", model="test-model")
    local_brain._health_cache_set(cfg.host)
    assert local_brain._health_cache_hit(cfg.host)

    def refused(*args, **kwargs):
        raise urllib.error.URLError(ConnectionRefusedError(10061, "refused"))
    monkeypatch.setattr(local_brain, "open_ollama", refused)
    monkeypatch.setattr(local_brain, "ensure_server_running", lambda cfg: None)
    with pytest.raises(OSError):
        local_brain.chat(cfg, "hello", "system")
    # The next call checks the server (and restarts it) instead of trusting the old "alive" mark.
    assert not local_brain._health_cache_hit(cfg.host)
