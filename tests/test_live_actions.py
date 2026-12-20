"""Offline regressions for the first live assistant session failures."""
from types import SimpleNamespace

import pytest

from brains.chat import ChatResult, ToolCallRequest
from contracts import IntentResult, RuntimeState, Transcript
from nlu.parser import nlu_parse
from test_agent_turn import FakeBrain, _executor, _turn
from tools import builtins
from tools.executor import ToolExecutor
from tools.permissions import ToolPermissions
from tools.registry import ToolContext, ToolDefinition, ToolRegistry, ToolSchema
from tools.video import resolve_video, unwrap_search_redirect, youtube_video_url


VIDEO = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


@pytest.mark.parametrize("url", [VIDEO, "https://youtu.be/dQw4w9WgXcQ?t=3",
    "https://m.youtube.com/shorts/dQw4w9WgXcQ", "https://www.youtube.com/live/dQw4w9WgXcQ",
    "//duckduckgo.com/l/?uddg=https%3A%2F%2Fyoutu.be%2FdQw4w9WgXcQ", "www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.youtube.com%2Fwatch%3Fv%3DdQw4w9WgXcQ"])
def test_canonical_video_links(url):
    assert youtube_video_url(url) == VIDEO


@pytest.mark.parametrize("url", ["https://youtube.com/results?search_query=jokes", "https://youtube.com/@channel",
    "https://youtube.com.evil.example/watch?v=dQw4w9WgXcQ", "file:///watch?v=dQw4w9WgXcQ",
    "https://youtube.com/watch?v=short", "https://[broken"])
def test_non_video_urls_are_not_treated_as_watch_pages(url):
    assert youtube_video_url(url) is None


def test_video_search_opens_actual_result_without_download(monkeypatch):
    opened, searched = [], []
    monkeypatch.setattr(builtins, "webbrowser", SimpleNamespace(open=lambda url, **kw: opened.append(url) or True))
    monkeypatch.setattr(builtins, "_web_search", lambda args, ctx: searched.append(args) or {"results": [
        {"url": "https://youtube.com/results?search_query=jokes", "title": "Results"},
        {"url": VIDEO, "title": "A comedy clip"},
    ]})
    monkeypatch.setattr("tools.music.search_and_download", lambda *a: pytest.fail("Local playback must not download audio"))
    result = builtins._play_video({"query": "a funny video"}, ToolContext(user_prompt="play a video"))
    assert opened == [VIDEO]
    assert searched[0]["query"] == "a funny video site:youtube.com/watch"
    assert result == {"url": VIDEO, "title": "A comedy clip", "delivery": "browser"}
    summary = builtins._summarize_play_video(result)
    assert summary == "Opened A comedy clip in your browser."
    assert "playing" not in summary.lower()


def test_local_music_direct_url_uses_browser_and_no_search_or_download(monkeypatch):
    opened = []
    monkeypatch.setattr(builtins.webbrowser, "open", lambda url, **kw: opened.append(url) or True)
    monkeypatch.setattr(builtins, "_web_search", lambda *a: pytest.fail("Direct URL does not need search"))
    monkeypatch.setattr("tools.music.search_and_download", lambda *a: pytest.fail("No local audio downloader"))
    result = builtins._play_music({"query": VIDEO}, ToolContext(user_prompt="play it"))
    assert opened == [VIDEO]
    assert "path" not in result
    assert builtins._summarize_play_music(result).startswith("Opened")


def test_discord_video_returns_link_without_opening_host_browser(monkeypatch):
    monkeypatch.setattr(builtins.webbrowser, "open", lambda *a, **kw: pytest.fail("Do not open host browser for Discord video"))
    result = builtins._play_video({"query": VIDEO}, ToolContext(user_prompt="play it", surface="discord:123"))
    assert result["delivery"] == "link"
    assert VIDEO in builtins._summarize_play_video(result)


def test_video_with_no_actual_search_result_does_not_invent_a_url(monkeypatch):
    monkeypatch.setattr(builtins.webbrowser, "open", lambda *a, **kw: pytest.fail("No video result to open"))
    monkeypatch.setattr(builtins, "_web_search", lambda *a: {"results": [{"url": "https://youtube.com/@channel"}]})
    with pytest.raises(ValueError, match="video_not_found"):
        builtins._play_video({"query": "missing clip"}, ToolContext(user_prompt="play it"))


def test_web_search_results_carry_the_real_page_not_the_search_redirect():
    redirect = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fguide%3Fa%3D1%26b%3D2&amp;rut=abc123"
    page = (f'<a rel="nofollow" class="result__a" href="{redirect}">The <b>Guide</b></a>'
            '<a class="result__snippet" href="x">How it works</a>'
            '<a class="result__a" href="https://direct.example/page">Direct</a>')
    results = builtins._parse_duckduckgo_html(page, max_results=5)
    assert [r["url"] for r in results] == ["https://example.org/guide?a=1&b=2", "https://direct.example/page"]
    assert results[0]["title"] == "The Guide" and results[0]["snippet"] == "How it works"
    lite = f'<a rel="nofollow" class="result-link" href="{redirect}">Guide</a>'
    assert builtins._parse_duckduckgo_lite_html(lite, max_results=5) == [
        {"title": "Guide", "url": "https://example.org/guide?a=1&b=2"}]


@pytest.mark.parametrize("raw,expected", [
    ("//duckduckgo.com/l/?uddg=javascript%3Aalert(1)", "https://duckduckgo.com/l/?uddg=javascript%3Aalert(1)"),
    ("https://duckduckgo.com/l/?rut=abc", "https://duckduckgo.com/l/?rut=abc"),
    ("https://example.org/?uddg=https%3A%2F%2Fevil.example", "https://example.org/?uddg=https%3A%2F%2Fevil.example"),
    ("https://[broken", "https://[broken"),
])
def test_only_a_real_search_redirect_is_unwrapped(raw, expected):
    assert unwrap_search_redirect(raw) == expected


def test_results_page_becomes_a_search_for_actual_video():
    searched = []
    result = resolve_video("https://youtube.com/results?search_query=funny+cats", lambda args: searched.append(args) or {"results": [{"url": VIDEO}]})
    assert result["url"] == VIDEO
    assert searched[0]["query"] == "funny cats site:youtube.com/watch"


@pytest.mark.parametrize("query", ["AC/DC: Thunderstruck", "Queen: Bohemian Rhapsody"])
def test_colon_in_artist_or_title_is_a_search_query(query):
    calls = []
    assert resolve_video(query, lambda args: calls.append(args) or {"results": [{"url": VIDEO}]})["url"] == VIDEO
    assert calls[0]["query"] == query + " site:youtube.com/watch"


@pytest.mark.parametrize("query,error", [("https://[broken", "video_url_not_supported"),
    ("file:///secret.mp4", "video_url_not_supported"), ("javascript:alert(1)", "video_url_not_supported"),
    ("play a video", "media_query_needed"), ("some music", "media_query_needed")])
def test_missing_topic_and_invalid_urls_do_not_trigger_search(query, error):
    with pytest.raises(ValueError, match=error):
        resolve_video(query, lambda args: pytest.fail("No usable query to search"))


@pytest.mark.parametrize("text,expected", [
    ("I need you to quit.", "EXIT"), ("I want you to exit now, please.", "EXIT"),
    ("Rin, I'd like you to shut down.", "EXIT"), ("Please quit or go to sleep.", "SLEEP"),
    ("I need you to go to sleep.", "SLEEP"), ("Could you please sleep or quit?", "SLEEP"),
])
def test_spoken_lifecycle_requests_skip_the_model(tmp_path, text, expected):
    actions = nlu_parse(text, trace_id="live").actions
    assert [action.type for action in actions] == [expected]
    brain = FakeBrain()
    result, _, _ = _turn(tmp_path, text=text, brain=brain, nlu_actions=actions)
    assert result.should_exit is (expected == "EXIT")
    assert result.should_sleep is (expected == "SLEEP")
    assert not brain.calls


@pytest.mark.parametrize("text", ["I need you to quit smoking", "I don't want you to quit.",
    "Please don't go to sleep", "Should I quit or go to sleep?", "Explain 'I need you to quit'.",
    "I need you to quit the game and help me", "Please quit or read my notes"])
def test_lifecycle_matching_does_not_swallow_conversation(text):
    assert not {a.type for a in nlu_parse(text, trace_id="t").actions} & {"EXIT", "SLEEP"}


def test_joke_signoff_does_not_trigger_lookup_retry(tmp_path):
    joke = "Why did the scarecrow win an award? Because he was outstanding in his field. I'll see myself out."
    brain = FakeBrain(ChatResult(content=joke))
    result, _, spoken = _turn(tmp_path, text="Tell me a funny joke", brain=brain, tool_executor=_executor(tmp_path), allow_tools=True)
    assert result.reply == joke
    assert len(brain.calls) == 1
    assert " ".join(spoken) == joke


def _fake_tools(tmp_path, handlers):
    registry = ToolRegistry()
    for name, handler in handlers.items():
        registry.register(ToolDefinition(ToolSchema(name=name, description="Test", args_schema={"type": "object"},
                                                   side_effects=name != "web_search"), handler=handler, summarize=str))
    return ToolExecutor(registry=registry, permissions=ToolPermissions(allowed_read_roots={tmp_path}, allowed_write_roots={tmp_path}))


def test_identical_failure_is_not_executed_twice_and_final_round_can_open(tmp_path):
    attempts, opened = [], []
    def fail(args, ctx):
        attempts.append(args)
        raise ValueError("video_not_found")
    executor = _fake_tools(tmp_path, {"play_video": fail, "web_search": lambda a, c: {"url": VIDEO},
        "open_url": lambda a, c: opened.append(a["url"]) or "Opened the selected video."})
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("1", "play_video", {"query": "funny"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("2", "play_video", {"query": "funny"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("3", "web_search", {"query": "funny video"})]),
        ChatResult(content="Opening it now.", tool_calls=[ToolCallRequest("4", "open_url", {"url": VIDEO})]),
    )
    result, _, spoken = _turn(tmp_path, text="play a video", brain=brain, tool_executor=executor, allow_tools=True)
    assert attempts == [{"query": "funny"}]
    assert opened == [VIDEO]
    assert len(brain.calls) == 4
    assert "Opened the selected video." in result.reply
    assert "step limit" not in result.reply
    assert "Opening it now." not in spoken
    assert "Not retried" in brain.calls[2]["messages"][-1]["content"]


def test_failed_backend_is_removed_instead_of_retrying_changed_queries(tmp_path):
    attempts = []
    def fail(args, ctx):
        attempts.append(args)
        raise ValueError("no_results_or_download_failed")
    executor = _fake_tools(tmp_path, {"play_music": fail, "play_video": lambda a, c: "Opened a video page."})
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("1", "play_music", {"query": "funny"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("2", "play_music", {"query": "different funny"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("3", "play_video", {"query": "funny"})]),
        ChatResult(content="Opened a video page."),
    )
    result, _, _ = _turn(tmp_path, text="play a video", brain=brain, tool_executor=executor, allow_tools=True)
    assert len(attempts) == 1
    assert {spec["function"]["name"] for spec in brain.calls[1]["tools"]} == {"play_video"}
    assert result.reply == "Opened a video page."


def test_failed_action_does_not_end_with_an_unperformed_retry_promise(tmp_path):
    def fail(args, ctx):
        raise ValueError("open_failed")
    executor = _fake_tools(tmp_path, {"open_url": fail})
    brain = FakeBrain(
        ChatResult(content="I opened it!", tool_calls=[ToolCallRequest("1", "open_url", {"url": VIDEO})]),
        ChatResult(content="The browser failed. Let me try again."),
    )
    result, _, spoken = _turn(tmp_path, text="open this video", brain=brain, tool_executor=executor, allow_tools=True)
    assert "Let me try" not in result.reply
    assert "I opened it!" not in spoken
    assert "Let me try" not in " ".join(spoken)
    assert not result.actions_executed[0]["success"]


def test_unavailable_discord_audio_is_not_advertised(tmp_path, monkeypatch):
    monkeypatch.setattr("tools.music.audio_download_available", lambda: False)
    brain = FakeBrain(ChatResult(content="I can send a video link."))
    state = RuntimeState(user_id="u-agent-discord-media", stt_mode="local", chat_mode="local", reminder_surface="discord:123")
    _turn(tmp_path, text="play music", brain=brain, tool_executor=_executor(tmp_path), allow_tools=True, state=state)
    names = {spec["function"]["name"] for spec in brain.calls[0]["tools"]}
    assert "play_music" not in names
    assert "play_video" in names


def test_ordinary_conversation_still_streams_before_the_model_finishes(tmp_path):
    from brains.chat import ChatCallers
    from runtime.text_turn._agent import run_native_turn
    spoken = []
    def chat(messages, *, on_sentence, **kwargs):
        on_sentence("A normal conversation answer.")
        assert spoken == ["A normal conversation answer."]
        return ChatResult(content="A normal conversation answer.")
    run_native_turn(
        chat_callers=ChatCallers(local=chat, openai=lambda *a, **k: pytest.fail("No cloud call")),
        transcript=Transcript("t", "Tell me a joke", "Tell me a joke"), intent_result=IntentResult("t"),
        brain_knobs=SimpleNamespace(print_router_debug=False, fallback_to_cloud=False),
        state=RuntimeState(user_id="u-agent-live-stream", stt_mode="local", chat_mode="local"),
        context="", text_for_brain="Tell me a joke", trace_id="t", tool_executor=_executor(tmp_path),
        allow_tools=True, on_sentence=spoken.append, speak=spoken.append, actions_executed=[],
    )
    assert spoken == ["A normal conversation answer."]


def test_failed_read_can_be_retried_after_a_confirmed_write(tmp_path):
    executor = _executor(tmp_path)
    brain = FakeBrain(
        ChatResult(content="", tool_calls=[ToolCallRequest("read1", "read_file", {"path": "new.txt"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("write", "write_file", {"path": "new.txt", "content": "created"})]),
        ChatResult(content="", tool_calls=[ToolCallRequest("read2", "read_file", {"path": "new.txt"})]),
        ChatResult(content="Created and verified your note."),
    )
    _, state, _ = _turn(tmp_path, text="Read the note or create it if missing", brain=brain, tool_executor=executor, allow_tools=True)
    result, _, _ = _turn(tmp_path, text="yes", brain=brain, tool_executor=executor, allow_tools=True, state=state)
    assert [a["payload"]["name"] for a in result.actions_executed] == ["write_file", "read_file"]
    assert result.actions_executed[-1]["success"]
