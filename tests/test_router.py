from contracts import IntentResult, RuntimeState, Transcript
from brains.router import decide_route


def test_router_forced_cloud():
    transcript = Transcript(trace_id="t1", raw_text="hi", normalized_text="hi")
    intent = IntentResult(trace_id="t1", name="chat")
    state = RuntimeState(user_id="u1", stt_mode="local", chat_mode="cloud")
    decision = decide_route(
        transcript,
        intent,
        force_openai_words=[],
        local_max_chars=100,
        state=state,
    )
    assert decision.route == "OPENAI"


def test_router_keyword_forces_openai():
    transcript = Transcript(trace_id="t2", raw_text="explain this", normalized_text="explain this")
    intent = IntentResult(trace_id="t2", name="chat")
    state = RuntimeState(user_id="u1", stt_mode="local", chat_mode="auto")
    decision = decide_route(
        transcript,
        intent,
        force_openai_words=["explain"],
        local_max_chars=100,
        state=state,
    )
    assert decision.route == "OPENAI"


def test_router_length_forces_openai():
    transcript = Transcript(trace_id="t3", raw_text="a" * 200, normalized_text="a" * 200)
    intent = IntentResult(trace_id="t3", name="chat")
    state = RuntimeState(user_id="u1", stt_mode="local", chat_mode="auto")
    decision = decide_route(
        transcript,
        intent,
        force_openai_words=[],
        local_max_chars=50,
        state=state,
    )
    assert decision.route == "OPENAI"
