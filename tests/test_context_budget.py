import pytest

from brains.context_budget import SYNTHETIC_USER_KEY, estimate_prompt_tokens, fit_chat_history
from brains.chat import ToolCallRequest


def test_history_leaves_response_headroom_and_preserves_current_tool_chain():
    messages = [{"role": "system", "content": "System instructions."}]
    for i in range(8):
        messages += [{"role": "user", "content": f"Old question {i}."},
                     {"role": "assistant", "content": "A long old answer. " * 120}]
    current = [
        {"role": "user", "content": "Current question and runtime context."},
        {"role": "assistant", "content": "", "tool_calls": [ToolCallRequest("c1", "read_file", {"path": "note"})]},
        {"role": "tool", "tool_call_id": "c1", "content": "Current evidence."},
    ]
    messages += current
    original = list(messages)
    tools = [{"function": {"description": "Tool schema. " * 50}}]
    fitted = fit_chat_history(messages, tools, 4096)
    assert fitted[0] == messages[0]
    assert fitted[-3:] == current
    assert len(fitted) < len(messages)
    assert estimate_prompt_tokens(fitted, tools) <= 4096 - 1024 - 256
    assert messages == original


def test_oversized_current_request_is_reported_without_slicing_it():
    messages = [{"role": "system", "content": "Rules"}, {"role": "user", "content": "x" * 40000}]
    with pytest.raises(RuntimeError, match="context budget exceeded"):
        fit_chat_history(messages, None, 8192)
    assert len(messages[-1]["content"]) == 40000


def test_nudge_overflow_never_discards_the_request_it_continues():
    messages = [{"role": "system", "content": "Rules"},
                {"role": "user", "content": "x" * 10050}]
    assert fit_chat_history(messages, None, 4096) == messages
    messages += [{"role": "assistant", "content": "Let me check that for you."},
                 {"role": "user", "content": "(Go ahead and use the tool now instead of saying you will.)",
                  SYNTHETIC_USER_KEY: True}]
    with pytest.raises(RuntimeError, match="context budget exceeded"):
        fit_chat_history(messages, None, 4096)
    assert messages[1]["content"] == "x" * 10050


def test_trimming_removes_old_nudges_with_their_exchange_and_keeps_current_tools():
    system = {"role": "system", "content": "Rules"}
    old = [{"role": "user", "content": "Old task"},
           {"role": "assistant", "content": "Old answer " * 2000},
           {"role": "user", "content": "Old nudge", SYNTHETIC_USER_KEY: True},
           {"role": "assistant", "content": "Old task finished"}]
    current = [
        {"role": "user", "content": "Current task"},
        {"role": "assistant", "content": "Let me read it."},
        {"role": "user", "content": "Use the tool now", SYNTHETIC_USER_KEY: True},
        {"role": "assistant", "tool_calls": [ToolCallRequest("c", "read_file", {"path": "note"})]},
        {"role": "tool", "tool_call_id": "c", "content": "Evidence"},
    ]
    assert fit_chat_history([system] + old + current, None, 4096) == [system] + current


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_provider_serializers_strip_internal_turn_metadata(provider):
    import json
    from brains.local_brain import _to_ollama_messages
    from brains.openai_brain import _to_openai_messages

    convert = _to_ollama_messages if provider == "ollama" else _to_openai_messages
    messages = [{"role": "user", "content": "Use the tool now", SYNTHETIC_USER_KEY: True}]
    wire = convert(messages)
    assert wire == [{"role": "user", "content": "Use the tool now"}]
    assert SYNTHETIC_USER_KEY not in json.dumps(wire)
    assert messages[0][SYNTHETIC_USER_KEY] is True


def test_small_request_and_unset_context_are_preserved():
    messages = [{"role": "user", "content": "Hello."}]
    assert fit_chat_history(messages, None, 8192) == messages
    assert fit_chat_history(messages, None, 0) == messages


def test_larger_context_keeps_history_that_an_8k_window_cannot_fit():
    messages = [{'role': 'system', 'content': 'Rules.'}]
    for i in range(32):
        messages += [{'role': 'user', 'content': f'Question {i}.'},
                     {'role': 'assistant', 'content': 'A detailed remembered answer. ' * 60}]
    messages += [{'role': 'user', 'content': 'Recall question zero.'}]
    assert fit_chat_history(messages, None, 65536) == messages
    assert len(fit_chat_history(messages, None, 8192)) < len(messages)


def test_64k_context_still_leaves_room_for_a_detailed_answer():
    messages = [{'role': 'system', 'content': 'Rules.'}]
    for i in range(100):
        messages += [{'role': 'user', 'content': f'Question {i}.'},
                     {'role': 'assistant', 'content': 'Long detailed response. ' * 160}]
    messages += [{'role': 'user', 'content': 'Explain the final answer fully.'}]
    fitted = fit_chat_history(messages, None, 65536)
    assert estimate_prompt_tokens(fitted) <= 65536 - 4096 - 256
    assert fitted[-1] == messages[-1]


def test_incremental_size_matches_full_json_with_unicode_and_tool_objects():
    import math
    from brains.context_budget import _prompt_size_parts
    messages = [
        {"role": "system", "content": "Rules: café, 日本語, 🎤"},
        {"role": "user", "content": 'Quotes: "hello"\nnext line'},
        {"role": "assistant", "tool_calls": [ToolCallRequest("c", "calculate", {"expression": "2+2"})]},
        {"role": "tool", "content": "4", "tool_call_id": "c"},
    ]
    tools = [{"name": "calculate", "description": "算数"}]
    for length in range(len(messages) + 1):
        count, _ = _prompt_size_parts(messages[:length], tools)
        assert math.ceil(count / 4) + 256 == estimate_prompt_tokens(messages[:length], tools)


def test_long_history_serializes_each_message_once(monkeypatch):
    import brains.context_budget as module
    messages = [{"role": "system", "content": "Rules"}]
    for i in range(400):
        messages += [{"role": "user", "content": f"Question {i}"},
                     {"role": "assistant", "content": "Long old answer. " * 100}]
    messages += [{"role": "user", "content": "Current request"}]
    original = module.json.dumps
    calls = []
    def counted(value, **kwargs):
        calls.append(1)
        return original(value, **kwargs)
    monkeypatch.setattr(module.json, "dumps", counted)
    fitted = fit_chat_history(messages, None, 8192)
    assert len(calls) == len(messages) + 1
    assert fitted[0] == messages[0] and fitted[-1] == messages[-1]
    assert len(fitted) < len(messages)


@pytest.mark.parametrize("limit", [1024, 2048, 4096, 8192])
def test_optimized_fitting_keeps_same_exchanges_as_reference(limit):
    messages = [{"role": "system", "content": "Rules"}, {"role": "developer", "content": "Guidance"}]
    for i in range(30):
        messages += [{"role": "user", "content": f"Question {i} 日本語"},
                     {"role": "assistant", "content": "Answer 🎤. " * (i + 1)}]
    expected = list(messages)
    reserve = min(4096, max(1, limit // 4), max(1024, limit // 16))
    budget = limit - reserve - min(256, limit // 16)
    while estimate_prompt_tokens(expected) > budget:
        users = [i for i, message in enumerate(expected) if message["role"] == "user"]
        del expected[users[0]:users[1]]
    assert fit_chat_history(messages, None, limit) == expected
