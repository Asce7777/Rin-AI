"""Keyword shortcuts in the conversation path must not swallow ordinary sentences.

Three places answer without the model: a staged "shall I go ahead?", questions about
Rin's own runtime state, and follow-ups on the last web search. Each used to fire on
sentences that merely contained one of its words.
"""
import time

import pytest

from contracts import RuntimeState
from runtime.text_turn import _pending
from runtime.text_utils import handle_runtime_query, is_affirmation
from runtime.tool_dispatch import is_search_followup, is_source_request, parse_natural_tool_request


# ---- "yes" to a staged action ---------------------------------------------------------------

@pytest.mark.parametrize("text", ["do it", "Do it.", "go for it", "please do", "sure, why not", "yes do it", "okay go ahead",
                                  "do that please", "yes, create a new profile", "yes that's correct"])
def test_go_aheads_that_start_like_questions_still_confirm(text):
    assert is_affirmation(text)


@pytest.mark.parametrize("text", ["okay, play some music", "sure tell me a joke", "yeah turn the volume down",
                                  "ok what time is it", "do you know the weather", "why not try the other file",
                                  "okay so the meeting moved to friday"])
def test_a_new_request_that_opens_with_a_yes_word_is_not_a_confirmation(text):
    assert not is_affirmation(text)


def _state(**pending):
    state = RuntimeState(user_id="nathan", stt_mode="local")
    state.pending_tool_call = {"name": "delete_file", "args": {"path": "notes.txt"}, "raw": "delete notes.txt",
                               "user_id": state.user_id, "staged_at": time.time(), **pending}
    return state


def _reply_to_pending(state, text):
    history = []
    result = _pending.try_pending_tool_call(
        text=text, text_for_brain=text, trace_id="t", state=state, mem_store=None, voice_store=None,
        tool_executor=None, allow_tools_for_user=lambda user: True, call_local=None, call_openai=None,
        add_turn_to_history=lambda user, reply: history.append((user, reply)))
    return result, history


def test_an_unrelated_reply_drops_the_staged_action_and_is_answered_normally():
    state = _state()
    result, history = _reply_to_pending(state, "what's the weather like tomorrow")
    # None means "not handled here": the turn goes on to the model, and nothing is left staged.
    assert result is None and state.pending_tool_call is None and history == []


def test_a_refusal_still_cancels_and_says_so():
    state = _state()
    result, _ = _reply_to_pending(state, "no, leave it")
    assert result.reply == "Okay, cancelled." and state.pending_tool_call is None


def test_a_yes_long_after_the_question_does_not_run_the_old_action():
    state = _state(staged_at=time.time() - _pending.PENDING_CONFIRMATION_SECONDS - 5)
    result, history = _reply_to_pending(state, "yes")
    assert result is None and state.pending_tool_call is None and history == []


def test_a_prompt_yes_still_reaches_the_staged_action():
    state = _state()
    result, _ = _reply_to_pending(state, "yes")
    # No executor in this test, so the confirmed path answers that tools are off - proof it took the yes.
    assert result is not None and state.pending_tool_call is None and "Tools are disabled" in result.reply


# ---- questions about Rin's own state --------------------------------------------------------

@pytest.mark.parametrize("text", ["My brain is fried right now", "What's the best model for coding right now?",
                                  "I'm fixing a memory leak at the moment", "the llm paper is trending right now",
                                  "my memory is terrible at the moment"])
def test_sentences_that_only_mention_the_words_go_to_the_conversation(text):
    assert handle_runtime_query(text, RuntimeState(user_id="nathan", stt_mode="local")) is None


@pytest.mark.parametrize("text,expected", [
    ("are you using local whisper right now?", "speech-to-text"),
    ("which model are you using right now", "Ollama"),
    ("is your memory enabled right now", "Memory write is"),
])
def test_real_questions_about_her_own_setup_are_still_answered_directly(text, expected):
    state = RuntimeState(user_id="nathan", stt_mode="local")
    state.chat_mode = "local"
    assert expected in (handle_runtime_query(text, state) or "")


# ---- follow-ups on the last web search ------------------------------------------------------

@pytest.mark.parametrize("text", ["Is Blender open source?", "what's a good source of protein", "is soy a good source of protein",
                                  "what's the best open source video editor", "open the first tab in chrome",
                                  "open the first email from my boss", "the source of the river is in the alps"])
def test_ordinary_sentences_are_not_search_follow_ups(text):
    assert not is_search_followup(text)


@pytest.mark.parametrize("text", ["where did you get that?", "what's your source", "what was the source for that",
                                  "sources?", "which site did that come from", "cite your sources"])
def test_asking_where_an_answer_came_from_is_recognised(text):
    assert is_source_request(text)


@pytest.mark.parametrize("text,index", [("open the second result", 1), ("open the first one", 0), ("open the top link", 0),
                                        ("open result 3", 2), ("open the third", 2)])
def test_opening_a_numbered_result_still_works(text, index):
    parsed = parse_natural_tool_request(text)
    assert parsed and parsed["name"] == "open_search_result" and parsed["args"]["index"] == index


# ---- speech is not cut off by a word that merely ends in "action:" --------------------------

def test_the_stream_gate_only_stops_at_a_real_tool_marker():
    from runtime.text_turn._stream_gate import ToolActionStreamGate
    spoken = []
    gate = ToolActionStreamGate(spoken.append)
    gate("Customer satisfaction: pretty high this week.")
    gate("My reaction: mild surprise.")
    assert spoken == ["Customer satisfaction: pretty high this week.", "My reaction: mild surprise."] and not gate.held_back
    gate("On it. ACTION:TOOL_CALL name=web_search")
    gate("Done!")
    assert spoken[-1] == "On it." and gate.held_back and "Done!" not in spoken
