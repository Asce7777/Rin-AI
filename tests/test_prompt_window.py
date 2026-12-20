"""The history shown to the model keeps the same beginning for most turns of a long conversation.

Ollama reuses what it has already read only while the prompt starts the same way. A window
that drops its oldest exchange every turn changes the start every turn.
"""
from runtime import session


def _talk(user, turns, first=0):
    for index in range(first, first + turns):
        session.add_turn_to_history(user, f"question {index}", f"answer {index}", max_pairs=16, persist=False)


def _forget(user):
    session._session_history.pop(user, None)
    session._session_persistable_history.pop(user, None)
    session._dropped_pairs.pop(user, None)


def test_a_short_conversation_is_shown_whole():
    user = "u-window-short"
    try:
        _talk(user, 10)
        shown = session.get_prompt_turns(user, max_pairs=16)
        assert [pair[0] for pair in shown] == [f"question {n}" for n in range(10)]
    finally:
        _forget(user)


def test_in_a_long_conversation_the_first_turn_shown_moves_in_steps_not_every_turn():
    user = "u-window-long"
    try:
        _talk(user, 16)
        starts = []
        for turn in range(16, 40):
            _talk(user, 1, first=turn)
            shown = session.get_prompt_turns(user, max_pairs=16)
            assert 12 < len(shown) <= 16                         # never more than the limit, never under three quarters
            assert shown[-1] == (f"question {turn}", f"answer {turn}")
            starts.append(int(shown[0][0].split()[1]))
        # The start changes once every four turns (a quarter of the window), not on every turn.
        changes = sum(1 for before, after in zip(starts, starts[1:]) if before != after)
        assert changes == 5 and starts == sorted(starts)
        assert all(start % 4 == 0 for start in starts)
    finally:
        _forget(user)


def test_the_plain_recent_turns_reader_is_unchanged():
    user = "u-window-recent"
    try:
        _talk(user, 20)
        assert len(session.get_recent_turns(user, max_pairs=16)) == 16
        assert session.get_recent_turns(user, max_pairs=3)[-1] == ("question 19", "answer 19")
    finally:
        _forget(user)
