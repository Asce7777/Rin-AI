from runtime import session


def test_background_history_excludes_private_turns_after_public_turn(monkeypatch):
    monkeypatch.setattr(session, "_session_history", {})
    monkeypatch.setattr(session, "_session_persistable_history", {})
    monkeypatch.setattr(session, "_loaded_users", {"alice"})
    monkeypatch.setattr(session, "_persist_turn", lambda *args: None)
    session.add_turn_to_history("alice", "public project", "noted")
    session.add_turn_to_history("alice", "private secret", "private reply", persist=False)
    session.add_turn_to_history("alice", "public followup", "okay")

    safe = session.render_history_block("alice", include_private=False)
    assert "public project" in safe and "public followup" in safe
    assert "private secret" not in safe and "private reply" not in safe
    assert "private secret" in session.render_history_block("alice")
    session.clear_session_ram_history("alice")
    assert session.render_history_block("alice", include_private=False) == ""


def test_summary_preserves_bullets_without_unnecessary_model_rewrites():
    calls = []
    response = "- You chose local speech.\n- Rin will track the project.\n- Next task is testing."

    def decider(*args):
        calls.append(args)
        return response

    result = session.update_session_summary(
        decider_call=decider, previous_summary="", user_text="keep testing", assistant_text="okay",
    )
    assert result == response
    assert len(calls) == 1


def test_summary_respects_configured_character_budget(monkeypatch):
    monkeypatch.setattr(session, "SESSION_SUMMARY_MAX_CHARS", 30)
    result = session.update_session_summary(
        decider_call=lambda *_: "- You chose local speech.\n- Rin will track the project.",
        previous_summary="", user_text="hi", assistant_text="hello",
    )
    assert len(result) <= 30
