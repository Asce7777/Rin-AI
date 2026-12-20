import config
from training import feedback


def test_forget_user_clears_feedback_and_regeneration_targets(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "TRAINING_FEEDBACK_ENABLED", True)
    monkeypatch.setattr(feedback, "TRAINING_DATA_DIR", str(tmp_path))
    manager = feedback.FeedbackManager()
    manager.record_turn("alice", "old public question", "old public answer", discord_message_id=1)
    manager.record_turn("bob", "another question", "another answer", discord_message_id=2)

    manager.forget_user("alice")

    assert manager.get_last_turn("alice") is None
    assert manager.rate_last("alice", 1) is None
    assert manager.rate_message(1, 1) is None
    assert manager.get_last_turn("bob")["assistant_text"] == "another answer"
    assert manager.rate_message(2, 1) is not None


def test_returned_feedback_target_cannot_mutate_internal_history(monkeypatch):
    monkeypatch.setattr(config, "TRAINING_FEEDBACK_ENABLED", True)
    manager = feedback.FeedbackManager()
    manager.record_turn("alice", "question", "answer")
    manager.get_last_turn("alice")["assistant_text"] = "changed"
    assert manager.get_last_turn("alice")["assistant_text"] == "answer"
