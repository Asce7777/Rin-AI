from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from contracts import RuntimeState
from runtime.voice_identity import (
    apply_voice_match_to_state, can_retain_voice_match, change_voice_user,
    clear_voice_match, should_accept_voice_match,
)
from voice.ops import average_embeddings
from voice.store import VoiceProfileStore
from voice.thresholds import calibrated_threshold, voice_threshold


def _store(tmp_path):
    return VoiceProfileStore(str(tmp_path / "profiles.db"))


def test_different_backend_dimensions_are_skipped_without_crashing(tmp_path):
    store = _store(tmp_path)
    store.add_profile("ECAPA", np.ones(192, dtype=np.float32))
    other = store.add_profile("Resemblyzer", np.ones(256, dtype=np.float32))
    result = store.match(np.ones(256, dtype=np.float32))
    assert result[0].user_id == other.user_id
    assert result[1] > 0.99
    assert store.match(np.ones(128, dtype=np.float32)) is None


@pytest.mark.parametrize("embedding", [np.zeros(192), np.full(192, np.nan), np.full(192, np.inf), np.ones((2, 192))])
def test_invalid_embeddings_cannot_be_enrolled_or_matched(tmp_path, embedding):
    store = _store(tmp_path)
    with pytest.raises(ValueError, match="embedding_invalid"):
        store.add_profile("Invalid", embedding)
    assert store.match(embedding) is None
    assert store.count() == 0


def test_near_tie_between_speakers_is_unknown(tmp_path):
    store = _store(tmp_path)
    store.add_profile("Alice", np.array([1.0, 0.0]))
    store.add_profile("Bob", np.array([0.995, 0.1]))
    assert store.match(np.array([1.0, 0.0])) is None


def test_single_historical_spike_does_not_override_profile_consensus(tmp_path):
    store = _store(tmp_path)
    store.upsert_profile_with_id("spike", "Spike", [np.array([0.0, 1.0])] * 3 + [np.array([1.0, 0.0])])
    good = store.add_profile("Correct", np.array([0.9, np.sqrt(0.19)]))
    result = store.match(np.array([1.0, 0.0]))
    assert result[0].user_id == good.user_id
    assert result[2] > 0.89


def test_incompatible_update_preserves_existing_profile(tmp_path):
    store = _store(tmp_path)
    profile = store.add_profile("Alice", np.ones(192))
    with pytest.raises(ValueError, match="embedding_dimension_mismatch"):
        store.upsert_profile_with_id(profile.user_id, "Alice", [np.ones(256)])
    store.merge_embedding(profile.user_id, np.ones(256))
    saved = store.get_profile(profile.user_id)
    assert len(saved.embeddings) == 1
    assert saved.embedding.shape == (192,)


def test_explicit_reenrollment_replaces_only_the_selected_profiles_embedding_space(tmp_path):
    store = _store(tmp_path)
    original = store.add_profile("Alice", np.ones(192))
    other = store.add_profile("Bob", np.ones(192))
    updated = store.upsert_profile_with_id(original.user_id, "Alice", [np.ones(256)], replace_existing=True)
    assert updated.created_at == original.created_at
    assert updated.embedding.shape == (256,)
    assert len(updated.embeddings) == 1
    assert store.get_profile(other.user_id).embedding.shape == (192,)
    assert store.match(np.ones(256))[0].user_id == original.user_id


def test_failed_replacement_rolls_back_profile_and_samples(tmp_path, monkeypatch):
    import voice.store as module

    store = _store(tmp_path)
    original = store.add_profile("Alice", np.ones(192))
    actual = module._emb_to_blob
    calls = 0

    def fail_during_sample_write(embedding):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic storage failure")
        return actual(embedding)

    monkeypatch.setattr(module, "_emb_to_blob", fail_during_sample_write)
    with pytest.raises(RuntimeError, match="synthetic storage failure"):
        store.upsert_profile_with_id(original.user_id, "Alice", [np.ones(256)], replace_existing=True)
    restored = store.get_profile(original.user_id)
    assert restored.embedding.shape == (192,)
    assert len(restored.embeddings) == 1


def test_enrollment_retains_individual_phrases_and_calibration(tmp_path):
    store = _store(tmp_path)
    samples = [np.array([1.0, 0.0, 0.0]), np.array([0.9, 0.2, 0.0]), np.array([0.9, 0.0, 0.2])]
    profile = store.add_profile("Alice", samples[0], embeddings=samples)
    reloaded = store.get_profile(profile.user_id)
    assert len(reloaded.embeddings) == 3
    assert reloaded.calib_count == 3
    assert reloaded.calib_mean is not None
    assert all(np.isclose(np.linalg.norm(e), 1.0) for e in reloaded.embeddings)


def test_repeated_enrollment_vectors_cannot_create_impossible_thresholds(tmp_path):
    store = _store(tmp_path)
    profile = store.add_profile("Alice", np.ones(192), embeddings=[np.ones(192)] * 3)
    recognizer = SimpleNamespace(backend_name=lambda: "ecapa")
    for kind in ("match", "max", "guard", "tools"):
        assert calibrated_threshold(profile, kind=kind, recognizer=recognizer) == voice_threshold(recognizer, kind)


def test_calibration_has_headroom_and_never_lowers_configured_floor():
    recognizer = SimpleNamespace(backend_name=lambda: "ecapa")
    for mean, std in ((1.0, 0.0), (0.90, 0.04), (0.3, 0.2)):
        profile = SimpleNamespace(calib_mean=mean, calib_std=std, calib_count=3)
        for kind in ("match", "max", "guard"):
            threshold = calibrated_threshold(profile, kind=kind, recognizer=recognizer)
            assert voice_threshold(recognizer, kind) <= threshold <= 0.95


def test_invalid_stored_blob_does_not_break_matching(tmp_path):
    store = _store(tmp_path)
    invalid = store.add_profile("Broken", np.ones(192))
    good = store.add_profile("Good", np.array([1.0, 0.0]))
    with store._conn:
        store._conn.execute("UPDATE voice_profiles SET embedding = ? WHERE user_id = ?", (b"bad", invalid.user_id))
        store._conn.execute("UPDATE voice_embeddings SET embedding = ? WHERE user_id = ?", (b"bad", invalid.user_id))
    assert store.match(np.array([1.0, 0.0]))[0].user_id == good.user_id


def test_average_does_not_silently_choose_one_backend():
    assert average_embeddings([np.ones(192), np.ones(256)]) is None
    assert average_embeddings([np.zeros(192)]) is None
    assert average_embeddings([np.array([1.0, 0.0]), np.array([-1.0, 0.0])]) is None


def test_low_centroid_confidence_cannot_adapt_profile_despite_a_high_spike():
    state = RuntimeState(user_id="owner", stt_mode="local")
    store = Mock()
    apply_voice_match_to_state(
        state, prof=SimpleNamespace(user_id="owner"), score_avg=0.61, t_avg=0.65,
        score_max=0.99, embedding=np.array([1.0, 0.0]), voice_store=store,
        identity=SimpleNamespace(resolve=lambda **k: "owner"), identity_kwargs={},
        update_min_score=0.85, history_size=5,
    )
    store.update_last_seen.assert_called_once_with("owner")
    store.merge_embedding.assert_not_called()


def test_clear_verification_does_not_change_conversation_identity():
    state = RuntimeState(user_id="owner", stt_mode="local", recognized_voice_id="voice", recognized_voice_score=0.9,
                         recognized_voice_threshold=0.65, last_voice_match_at=123.0, last_voice_match_user_id="owner")
    clear_voice_match(state)
    assert state.user_id == "owner"
    assert state.recognized_voice_id is None
    assert state.recognized_voice_score is None
    assert state.recognized_voice_threshold is None
    assert state.last_voice_match_at == 0
    assert state.last_voice_match_user_id is None


def test_nonfinite_scores_can_never_authorize_identity():
    assert not should_accept_voice_match(score_avg=np.inf, score_max=0.99, t_avg=0.65, t_max=0.72, t_guard=0.6)


def test_speaker_change_clears_previous_user_context_but_preserves_privacy_preferences():
    state = RuntimeState(
        user_id="owner", stt_mode="local", user_label="Alice", relationship_hint="old friendship",
        activity_context="old game", current_tone="sad", was_interrupted=True,
        pending_memory_delete={"scope": "all"}, pending_provisional_list=[{"id": 7}],
        pending_tool_call={"name": "write_file"}, pending_rag_rebuild={"path": "private"},
        pending_voice_enroll={"name": "Alice"}, last_web_search_results=[{"url": "old"}],
        last_web_search_query="old question", recognized_voice_id="voice", recognized_voice_score=0.9,
        last_voice_match_at=123, last_voice_match_user_id="owner", unknown_voice_count=2,
        memory_read_enabled=False, memory_write_enabled=False, turn_private=True,
        mood_hint="cheerful", screen_context="shared screen", group_mode_hint="group",
        response_mode="text", reminder_surface="discord:123",
    )
    change_voice_user(state, "user:unknown")
    assert state.user_id == "user:unknown"
    for field in (
        "user_label", "relationship_hint", "activity_context", "current_tone",
        "pending_memory_delete", "pending_provisional_list", "pending_tool_call",
        "pending_rag_rebuild", "pending_voice_enroll", "last_web_search_results",
        "last_web_search_query", "recognized_voice_id", "recognized_voice_score",
        "last_voice_match_user_id",
    ):
        assert getattr(state, field) is None
    assert not state.was_interrupted
    assert state.last_voice_match_at == 0 and state.unknown_voice_count == 0
    assert not state.memory_read_enabled and not state.memory_write_enabled
    assert state.turn_private
    assert (state.mood_hint, state.screen_context, state.group_mode_hint) == ("cheerful", "shared screen", "group")
    assert (state.response_mode, state.reminder_surface) == ("text", "discord:123")


def test_repeat_identity_keeps_current_users_pending_action():
    pending = {"name": "write_file"}
    state = RuntimeState(user_id="owner", stt_mode="local", pending_tool_call=pending,
                         user_label="Alice", recognized_voice_id="voice", last_voice_match_at=123)
    change_voice_user(state, "owner")
    assert state.pending_tool_call is pending
    assert state.user_label == "Alice"
    assert state.recognized_voice_id == "voice" and state.last_voice_match_at == 123


def test_accepted_new_speaker_drops_old_user_actions_and_installs_new_verification():
    state = RuntimeState(user_id="old_user", stt_mode="local", user_label="Alice",
                         pending_tool_call={"name": "write_file"}, memory_write_enabled=False)
    apply_voice_match_to_state(
        state, prof=SimpleNamespace(user_id="new_voice"), score_avg=0.9, t_avg=0.65,
        score_max=0.95, embedding=np.array([1.0, 0.0]), voice_store=Mock(),
        identity=SimpleNamespace(resolve=lambda **k: "new_user"), identity_kwargs={},
        update_min_score=0.85, history_size=5,
    )
    assert state.user_id == "new_user"
    assert state.pending_tool_call is None and state.user_label is None
    assert state.recognized_voice_id == "new_voice"
    assert state.last_voice_match_user_id == "new_user" and state.last_voice_match_at > 0
    assert not state.memory_write_enabled


@pytest.mark.parametrize("candidate,score,now,expected", [
    ("voice", 0.62, 130.0, True),
    ("someone_else", 0.90, 130.0, False),
    (None, 0.90, 130.0, False),
    ("voice", 0.59, 130.0, False),
    ("voice", 0.62, 250.0, False),
    ("voice", 0.62, 99.0, False),
    ("voice", np.nan, 130.0, False),
])
def test_sticky_identity_requires_same_candidate_guard_and_recent_evidence(candidate, score, now, expected):
    state = RuntimeState(user_id="owner", stt_mode="local", recognized_voice_id="voice",
                         last_voice_match_at=100.0, last_voice_match_user_id="owner")
    assert can_retain_voice_match(state, candidate_id=candidate, score_avg=score, guard_threshold=0.60,
                                  now=now, sticky_seconds=120.0) is expected
