import time
from types import SimpleNamespace

from memory import MemoryStore
from memory.decider import _should_be_provisional
from memory.schemas import MemoryItem
from runtime import session


def _store(tmp_path) -> MemoryStore:
    return MemoryStore(str(tmp_path / "rin_memory.db"))


def _add(store, *, mtype, key, value, status="confirmed", ttl_days=365, age_days=0.0):
    item = MemoryItem.new(
        user_id="u1", mtype=mtype, key=key, value=value, confidence=0.6,
        evidence="test", ttl_days=ttl_days, source="test", meta={"status": status},
    )
    if age_days:
        item.created_at = item.last_seen_at = time.time() - age_days * 86400.0
    store.upsert(item)


def test_short_value_does_not_block_longer_fact(tmp_path):
    store = _store(tmp_path)
    _add(store, mtype="profile", key="favorite_food", value="sushi")
    assert not store.has_same_value_any_type("u1", "doesn't like sushi with mayo", types=["profile", "preference"])
    _add(store, mtype="preference", key="no_emoji", value="user prefers no emojis")
    assert store.has_same_value_any_key("u1", "preference", "user prefers no emojis in replies")


def test_provisional_memories_are_promoted_not_expired(tmp_path):
    store = _store(tmp_path)
    _add(store, mtype="preference", key="favorite_game", value="Elden Ring", status="provisional", ttl_days=30, age_days=4)
    _add(store, mtype="preference", key="favorite_song", value="Yesterday", status="provisional", ttl_days=30, age_days=1)
    _add(store, mtype="note", key="old_guess", value="stale", status="provisional", ttl_days=7, age_days=30)

    assert store.promote_provisional(older_than_days=3) == 1
    game = store.peek("u1", "preference", "favorite_game")
    assert game["status"] == "confirmed" and game["ttl_days"] >= 365
    assert store.peek("u1", "preference", "favorite_song")["status"] == "provisional"
    assert store.peek("u1", "note", "old_guess")["status"] == "provisional"


def test_explicit_statements_are_not_provisional():
    assert not _should_be_provisional(user_text="Don't forget my mom's birthday is Friday", actions_executed=None)
    assert not _should_be_provisional(user_text="I'm a nurse and I work nights", actions_executed=None)
    assert not _should_be_provisional(user_text="I just adopted a cat yesterday!", actions_executed=None)
    assert _should_be_provisional(user_text="that movie was pretty long", actions_executed=None)


def test_recent_conversation_survives_restart(tmp_path):
    session.set_persistence_path(str(tmp_path / "history.db"))
    try:
        session.add_turn_to_history("u-restart", "my cat is named Miso", "Cute name!")
        session.add_turn_to_history("u-restart", "secret stuff", "ok", persist=False)

        session._session_history.clear()  # simulate a process restart
        session._loaded_users.clear()

        block = session.render_history_block("u-restart")
        assert "my cat is named Miso" in block
        assert "secret stuff" not in block
    finally:
        session.set_persistence_path(None)
        session._session_history.pop("u-restart", None)
        session._session_persistable_history.pop("u-restart", None)


def test_expanded_history_is_retained_and_restored_after_restart(tmp_path):
    from config import SESSION_HISTORY_PAIRS
    user = 'u-expanded-history'
    session.set_persistence_path(str(tmp_path / 'expanded.db'))
    try:
        for i in range(SESSION_HISTORY_PAIRS + 4):
            session.add_turn_to_history(user, f'question {i}', f'answer {i}')
        recent = session.get_recent_turns(user, max_pairs=SESSION_HISTORY_PAIRS)
        assert len(recent) == SESSION_HISTORY_PAIRS
        assert recent[0] == ('question 4', 'answer 4')
        session._session_history.pop(user, None)
        session._session_persistable_history.pop(user, None)
        session._loaded_users.discard(user)
        assert session.get_recent_turns(user, max_pairs=SESSION_HISTORY_PAIRS) == recent
    finally:
        session.set_persistence_path(None)
        session._session_history.pop(user, None)
        session._session_persistable_history.pop(user, None)


def test_semantic_results_enforce_sqlite_user_and_status(tmp_path, monkeypatch):
    store = _store(tmp_path)
    _add(store, mtype="profile", key="visible", value="public fact")
    _add(store, mtype="profile", key="hidden", value="deleted fact")
    other = MemoryItem.new(
        user_id="u2", mtype="profile", key="private", value="another user's fact",
        confidence=0.9, evidence="test", ttl_days=365, source="test",
    )
    store.upsert(other)
    # Simulate an old index and inconsistent legacy metadata. SQLite's
    # owner/status columns remain authoritative even if Chroma is stale.
    store._conn.execute("UPDATE memories SET status='deleted' WHERE key='hidden'")
    store._conn.commit()
    rows = store._conn.execute("SELECT memory_id FROM memories").fetchall()
    hits = [SimpleNamespace(memory_id=row[0], score=0.9, metadata={}) for row in rows]
    fake_embedder = SimpleNamespace(query=lambda **kwargs: hits)
    monkeypatch.setattr(store, "_ensure_embedder", lambda: fake_embedder)

    assert [r["key"] for r in store.query_semantic("u1", "fact", top_k=10)] == ["visible"]


def test_merging_a_user_into_itself_cannot_delete_memories(tmp_path):
    store = _store(tmp_path)
    _add(store, mtype="profile", key="name", value="Alice")
    assert store.merge_user_files("u1", "u1", keep_source=False)
    assert store.peek("u1", "profile", "name")["value"] == "Alice"
