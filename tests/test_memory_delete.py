from memory import MemoryStore
from memory.schemas import MemoryItem


def test_memory_delete_marks_deleted(tmp_path):
    store = MemoryStore(str(tmp_path / "rin_memory.db"))
    item = MemoryItem.new(
        user_id="u1",
        mtype="fact",
        key="city",
        value="Paris",
        confidence=0.9,
        evidence="test",
        ttl_days=0,
        source="test",
    )
    store.upsert(item)
    ok = store.mark_deleted("u1", "fact", "city", reason="test")
    assert ok
    got = store.peek("u1", "fact", "city")
    assert got is not None
    meta = got.get("meta") or {}
    assert meta.get("status") == "deleted"
