from memory import MemoryStore
from memory.schemas import MemoryItem


def _make_store(tmp_path):
    return MemoryStore(str(tmp_path / "rin_memory.db"))


def test_memory_store_upsert_and_peek(tmp_path):
    store = _make_store(tmp_path)
    item = MemoryItem.new(
        user_id="u1",
        mtype="fact",
        key="favorite_color",
        value="blue",
        confidence=0.9,
        evidence="user said",
        ttl_days=0,
        source="test",
    )
    store.upsert(item)
    got = store.peek("u1", "fact", "favorite_color")
    assert got is not None
    assert got.get("value") == "blue"


def test_memory_store_vacuum_all(tmp_path):
    store = _make_store(tmp_path)
    item = MemoryItem.new(
        user_id="u2",
        mtype="note",
        key="k1",
        value="v1",
        confidence=0.5,
        evidence="test",
        ttl_days=0,
        source="test",
    )
    store.upsert(item)
    total = store.vacuum_all(keep_deleted=False, keep_provisional=True)
    assert total == 1
