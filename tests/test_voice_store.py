import numpy as np

from voice.store import VoiceProfileStore


def test_voice_store_add_and_match(tmp_path):
    db = str(tmp_path / "test.db")
    store = VoiceProfileStore(db)
    emb = np.ones(256, dtype=np.float32)
    prof = store.add_profile("Test User", emb)
    assert prof.user_id == "test_user"
    assert prof.name == "Test User"

    result = store.match(emb)
    assert result is not None
    matched, score_max, score_avg = result
    assert matched.user_id == "test_user"
    assert score_max > 0.9


def test_voice_store_compact(tmp_path):
    db = str(tmp_path / "test.db")
    store = VoiceProfileStore(db)
    emb = np.ones(256, dtype=np.float32)
    prof = store.add_profile("Test User", emb)
    count = store.compact()
    assert count == 1
    assert prof.user_id
