"""Smoke tests for the unified voice-enrollment helpers."""
from __future__ import annotations

import numpy as np
import pytest

from runtime.voice_enroll import (
    STAGE_CAPTURE_PHRASE,
    CaptureStepResult,
    extract_name,
    start_capture,
    step_capture_phrase,
)


class TestExtractName:
    def test_strips_my_name_is_prefix(self):
        assert extract_name("my name is Alice") == "Alice"

    def test_strips_this_is_prefix(self):
        assert extract_name("this is Bob") == "Bob"

    def test_handles_filler_words(self):
        assert extract_name("still Charlie here") == "Charlie here"

    def test_drops_trailing_clause_after_but(self):
        assert extract_name("my name is Dave but call me whatever") == "Dave"

    def test_strips_punctuation(self):
        assert extract_name("Eve!!! ???") == "Eve"

    def test_preserves_apostrophes_and_hyphens(self):
        assert extract_name("Mary-Jane O'Connor") == "Mary-Jane O'Connor"

    def test_empty_input_returns_empty(self):
        assert extract_name("") == ""
        assert extract_name("   ") == ""

    def test_normalizes_whitespace(self):
        assert extract_name("  Frank   Smith  ") == "Frank Smith"


class TestStartCapture:
    def test_creates_canonical_pending_dict(self):
        pending = start_capture(name="Alice", max_phrases=3)
        assert pending["stage"] == STAGE_CAPTURE_PHRASE
        assert pending["pending_name"] == "Alice"
        assert pending["remaining"] == 3
        assert pending["embeddings"] == []
        assert "prompted_at" in pending

    def test_floors_max_phrases_at_one(self):
        pending = start_capture(name="Alice", max_phrases=0)
        assert pending["remaining"] == 1
        pending = start_capture(name="Alice", max_phrases=-5)
        assert pending["remaining"] == 1

    def test_seeds_initial_embeddings(self):
        seed = np.ones(192, dtype=np.float32)
        pending = start_capture(name="Bob", max_phrases=2, initial_embeddings=[seed])
        assert len(pending["embeddings"]) == 1
        assert pending["embeddings"][0] is seed


class TestStepCapturePhrase:
    def _emb(self, value: float) -> np.ndarray:
        return np.full(192, value, dtype=np.float32)

    def test_too_short_audio_keeps_pending_unchanged(self):
        pending = start_capture(name="Alice", max_phrases=3)
        original_remaining = pending["remaining"]
        result = step_capture_phrase(
            pending,
            embedding=self._emb(1.0),
            audio_seconds=0.5,
            min_seconds=2.0,
        )
        assert result.too_short is True
        assert result.pending is pending
        assert pending["remaining"] == original_remaining
        assert pending["embeddings"] == []
        assert "longer" in result.reply.lower()

    def test_none_embedding_returns_retry_message(self):
        pending = start_capture(name="Alice", max_phrases=3)
        result = step_capture_phrase(
            pending,
            embedding=None,
            audio_seconds=3.0,
            min_seconds=2.0,
        )
        assert result.finalized is False
        assert result.pending is pending
        assert pending["remaining"] == 3
        assert "try again" in result.reply.lower()

    def test_intermediate_phrase_decrements_remaining(self):
        pending = start_capture(name="Alice", max_phrases=3)
        result = step_capture_phrase(
            pending,
            embedding=self._emb(0.5),
            audio_seconds=3.0,
            min_seconds=2.0,
        )
        assert result.finalized is False
        assert result.pending is pending
        assert pending["remaining"] == 2
        assert len(pending["embeddings"]) == 1
        assert "2 more" in result.reply

    def test_final_phrase_finalizes_with_average(self):
        pending = start_capture(name="Alice", max_phrases=2)
        # Step 1
        step_capture_phrase(
            pending,
            embedding=self._emb(0.0),
            audio_seconds=3.0,
            min_seconds=2.0,
        )
        # Step 2 — should finalize.
        result = step_capture_phrase(
            pending,
            embedding=self._emb(1.0),
            audio_seconds=3.0,
            min_seconds=2.0,
        )
        assert result.finalized is True
        assert result.pending is None
        assert result.avg_embedding is not None
        assert result.avg_embedding.shape == (192,)
        # Average of 0.0 and 1.0 should be 0.5 across all dims.
        assert np.allclose(result.avg_embedding, 0.5)

    def test_finalizes_in_one_step_when_max_phrases_is_one(self):
        pending = start_capture(name="Alice", max_phrases=1)
        result = step_capture_phrase(
            pending,
            embedding=self._emb(0.7),
            audio_seconds=3.0,
            min_seconds=2.0,
        )
        assert result.finalized is True
        assert result.pending is None
        assert np.allclose(result.avg_embedding, 0.7)
