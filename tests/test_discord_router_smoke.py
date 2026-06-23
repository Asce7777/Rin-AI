"""Smoke tests for ``DiscordVoiceRouter._handle_segment`` (audit b4_tests).

The router's ``__init__`` starts threads, opens Azure handles, loads
OpenWakeWord, etc. — none of which we want at test time. So these tests
build a router instance via ``object.__new__`` and only populate the
attributes the segment handler actually reads. They're deliberately
narrow: they pin the two latency-critical paths (sleep guard + voice-id
cache hit) so the REF-1 split (``discord_bot.py`` -> ~9 modules) can be
verified module-for-module against pre-split behavior.
"""
from __future__ import annotations

from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import discord_bot
from discord_bot import DiscordVoiceRouter, VoiceSegment
from contracts import RuntimeState


@pytest.fixture(autouse=True)
def _reset_states():
    """Wipe the module-global ``_states`` dict between tests.

    ``get_state_for_canonical`` caches RuntimeState by canonical id, so
    leaks from one test (e.g. ``recognized_voice_id`` set by the cache-hit
    test) would otherwise short-circuit the next test's embed path.
    """
    discord_bot._states.clear()
    yield
    discord_bot._states.clear()


def _stub_router() -> DiscordVoiceRouter:
    """Build a minimally-populated router that bypasses ``__init__``.

    Only the attributes ``_handle_segment`` reads (or writes) are set.
    Anything left out will raise ``AttributeError`` — that's intentional;
    it surfaces if the method starts depending on new state without us
    refreshing this fixture.
    """
    r = object.__new__(DiscordVoiceRouter)
    r._sleeping = False
    r._sleep_epoch = 0.0
    r._user_labels = {}
    r._voice_id_cache = {}
    r._voice_id_cache_ttl_sec = 8.0
    r._voice_id_cache_min_margin = 0.10
    r._stt_warned = False
    r._stt_ready = None
    r._conversation_ctx = {}
    r._processing_user = None
    r.voice_recognizer = None
    r.voice_store = None
    r.mem_store = MagicMock()
    r._stt = MagicMock()
    r._stt.commit_and_wait_final.return_value = ""
    r._stt.begin_turn.return_value = None
    r._stt.append_frame_16k.return_value = None
    r._mood = MagicMock()
    r._mood.get_mood_instruction.return_value = ""
    r.bot = MagicMock()
    r.bot.loop = MagicMock()
    r.text_channel = MagicMock()
    r.text_channel.guild = None
    r.text_channel.id = 0
    r.text_channel.send = MagicMock()
    r._voice_client = MagicMock()
    r._group_ctx = MagicMock()
    r._group_ctx.group_mode_hint.return_value = None
    r._group_ctx.record_speech.return_value = None
    return r


def _silence_segment(user_id: str = "111") -> VoiceSegment:
    """A short segment of silent audio (stereo int16 @ 48 kHz)."""
    n = 4800  # 0.05 s of stereo
    audio = np.zeros(n * 2, dtype=np.int16)
    return VoiceSegment(user_id=user_id, audio_i16=audio, rms=0.0, ts=100.0)


def test_handle_segment_sleep_with_old_ts_short_circuits():
    """When sleeping and the segment is older than the sleep epoch we
    must drop it immediately — no preprocessing, no STT, no Discord IO.

    This is the path used right after the user says "sleep". Anything
    queued before that command is stale and should be discarded.
    """
    r = _stub_router()
    r._sleeping = True
    r._sleep_epoch = 200.0  # newer than seg.ts=100.0

    # Patch the audio preprocessor so we can detect any leakage past
    # the early return.
    with patch.object(discord_bot, "_discord_audio_preprocessor") as pre:
        r._handle_segment(_silence_segment())
        pre.process.assert_not_called()


def test_handle_segment_voice_id_cache_hit_skips_embed():
    """When a cached voice-id is still fresh, the segment handler must
    *not* call ``voice_recognizer.embed`` — that's the whole point of the
    cache (audit Discord-latency item).

    We seed the cache with a high-confidence entry, then check that:
      * voice_recognizer.embed is never invoked
      * state.recognized_voice_id matches the cached canonical id
      * the cache entry survives the call
    """
    r = _stub_router()
    discord_uid = "user-42"

    # Set up a recognizer + store that *would* be exercised on a miss.
    rec = MagicMock()
    rec.is_ready.return_value = True
    rec.embed = MagicMock(side_effect=AssertionError("embed must not be called on cache hit"))
    store = MagicMock()
    r.voice_recognizer = rec
    r.voice_store = store

    # Seed the cache with a fresh entry.
    import time as _time
    r._voice_id_cache[discord_uid] = (
        "voice-canonical-uid",
        0.92,        # cached score_avg
        0.55,        # cached threshold (well above)
        _time.time() + 60.0,  # expires 1 minute from now
    )

    # Patch IDENTITY.resolve so it returns a stable canonical id without
    # hitting the SQLite identity map. The first call (top of method)
    # resolves the segment user; the second (cache-hit branch) folds in
    # the cached local_voice_id.
    with patch.object(discord_bot, "IDENTITY") as identity, \
            patch.object(discord_bot, "_discord_audio_preprocessor") as pre:
        identity.resolve.side_effect = lambda **kw: kw.get("local_voice_id") or "canonical-base"
        pre.process.return_value = np.zeros(800, dtype=np.int16)  # 0.05s @ 16k mono

        r._handle_segment(_silence_segment(user_id=discord_uid))

    # Cache hit means embed was never called.
    rec.embed.assert_not_called()

    # The handler resolves the segment user → "canonical-base" first,
    # then mutates *that* state with the cached voice match. Look it up
    # by the original canonical key.
    state = discord_bot.get_state_for_canonical("canonical-base")
    assert state.recognized_voice_id == "voice-canonical-uid"
    assert state.recognized_voice_score == pytest.approx(0.92)
    assert state.recognized_voice_threshold == pytest.approx(0.55)

    # Cache entry should still be present (we don't pop on a hit).
    assert discord_uid in r._voice_id_cache


def test_handle_segment_voice_id_cache_expired_evicts_entry():
    """Stale cache entries get popped, so the next turn falls through to
    a real embed."""
    r = _stub_router()
    discord_uid = "user-43"

    rec = MagicMock()
    rec.is_ready.return_value = True
    rec.embed.return_value = None  # no profile match -> nothing happens
    store = MagicMock()
    r.voice_recognizer = rec
    r.voice_store = store

    import time as _time
    r._voice_id_cache[discord_uid] = (
        "voice-canonical-uid",
        0.92,
        0.55,
        _time.time() - 1.0,  # already expired
    )

    with patch.object(discord_bot, "IDENTITY") as identity, \
            patch.object(discord_bot, "_discord_audio_preprocessor") as pre:
        identity.resolve.return_value = "canonical-base"
        pre.process.return_value = np.zeros(800, dtype=np.int16)

        r._handle_segment(_silence_segment(user_id=discord_uid))

    # Expired entry must be evicted.
    assert discord_uid not in r._voice_id_cache
    # Embed *should* have been attempted on the cache miss.
    rec.embed.assert_called_once()


def test_handle_segment_stt_not_ready_returns_quietly():
    """If the STT model is still downloading, the handler short-circuits
    and warns the user once (not on every segment)."""
    import threading
    r = _stub_router()
    r._stt_ready = threading.Event()  # not set → not ready

    with patch.object(discord_bot, "IDENTITY") as identity, \
            patch.object(discord_bot, "_discord_audio_preprocessor") as pre, \
            patch.object(discord_bot, "asyncio") as aio:
        identity.resolve.return_value = "canonical-base"
        pre.process.return_value = np.zeros(800, dtype=np.int16)

        # First segment → user gets a warning.
        r._handle_segment(_silence_segment(user_id="user-99"))
        assert r._stt_warned is True
        first_call_count = aio.run_coroutine_threadsafe.call_count
        assert first_call_count == 1

        # Second segment → no second warning.
        r._handle_segment(_silence_segment(user_id="user-99"))
        assert aio.run_coroutine_threadsafe.call_count == first_call_count
