"""Exercise production voice branches without importing either live entry point."""
import __future__
import ast
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from contracts import RuntimeState
from runtime.voice_enroll import step_capture_phrase
from runtime.voice_identity import (
    apply_voice_match_to_state, can_retain_voice_match, change_voice_user,
    clear_voice_match, has_recent_voice_match, should_accept_voice_match,
)
from voice.ops import average_embeddings


ROOT = Path(__file__).resolve().parents[1]


def _compile_function(node, namespace, filename):
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(ROOT / filename), "exec", flags=__future__.annotations.compiler_flag), namespace)
    return namespace[node.name]


def _shared_namespace():
    return {
        "np": np, "time": SimpleNamespace(time=lambda: 130.0),
        "apply_voice_match_to_state": apply_voice_match_to_state,
        "clear_voice_match": clear_voice_match,
        "change_voice_user": change_voice_user,
        "can_retain_voice_match": can_retain_voice_match,
        "has_recent_voice_match": has_recent_voice_match,
        "should_accept_voice_match": should_accept_voice_match,
        "compute_acceptance_thresholds": lambda *a, **k: (0.65, 0.75, 0.60),
        "VOICE_EMB_UPDATE_MIN_SCORE": 0.85, "VOICE_EMB_HISTORY": 5,
        "VOICE_ENROLL_MIN_SECONDS": 1.0,
        "voice_threshold": lambda recognizer, kind: 0.60,
    }


@pytest.fixture
def cli_voice():
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    block = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(isinstance(n, ast.Name) and n.id == "VOICE_ID_ENABLED" for n in ast.walk(node.test))
        and any(isinstance(n, ast.Attribute) and n.attr == "pending_voice_enroll" for n in ast.walk(node))
    )
    # Production continues return control to the listen loop. A one-item loop
    # preserves those branches while stopping before STT, memory or TTS work.
    function = ast.parse("def run_voice(state, turn_audio, text):\n    for _turn in (0,):\n        pass\n").body[0]
    function.body[0].body = [copy.deepcopy(block)]
    recognizer = Mock()
    recognizer.is_ready.return_value = True
    recognizer.min_seconds = 1.0
    recognizer.embed.return_value = np.array([1.0, 0.0])
    recognizer.last_embedding_error.return_value = "audio_too_quiet"
    recognizer.last_audio_quality.return_value = {}
    store = Mock()
    store.match.return_value = None
    namespace = _shared_namespace()
    namespace.update({
        "VOICE_ID_ENABLED": True, "voice_store": store, "voice_recognizer": recognizer,
        "SAMPLE_RATE": 16000, "VOICE_MIN_SECONDS": 1.0, "VOICE_MATCH_STICKY_SECONDS": 120.0,
        "VOICE_UNKNOWN_CONFIRM_COUNT": 3, "VOICE_VERIFY_MIN_SECONDS": 1.0,
        "VOICE_VERIFY_MAX_RETRIES": 3, "VOICE_ENROLL_PHRASES": 3,
        "_average_embeddings": average_embeddings, "_step_capture_phrase": step_capture_phrase,
        "_calibrated_threshold": lambda prof, kind: {"match": 0.65, "max": 0.75, "guard": 0.60}[kind],
        "_voice_threshold": lambda kind: 0.60,
        "identity_map": SimpleNamespace(resolve=lambda **k: "user:" + k["local_voice_id"]),
        "_is_affirmation": lambda text: text == "yes", "_is_negation": lambda text: text == "no",
        "_extract_name": lambda text: text,
        "_ollama_coord": Mock(), "speak_with_barge_in": Mock(), "_set_state": Mock(),
        "_allow_barge_in_for_user": lambda user_id: False,
        "UXState": SimpleNamespace(IDLE="idle"), "tts": None, "ux": None,
    })
    run = _compile_function(function, namespace, "main.py")
    return SimpleNamespace(run=run, recognizer=recognizer, store=store, namespace=namespace)


@pytest.fixture
def discord_voice():
    tree = ast.parse((ROOT / "discord_bot.py").read_text(encoding="utf-8"))
    router_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DiscordVoiceRouter")
    handler = copy.deepcopy(next(n for n in router_node.body if isinstance(n, ast.FunctionDef) and n.name == "_handle_segment"))
    recognition_index = next(
        index for index, node in enumerate(handler.body)
        if isinstance(node, ast.If)
        and "self.voice_recognizer" in ast.unparse(node.test)
        and "self.voice_store" in ast.unparse(node.test)
    )
    # Keep preprocessing, enrollment and recognition exactly as wired, and
    # stop before the first transcription/client operation.
    handler.body = handler.body[:recognition_index + 1]
    state = _known_state(user_id="discord:42")
    recognizer = Mock()
    recognizer.is_ready.return_value = True
    recognizer.embed.return_value = np.array([1.0, 0.0])
    store = Mock()
    store.match.return_value = None
    router = SimpleNamespace(
        _sleeping=False, _sleep_epoch=0, _user_labels={},
        voice_recognizer=recognizer, voice_store=store, _voice_id_cache={},
        _voice_id_cache_min_margin=0.1, _voice_id_cache_ttl_sec=60,
        text_channel=SimpleNamespace(send=Mock()), bot=SimpleNamespace(loop=None),
    )
    namespace = _shared_namespace()
    namespace.update({
        "IDENTITY": SimpleNamespace(resolve=lambda **k: "discord:42"),
        "get_state_for_canonical": lambda user_id: state,
        "_discord_audio_preprocessor": SimpleNamespace(process=lambda audio, **k: audio),
        "DISCORD_VOICE_SAMPLE_RATE": 16000, "PRINT_ROUTER_DEBUG": False,
        "step_capture_phrase": step_capture_phrase,
        "asyncio": SimpleNamespace(run_coroutine_threadsafe=Mock()),
    })
    handler_fn = _compile_function(handler, namespace, "discord_bot.py")
    segment = SimpleNamespace(user_id="42", ts=130.0, audio_i16=np.ones(32000, dtype=np.int16))
    return SimpleNamespace(run=lambda: handler_fn(router, segment), state=state, router=router,
                           recognizer=recognizer, store=store, namespace=namespace)


def _known_state(user_id="user:owner"):
    return RuntimeState(
        user_id=user_id, stt_mode="local", recognized_voice_id="owner",
        recognized_voice_score=0.90, recognized_voice_threshold=0.65,
        last_voice_match_at=100.0, last_voice_match_user_id=user_id,
        user_label="Owner", relationship_hint="previous speaker context",
        pending_tool_call={"name": "write_file"}, memory_write_enabled=False,
    )


def _candidate(user_id="owner", maximum=0.64, average=0.62):
    return SimpleNamespace(user_id=user_id, name=user_id), maximum, average


def test_discord_valid_cache_skips_embedding(discord_voice):
    case = discord_voice
    case.router._voice_id_cache["42"] = ("owner", 0.9, 0.65, 150.0)
    case.run()
    case.recognizer.embed.assert_not_called()
    case.store.match.assert_not_called()
    assert case.state.recognized_voice_id == "owner"
    assert case.state.recognized_voice_score == 0.9


def test_discord_expired_cache_reembeds_despite_previous_recognized_id(discord_voice):
    case = discord_voice
    case.router._voice_id_cache["42"] = ("old_voice", 0.95, 0.65, 120.0)
    case.store.match.return_value = _candidate("new_voice", maximum=0.94, average=0.90)
    case.run()
    case.recognizer.embed.assert_called_once()
    case.store.match.assert_called_once()
    assert case.state.recognized_voice_id == "new_voice"
    assert case.router._voice_id_cache["42"][0] == "new_voice"
    assert case.state.user_id == "discord:42"


@pytest.mark.parametrize("match", [None, _candidate("other", maximum=0.5, average=0.3)])
def test_discord_ambiguous_or_rejected_voice_clears_proof_and_keeps_transport_identity(discord_voice, match):
    case = discord_voice
    case.router._voice_id_cache["42"] = ("owner", 0.9, 0.65, 120.0)
    case.store.match.return_value = match
    case.run()
    assert case.state.user_id == "discord:42"
    assert case.state.recognized_voice_id is None
    assert case.state.recognized_voice_score is None
    assert case.state.last_voice_match_at == 0
    assert case.state.last_voice_match_user_id is None
    assert "42" not in case.router._voice_id_cache


def test_discord_invalid_audio_after_cache_expiry_clears_old_proof(discord_voice):
    case = discord_voice
    case.recognizer.embed.return_value = None
    case.run()
    case.store.match.assert_not_called()
    assert case.state.user_id == "discord:42"
    assert case.state.recognized_voice_id is None


@pytest.mark.parametrize("match", [None, _candidate("different", maximum=0.64, average=0.62)])
def test_cli_reliable_rejection_cannot_inherit_previous_user_or_pending_actions(cli_voice, match):
    state = _known_state()
    cli_voice.store.match.return_value = match
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "yes")
    assert state.user_id == "user:unknown"
    assert state.recognized_voice_id is None and state.last_voice_match_at == 0
    assert state.pending_tool_call is None
    assert state.user_label is None and state.relationship_hint is None
    assert not state.memory_write_enabled


def test_cli_same_candidate_above_guard_retains_identity_without_refreshing_ttl(cli_voice):
    state = _known_state()
    pending = state.pending_tool_call
    cli_voice.store.match.return_value = _candidate()
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "yes")
    assert state.user_id == "user:owner" and state.recognized_voice_id == "owner"
    assert state.pending_tool_call is pending
    assert state.last_voice_match_at == 100.0
    cli_voice.store.merge_embedding.assert_not_called()


@pytest.mark.parametrize("score,last_match", [(0.59, 100.0), (0.62, 1.0)])
def test_cli_same_candidate_below_guard_or_outside_sticky_window_is_unknown(cli_voice, score, last_match):
    state = _known_state()
    state.last_voice_match_at = last_match
    cli_voice.store.match.return_value = _candidate(average=score)
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "hello")
    assert state.user_id == "user:unknown"
    assert state.recognized_voice_id is None


def test_cli_short_audio_keeps_identity_and_ttl_evidence_without_new_score(cli_voice):
    state = _known_state()
    cli_voice.run(state, np.ones(4000, dtype=np.int16), "yes")
    cli_voice.recognizer.embed.assert_not_called()
    assert state.user_id == "user:owner" and state.recognized_voice_id == "owner"
    assert state.recognized_voice_score is None
    assert state.last_voice_match_at == 100.0
    assert state.last_voice_match_user_id == "user:owner"
    assert state.pending_tool_call is not None


def test_cli_low_quality_audio_does_not_refresh_existing_match(cli_voice):
    state = _known_state()
    cli_voice.recognizer.embed.return_value = None
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "hello")
    cli_voice.store.match.assert_not_called()
    assert state.user_id == "user:owner" and state.last_voice_match_at == 100.0
    assert state.recognized_voice_score is None


def test_cli_first_short_turn_logs_skipped_recognition_without_claiming_a_mismatch(cli_voice, capsys):
    state = RuntimeState(user_id="user:unknown", stt_mode="local")
    cli_voice.namespace["VOICE_MIN_SECONDS"] = 2.0
    cli_voice.run(state, np.ones(24480, dtype=np.int16), "do you remember")
    cli_voice.recognizer.embed.assert_not_called()
    output = capsys.readouterr().out
    assert "skipped reason=audio_too_short duration_s=1.53 min_s=2.00" in output
    assert "evidence=unverified match_age_s=none" in output
    assert "rejected" not in output and "matched" not in output
    assert state.user_id == "user:unknown"


def test_cli_short_followup_reports_recent_evidence_without_refreshing_it(cli_voice, capsys):
    state = _known_state()
    cli_voice.run(state, np.ones(4000, dtype=np.int16), "yes")
    assert "evidence=recent match_age_s=30.0" in capsys.readouterr().out
    assert state.last_voice_match_at == 100.0 and state.recognized_voice_score is None


def test_cli_quality_rejection_reports_encoder_reason(cli_voice, capsys):
    state = _known_state()
    cli_voice.recognizer.embed.return_value = None
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "hello")
    assert "skipped reason=audio_too_quiet" in capsys.readouterr().out


@pytest.mark.parametrize("sample_count", [4000, 32000])
def test_cli_inconclusive_audio_cannot_extend_an_expired_identity(cli_voice, sample_count):
    state = _known_state()
    state.last_voice_match_at = 1.0
    cli_voice.recognizer.embed.return_value = None
    cli_voice.run(state, np.ones(sample_count, dtype=np.int16), "yes")
    assert state.user_id == "user:unknown"
    assert state.recognized_voice_id is None and state.recognized_voice_score is None
    assert state.pending_tool_call is None
    assert state.relationship_hint is None


def test_cli_bad_new_verification_audio_cannot_approve_stale_embedding(cli_voice):
    state = _known_state(user_id="user:unknown")
    clear_voice_match(state)
    pending = {"stage": "verify_existing", "existing_id": "owner", "embeddings": [np.array([1.0, 0.0])]}
    state.pending_voice_enroll = pending
    cli_voice.recognizer.embed.return_value = None
    cli_voice.store.match.return_value = _candidate(maximum=0.99, average=0.99)
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "verify me")
    cli_voice.store.match.assert_not_called()
    assert state.user_id == "user:unknown" and state.recognized_voice_id is None
    assert state.pending_voice_enroll is pending
    assert pending["embeddings"] == [] and pending["retries"] == 1
    assert pending["audio_chunks"] == []
    for _ in range(2):
        cli_voice.run(state, np.ones(32000, dtype=np.int16), "verify me")
    assert state.pending_voice_enroll is None


def test_cli_verification_waits_for_recognizer_minimum_and_keeps_short_audio(cli_voice):
    state = _known_state(user_id="user:unknown")
    clear_voice_match(state)
    pending = {"stage": "verify_existing", "existing_id": "owner", "embeddings": []}
    state.pending_voice_enroll = pending
    cli_voice.namespace["VOICE_VERIFY_MIN_SECONDS"] = 1.5
    cli_voice.recognizer.min_seconds = 2.0
    first = np.ones(28800, dtype=np.int16)  # 1.8 s: above config, below backend.
    cli_voice.run(state, first, "verify my voice")
    cli_voice.recognizer.embed.assert_not_called()
    cli_voice.store.match.assert_not_called()
    assert state.pending_voice_enroll is pending
    assert pending["audio_chunks"][0] is first
    assert state.user_id == "user:unknown"

    cli_voice.store.match.return_value = _candidate(maximum=0.99, average=0.99)
    cli_voice.run(state, np.ones(4800, dtype=np.int16), "a little more")
    cli_voice.recognizer.embed.assert_called_once()
    assert cli_voice.recognizer.embed.call_args.args[0].size == 33600
    assert state.pending_voice_enroll is None
    assert state.user_id == "user:owner"


def test_cli_verification_mismatch_clears_failed_samples_before_next_attempt(cli_voice):
    state = _known_state(user_id="user:unknown")
    clear_voice_match(state)
    pending = {"stage": "verify_existing", "existing_id": "owner", "embeddings": [np.array([0.0, 1.0])]}
    state.pending_voice_enroll = pending
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "verify me")
    assert pending["embeddings"] == [] and pending["retries"] == 1
    cli_voice.store.match.return_value = _candidate(maximum=0.99, average=0.99)
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "verify me again")
    np.testing.assert_allclose(cli_voice.store.match.call_args.args[0], [1.0, 0.0])
    assert state.user_id == "user:owner" and state.pending_voice_enroll is None


def test_cli_incompatible_enrollment_clears_pending_capture(cli_voice):
    state = _known_state()
    state.pending_voice_enroll = {"stage": "capture_phrase", "pending_name": "Owner", "remaining": 1,
                                  "embeddings": [np.ones(3)]}
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "a phrase")
    assert state.pending_voice_enroll is None
    cli_voice.store.add_profile.assert_not_called()


def test_cli_successful_enrollment_persists_each_sample_before_clearing_pending(cli_voice):
    state = _known_state(user_id="user:unknown")
    state.pending_voice_enroll = {"stage": "capture_phrase", "pending_name": "Owner", "remaining": 1,
                                  "embeddings": [np.array([1.0, 0.1])]}
    cli_voice.store.add_profile.return_value = SimpleNamespace(user_id="owner", name="Owner")
    cli_voice.run(state, np.ones(32000, dtype=np.int16), "a phrase")
    saved = cli_voice.store.add_profile.call_args.kwargs["embeddings"]
    assert len(saved) == 2
    assert state.pending_voice_enroll is None and state.user_id == "user:owner"
    assert state.pending_tool_call is None
    assert not state.memory_write_enabled


def test_discord_incompatible_enrollment_clears_pending_capture(discord_voice):
    case = discord_voice
    case.state.pending_voice_enroll = {"stage": "capture_phrase", "pending_name": "Owner", "remaining": 1,
                                       "embeddings": [np.ones(3)]}
    case.run()
    assert case.state.pending_voice_enroll is None
    case.store.upsert_profile_with_id.assert_not_called()


def test_discord_explicit_enrollment_replaces_only_authenticated_profile(discord_voice):
    case = discord_voice
    case.state.pending_voice_enroll = {"stage": "capture_phrase", "pending_name": "Owner", "remaining": 1,
                                       "embeddings": [np.array([1.0, 0.1])]}
    case.run()
    saved = case.store.upsert_profile_with_id.call_args.kwargs
    assert saved["user_id"] == "discord:42" and saved["replace_existing"] is True
    assert len(saved["embeddings"]) == 2
    assert case.state.pending_voice_enroll is None


@pytest.mark.parametrize("cached", [False, True])
def test_discord_accepted_same_voice_alias_preserves_pending_actions(discord_voice, cached):
    case = discord_voice
    case.namespace["IDENTITY"] = SimpleNamespace(
        resolve=lambda **k: "user:owner" if k.get("local_voice_id") == "owner" else "discord:42",
    )
    case.state.user_id = "user:owner"
    case.state.last_voice_match_user_id = "user:owner"
    case.router._user_labels["42"] = "Discord display name"
    case.namespace["PRINT_ROUTER_DEBUG"] = True
    pending = case.state.pending_tool_call
    if cached:
        case.router._voice_id_cache["42"] = ("owner", 0.9, 0.65, 150.0)
    else:
        case.store.match.return_value = _candidate(maximum=0.95, average=0.9)
    case.run()
    assert case.state.user_id == "user:owner"
    assert case.state.pending_tool_call is pending
    assert case.state.user_label == "Discord display name"


def test_discord_rejected_voice_alias_returns_to_transport_identity_and_clears_alias_context(discord_voice):
    case = discord_voice
    case.state.user_id = "user:owner"
    case.state.last_voice_match_user_id = "user:owner"
    case.router._user_labels["42"] = "Discord display name"
    case.run()
    assert case.state.user_id == "discord:42"
    assert case.state.pending_tool_call is None and case.state.relationship_hint is None
    assert case.state.user_label == "Discord display name"
