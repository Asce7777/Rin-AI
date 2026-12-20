"""Preferences remain local, credential-free, and safe to inspect offline."""
from dataclasses import asdict
import json
import os
from pathlib import Path

import pytest

from rin_app import settings


@pytest.mark.parametrize("value", [[], None, {"unknown": True}, {"input_device": 0},
                                   {"input_device": "bad\nselector"}, {"output_device": "bad\0selector"},
                                   {"input_device": "x" * 501}, {"stt_profile": "missing"},
                                   {"show_avatar": 1}, {"allow_cloud_transcription": "false"}])
def test_settings_reject_invalid_or_unknown_values(value):
    with pytest.raises(ValueError):
        settings.AppSettings.from_mapping(value)


def test_a_saved_file_keeps_every_valid_preference_past_an_unknown_key_or_a_bad_value(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "environment_values", lambda root: {"RIN_INPUT_DEVICE": "from-env"})
    path = tmp_path / ".rin" / "settings.json"
    path.parent.mkdir()
    path.write_text(json.dumps({
        "input_device": " USB mic, MME ", "output_device": "USB speaker, MME", "show_avatar": False,
        "chattiness": "chatty", "liveliness": "calm", "step_aside": False, "desktop_on_launch": True,
        "stt_profile": "a-profile-that-was-retired", "allow_cloud_transcription": "yes",
        "renamed_in_a_later_version": 3}), encoding="utf-8")
    loaded = settings.load_settings(path, tmp_path)
    assert loaded == settings.AppSettings(
        input_device="USB mic, MME", output_device="USB speaker, MME", show_avatar=False, chattiness="chatty",
        liveliness="calm", step_aside=False, desktop_on_launch=True,
        stt_profile=settings.AppSettings().stt_profile, allow_cloud_transcription=False)   # only these two fell back
    settings.save_settings(loaded, path)
    assert settings.load_settings(path, tmp_path) == loaded
    # Saving a preference from the app stays strict, and a file that is not preferences at all is still an error.
    with pytest.raises(ValueError):
        settings.AppSettings.from_mapping({"renamed_in_a_later_version": 3})
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        settings.load_settings(path, tmp_path)


def test_restart_fields_are_exactly_what_a_voice_session_reads_at_start_and_cannot_change_live(tmp_path, monkeypatch):
    from dataclasses import fields, replace
    monkeypatch.setattr(settings, "environment_values", lambda root: {})
    monkeypatch.setattr(settings, "cached_model_path", lambda *args: None)
    base = settings.AppSettings()
    other = {"input_device": "1", "output_device": "2", "stt_profile": "small", "show_avatar": False,
             "allow_cloud_transcription": True, "chattiness": "chatty", "liveliness": "calm", "step_aside": False,
             "desktop_on_launch": True, "camera_on_launch": False}
    assert set(other) == {field.name for field in fields(settings.AppSettings)}    # a new preference must be classified
    started_with = settings.runtime_environment(base, root=tmp_path)
    read_at_start = {name for name, value in other.items()
                     if settings.runtime_environment(replace(base, **{name: value}), root=tmp_path) != started_with}
    # Liveliness is passed at start as well, but the app sends a change to her running body at once.
    assert read_at_start - {"liveliness"} == set(settings.VOICE_RESTART_FIELDS)
    for name, value in other.items():
        assert settings.needs_voice_restart(base, replace(base, **{name: value})) is (name in settings.VOICE_RESTART_FIELDS)


def test_settings_preserve_device_zero_and_trim_names():
    selected = settings.AppSettings.from_mapping({"input_device": " 0 ", "output_device": " USB speaker, MME "})
    assert selected.input_device == "0" and selected.output_device == "USB speaker, MME"
    assert not selected.allow_cloud_transcription


def test_saved_preferences_never_copy_environment_credentials_or_modify_dotenv(tmp_path, monkeypatch):
    dotenv = tmp_path / ".env"
    original = "OPENAI_API_KEY=private-env-key\nRIN_INPUT_DEVICE=old-device\nRIN_LOCAL_WHISPER_MODEL=small\n"
    dotenv.write_text(original, encoding="utf-8")
    monkeypatch.setenv("SERVICE_TOKEN", "private-inherited-token")
    selected = settings.AppSettings(input_device="USB mic, MME", output_device="USB speaker, MME",
                                    stt_profile="turbo", show_avatar=False, allow_cloud_transcription=True)
    path = tmp_path / ".rin" / "settings.json"
    settings.save_settings(selected, path)
    serialized = path.read_text(encoding="utf-8")
    assert json.loads(serialized) == asdict(selected)
    assert set(json.loads(serialized)) == {"input_device", "output_device", "stt_profile", "show_avatar",
                                           "allow_cloud_transcription", "chattiness",
                                           "liveliness", "step_aside", "desktop_on_launch",
                                           "camera_on_launch"}
    assert "private-env-key" not in serialized and "private-inherited-token" not in serialized
    assert "OPENAI_API_KEY" not in serialized and "SERVICE_TOKEN" not in serialized
    assert dotenv.read_text(encoding="utf-8") == original
    assert not path.with_suffix(".json.tmp").exists()
    assert settings.load_settings(path, tmp_path) == selected


def test_environment_overrides_dotenv_without_changing_either(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("RIN_LOCAL_WHISPER_MODEL=small\nONLY_DOTENV_TEST=value\nUNSET_DOTENV_TEST\n", encoding="utf-8")
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("UNSET_DOTENV_TEST", raising=False)
    monkeypatch.setenv("RIN_LOCAL_WHISPER_MODEL", "large-v3")
    env = settings.environment_values(tmp_path)
    assert env["RIN_LOCAL_WHISPER_MODEL"] == "large-v3" and env["ONLY_DOTENV_TEST"] == "value"
    assert "UNSET_DOTENV_TEST" not in env
    env["RIN_LOCAL_WHISPER_MODEL"] = "other"
    assert os.environ["RIN_LOCAL_WHISPER_MODEL"] == "large-v3"
    assert "small" in path.read_text(encoding="utf-8")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    assert "ONLY_DOTENV_TEST" not in settings.environment_values(tmp_path)


@pytest.mark.parametrize("env,profile", [({}, "turbo"), ({"RIN_LOCAL_WHISPER_MODEL": "small"}, "custom"),
                                         ({"RIN_LOCAL_WHISPER_DEVICE": "cpu"}, "custom")])
def test_first_launch_preserves_explicit_recognizer_and_never_inherits_cloud_permission(tmp_path, monkeypatch, env, profile):
    env = env | {"RIN_INPUT_DEVICE": "USB mic, MME", "RIN_OUTPUT_DEVICE": "USB speaker, MME",
                 "RIN_ALLOW_CLOUD_FALLBACK": "1", "RIN_STT_MODE": "realtime"}
    monkeypatch.setattr(settings, "environment_values", lambda root: dict(env))
    selected = settings.load_settings(tmp_path / "missing.json", tmp_path)
    assert selected.stt_profile == profile and not selected.allow_cloud_transcription
    assert selected.input_device == "USB mic, MME" and selected.output_device == "USB speaker, MME"


@pytest.mark.parametrize("profile,model,beam", [("small", "small", "1"), ("turbo", "large-v3-turbo", "5"),
                                               ("distil", "distil-whisper/distil-large-v3.5-ct2", "5"),
                                               ("quality", "large-v3", "5")])
def test_profile_uses_cached_model_and_local_gpu_settings(tmp_path, monkeypatch, profile, model, beam):
    existing = {"RIN_STT_MODE": "realtime", "RIN_ALLOW_CLOUD_FALLBACK": "1",
                "RIN_LOCAL_WHISPER_DEVICE": "cpu", "RIN_LOCAL_WHISPER_COMPUTE": "int8"}
    monkeypatch.setattr(settings, "environment_values", lambda root: dict(existing))
    cached, lookups = tmp_path / "cached-model", []

    def resolve(model_id, root):
        lookups.append((model_id, root))
        return str(cached)

    monkeypatch.setattr(settings, "cached_model_path", resolve)
    selected = settings.AppSettings(stt_profile=profile, input_device="0", output_device="USB speaker, MME", show_avatar=False)
    stop_file = tmp_path / "sessions" / "test" / "stop"
    env = settings.runtime_environment(selected, root=tmp_path, stop_file=stop_file)
    assert lookups == [(model, tmp_path)] and env["RIN_LOCAL_WHISPER_MODEL"] == str(cached)
    assert env["RIN_LOCAL_WHISPER_BEAM"] == beam
    assert env["RIN_LOCAL_WHISPER_DEVICE"] == "cuda" and env["RIN_LOCAL_WHISPER_COMPUTE"] == "float16"
    assert env["RIN_LOCAL_WHISPER_CONDITION_ON_PREV"] == env["RIN_LOCAL_WHISPER_VAD_FILTER"] == "0"
    assert env["RIN_STT_MODE"] == "local" and env["RIN_ALLOW_CLOUD_FALLBACK"] == "0"
    assert env["RIN_INPUT_DEVICE"] == "0" and env["RIN_OUTPUT_DEVICE"] == "USB speaker, MME"
    assert env["RIN_CONTROL_STOP_FILE"] == str(stop_file)
    assert env["RIN_CONTROL_PARENT_PID"] == str(os.getpid())
    assert env["RIN_AVATAR_ENABLED"] == "0" and env["RIN_START_MODE"] == "wakeword"
    assert existing["RIN_STT_MODE"] == "realtime"


def test_custom_configuration_is_preserved_and_cloud_requires_explicit_setting(tmp_path, monkeypatch):
    existing = {"RIN_LOCAL_WHISPER_MODEL": "custom/model", "RIN_LOCAL_WHISPER_BEAM": "7",
                "RIN_LOCAL_WHISPER_DEVICE": "cpu", "RIN_LOCAL_WHISPER_COMPUTE": "int8",
                "RIN_LOCAL_WHISPER_VAD_FILTER": "1", "OPENAI_API_KEY": "private-worker-secret"}
    monkeypatch.setattr(settings, "environment_values", lambda root: dict(existing))
    monkeypatch.setattr(settings, "cached_model_path", lambda *args: pytest.fail("Custom configuration must not resolve/download profiles"))
    selected = settings.AppSettings(stt_profile="custom", allow_cloud_transcription=True)
    env = settings.runtime_environment(selected, root=tmp_path)
    assert all(env[key] == value for key, value in existing.items())
    assert env["RIN_STT_MODE"] == "local" and env["RIN_ALLOW_CLOUD_FALLBACK"] == "1"
    spec = settings.effective_stt(selected, tmp_path)
    assert spec["model"] == "custom/model" and spec["device"] == "cpu" and spec["beam"] == "7"
    assert "private-worker-secret" not in json.dumps(spec)


@pytest.fixture
def offline_cache(tmp_path, monkeypatch):
    hub = pytest.importorskip("huggingface_hub")
    from huggingface_hub import constants
    global_cache = tmp_path / "global-hub"
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(global_cache))

    def no_download(*args, **kwargs):
        pytest.fail("Opening preferences/cache inspection must never download models")

    monkeypatch.setattr(hub, "snapshot_download", no_download)
    monkeypatch.setattr(hub, "hf_hub_download", no_download)
    return hub, global_cache


def write_cached_model(path):
    path.mkdir(parents=True)
    (path / "model.bin").write_bytes(b"test model placeholder")
    (path / "config.json").write_text("{}", encoding="utf-8")
    return path / "model.bin"


def test_workspace_cache_precedes_global_and_requires_no_download(tmp_path, monkeypatch, offline_cache):
    hub, global_cache = offline_cache
    filename = write_cached_model(tmp_path / ".models" / "stt" / "snapshot")
    queries = []

    def lookup(repository, name, *, cache_dir):
        queries.append((repository, name, Path(cache_dir)))
        return str(filename)

    monkeypatch.setattr(hub, "try_to_load_from_cache", lookup)
    assert settings.cached_model_path("large-v3-turbo", tmp_path) == str(filename.parent)
    assert queries == [("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "model.bin", tmp_path / ".models/stt")]


def test_global_cache_is_used_only_after_workspace_miss(tmp_path, monkeypatch, offline_cache):
    hub, global_cache = offline_cache
    filename = write_cached_model(global_cache / "snapshot")
    queried = []

    def lookup(repository, name, *, cache_dir):
        queried.append(Path(cache_dir))
        return str(filename) if Path(cache_dir) == global_cache else None

    monkeypatch.setattr(hub, "try_to_load_from_cache", lookup)
    assert settings.cached_model_path("small", tmp_path) == str(filename.parent)
    assert queried == [tmp_path / ".models/stt", global_cache]


def test_missing_or_incomplete_cache_stays_offline_and_preserves_selected_model(tmp_path, monkeypatch, offline_cache):
    hub, _ = offline_cache
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "model.bin").write_bytes(b"partial")
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *args, **kwargs: str(incomplete / "model.bin"))
    monkeypatch.setattr(settings, "environment_values", lambda root: {})
    assert settings.cached_model_path("large-v3", tmp_path) is None
    selected = settings.AppSettings(stt_profile="quality")
    env = settings.runtime_environment(selected, root=tmp_path)
    assert env["RIN_LOCAL_WHISPER_MODEL"] == "large-v3"  # Never silently downgrade to a cached small model.
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *args, **kwargs: object())
    assert settings.cached_model_path("small", tmp_path) is None


def test_direct_local_model_and_unknown_identifier_never_query_remote_cache(tmp_path, monkeypatch, offline_cache):
    hub, _ = offline_cache
    filename = write_cached_model(tmp_path / "my-model")
    monkeypatch.setattr(hub, "try_to_load_from_cache", lambda *args, **kwargs: pytest.fail("Unexpected cache query"))
    assert settings.cached_model_path(str(filename.parent), tmp_path) == str(filename.parent.resolve())
    assert settings.cached_model_path("unregistered/custom-model", tmp_path) is None
