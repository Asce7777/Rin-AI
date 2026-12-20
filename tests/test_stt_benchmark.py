import json
from types import SimpleNamespace

import pytest

from scripts.benchmark_rin_stt import load_samples, resolve_model, timed_transcribe, word_error


def test_wer_counts_insertions_deletions_substitutions_and_normalizes_punctuation():
    assert word_error("Hello, RIN!", "hello rin") == {"word_errors": 0, "reference_words": 2, "normalized_wer": 0}
    assert word_error("please turn the light off", "please turn lights off now")["word_errors"] == 3
    assert word_error("don’t stop", "don't stop")["word_errors"] == 0
    assert word_error("one two", "1 2")["normalized_wer"] == 1


def test_empty_reference_reports_hallucination_without_division_by_zero():
    assert word_error("", "")["normalized_wer"] == 0
    result = word_error("", "thanks for watching")
    assert result["word_errors"] == 3 and result["normalized_wer"] is None


def test_transcription_timer_includes_lazy_generator_execution():
    tick = [0.0]

    def transcribe(audio, **options):
        assert options == {"beam_size": 5}
        tick[0] += 1

        def segments():
            tick[0] += 4
            yield SimpleNamespace(text=" recognized text")

        return segments(), None

    text, elapsed = timed_transcribe(SimpleNamespace(transcribe=transcribe), object(), {"beam_size": 5}, clock=lambda: tick[0])
    assert text == "recognized text" and elapsed == 5


def test_manifest_paths_are_relative_and_empty_reference_is_retained(tmp_path):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"test")
    manifest = tmp_path / "samples.json"
    manifest.write_text(json.dumps([{"audio": "sample.wav", "reference": ""}]), encoding="utf-8")
    assert load_samples([], manifest) == [{"audio": str(audio), "reference": ""}]


def test_missing_audio_and_malformed_manifest_fail_before_model_loading(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_samples([tmp_path / "missing.wav"])
    manifest = tmp_path / "samples.json"
    manifest.write_text('{"audio":"sample.wav"}', encoding="utf-8")
    with pytest.raises(ValueError, match="JSON list"):
        load_samples([], manifest)


def test_model_resolution_reuses_global_cache_without_a_network_request(monkeypatch, tmp_path):
    from faster_whisper import utils
    calls = []

    def download(model, *, cache_dir=None, local_files_only=False):
        calls.append((model, cache_dir, local_files_only))
        assert local_files_only, "offline resolution tried to download"
        if cache_dir is not None:
            raise FileNotFoundError()
        return "existing-global-snapshot"

    monkeypatch.setattr(utils, "download_model", download)
    assert resolve_model("large-v3-turbo", str(tmp_path), False) == "existing-global-snapshot"
    assert len(calls) == 2


def test_uncached_model_requires_explicit_download_opt_in(monkeypatch, tmp_path):
    from faster_whisper import utils
    calls = []

    def download(model, *, cache_dir=None, local_files_only=False):
        calls.append(local_files_only)
        if local_files_only:
            raise FileNotFoundError()
        assert cache_dir == str(tmp_path)
        return "new-workspace-snapshot"

    monkeypatch.setattr(utils, "download_model", download)
    with pytest.raises(RuntimeError, match="--allow-download"):
        resolve_model("large-v3-turbo", str(tmp_path), False)
    assert calls == [True, True]
    assert resolve_model("large-v3-turbo", str(tmp_path), True) == "new-workspace-snapshot"
    assert calls[-3:] == [True, True, False]


def test_worker_writes_a_failure_report_instead_of_hiding_unsupported_compute(monkeypatch, tmp_path):
    from scripts import benchmark_rin_stt as benchmark
    plan = tmp_path / "plan.json"
    result = tmp_path / "result.json"
    plan.write_text(json.dumps({"model": "large-v3-turbo"}), encoding="utf-8")

    def fail(_plan):
        raise ValueError("unsupported compute")

    monkeypatch.setattr(benchmark, "run_model", fail)
    assert benchmark.worker(plan, result) == 1
    assert json.loads(result.read_text())["error"] == "ValueError: unsupported compute"
