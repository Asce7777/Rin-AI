r"""Compare local Whisper models on audio files; never opens a mic or uses cloud STT.

Examples:
  python scripts/benchmark_rin_stt.py sample.wav --models small large-v3 --beams 1 5
  python scripts/benchmark_rin_stt.py --manifest samples.json --models large-v3-turbo --allow-download

Manifest: [{"audio": "sample.wav", "reference": "The words that were spoken."}]
Audio paths in a manifest are relative to that manifest. Downloads are opt-in;
new model weights go to .models/stt. Existing Hugging Face caches are read too.
Reports omit transcripts unless --include-transcripts is explicitly requested.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import unicodedata
import uuid

ROOT = Path(__file__).resolve().parents[1]


def words(text):
    """Case/punctuation normalization only; no semantic or number rewriting."""
    text = unicodedata.normalize("NFKC", text).lower().replace("\u2019", "'")
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text, flags=re.UNICODE)


def word_error(reference, hypothesis):
    reference, hypothesis = words(reference), words(hypothesis)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, 1):
        row = [i]
        for j, hyp_word in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (ref_word != hyp_word)))
        previous = row
    errors = previous[-1]
    return {"word_errors": errors, "reference_words": len(reference),
            "normalized_wer": errors / len(reference) if reference else (0.0 if not hypothesis else None)}


def load_samples(paths, manifest=None):
    samples = [{"audio": str(Path(path).resolve())} for path in paths]
    if manifest:
        manifest = Path(manifest).resolve()
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError("Manifest must be a JSON list of audio/reference objects.")
        for item in data:
            if not isinstance(item, dict) or not isinstance(item.get("audio"), str):
                raise ValueError("Each manifest item needs an audio path.")
            if "reference" in item and not isinstance(item["reference"], str):
                raise ValueError("Reference transcripts must be strings; omit unknown references.")
            entry = {"audio": str((manifest.parent / item["audio"]).resolve())}
            if "reference" in item:
                entry["reference"] = item["reference"]
            samples.append(entry)
    if not samples:
        raise ValueError("Provide at least one audio file or --manifest.")
    for sample in samples:
        if not Path(sample["audio"]).is_file():
            raise ValueError(f"Audio file not found: {sample['audio']}")
    return samples


def gpu_snapshot():
    """Board-wide usage includes other applications; this is not allocator peak."""
    try:
        proc = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if proc.returncode:
            return []
        return [{"name": name.strip(), "total_mib": int(total), "used_mib": int(used)}
                for name, total, used in (line.rsplit(",", 2) for line in proc.stdout.strip().splitlines())]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []


def timed_transcribe(model, audio, options, *, clock=time.perf_counter):
    """Include generator consumption; faster-whisper starts decoding lazily."""
    started = clock()
    segments, _ = model.transcribe(audio, **options)
    text = "".join(segment.text for segment in segments).strip()
    return text, clock() - started


def resolve_model(model_name, download_root, allow_download):
    from faster_whisper.utils import download_model
    if Path(model_name).is_dir():
        return str(Path(model_name).resolve())
    # Reuse workspace weights or the pre-existing cache without touching the
    # network. An explicit opt-in may fetch missing public weights locally.
    for cache in (download_root, None):
        try:
            return download_model(model_name, cache_dir=cache, local_files_only=True)
        except Exception:
            pass
    if not allow_download:
        raise RuntimeError(f"{model_name} is not cached. Use --allow-download to fetch weights into {download_root}.")
    Path(download_root).mkdir(parents=True, exist_ok=True)
    return download_model(model_name, cache_dir=download_root, local_files_only=False)


def run_model(plan):
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    # Rin's normal process imports Torch before inference through voice/model
    # setup. Load its installed runtime here too so Windows resolves CUDA DLLs.
    if os.name == "nt" and plan["device"] == "cuda":
        import torch  # noqa: F401
    import ctranslate2
    from faster_whisper import WhisperModel, decode_audio

    supported = sorted(ctranslate2.get_supported_compute_types(plan["device"]))
    if plan["compute_type"] not in supported and plan["compute_type"] not in {"default", "auto"}:
        raise ValueError(f"Compute type {plan['compute_type']} is not supported on {plan['device']}: {supported}")
    before = gpu_snapshot()
    started = time.perf_counter()
    model_path = resolve_model(plan["model"], plan["download_root"], plan["allow_download"])
    resolve_seconds = time.perf_counter() - started
    started = time.perf_counter()
    model = WhisperModel(model_path, device=plan["device"], compute_type=plan["compute_type"], local_files_only=True)
    load_seconds = time.perf_counter() - started
    audio_samples = []
    for sample in plan["samples"]:
        audio = decode_audio(sample["audio"], sampling_rate=16000)
        if not len(audio):
            raise ValueError(f"Empty audio file: {sample['audio']}")
        audio_samples.append((sample, audio))
    common = {"language": plan["language"], "condition_on_previous_text": False,
              "vad_filter": plan["vad_filter"], "temperature": 0.0,
              "hotwords": plan["hotwords"] or None}
    profiles = []
    for beam in plan["beams"]:
        options = {**common, "beam_size": beam}
        warmups = []
        for _ in range(plan["warmup"]):
            _, seconds = timed_transcribe(model, audio_samples[0][1], options)
            warmups.append(seconds)
        results = []
        observed = gpu_snapshot()
        for sample, audio in audio_samples:
            durations, hypotheses = [], []
            for _ in range(plan["repeats"]):
                text, seconds = timed_transcribe(model, audio, options)
                durations.append(seconds)
                hypotheses.append(text)
            seconds = len(audio) / 16000
            result = {"audio": sample["audio"], "audio_seconds": seconds,
                      "decode_seconds": durations, "median_seconds": statistics.median(durations),
                      "realtime_factor": statistics.median(durations) / seconds,
                      "distinct_hypotheses": len(set(hypotheses))}
            if "reference" in sample:
                result.update(word_error(sample["reference"], hypotheses[0]))
            if plan["include_transcripts"]:
                result["transcript"] = hypotheses[0]
                if "reference" in sample:
                    result["reference"] = sample["reference"]
            results.append(result)
            current = gpu_snapshot()
            if current and (not observed or current[0]["used_mib"] > observed[0]["used_mib"]):
                observed = current
        reference_words = sum(item.get("reference_words", 0) for item in results)
        errors = sum(item.get("word_errors", 0) for item in results)
        profiles.append({"beam_size": beam, "warmup_seconds": warmups,
                         "total_audio_seconds": sum(item["audio_seconds"] for item in results),
                         "total_median_decode_seconds": sum(item["median_seconds"] for item in results),
                         "reference_words": reference_words, "word_errors": errors,
                         "corpus_normalized_wer": errors / reference_words if reference_words else None,
                         "gpu_max_observed_board_usage": observed, "samples": results})
    return {"model": plan["model"], "resolved_model_path": model_path,
            "device": plan["device"], "compute_type": plan["compute_type"],
            "supported_compute_types": supported, "model_resolve_seconds": resolve_seconds,
            "model_load_seconds": load_seconds, "gpu_before": before,
            "settings": common, "profiles": profiles}


def worker(plan_path, result_path):
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    try:
        result = run_model(plan)
    except Exception as exc:
        result = {"model": plan["model"], "error": f"{type(exc).__name__}: {exc}"}
    Path(result_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 1 if "error" in result else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="*")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--models", nargs="+", default=["small", "large-v3-turbo", "distil-large-v3.5", "large-v3"])
    parser.add_argument("--beams", nargs="+", type=int, default=[1, 5])
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--language", default="en")
    parser.add_argument("--hotwords", default="Rin")
    parser.add_argument("--vad-filter", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--download-root", type=Path, default=ROOT / ".models" / "stt")
    parser.add_argument("--include-transcripts", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / ".test_runs" / "stt-benchmark" / "latest.json")
    parser.add_argument("--model-timeout", type=float, default=1800)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        return worker(*args.worker)
    if args.repeats < 1 or args.warmup < 0 or any(beam < 1 for beam in args.beams) or args.model_timeout <= 0:
        parser.error("Use positive repeats/beam sizes/timeout and nonnegative warmup count.")
    try:
        samples = load_samples(args.audio, args.manifest)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output = args.output.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    work = args.output.parent / f"run-{uuid.uuid4().hex[:10]}"
    work.mkdir()
    packages = {}
    for name in ("faster-whisper", "ctranslate2", "torch", "huggingface-hub"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "packages": packages,
              "scope": "Raw local ASR only; excludes mic/DSP/VAD capture delay, CPU fallback, brain, and TTS.",
              "memory_note": "GPU memory is sampled board-wide usage, not a peak or model-only measurement.",
              "normalization": "Unicode case/punctuation normalization; numbers and contractions are not expanded.",
              "models": []}
    for index, model_name in enumerate(args.models):
        plan = {"model": model_name, "samples": samples, "device": args.device, "compute_type": args.compute_type,
                "language": args.language, "hotwords": args.hotwords, "vad_filter": args.vad_filter,
                "repeats": args.repeats, "warmup": args.warmup, "beams": args.beams,
                "download_root": str(args.download_root.resolve()), "allow_download": args.allow_download,
                "include_transcripts": args.include_transcripts}
        plan_path, result_path = work / f"{index}-plan.json", work / f"{index}-result.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        print(f"Benchmarking {model_name} ({args.device}/{args.compute_type})...", flush=True)
        try:
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", str(plan_path), str(result_path)],
                                  timeout=args.model_timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result_path.is_file():
                result = json.loads(result_path.read_text(encoding="utf-8"))
            else:
                result = {"model": model_name, "error": f"Worker exited {proc.returncode} without a report; check CUDA/runtime errors above."}
        except subprocess.TimeoutExpired:
            result = {"model": model_name, "error": f"Worker exceeded {args.model_timeout:g}s and was stopped."}
        finally:
            # Plans contain reference text even when the final report does not.
            plan_path.unlink(missing_ok=True)
        report["models"].append(result)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if "error" in result:
            print(f"  ERROR: {result['error']}", flush=True)
        else:
            for profile in result["profiles"]:
                wer = profile["corpus_normalized_wer"]
                quality = "no reference" if wer is None else f"WER={wer:.1%}"
                print(f"  beam={profile['beam_size']} decode={profile['total_median_decode_seconds']:.3f}s / "
                      f"{profile['total_audio_seconds']:.2f}s audio; {quality}", flush=True)
    print(f"Report: {args.output}")
    return int(any("error" in item for item in report["models"]))


if __name__ == "__main__":
    raise SystemExit(main())
