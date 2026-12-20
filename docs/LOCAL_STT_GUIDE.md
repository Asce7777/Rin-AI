# Choosing Rin's local speech recognizer

For this machine, **Whisper large-v3-turbo is the first upgrade to evaluate**, with CUDA, float16, English, and beam size 5. It uses the existing faster-whisper backend and leaves Rin's microphone, continuation, voice identity, and transcript filtering pipeline intact. Distil-Large-v3.5 is a particularly fast English alternative. Keep full large-v3 available as an accuracy comparison; a larger model is not automatically better on every utterance.

The pre-existing configuration was `small`, CUDA, float16, beam 1. The new Control Center defaults to **large-v3-turbo, CUDA, float16, beam 5** unless an explicit recognizer override already exists. Saved app preferences override the app-launched session; `.env` and the console entry point are preserved. The selected microphone remains the Windows default unless you select another device. Model comparisons do not change Rin's pause timer.

## Measurements on this PC

Hardware: NVIDIA GeForce RTX 5090, 32,607 MiB reported VRAM. Runtime: faster-whisper 1.2.1, CTranslate2 4.6.3, Torch 2.11.0.dev20260127+cu130. No Ollama model was loaded during the first isolated measurements. A follow-up with the configured `qwen3.8:27b` brain and 65,536-token context resident is reported below.

The first comparison used faster-whisper's public **11-second JFK test clip**, five timed repetitions after a warmup, language `en`, temperature zero, no internal VAD, and previous-text conditioning disabled. Timings include consumption of the lazy segment generator. They exclude model loading, audio-file decoding, microphone processing, endpoint delay, brain work, and TTS.

| Model | Beam 1, warm decode | Beam 5, warm decode | Weight files | Approx. added board VRAM during test |
| --- | ---: | ---: | ---: | ---: |
| Current small | 143 ms | 213 ms | 0.45 GiB | 1.0 GiB |
| large-v3-turbo | 98 ms | 144 ms | 1.51 GiB | 2.6 GiB |
| Distil-Large-v3.5 | 82 ms | 114 ms | 1.41 GiB | 2.3 GiB |
| large-v3 | 368 ms | 460 ms | 2.88 GiB | 4.2 GiB |

**All four had zero normalized word errors on this easy clip. That does not establish a quality ranking.** The useful result is that turbo beam 5 matched small beam 1's decoding time here, and Distil beam 5 was faster. These are local measurements, not upstream marketing figures. Memory is sampled whole-board usage minus the pre-load reading; it is not a process allocator peak and other apps can affect it. Raw reports are in `.test_runs/stt-benchmark/cached-models.json` and `new-models.json`.

An unrestricted local-runtime check of turbo measured **1.290 seconds to load**, **0.685 seconds for its first inference**, and **0.135 seconds median for subsequent inferences** on the same clip. Earlier 22–24-second first-inference measurements occurred inside the restrictive tool sandbox and did not reproduce in normal runtime access. They must not be presented as Rin's normal startup behavior. The exact sandbox mechanism was not isolated. Evidence: `.test_runs/stt-benchmark/native-runtime-check.json`.

A second test used 16 **synthetic** clips generated offline by Windows David/Zira voices: four phrases per voice, each clean and with deterministic white noise at 8 dB RMS signal-to-noise ratio. The phrases included `Rin`, Blender, microphone/transcription terms, and short yes/no replies. Total: 71.96 seconds and 140 reference words. It used three repetitions per clip. No microphone or paid TTS service was used.

| Model | Beam 5 total of per-clip median decoding times | Normalized word errors |
| --- | ---: | ---: |
| small | 1.624 s | 0 / 140 |
| large-v3-turbo | 1.482 s | 0 / 140 |
| Distil-Large-v3.5 | 1.423 s | 0 / 140 |
| large-v3 | 3.934 s | 0 / 140 |

Full large-v3 at beam 1 made one `Rin` → `RIM` substitution on a noisy synthetic clip; beam 5 corrected it. The other models at beam 1 also scored zero errors. This small synthetic test is a functionality/latency check, **not a real-room accuracy benchmark**. It shows why keeping a full-model comparison is useful but does not justify declaring it universally superior. Raw data and fixture-generation instructions remain in `.test_runs/stt-benchmark/synthetic-results.json`, `synthetic-samples.json`, and `make_demo.py`.

## Profiles to compare

### Shared GPU check

A follow-up loaded the already-cached `qwen3.8:27b` Q4_K_M brain with its configured **65,536-token context**, using one synthetic prompt and no personal conversation. Ollama reported the model fully GPU-resident. With it resident, the same public clip decoded at beam 5 in **137 ms for Turbo**, **113 ms for Distil**, and **395 ms for full large-v3** (medians of five warm runs). Turbo therefore retained its speed in this memory-sharing check. Maximum observed board usage during the Turbo samples was **27,191 MiB of 32,607 MiB** (about 26.6 of 31.8 GiB), leaving roughly 5.3 GiB. Full large-v3 reached 28,894 MiB.

This was co-residency, not simultaneous language-model generation. It did not exercise voice-ID inference, a full conversation, TTS or a freshly opened avatar together. Readings include all board allocations; leave room for other GPU applications. The temporary brain load had a three-minute expiry, with no existing loaded model evicted. Evidence: `.test_runs/stt-benchmark/with-brain-residency.json` and `with-brain-asr.json`. The check uses Ollama's documented [generation](https://docs.ollama.com/api/generate) and [running-model inventory](https://docs.ollama.com/api/ps) endpoints.

### Available application profiles

| Choice | Model value | Compute | Beam | Purpose |
| --- | --- | --- | ---: | --- |
| Recommended candidate | `large-v3-turbo` | CUDA `float16` | 5 | Fast multilingual model with stronger capacity than small |
| Fast English candidate | `distil-whisper/distil-large-v3.5-ct2` | CUDA `float16` | 5 | English conversation; use the official converted checkpoint |
| Full-model comparison | `large-v3` | CUDA `float16` | 5 | Compare difficult names, accents, noise, and long turns |
| Existing baseline | `small` | CUDA `float16` | 1 | Reproduce the previous recognizer |

Use language `en` for English, `condition_on_previous_text=False` for independent conversational turns, and the existing vocabulary hints such as `Rin`. Keep faster-whisper's internal VAD off while evaluating Rin's already-segmented microphone turns, so the comparison does not change two segmentation systems simultaneously. Test additional names in `RIN_LOCAL_WHISPER_HOTWORDS` rather than supplying a long fictional prompt.

On this installed CTranslate2 build, the GPU capability query returns `float16`, `float32`, and `bfloat16`; it does **not** report `int8_float16`. Do not select GPU INT8 just because a generic benchmark recommends it. CPU INT8 is a different capability. The existing CPU fallback remains a recovery path and does not change the selected model to a smaller one.

## Repeatable local benchmark

The benchmark never opens a microphone or sends audio to a service. It runs one model per subprocess so GPU allocations are released between models and native runtime failures are isolated. Cached models work offline. `--allow-download` explicitly permits missing public weights to be fetched into `.models/stt`; it does not upload audio. Reports omit transcript text unless `--include-transcripts` is requested.

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_rin_stt.py path\to\sample.wav --models small large-v3-turbo distil-whisper/distil-large-v3.5-ct2 large-v3 --beams 1 5
```

For accuracy evaluation, create a local JSON manifest whose audio paths are relative to the manifest:

```json
[
  {"audio": "quiet.wav", "reference": "Rin please explain this Blender joint"},
  {"audio": "short.wav", "reference": "yes please"},
  {"audio": "silence.wav", "reference": ""}
]
```

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_rin_stt.py --manifest samples.json --models small large-v3-turbo distil-whisper/distil-large-v3.5-ct2 large-v3 --beams 1 5 --repeats 5 --output .test_runs\stt-benchmark\my-voice.json
```

Use 20–50 utterances that cover quiet speech, normal speech, a fan, distance, names, corrections, short answers, and a few genuine silences. Written references must match what was actually spoken. The metric normalizes case and punctuation; it deliberately does not turn digits into words or expand contractions, so inspect those differences. Empty references count inserted words without dividing by zero. This is raw recognizer evaluation; test the full app afterward to check microphone selection, clipped beginnings, interruptions, and the transcript filter.

For the first run on uncached models, add `--allow-download`. For CPU testing, use `--device cpu --compute-type int8`. The timeout is per model and can be increased with `--model-timeout` for slow downloads or a large corpus.

## Cache and app integration

The project now contains the turbo and Distil weights under `.models/stt` (about 2.92 GiB combined). Small and full large-v3 already existed in the user's Hugging Face cache. The benchmark checks the project cache first, then the existing global cache, and only downloads with the explicit flag. Using the resolved local snapshot directory as `RIN_LOCAL_WHISPER_MODEL` lets the app reuse these weights without another download.

The upstream faster-whisper alias `large-v3-turbo` currently points to `mobiuslabsgmbh/faster-whisper-large-v3-turbo`, a CTranslate2 conversion. The downloaded Distil model is published directly by the Distil-Whisper team. Neither requires remote model code. Weight directories can be retained alongside each other; only the selected model needs to occupy GPU memory.

## Other recognizers worth evaluating separately

- **Parakeet TDT 0.6B v3:** NVIDIA's 600M-parameter recognizer supports 25 European languages and publishes a NeMo integration. Its model card lists Linux as the supported operating system, so a Windows deployment needs a separately validated integration, potentially a WSL service. Its throughput claims are not measurements of Rin's short-turn latency. It is not a model-name replacement for `WhisperModel`. [NVIDIA model card](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)
- **Qwen3-ASR 0.6B / 1.7B:** Qwen publishes multilingual offline/streaming models and a separate `qwen-asr` package. The documented fast streaming path uses vLLM, and upstream recommends an isolated environment. Evaluate it in a separate environment/service instead of upgrading Rin's dependencies in place; local Windows latency and memory have not been measured here. [Official Qwen3-ASR repository](https://github.com/QwenLM/Qwen3-ASR)
- **Whisper.cpp:** worth considering for a low-power robot endpoint or alternative native runtime, but changing inference engines adds integration work. The existing PC already runs the tested CUDA faster-whisper path quickly. Keep recognition on the PC for the first robot prototype and stream audio rather than putting a large recognizer on a tiny board. [Official whisper.cpp repository](https://github.com/ggml-org/whisper.cpp)

Upstream context: Turbo prunes Whisper large-v3's decoder from 32 layers to 4, trading some quality for speed. Distil-Large-v3.5 targets English and publishes a different short-form/long-form accuracy tradeoff. These are model-author results, not guarantees on a headset or across-room mic. [Turbo model card](https://huggingface.co/openai/whisper-large-v3-turbo), [Distil model card](https://huggingface.co/distil-whisper/distil-large-v3.5), [official CTranslate2 conversion](https://huggingface.co/distil-whisper/distil-large-v3.5-ct2)

The installed faster-whisper runtime already supports these model families. Its official Windows GPU instructions require appropriate CUDA/cuDNN libraries and note that inference starts when the segment generator is consumed; the benchmark accounts for that. Avoid copying Linux-only dependency commands into this working Windows environment. [faster-whisper instructions](https://github.com/SYSTRAN/faster-whisper)

For across-room use, improving microphone placement and acoustic echo cancellation may matter more than changing an already competent recognizer. Use the audio diagnostics and route both microphone and playback through the same AEC speakerphone when testing that hardware. Noise reduction alone does not cancel Rin's speaker playback.
