# Rin

A Windows voice assistant with local-first transcription, local/cloud language
models, memory, tools, Discord integration and a Blender-authored desktop avatar.

## Use the installed project

Double-click **Start Rin.cmd**. It is the only launcher. It opens the **Rin
Control Center** with six pages:

- **Dashboard** — what Rin is doing, this computer's vital signs, Rin herself
  (**Bring Rin onto the desktop** and she walks, climbs your windows, naps and
  reacts to you; see [Rin on your desktop](docs/rin-desktop-life.md)), and the
  controls for voice and Discord.
- **Chat** — type to Rin: the same brain, memory and tools as her voice, without
  the microphone. See [Rin as a companion and a right hand](docs/rin-companion.md)
  for what she can do, what she says unasked, and how to tune her character.
- **Jobs** — find roles at Lockheed Martin and Northrop Grumman, tick the ones
  you want, and press **Apply to selected**. Rin fills in and submits each
  application from your saved facts, shows her live progress, and lists anything
  that needs you with the one step that fixes it (sign in, answer a new
  question, accept certification text). See [job applications](docs/rin-autonomy.md).
- **Studio** — Rin writes a short story, has a cloud video model film it, edits it with
  her narration and captions, and shows it to you. Press **Post** and it goes to her
  YouTube channel; she reads the first day's numbers and lets them decide what she makes
  next. Filming stays inside a daily budget you set, and nothing is posted without you
  unless you say so. See [Rin's video studio](docs/rin-studio.md) for the keys it needs.
- **Voice & audio** — devices, speech-recognition profile, desktop avatar, and how
  talkative Rin is.
- **Activity** — session log and diagnostics.

Opening the app does not start the microphone, a model, or any site visit.
Rin's chat model loads when you send your first typed message.
The 3D workshop and audio check are buttons inside the app.

Choose devices and a local transcription profile in the app, then save. Its default
profile is **Large v3 Turbo**, CUDA/float16, beam 5, unless an existing explicit
recognizer configuration is present. Cloud transcription fallback is off by default.
Turbo and Distil weights are cached locally on this installation.

App preferences live in `.rin/settings.json`. Keep credentials and advanced runtime
settings in `.env`; the app does not rewrite that file. Existing brain and speech
generation providers are preserved, so local transcription does not imply that
every service is local. The launcher uses this project's `.venv`.

See the [Control Center guide](docs/RIN_APP_GUIDE.md) for lifecycle, settings,
microphone measurement and troubleshooting, and the [measured speech comparison](docs/LOCAL_STT_GUIDE.md)
for the local model choices. The console entry point remains `.venv\Scripts\python.exe main.py`.

## Across-room, hands-free audio

Use a USB speakerphone with acoustic echo cancellation, or a supported microphone
array with its playback-reference path connected. Send Rin's speech through the
same device. A close-talk desk microphone is less suitable for this use.

Use **Voice & audio** to select the input and output. For the console entry point,
list device selectors with `.venv\Scripts\python.exe scripts\check_rin_audio.py`,
then set them in `.env`:

```dotenv
RIN_INPUT_DEVICE="your exact microphone name, its host API"
RIN_OUTPUT_DEVICE="your exact speaker name, its host API"
```

Use the actual names and host APIs printed by the check, not the placeholders above.
For AEC hardware, select its microphone and speaker together. The current capture
pipeline needs an input backend supporting 16 kHz mono: the installed HS80 works
through MME, but its WASAPI entry rejected that format during this check. Do not
switch backend solely because it sounds newer; check the selected device first.
The selection applies to wake-word listening, conversation capture and interruption
detection. An empty value uses the Windows default. Device indices work too, but
can change when USB devices reconnect. An invalid explicit choice produces an
error instead of silently listening to a different microphone.

To measure your room, stop Rin and choose **Measure microphone** in the app,
or run this command and follow its quiet and speaking prompts:

```powershell
.venv\Scripts\python.exe scripts\check_rin_audio.py --calibrate
```

Calibration keeps level statistics only; it does not save, transcribe or upload
audio. It reports input levels, clipping and suggested thresholds. It does not
silently change `.env`. Test from your normal speaking distance, including while
Rin's speaker is playing. Software noise reduction alone does not provide acoustic
echo cancellation.

See [microphones, STT alternatives and a tiny robot](docs/rin-hardware-and-speech-options.md)
for the local-first upgrade path, hardware options and sources.

## Development and verification

Rin applies to jobs through her own Chrome profile, so sign in to each employer
once from the Jobs page (**Sign in to …**); being signed in in your everyday
browser does not count. Applying needs the optional browser dependency in
`requirements-browser.txt` (already installed here). The same actions are
available from a terminal with `.venv\Scripts\python.exe -m autonomy.eightfold --help`.

Discord is optional: **Start Discord** on the Dashboard connects Rin there and
runs her named automations. For a console-only Discord session, run
`.venv\Scripts\python.exe -m autonomy phone`.

The existing environment already contains the runtime. On a fresh checkout, create
a Python virtual environment and install `requirements.txt` and
`requirements-avatar.txt`. GPU inference additionally needs a compatible
CUDA/CTranslate2/PyTorch setup; model downloads and service credentials are separate.
Do not replace a working GPU environment just to update every dependency.

Run the offline regression suite:

```powershell
.venv\Scripts\python.exe scripts\run_tests.py
```

The runner isolates personal data and temporary files, disables pytest's shared
cache, removes its own successful scratch run, and keeps failed-run artifacts in
`.test_runs`. Pass a test file to run a smaller selection. Tests mock model/audio
services; they do not measure recognition accuracy in your room.

Inspect resource use without loading/unloading models:

```powershell
.venv\Scripts\python.exe scripts\profile_runtime_memory.py --duration 0
```

## Folder map

| Folder | Purpose |
| --- | --- |
| `audio`, `stt`, `voice` | Capture/DSP, speech recognition and speaker identity |
| `brains`, `runtime`, `nlu`, `tools` | Model calls, conversation, intents and actions (character: `brains/prompts.py`) |
| `rin_app` | The Control Center app: pages, typed chat, preferences and owned worker lifecycle |
| `autonomy` | Job applications (`autonomy/eightfold`), named automations and the Discord worker |
| `studio` | Her video studio: story, filming, editing, posting, first-day numbers and what she learns from them |
| `avatar`, `assets/rin` | Her desktop body and behaviour (`avatar/life.py`), renderer, versioned Blender masters and GLB exports |
| `robot` | Existing mock actuator scaffold; no camera/audio transport yet |
| `scripts`, `tests`, `docs` | Diagnostics, regression checks and project documentation |
| `.venv`, `voice_models`, `.models` | Installed dependencies and local model weights |
| `.rin` | Private preferences, saved facts, the application queue, Rin's browser profile and logs; optional `persona.md` character notes |
| `memory_db`, `memory_chroma`, `voice_db`, `training_data` | Personal persistent data |
| `.test_runs`, `.pytest_cache`, `__pycache__` | Generated test/cache data |

The active model is selected by `assets/rin/design/runtime-model.json` (currently [v6](docs/rin-v6-model.md)). Retain older
Blender releases as rollback/source assets. Personal memory and voice profiles are
not cleanup targets. Generated logs, caches and local secrets are excluded from Git.

See [Rin as a companion and a right hand](docs/rin-companion.md),
[conversation/runtime behavior](docs/quality-workflow.md),
[avatar history](docs/virtual-body-feasibility.md), and
[this optimization pass](docs/optimization-2026-10-27.md).
