# Rin optimization and articulation pass — October 27, 2026

This pass preserves the extensive pre-existing changes, personal data, working
environment and previous model releases. It improves specific measured or
reproducible issues. It does not establish that every part of Rin is now optimal.
The first-pass results are recorded below; the subsequent Control Center and
local speech measurements are described in the follow-up section at the end.

## Runtime and project workflow

- **Linear history fitting.** `brains/context_budget.py` now counts each message's
  JSON bytes once. It drops the same oldest complete exchanges while preserving
  system/developer instructions and the current request/tool chain. The previous
  implementation reserialized the remaining conversation on every removal.
- **Current-task preservation.** Internal tool-use nudges no longer count as new
  user requests during trimming. The original request and tool evidence remain
  together, including across confirmation/resume; the internal marker is excluded
  from both providers' wire messages.
- **Measured result:** a synthetic 400-exchange history targeting an 8192-token
  context took a median **481 ms before / 3.08 ms after** over five runs each.
  Both versions kept the identical 18 messages. This is about 156× faster for
  that trimming operation; it is not an end-to-end inference-speed benchmark.
  Small conversations have much less trimming work to save.
- **Correct audio cleanup.** Windows process handles now have explicit ctypes
  pointer-sized signatures. Access-denied/unknown process status preserves audio;
  only confirmed stale processes are reaped. POSIX `ESRCH` is recognized as a dead
  process. Cleanup skips redirected subdirectories.
- **Isolated checks.** `scripts/run_tests.py` creates a unique scratch folder
  inside `.test_runs`, avoids the shared pytest cache, removes its successful
  run data and retains failures. This avoids the shared Windows temp-directory
  permission failure observed in the original test command.
- **Usable entry points.** Launchers explain a missing virtual environment,
  the workshop preserves failure output, and the app's Voice & audio page provides
  device diagnostics. The root README maps the project and its run/check paths.
- Generated `debug.log` and `music_cache` are now ignored by Git.

The handle fix follows Microsoft's [OpenProcess contract](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-openprocess)
and Python's [ctypes function signatures](https://docs.python.org/3/library/ctypes.html#return-types).

## Microphone and recognition

The observed configuration uses faster-whisper `small`, CUDA/float16, beam 1,
outdoor microphone DSP, AGC, WebRTC VAD mode 2 and a 600 ms silence endpoint.
The Windows default was the CORSAIR HS80 through MME, with virtual Steam inputs
also present. These facts do not establish why a particular utterance failed.

Explicit input selection now covers wake-word capture, normal speech and
barge-in; explicit output selection supports using the same hardware AEC device
for Rin's playback. The check command validates input format support. The HS80's
WASAPI input rejected 16 kHz, while MME accepted it; no backend was silently
changed. Local level calibration is opt-in and saves no audio.

Cloud transcription now handles disconnection, failed/unfinished turns and stale
events more strictly. Partial transcripts from a timed-out turn must not execute
as commands. The retired Realtime beta header is removed. The configured local
model, paid service choice and `.env` values remain as supplied.

For the stated across-room/hands-free preference, the recommended first hardware
trial is a USB AEC speakerphone placed toward the conversation area, with input
and playback both selected. A ReSpeaker array is a more configurable alternative.
Then compare a larger local faster-whisper model on the same real recordings.
See [the sourced hardware and STT comparison](rin-hardware-and-speech-options.md).

## Model and robot scope

The selected v5 model has **64 deform joints**, including eight new weighted
upper-arm/forearm twist joints, Blender hand grip/spread controls and a portable
hand demonstration action. Native animation drives the same twist helpers.

Removing **680,442 vertices unused by any face polygon**, plus their stray edges,
reduced the authoring file from **179,762,535 to 109,038,140 bytes (39.34%)** despite
the added rig. The separate face mesh now has 8,565 stored vertices instead of
689,007. Export comparisons verify unchanged visible geometry/UVs, byte-identical
texture images and exact facial morph deltas. All **1,269,332 triangles** and the
original 8K atlas remain. Earlier releases remain available for rollback.

See the v5 build/check reports and the avatar documentation for exact release
checks and remaining topology limitations. This is an articulation and asset
efficiency upgrade, not a replacement character topology or collision-based cloth
and hair simulation.

The small robot is an architecture and parts proposal. It would be a client of
the existing PC session: simple expressions on its screen, snapshots for vision,
and eventually duplex audio. No robot gateway, camera integration or physical
hardware has been deployed. The existing mock drone-style actuator interface
does not implement those media features.

## Verification and remaining measurements

The unmodified baseline passed **1,244 tests** after using a writable unique
temporary directory. The integrated changes passed **1,289 tests in 21.49 s**
using `scripts/run_tests.py`. The sole warning is the installed WebRTC VAD
package's existing `pkg_resources` deprecation. `pip check` found no broken
installed requirements. Model checks additionally cover source detail, Blender
controls, all-action numerical motion and glTF validation.

After the final unused-vertex cleanup, **112 targeted avatar tests passed**.
The final export also passed Blender control/IK checks, all 30 poses in the actual
offscreen renderer, eight captured views, and Khronos glTF validation with zero
issues. The runtime report records the selected asset hash. The authenticated
host check hit Windows DPAPI restrictions in the sandbox; a separate approved
offscreen renderer completed verification. The existing desktop host was left
running with its previously loaded model; reopen the workshop to see v5.

Initial folder inventory: approximately 4.56 GiB of dependencies, 1.52 GiB of
versioned avatar assets and 0.47 GiB of previous test artifacts. Removing those
dependencies or source models would not speed inference. Older test artifacts
were retained; the new runner avoids adding successful-run clutter.

No microphone speech was recorded, no recognizer accuracy/WER was measured,
and no cloud API calls or hardware purchases were made. Real next measurements
are distance/echo/noise capture, name/number/short-reply transcription accuracy,
end-of-speech to audible reply, and GPU contention with the normal brain/avatar.

## Follow-up: native application, ownership and measured local speech

`Start Rin.cmd` now opens the native PySide6 Control Center. Its Start button
launches the assistant and avatar together. Stop, Restart and window-close
coordinate the session; the separately launched 3D workshop belongs to the app
as well. Reopening a launcher activates the existing app. Blender authoring stays
independent to protect unsaved edits. Devices, local STT profiles, optional cloud
transcription fallback, activity and explicit microphone-level measurement are
available in the UI. Preferences stay in `.rin/settings.json`; `.env` is preserved.

The runtime uses a session-specific stop marker and cooperative cancellation.
Windows Job objects protect the app's own workers, while avatar owner watches
retain exact process handles and support authenticated handoff. The implementation
accounts for Windows virtual-environment redirectors: it owns the actual Python
interpreter, retaining the venv through CPython's launcher mechanism. User apps
opened through Rin's tools are allowed to outlive Rin. A legacy avatar host is
gracefully replaced through its authenticated control channel when the managed
session starts, and a stale selected model triggers a managed refresh. Startup
status is checked every half-second until ready, then every ten seconds.

The app reports capture readiness only after the microphone stream actually
opens, keeps a running session's settings fixed until restart, rejects stale
worker output, and reports the observed transcription backend. Opening the UI
or running ordinary diagnostics does not open a recording stream. The optional
12-second level measurement has its own cancellable worker and saves no audio.

This machine's RTX 5090 supports a stronger recognizer at essentially the old
decoding latency. On the public 11-second clip, small/beam 1 took 143 ms and
large-v3-turbo/beam 5 took 144 ms; Distil-Large-v3.5/beam 5 took 114 ms and
full large-v3/beam 5 took 460 ms. A synthetic 16-clip noisy/clean comparison
also passed, but it is not a room-acoustics or personal-voice quality assessment.
Turbo and Distil weights are cached locally (2.92 GiB combined). Turbo/beam 5
is the new app default unless an explicit existing recognizer override is present.

A further test kept the configured `qwen3.8:27b` brain fully GPU-resident with
its 65,536-token context. Turbo decoded in 137 ms, Distil in 113 ms, and full
large-v3 in 395 ms. Turbo's maximum observed board usage was 27,191 MiB out of
32,607 MiB. This verifies co-residency, not simultaneous generation or the full
voice-ID/TTS/avatar pipeline. See [the measured STT guide](LOCAL_STT_GUIDE.md)
for methods, exact scope, reports and upstream sources.

Eight real process/job checks cover startup gating, normal and forced shutdown,
owner crash, actual interpreter PID ownership, and preservation of a dummy user
application. Four real headless avatar checks cover spawned/adopted hosts and
normal/crash exits; these passed with normal Windows DPAPI access. A real hidden
Control Center plus real 3D workshop check closed all seven tracked processes,
including Qt renderer helpers, in 109.5 ms. Its assistant was an inert fixture;
that timing must not be presented as full loaded-assistant shutdown latency.
Report: `.test_runs/control-center-lifecycle/report.json`. Repeat with
`scripts/check_rin_control_center.py` under normal Windows desktop permissions.

The final full regression run passed **1,404 tests in 25.64 seconds**. Four
Windows DPAPI-dependent cases skipped inside the sandbox and then passed
separately with normal Windows access. `pip check` reports no broken requirements;
the existing WebRTC VAD `pkg_resources` deprecation warning remains. Native app
screenshots were visually checked using the Windows Qt platform, with hidden
windows; Qt's generic offscreen plugin did not render the installed fonts correctly.

See [the application guide](RIN_APP_GUIDE.md). No real microphone speech or cloud
inference was used for this follow-up. Real-room recognition and complete
end-of-speech-to-audible-response latency remain measurements for the user's
normal setup.
