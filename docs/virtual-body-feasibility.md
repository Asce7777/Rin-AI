# An expressive virtual body for Rin

## Current body: Rin Articulated v5

The active asset is `assets/rin/blender/production-v5/rin-articulated-v5.glb`.
It retains v4's visible surface and textures, adds eight weighted arm twist
joints (64 deform joints total), and provides Blender grip/spread controls.
Removing unused face vertices makes its editable `.blend` 39.34% smaller than
v4. See [v5 model controls and verification](rin-v5-model.md) for usage, preview
renders, limitations and rollback. Use **Open 3D workshop** in the app to
inspect it; an already-running desktop host continues using its loaded asset.

## Previous body: Rin Full Quality v4

This previous release selected `assets/rin/blender/production-v4/rin-full-quality-v4.glb`.
The v3 reduction was the wrong tradeoff for the requested visual quality. This
version restores every one of the 1,269,332 source triangles, the original 8K
color atlas and original 4K normal/metallic-roughness maps. The preservation
check confirms zero position/UV error against v2 and byte-identical body maps.
The previous upright-head and separate facial-surface work is retained.

Body, face, hair and jacket are separate skinned objects. Both hands now have
five three-joint finger chains: 30 new deform joints, 56 deform joints in total.
The live controller adds ribcage breathing, small balance shifts, relaxed wrist
and finger movement, and individually damped hair/hem sections responding to
head movement, acceleration and locomotion. Separation preserves the existing
triangles, UVs, normals and boundary weights; it does not invent missing cloth
thickness or replace the garment topology.

Walking and running coordinate pelvis translation/rotation, torso counterturn,
head stabilization, shoulder/arm swing, elbow bend, foot lift and heel/toe roll.
Swing curves match stance velocity at lift-off and landing. Native leg IK uses
Rin's real proportions and compensates for desktop travel during stance.
Distance-driven cadence advances between desktop packets; its timing check
renders at 60 Hz with uneven 20–30 Hz position updates. Stationary gesture
previews retain an independent animation cycle. Walk/run changes preserve phase.
Pickup from lying down now has a longer full-body transition. Running is a
distinct action and is selected for faster directed moves. The AI's
`avatar_control` tool accepts an optional movement speed in pixels per second
(180 walking, 450 running); the default remains walking.

The editable `rin-full-quality-v4.blend` opens with `Rin_Idle` selected. Press
Play, or choose `Rin_Walk`, `Rin_Run` or `Rin_Wave` in the Action Editor. These
four portable full-body actions include fingers and secondary motion, alongside
the four original actions. They are included in the GLB. The app additionally
provides all 30 interactive actions, contact handling and live facial materials.
Blender IK target/pole controls and six facial shape sliders remain available.

Use **Start Rin.cmd** for the AI and desktop body, and **Open 3D workshop** (in the app) for
pose, portrait, hand-detail and rotation review. The workshop copies the full
selected GLB. Restart only the avatar host after asset or renderer updates with
`.venv\Scripts\python.exe scripts\restart_rin_desktop.py`.

Verification reports use the `rin-v4-` prefix: detail preservation, Blender
controls, glTF validation, motion, native integration, desktop integration,
brain/voice and actual-host readiness. The focused Python regression suite
passes 250 tests. Canvas captures are in `assets/rin/blender/production-v4/review`.
The real desktop retained 60 FPS with the full-resolution asset during review.

This remains a Meshy-derived surface. Hair and jacket use weighted secondary
bones rather than collision-based cloth/hair simulation. Eye closure/gaze and
mouth interior still use the app's facial material; this is not a rebuilt VRM
eye or oral-cavity rig. Extreme garment poses can still expose topology limits.

## Previous integration: Rin Studio v3

The current asset is selected by `assets/rin/design/runtime-model.json` and
loads `assets/rin/blender/production-v3/rin-runtime-v3.glb`. The editable
`rin-authoring-v3.blend` retains the full original geometry and 8K color atlas;
`rin-runtime-v3.blend` uses the reviewed desktop geometry and 4K color / 2K data
maps. The v2 files and original imports are preserved. The older notes below
describe earlier versions and should not be used to identify the current asset.

This pass adds Blender arm/leg IK target and pole controls, facial sliders,
six facial geometry shapes and five secondary deform bones for hair and jacket
motion. FK remains the default for the existing portable clips. Desktop motion
uses actual segment lengths, stance locks that compensate for window travel,
and a monotonic animation clock instead of repeatedly resetting time on IPC
arrival. Mouth and lid inputs no longer pass through redundant smoothing.

The final geometry allocation preserves the face, mesh boundaries, hands,
neckline, fitted top and hair detail. Source normals are projected back onto
the simplified surface and undefined UV tangents are repaired. Cloth roughness,
metallic response and facial fill were refined in Blender and the renderer.
The runtime is approximately 390,000 triangles and 35 MB, versus 1.27 million
and 106 MB previously. Active texture storage is estimated at 149 MiB versus
533 MiB with uncompressed RGBA mip chains; this is not total measured VRAM.

A real smoke test used the configured `qwen3.8:27b` brain, the normal streaming
sentence callback, Azure voice and actual speaker playback. The new model
followed the speech and closed its mouth afterward. The renderer held about
60 FPS during that test. No microphone or personal conversation was used,
and no memory was written. Reports are in `rin-v3-brain-check.json`,
`rin-v3-motion-check.json`, `rin-v3-desktop-check.json`,
`rin-v3-blender-check.json` and `rin-v3-gltf-validation.json`.

Use **Start Rin.cmd** for the existing AI and body, or **Open 3D workshop** (in the app) for
visual inspection. To refresh an already-running body after an update, run
`.venv\Scripts\python.exe scripts\restart_rin_desktop.py`. This restarts only
Rin's desktop host. The normal launcher controls the microphone and AI session.

The surface is still Meshy-derived. Individual fingers, separate eyeballs and a
modeled oral cavity are not added. Eye closure/gaze and the mouth interior still
use the application's facial material; the six geometric shapes are portable,
but those material effects are not a complete VRM facial rig. Extreme garment
poses can still expose limitations of the original fused topology.

## Previous integration: imported Rin v2

The desktop renderer now loads `assets/rin/blender/face-v2/rin-face-v2.glb`.
This is the revised Meshy character with the upright head and cleaned face,
with all 1,269,332 source triangles and the original 8K costume/hair atlas.
The older procedural v4 body is retained for comparison and is no longer the
default. The following older feasibility and art notes remain as history.

Double-click **Start Rin.cmd** in the project root to run the existing AI with
the native desktop body. The launcher enables the avatar for that session;
it does not change credentials or voice/brain preferences. **Open 3D workshop** (in the app)
opens the same model with pose, expression, portrait and rotation controls.
If the AI was already running during an update, restart it using Start Rin.cmd.

The runtime adapter supports all 29 desktop actions, automatic blinks, subtle
eye gaze, expressions, head tracking and playback-driven mouth movement. It
retargets the shared choreography onto the imported skeleton, uses the native
authored arm clip for waving, and measures support on the actual skinned mesh.
Speech cancellation closes the mouth; the speaking label alone does not open it.

The face controls are custom live material controls in this renderer. They are
not VRM blend shapes or a rebuilt anatomical eye/jaw rig. Fingers remain rigid,
and extreme clothing poses can still expose limitations of the fused Meshy
surface. The workshop's **Copy source GLB** preserves the portable source rig
and its four baked body clips; live face controls and the 29-action desktop
driver are part of the app, not that exported GLB. The editable Blender master
and original imports remain preserved.

Verification is recorded in `rin-native-integration-check.json` (all actions,
face controls, visible pixel changes) and `rin-native-desktop-check.json` (real
loopback transport, desktop tick, speech envelopes/cancel, resize, hide/show
and transparent hit mask). The checks capture only Rin's own canvas and do
not start AI providers, record the microphone, or screenshot other apps.
The final focused regression run passed **245 tests** covering the avatar,
speech playback, interruption and voice entry points. The native host render
check measured about **60 FPS** with three draws and all source triangles on
this machine; this is not a guarantee under simultaneous heavy AI workloads.
`rin-native-ready-check.json` records the actual configured desktop host,
which was started successfully with this model. The complete AI conversation
loop is launched by Start Rin.cmd and was not exercised by the synthetic
speech-envelope checks.

## Desktop interaction

Rin uses the local `native3d` renderer, with a clickable silhouette, mouse
pickup, gravity, supported resting poses and a rebuilt observatory-technician
model. VTube Studio remains available as the separate `vts` fallback.

Mouse controls:

- **Click Rin** for a head-pat reaction and smile.
- **Double-click** for a wave suited to her standing, seated or lying pose.
- **Drag her body** to carry her. Her limbs dangle and her body responds to
  movement. The indicator predicts a usable landing surface below her.
- **Release** to let her fall. Recent drag movement supplies a limited,
  gentle throw; she reacts, falls, absorbs the landing and settles into a
  resting pose. Releasing does not create a platform or stop her in mid-air.
- **Hold Shift while releasing** to land lying down. Carrying a character
  that is already lying also preserves that resting preference. There is no
  Ctrl-drop override or automatic custom rest spot.
- **Right-click Rin** for head pats, seated/lying gestures, resting poses,
  roaming controls and the character workshop.
- **Pass all clicks through** disables direct interaction. Restore it with
  **Click and drag Rin** in the crescent tray menu, or run
  `python -m avatar interaction on`.

Only the rendered silhouette intercepts clicks; surrounding transparent
space passes through. Interaction uses ordinary Qt mouse events. Stale hit
masks are hidden, and losing mouse capture safely releases the character.

Supports come from **exposed window top edges and monitor work-area floors**.
A desk, shelf or object painted in a wallpaper, browser page or video does
not become a platform. The controller observes Windows geometry and window
events, using visible DWM frame bounds rather than invisible resize borders.
It maps monitor origins and display scaling, including negative coordinates.
This geometry observation does not require screenshots or an AI vision call.

Gravity uses swept contacts and bounded integration steps so a slow frame
cannot skip through a ledge. A surface must have enough width and headroom
for the chosen pose. The scene is revalidated during falling and attachment:
Rin follows a supporting window as it moves, and loses support if that ledge
is covered, closed or otherwise unavailable. The landing indicator is a
prediction; the actual fall uses current geometry.

The renderer reports contact from the posed feet, seat or lying support,
instead of relying only on a fixed image anchor. Walking uses two-bone leg
IK and a planted-foot phase; pose transitions, landing compression, hair
motion and resting gestures blend smoothly. There are **29 motion clips**,
including `held`, `fall`, `land`, seated and lying gesture families, and
`floor_sit`. Gestures resume the resting pose and retain its attachment.

The v4 art pass rebuilds the visible forms around the reference: a softer
jaw and nose, larger shaded amber irises, attached upper lashes, asymmetric
swept indigo locks, teal nape layers and a gold crescent clip. The hair uses
volumetric tapered locks and a continuous foundation. The jacket has a
connected, thick cream-lined collar, shaped cropped panels, rolled cuffs and
a fitted cream top. A curved shorts rise replaces the projecting central
plate. Boots, asymmetric utility pouches and the segmented floating instrument
have additional constructed detail. Subtle self-shadowing separates layers.

**Eight weighted skins** still deform the limbs, shorts rise, leg panels and
stitched seams. Small woven, knit and leather textures supply material detail.
The workshop palette updates derived garment and instrument materials and
carries their selected colors into fresh GLB exports.

This is still a procedural interpretation of the reference illustration.
It does not have the same finish as a fully artist-sculpted, hand-painted
production character, and there is no cloth simulation. Facial expressions
are runtime geometry rather than exported VRM expression presets. Roaming
routes across monitors with unequal floor heights can still show a height
step at the boundary; the geometry-aware falling path is separate from that
remaining route limitation.

Source and assets:

- `assets/rin/web/head.js`: facial sculpt, curved eyes, lashes and expressions.
- `assets/rin/web/hair.js`: layered volumetric hair and crescent clip.
- `assets/rin/web/instrument.js`: segmented instrument housing and lens.
- `assets/rin/web/body.js`: anatomy, tailored garments, materials and skinning.
- `assets/rin/web/mesh.js` and `sculpt.js`: assembly and surface helpers.
- `assets/rin/web/character.js`: poses, IK, contact and facial animation.
- `assets/rin/models/rin-technician.glb`: **27,423,052 bytes**, about
  **26.15 MiB**, with eight skins and all 29 clips.
- `assets/rin/design/rin-body-preview.png`, `rin-lying-preview.png` and
  `rin-face-preview.png`:
  actual model renders. `rin-technician-reference.png` remains the concept
  illustration, not a render of the mesh.
- `assets/rin/design/rin-model-review.png` and `rin-before-after.png`: composed
  sheets of actual renderer captures. `review-v4/` contains all 14 full-size
  views, expressions and supported resting-pose captures.
- `avatar/physics.py`, `behavior.py`, `touch.py` and `pickup.py`: gravity,
  choreography, mouse interaction and landing prediction.

Run `python -m avatar workshop` to preview clips and expressions, rotate the
model, adjust colors or export the animated GLB. Portrait inspection and
repeatable captures use the same renderer and snap directly to the requested
pose/time, so a capture does not accidentally show a transition midpoint:

```powershell
python -m avatar workshop --view face --angle 25 --mood amused --at 1.2
python -m avatar workshop sit --angle 25 --at 2 --capture .test_runs/rin-seated.png --quit-after 7
python -m avatar workshop --export
```

Current v4 verification: **136 avatar regression tests passed**. All eight
JavaScript source modules pass syntax checks. Fourteen actual renderer
captures cover front, profile, back, three-quarter, expressions, seated,
lying and waving poses, with **zero JavaScript errors or renderer failures**.
The exported GLB passes the official Khronos validator with **zero errors,
warnings or informational issues**, retaining eight skins and all 29 clips.
See `avatar-model-validation.json` and `avatar-v4-art-review.json` for the
validation results, model hash and capture record. A separate actual-renderer
check verified live skin recoloring and exported face/instrument palette
colors (`avatar-v4-palette-check.json`). Capture-time FPS samples
include startup compilation and export stalls; they are not a sustained
performance or memory benchmark for v4.

Reproduce the visual review and export using the project environment:

```powershell
.\.venv\Scripts\python.exe scripts/render_rin_review.py --output .test_runs/rin-review --export
```

Historical v3 interaction verification recorded a 35-second live release
exercise with `held -> fall -> land -> sit`, real mouse release reattachment
to an exposed workshop ledge, and a fall to the screen floor when that window
closed. All 29 live animation commands and a synthetic playback-timed mouth
envelope were also checked then. `avatar-v3-live-check.json` records those
prior checks; they have not been rerun as live mouse exercises for this art
pass. The earlier complete-suite result was 1,237 tests.

The earlier v3 lifecycle fix destroys its page/profile on close and recreates them when
opened again. The local open/close check released a renderer process and
approximately 600 MiB; see `avatar-v3-workshop-lifecycle.json`. After that
fix, a 45-second body-host sample reported 60 FPS and about 1.15–1.18 GiB RSS
across the host and its observed WebEngine descendant, with no increasing
trend in that interval (`avatar-v3-memory-sample.json`). This short sample
does not establish long-session memory behavior or measure VRAM. Earlier
`avatar-v2-*` and `avatar-interaction-live-check.json` reports describe the
previous implementation, rather than verifying these v3 changes.

## Initial 3D implementation (historical notes)

The selected direction is now an **adult observatory technician in 3D**. This
workspace uses `RIN_AVATAR_RENDERER=native3d`; the original VTube Studio path
remains available with `RIN_AVATAR_RENDERER=vts`. VTS is unnecessary for the
native character. Start the assistant normally with `python main.py`, or run
the independent body with `python -m avatar run`.

The original character assets are in `assets/rin/`:

- `design/rin-technician-reference.png`: generated front/side/back concept
  and expression reference. The brief and provenance are in
  `design/character-spec.json`.
- `web/character.js`: editable geometry, materials, articulated rig, facial
  expressions and procedural animation source.
- `models/rin-technician.glb`: actual exported mesh with 16 joint animation
  clips, usable in glTF-compatible tools. It is about 4 MB.
- `web/vendor/`: local Three.js modules, version metadata and MIT license.
  Rendering needs no CDN or external web connection.

Open **Character workshop** from Rin's gold crescent tray icon, or run
`python -m avatar workshop`. Preview all poses and expressions, turn her
around with the rotation slider, edit the costume colors, and export the
animated GLB. Colors save in `design/palette.json`; the export button updates
the model in this project. The desktop body picks up palette edits within
about a second. The workshop is an ordinary interactive window; the desktop body
passes mouse clicks through to the applications underneath.

Implemented behavior:

- Breathing, randomized blinks, gaze and head gestures blend with the body
  pose. Azure visemes and playback envelopes animate the mouth using the
  actual playback clock. Cancellation clears the mouth immediately.
- Ten facial expression states include curious, amused, concerned, proud,
  affectionate, excited and sleepy. Outgoing speech and Rin's existing mood
  values select reactions; explicit requested expressions take priority.
- Sixteen full-body clips include walk, climb, sit, lie, sleep, wave, stretch,
  yawn, peek, dance, celebrate, shrug, inspect, hop and reach. Quaternion pose
  blending smooths transitions.
- Idle exploration is enabled for the native body. It varies its fidgets,
  avoids the most recent choices, and may walk or climb after a longer quiet
  period. Actual speech onset interrupts autonomous travel. Processing and
  speaking suppress new autonomous actions; sleeping suppresses wandering.
- A read-only geometry provider finds exposed window tops with enough room
  above them. Perching choreographs approach, climb, hop and the selected
  resting pose. An attachment follows window movement and returns to the
  desktop floor if the window disappears. Maximized windows have no overhead
  ledge. Monitor origins and display scaling are mapped explicitly.
- Existing screen-awareness analysis triggers limited glances and expression
  reactions. There is no extra image/model request. These are periodic
  semantic reactions, not continuous video object detection or pixel-accurate
  knowledge of scenery inside a video.
- The local `desktop_button` tool can inspect accessible playback/navigation
  buttons and invoke a specifically requested target. Rin reaches and displays
  an instrument-ring marker first. It checks foreground window, process
  identity, element identity, label, bounds and snapshot age again before
  invoking. Stale or ambiguous targets cancel. It supports named media,
  navigation and window-size controls, not arbitrary application automation.
  Native button invocation was mock-tested; no external application's button
  was invoked during this development check.

Try saying “wave to me,” “do a little dance,” “lie down,” “sit on a window,”
“lie on a window,” or “stop roaming.” The registered `avatar_control` tool
also supports specific animations, `surfaces`, and a selected ledge's
`window_id`. CLI equivalents include:

```powershell
python -m avatar animate wave
python -m avatar expression proud
python -m avatar surfaces
python -m avatar perch sit
python -m avatar perch lie
python -m avatar roam off
python -m avatar workshop --export
python -m avatar status
```

This is an original, working **procedural stylized character**, with rigid
articulated parts. It is not yet a polished deforming anime/VRM asset matching
every detail of the concept sheet. The next art pass can replace geometry
with a sculpted, UV-mapped, weighted mesh, add facial blendshapes, cloth/hair
physics and hand/foot IK, while retaining the desktop controller. The GLB
exports joint clips; runtime procedural facial expressions are not packaged
as VRM presets. Walking/climbing use authored poses and screen trajectories,
not a physics simulation with contact-aware IK.

Live native results are in `avatar-3d-live-check.json`: all 16 commands
executed, real Azure speech produced 44 viseme events, the mouth closed after
playback, and manual expression priority held. A short sample measured about
60 FPS and 467–476 MB RSS across the host and its observed descendants. This
is a warm-up resource sample, not a memory-leak test or VRAM measurement.
The final regression suite passed **1,159 tests**. Live walk/climb/hop/sit
and window-following results are recorded in `avatar-3d-perch-check.json`;
the attached body followed an actual window move of 150 × 50 logical pixels.

The exported GLB also passed the [official Khronos validator](https://github.com/KhronosGroup/glTF-Validator)
with no errors or warnings; the machine-readable report is
`avatar-model-validation.json`. Window occlusion excludes transparent HUD and
tool windows using [Windows extended styles](https://learn.microsoft.com/en-us/windows/win32/winmsg/extended-window-styles),
which matters on this machine with GPU monitoring overlays.

The older 2D notes below describe the retained VTS fallback and its earlier
measurements.

## Earlier VTube Studio implementation

An expressive avatar is feasible and worth prototyping. For Rin's current
Windows and Python architecture, I would start with a small 2D character in
VTube Studio, driven by a separate local adapter. The main effort would be the
character art, rig, and convincing timing. A basic body does not require
retraining Rin or generating video for each response.

The VTube Studio integration is now implemented in `avatar/` and connected to
the local voice runtime. The remaining design sections describe possible custom
art and rig development. They are not claims that custom art or walking
animations have been created.

## Running the implemented body

VTube Studio 1.35.10 on `ws://127.0.0.1:8001` was authenticated as **Rin Avatar
Bridge**, using your loaded **Hiyori** sample model. Spout2 and Color Picker
background transparency were enabled in the app, with a black capture
background for correct premultiplied edges. The desktop companion is enabled
in this workspace's `.env` and starts automatically with `python main.py`.
Keep VTube Studio running; webcam tracking is unnecessary.

The desktop body is a transparent, always-on-top, click-through window. Its
purple tray icon offers placement, size, roaming, expressions, gestures,
visibility, and quit controls. By default she stays in the lower-right corner,
440 logical pixels tall. Movement eases over approximately one second.
Roaming is opt-in and moves between bottom corners during idle time, at
45–90 second intervals. The work area, taskbar, negative monitor coordinates,
monitor removal, and display scaling are accounted for.

Try saying:

- “Rin, move to the bottom left.”
- “Come here.” (Moves near the cursor.)
- “Hide your avatar.” / “Show your avatar.”
- “Make your avatar 600 pixels tall.”
- “Nod your head.” / “Tilt your head.”
- “Roam around my screen.” / “Stay here.”

Explicit short commands run without an LLM round trip. Other local requests
can use the registered `avatar_control` tool, including expressions and the
model's discovered animation hotkeys. Discord conversations do not control
the local body. These visual controls do not provide additional access to
other applications; Rin's existing tools still perform her computer tasks.

For manual operation from the workspace's virtual environment:

```powershell
python -m avatar run
python -m avatar status
python -m avatar doctor
python -m avatar move bottom-left
python -m avatar expression curious
python -m avatar gesture nod
python -m avatar resize 600
python -m avatar roam on
python -m avatar roam off
python -m avatar hide
python -m avatar show
python -m avatar stop
```

`run` starts the standalone desktop host; another copy exits without taking
over its port. `stop` or the tray's **Quit avatar** deliberately stops it and
the current voice session will respect that choice. Starting a new Rin session
can start it again. Voice shutdown releases the mouth and phase but leaves
the independent desktop companion idle; use the tray or `stop` to close it.

The main switches are `RIN_AVATAR_ENABLED=1`, `RIN_AVATAR_OVERLAY=1`,
`RIN_VTS_URL=ws://127.0.0.1:8001`, `RIN_AVATAR_PORT=8002`,
`RIN_AVATAR_FPS=60`, and `RIN_AVATAR_HEIGHT=440`. Set enabled to `0` to turn
the integration off. Optional overlay dependencies live in
`requirements-avatar.txt`; install with
`python -m pip install -r requirements-avatar.txt` on another machine. The
voice assistant and VTS bridge can operate without the Qt/Spout desktop
renderer; `python -m avatar run --headless` drives the model inside VTS.

## Speech and motion behavior

The adapter adds restrained head motion, breathing movement, randomized blinks,
small gaze shifts, listening attention, a thinking glance, nod/shake/tilt
gestures, and smooth temporary expressions. Hiyori's bundled mouth/eye mapping
amplifies input values; the adapter compensates without editing the model's
files. Other models use ordinary tracking ranges and may need their VTS
mapping/smoothing adjusted for their rig.

Mouth motion follows **actual local output playback**, including streamed
replies, cached reactions, briefings, and reminders. Azure viseme timestamps
are shifted by the exact removed leading silence and scheduled against the
output buffer's playback clock. The audible RMS envelope gates speech so
silence remains closed. Unknown clips and changed RVC paths use the actual
audio envelope instead. No microphone, music input, or synthesis-completed
event directly opens her mouth.

The animation uses the rig's mouth-open and mouth-form controls, not a full
22-shape phoneme rig. Bilabials close the mouth and rounded/wide phoneme
groups influence mouth form where supported. Output-device latency is
estimated from PortAudio's blocking stream latency; Bluetooth or device
enhancement delays may require further hardware-specific tuning.

Automatic expressions use small rules over Rin's outgoing reply locally; only
expression/gesture enums reach the renderer. User-requested expressions and
gestures take priority over an automatic acknowledgment. The user's emotional
tone is not copied onto her face. Expression rules are deliberately subtle;
they are not a second emotion model.

The bounded envelope expires within 80 ms if updates disappear. Cancellation
clears pending mouth data, and completion closes after the device drains.
Azure callback handlers disconnect before a synthesizer returns to the pool;
the metadata cache holds at most 128 clips. This avoids retaining every
utterance's audio or events in the avatar.

## Isolation, recovery, and local data

The host owns one WebSocket and reconnects with exponential backoff. It
rediscovers the model and animation controls after a model change. Audio and
phase events use authenticated JSON datagrams bound to `127.0.0.1:8002`.
The voice path uses a nonblocking socket and never waits for rendering. Stale,
reordered, oversized, or unauthenticated events are ignored. No transcript,
memory, microphone recording, or screenshot is sent to VTS.

VTS authorization and host connection tokens are encrypted with Windows
DPAPI under `.avatar/`. That directory is gitignored and denied to Rin's
file-reading tools. Authorize under the same Windows account that runs Rin.
If VTS revokes access, run `python -m avatar authorize` and approve the
**Rin Avatar Bridge** dialog yourself. The app permission is not automated.
Host diagnostics go to `.avatar/host.log`; `status` exposes connection and
Spout errors without printing tokens. A missing renderer does not stop speech.

If the model connects but the desktop body is absent, check `status`: enable
**Activate Spout2** in VTS's camera settings, choose **ColorPicker** as the
background, and enable **Transparent in capture**. On multi-GPU systems both
apps need compatible Spout adapters. An opaque capture is rejected rather
than painted as a rectangle over your desktop.

## Verified on this machine

Live results are saved in `avatar-live-check.json`, `avatar-reconnect-check.json`,
`avatar-ready-check.json`, and `avatar-resource-check.json` in this directory:

- A real Azure greeting produced 72 viseme events; mouth input varied from
  zero to 0.327 and returned to zero after playback.
- A playback interruption stopped audio in 13.6 ms in that run; mouth input
  was zero at the following check. This is one measurement, not a worst-case
  latency guarantee.
- Move, gesture, expression, hide, and show commands succeeded on the running
  desktop host.
- Actual direct TTS playback and the registered avatar tool were verified.
  A requested expression survived Rin's spoken acknowledgment, and a bundled
  Hiyori animation hotkey executed successfully.
- A deliberately dropped real VTS socket reconnected in about one second;
  the latest listening state survived, stale speech did not replay, and the
  test worker and sockets closed cleanly.
- Transparent 3840×2160 Spout input rendered at approximately 59 FPS. A
  five-second sample measured roughly 205 MB host RAM and 768 MB VTS RAM.
  CPU readings in the resource report are percentages of one logical core,
  not percentages of the whole computer. These are system-RAM measurements,
  not per-process VRAM figures, and were taken without a loaded chat model.

The full regression suite passed: **1,133 tests**. Coverage exercises audio
timing, cancellation, callback cleanup,
bounded caches, authentication, event validation, reconnects, desktop commands,
local/Discord separation, direct reminder playback, and optional imports.

The current Hiyori model exposes three bundled animation hotkeys and no
expression files. Procedural expressions work through its existing face
parameters. Moving the window is a smooth slide; walking, sitting on windows,
or manipulating desktop objects needs suitable animation/rig support and
additional interaction work. Custom Rin art remains a separate asset task.

## A visual direction of her own

One direction is a small observatory technician: an oversized utility jacket,
a crescent shaped hair clip, an amber accent light, and a floating instrument
ring. She has an expressive face, while the ring makes assistant activity
readable without placing diagnostic text on her body.

Listening could turn the ring slightly toward the speaker. Thinking could use
a gentle orbit and a small sideways glance. A successful task could resolve
the ring into a brief check shape. Amusement could be a raised eyebrow and a
small asymmetrical smile. Those movements would give Rin recurring physical
habits while leaving her words free to vary.

Keep the default motion restrained. Blinks, breathing, slight posture changes,
and occasional gaze movement create presence; constant bouncing and changing
expressions can make the body distracting. Treat this concept as an art brief
to refine, rather than a finished character design.

Custom art should include the Live2D rig and any walking/sitting animations you
want. The renderer can only play movements the rig supports. The adapter is
separate from the physical actuator code in `robot/`.

Implementation references: [VTube Studio API](https://github.com/DenchiSoft/VTubeStudio),
[VTS transparent Spout output](https://github.com/DenchiSoft/VTubeStudio/wiki/Recording-Streaming-with-OBS),
[Azure viseme events](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/how-to-speech-synthesis-viseme),
and [SpoutGL receiver example](https://github.com/jlai/Python-SpoutGL/blob/main/examples/image/receiver.py).
