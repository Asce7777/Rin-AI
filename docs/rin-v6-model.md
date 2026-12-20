# Rin v6: materials, moving cloth, fluid motion and her companion

Rin Articulated v6 is the selected model. It keeps everything v5 had — all
1,269,332 triangles, the UVs, the 8K colour atlas, the six facial shapes, the
actions, the arm-twist joints and the hand controls — and changes how she
catches light, how her jacket and hair move, and how she gets from one action to
the next. Her floating instrument companion, which existed only on the design
sheet, is now a real model that follows her.

Open `assets/rin/blender/production-v6/rin-articulated-v6.blend` to see or edit
her (the companion sits beside her in the same file). Earlier versions are
untouched; `scripts/select_rin_v5.py` switches back.

## What changed

**Materials.** v5 shaded every surface the same way: its roughness map was a
near-constant 0.86 and nothing was metallic, so buckles, hair, skin and cloth
were all the same flat matte. v6 has a generated roughness/metal map
(`textures/rin-orm-v6.png`) built by classifying each texel of the colour atlas
by the part of the model that uses it and by its colour:

| Surface | Result |
| --- | --- |
| Buckles, zip pulls, hair clip, belt hardware | metal, with highlights |
| Hair | lower roughness, so strands catch light |
| Leggings, boots | a soft specular; boots read as leather |
| Skin | softer than cloth |
| Shirt, collar lining, jacket cloth | stay matte; the jacket has a light cloth sheen |
| Indicator on the belt gear | emissive (`textures/rin-emissive-v6.png`) |
| Creases, overlaps, under the collar and jacket | baked soft shade (ambient occlusion) |

The shade is baked in Blender from the full-detail surface (Cycles, about 25
seconds on this graphics card) and stored in the red channel of the same map,
where glTF keeps occlusion, at two-thirds strength so nothing goes black.

The colour and normal maps are byte-identical to v5. The body, jacket and hair
each have their own material (`Rin_Body_v6`, `Rin_Jacket_v6`, `Rin_Hair_v6`), so
each can be tuned separately in Blender.

**Jacket joints.** Three more secondary joints, weighted with smooth falloffs
and never taking more than half of any vertex: `JacketHem.Back` (the cropped
back panel), `JacketCollar.L` and `JacketCollar.R`. With the existing two side
hems and three hair joints that makes eight sections that can move on their own.
In Blender they are in the bone collection **Secondary motion**; rotate one a few
degrees to see the cloth move.

**Cloth and hair dynamics** (`assets/rin/web/native-life.js`). Each section is a
spring, softer and less damped than before so it lags and settles instead of
tracking stiffly. Sections now respond to torso twist and lean as well as head
turns, and lift when her body drops away under them: the down-beat of a step, the
top of a hop, a landing. Cloth may lift away from her freely but only press in a
little, so it does not sink into her body.

**Transitions** (`assets/rin/web/character.js`). Changing action used to
cross-fade from a frozen copy of the old pose, which stops her for a frame and
then eases. Now the difference between where she was and the new pose is carried
forward with its velocity and decayed smoothly (inertial blending), so a gesture
flows out of a walk. Turning uses a spring, so a turn eases in as well as out.

**Companion** (`rin-companion.blend` / `.glb`, `assets/rin/web/native-companion.js`).
A segmented ivory shell ring on a dark metal frame with brass couplings and amber
indicator lights, around a large teal-lensed eye carried on a single vertical
axle, like a gyroscope; about 40,000 triangles and 25 cm across. It hovers beside
her head with a little lag, trails behind her when she walks, moves out of the
way of her arms, and settles low and dims when she sleeps. The eye turns toward
you when she listens or speaks and brightens with her voice; the ring sways
lazily around the eye when she is idle, squares up behind it when she is talking
to you, and spins right round while she is thinking.

**Renderer** (`assets/rin/web/viewer.js`).
- *Colour.* A neutral tone curve replaces the filmic one, which had been washing
  her skin toward white and greying the navy and amber. Her painted colours now
  come through as painted.
- *Her own shadows.* Hair shades her face, the jacket shades her shirt, an arm
  shades her body. (`RIN_AVATAR_SHADOWS=0` turns this off.)
- *Sharper.* She is drawn about a third above screen resolution, which keeps
  hair strands and trim clean at desktop size.
- A warm kicker light joins the teal rim light, and a soft patch of shade under
  her feet (or seat) sits her on the desktop.

## How much smoother

`scripts/check_rin_v6_runtime.py` plays the same sequence of actions through the
old cross-fade and the new transitions in the real renderer and measures the peak
angular acceleration of her hips, chest, head and upper arms around each change.
A hard cut in velocity shows up as a spike there.

| Into | Cross-fade (rad/s²) | Inertial (rad/s²) |
| --- | --- | --- |
| walk | 452 | 110 |
| wave | 457 | 104 |
| idle (from wave) | 116 | 94 |
| sit | 6 | 5 |
| idle (from sit) | 6 | 4 |
| hop | 63 | 121 |
| idle (from hop) | 23 | 18 |
| run | 452 | 130 |
| idle (from run) | 488 | 220 |
| **mean** | **229** | **89** |

Eight of nine are smoother; the mean peak is 61% lower. The hop is the exception:
it begins with a fast crouch that the old fade muted and the new blend shows at
full speed. That is how the hop is authored, not a fault in the blend.

## Rebuilding

Stages 1 and 3 run in Blender, stage 2 in the project's Python:

```powershell
$blender = 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe'
& $blender --background --python-exit-code 1 --python scripts/build_rin_companion.py
& $blender --background --python-exit-code 1 --python scripts/prepare_rin_v6.py
& $blender --background --python-exit-code 1 --python scripts/bake_rin_v6_ao.py
.venv/Scripts/python.exe scripts/make_rin_v6_textures.py
& $blender --background --python-exit-code 1 --python scripts/build_rin_v6.py
.venv/Scripts/python.exe scripts/check_rin_v6.py
.venv/Scripts/python.exe scripts/select_rin_v6.py
.venv/Scripts/python.exe scripts/check_rin_v6_runtime.py
```

The whole chain takes about two minutes. `check_rin_v6.py` compares the result
with v5 vertex by vertex and refuses a build whose surface or colour changed;
`select_rin_v6.py` refuses a build that has not passed it. The runtime check
starts its own hidden renderer and does not touch Rin's desktop host or the
microphone. Reports are `docs/rin-v6-build.json`, `rin-v6-check.json` and
`rin-v6-runtime-check.json`; review renders are in `production-v6/review/`.
`production-v6/build/` holds regenerable intermediates and is not tracked.

Material values live in the `SURFACES` table at the top of
`scripts/make_rin_v6_textures.py`; the companion's proportions are the constants
at the top of `scripts/build_rin_companion.py`.

## What this is not

The mesh is still the original generated surface: dense, fused where parts
touch, with a painted look to its texture. v6 does not retopologise it, simulate
cloth, add separate eyeballs or sculpt new detail. Her face is lit mostly by its
own painted texture, which is what keeps it clean and anime-like, so the new
shadows and baked shade are deliberately faint there. The surface map is derived
from colour, so printed orange (the shirt logo, the legging stripe) is treated as
part-metallic foil rather than ink. The jacket joints give the cloth sway and
lift, not folds.

## What was checked

On 2026-12-01, on this computer: the build and both verification scripts; all 30
actions in the real renderer (finite poses, twist joints, eight secondary
sections, companion present and following); the motion comparison above;
captures of nine poses; the dashboard's live model panel loading her inside the
real app (2.4 s to ready, 60 FPS); and her desktop body walking, climbing and
perching on the real desktop at 60 FPS (see [Rin on your desktop](rin-desktop-life.md)).

The colour, shadow, occlusion and companion changes were made after those live
runs. They were checked in captures from the real renderer, and the desktop body
was started once more to confirm it loads; her frame rate with shadows on was
not measured on screen. The companion is part of the area you can click and drag.
