# Rin v5 model and Blender controls

Rin Articulated v5 is the selected runtime model. Open `assets/rin/blender/production-v5/rin-articulated-v5.blend` for authoring. The portable model is `rin-articulated-v5.glb` in the same directory. Existing v1–v4 releases remain unchanged.

The model has 64 deform joints, including the existing 30 finger joints and eight new arm twist joints. Upper-arm helpers distribute axial rotation through the sleeve; forearm helpers distribute wrist roll along the forearm. The live desktop renderer evaluates the helpers, and exported GLB clips contain baked helper motion.

## Use the hand controls

1. Select `Rin_BodyRig` in Blender, then open Object Properties → Custom Properties.
2. Change `Hand_Grip_L` or `Hand_Grip_R` from 0 toward 1 to curl the corresponding fingers. A value around 0.4–0.7 gives a useful partial grip.
3. Change `Hand_Spread_L` or `Hand_Spread_R` between -1 and 1 to bring fingers together or spread them. Anatomical left and right refer to Rin's own sides.
4. Zero values preserve the existing finger animation. These controls add to the selected action, so strong grip on an already curled pose can cause finger contact or overlap.
5. Choose `Rin_Hand_Demo` in the Action Editor and play frames 1–100 to preview opening, gripping and wrist rotation. `Rin_Idle` is the default saved action.

The existing `IK_Arm_L/R`, `IK_Leg_L/R` and `Face_` properties still work. Twist joints update automatically; their bone collection is named `Arm twist deformation (automatic)`. The hidden `Hand control mechanisms` bone collection contains the additive grip mechanisms.

## Geometry and authoring optimization

All 1,269,332 original triangles, UVs and texture bytes remain intact, including the 8K color atlas and all six facial morph geometries. The face object previously carried 680,442 vertices and edges that no face polygon used. Removing that unused authoring data reduced the Blender file from 179,762,535 bytes to 109,038,140 bytes, about 39.3%, while retaining the drawn surface and facial shapes exactly. The GLB stays near 103.6 MB because its exporter already excluded that unused geometry.

Blender uses preserve-volume skinning for authoring. GLB uses portable linear skinning; both are exercised by the validation scripts. The underlying generated topology remains dense and fused in places. Extreme finger grips and shoulder poses still benefit from artist-led retopology and corrective shapes; added joints alone do not supply new garment topology, separate eyeballs, mouth anatomy or cloth simulation.

## Review and validation

Matched arm renders are in `assets/rin/blender/production-v5/review/v4-arm-twist.png` and `v5-arm-twist-linear.png`. `v5-hand-controls.png` shows the grip control, and `review/runtime/` contains captures from the actual desktop renderer.

From the project root, use the project Python environment for the ordinary checks and Blender's executable for Blender scripts:

```powershell
& 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe' --background --python-exit-code 1 --python scripts/build_rin_v5.py
& 'C:/Program Files/Blender Foundation/Blender 5.2/blender.exe' --background --python-exit-code 1 --python scripts/check_rin_blender_v5.py
.venv/Scripts/python.exe scripts/check_rin_v5_detail.py
.venv/Scripts/python.exe scripts/select_rin_v5.py
.venv/Scripts/python.exe scripts/check_rin_v5_runtime.py
```

The reports are `docs/rin-v5-build.json`, `rin-v5-blender-check.json`, `rin-v5-detail-check.json`, `rin-v5-runtime-check.json` and `rin-v5-gltf-validation.json`. The runtime check starts a separate hidden renderer; it does not restart Rin's existing desktop host or use a microphone. Qt's GPU subprocess requires normal desktop process permissions and may not start inside a restricted sandbox.

To select the retained v4 model again, run `.venv/Scripts/python.exe scripts/select_rin_v4.py`. An already running renderer loads a model when it starts, so launch a new Workshop window to review a changed selection.
