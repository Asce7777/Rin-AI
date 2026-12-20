"""Stage 1b of the v6 build: bake ambient occlusion from the full-detail surface.

  blender --background --python-exit-code 1 --python scripts/bake_rin_v6_ao.py

Writes assets/rin/blender/production-v6/build/ao.png (4096 px, regenerable): how much of the
sky each point on her costume, skin and hair can see within about 20 cm. Stage 2 stores it in
the red channel of the roughness/metal map, which is where glTF keeps occlusion, so creases,
the inside of the jacket, under the collar and between hair locks hold their own soft shade
whatever the lighting. Her face keeps its own material and is only an occluder here.

Nothing in the v5 file is changed (it is opened, baked from and never saved).
"""
from pathlib import Path
import sys
import time

import bpy

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/rin/blender/production-v5/rin-articulated-v5.blend"
BUILD = ROOT / "assets/rin/blender/production-v6/build"
SIZE = 4096
SAMPLES = 96
DISTANCE = 0.20          # metres: local contact shade, not a whole-figure gradient
START = time.monotonic()


def log(message):
    print("RIN_V6_AO", round(time.monotonic() - START, 1), message, flush=True)


bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
BUILD.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
rig = bpy.data.objects["Rin_BodyRig"]
rig.data.pose_position = "REST"                     # arms away from the body: nothing is shaded by a pose
targets = [bpy.data.objects[name] for name in ("Rin_Body_v5", "Rin_Jacket_v5", "Rin_Hair_v5")]

scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = False
device = "CPU"
try:
    preferences = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            preferences.compute_device_type = kind
            preferences.get_devices()
            usable = [item for item in preferences.devices if item.type == kind]
            if usable:
                for item in preferences.devices:
                    item.use = item.type == kind
                scene.cycles.device = "GPU"
                device = kind
                break
        except TypeError:
            continue
except Exception as exc:                            # no GPU kernels: the bake still works, slower
    log(f"GPU unavailable ({exc}); using the processor")
log({"device": device, "samples": SAMPLES})

if scene.world is None:
    scene.world = bpy.data.worlds.new("Bake")
scene.world.light_settings.distance = DISTANCE

image = bpy.data.images.new("Rin_AO_bake", SIZE, SIZE, alpha=False)
image.colorspace_settings.name = "Non-Color"
materials = {slot.material for obj in targets for slot in obj.material_slots if slot.material}
for material in materials:
    nodes = material.node_tree.nodes
    node = nodes.new("ShaderNodeTexImage")
    node.image = image
    for other in nodes:
        other.select = False
    node.select = True
    nodes.active = node                             # the bake writes into each material's active image node

scene.render.bake.margin = 12
scene.render.bake.margin_type = "EXTEND"
scene.render.bake.use_clear = True
bpy.ops.object.select_all(action="DESELECT")
for index, obj in enumerate(targets):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    scene.render.bake.use_clear = index == 0        # all three share one atlas: clear it once
    bpy.ops.object.bake(type="AO")
    log(f"baked {obj.name}")

image.filepath_raw = str(BUILD / "ao.png")
image.file_format = "PNG"
image.save()
log(f"saved {BUILD / 'ao.png'}")
sys.stdout.flush()
