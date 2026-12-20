"""Stage 3 of the v6 build: materials that tell surfaces apart, and a jacket that moves.

  blender --background --python-exit-code 1 --python scripts/build_rin_v6.py

Starts from the v5 master (which is left untouched) and keeps every triangle, UV,
colour texel, facial shape and action. Changes:

* Each part gets its own material using the stage-2 roughness/metal map, so
  hardware reads as metal and hair, leggings, skin and cloth respond differently
  to light. The jacket gains a cloth sheen; the belt indicators are emissive.
* Three more secondary-motion joints on the jacket: JacketHem.Back,
  JacketCollar.L and JacketCollar.R, weighted with smooth falloffs.
* The floating companion (scripts/build_rin_companion.py) is appended to the
  authoring file beside her; the desktop renderer loads it from its own GLB.

Run scripts/prepare_rin_v6.py and scripts/make_rin_v6_textures.py first.
"""
from pathlib import Path
import hashlib
import json
import sys
import time

import bpy
import numpy as np
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/rin/blender/production-v5/rin-articulated-v5.blend"
OUT = ROOT / "assets/rin/blender/production-v6"
REVIEW = OUT / "review"
ORM = OUT / "textures/rin-orm-v6.png"
EMISSIVE = OUT / "textures/rin-emissive-v6.png"
COMPANION = OUT / "rin-companion.blend"
START = time.monotonic()
# name, head, tail (metres; +X is Rin's left, +Y is behind her, +Z is up)
NEW_BONES = (
    ("JacketHem.Back", (0.0, 0.100, 1.250), (0.0, 0.112, 1.135)),
    ("JacketCollar.L", (0.075, 0.010, 1.365), (0.115, -0.015, 1.450)),
    ("JacketCollar.R", (-0.075, 0.010, 1.365), (-0.115, -0.015, 1.450)),
)


def log(message):
    print("RIN_V6", round(time.monotonic() - START, 1), message, flush=True)


def smooth(low, high, value):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def reset(rig):
    rig.animation_data.action = None
    for bone in rig.pose.bones:
        bone.location = (0, 0, 0)
        bone.rotation_quaternion = (1, 0, 0, 0)
        bone.rotation_euler = (0, 0, 0)
        bone.scale = (1, 1, 1)
    for name in rig.keys():
        if name.startswith(("IK_", "Face_", "Hand_")):
            rig[name] = 0.0
    rig.update_tag()
    bpy.context.view_layer.update()


for required in (SOURCE, ORM, EMISSIVE, COMPANION):
    if not required.is_file():
        raise SystemExit(f"Missing build input: {required}")

bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
bpy.context.preferences.filepaths.save_version = 0
rig = bpy.data.objects["Rin_BodyRig"]
parts = {name: bpy.data.objects[f"Rin_{name}_v5"] for name in ("Body", "Face", "Hair", "Jacket")}
reset(rig)
triangles_before = sum(len(p.vertices) - 2 for obj in parts.values() for p in obj.data.polygons)
source_digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()

# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
orm = bpy.data.images.load(str(ORM))
orm.name = "Rin_ORM_v6"
orm.colorspace_settings.name = "Non-Color"
orm.pack()
emissive = bpy.data.images.load(str(EMISSIVE))
emissive.name = "Rin_Emissive_v6"
emissive.pack()
costume = bpy.data.materials["Rin_Costume_Original8K_v4"]
materials = {}
for part, settings in (
    ("Body", {"emission": 3.0}),
    # A light cloth sheen only: more than this greys the navy in the desktop renderer.
    ("Jacket", {"sheen": 0.16, "sheen_roughness": 0.50, "sheen_tint": (0.30, 0.38, 0.70)}),
    # Hair gets its highlights from the lower roughness in the map; a sheen tints it teal.
    ("Hair", {}),
):
    mat = costume.copy()
    mat.name = f"Rin_{part}_v6"
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
    for node in nodes:
        if node.type == "TEX_IMAGE" and node.image and node.image.name == "Image_1":
            node.image = orm
    if "sheen" in settings:
        shader.inputs["Sheen Weight"].default_value = settings["sheen"]
        shader.inputs["Sheen Roughness"].default_value = settings["sheen_roughness"]
        shader.inputs["Sheen Tint"].default_value = (*settings["sheen_tint"], 1.0)
    if "emission" in settings:
        glow = nodes.new("ShaderNodeTexImage")
        glow.image = emissive
        glow.location = (shader.location.x - 420, shader.location.y - 520)
        links.new(glow.outputs["Color"], shader.inputs["Emission Color"])
        shader.inputs["Emission Strength"].default_value = settings["emission"]
    materials[part] = mat
    obj = parts[part]
    for slot in obj.material_slots:
        if slot.material == costume:
            slot.material = mat
# The few costume-atlas faces carried by the face mesh shade like the body.
for slot in parts["Face"].material_slots:
    if slot.material == costume:
        slot.material = materials["Body"]
log({"materials": sorted(m.name for m in materials.values())})

# ---------------------------------------------------------------------------
# Jacket joints
# ---------------------------------------------------------------------------
bpy.ops.object.select_all(action="DESELECT")
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for name, head, tail in NEW_BONES:
    bone = rig.data.edit_bones.new(name)
    bone.head, bone.tail = head, tail
    bone.parent = rig.data.edit_bones["Chest"]
    bone.use_deform = True
    bone.align_roll(Vector((0, 1, 0)))
bpy.ops.object.mode_set(mode="OBJECT")
secondary = rig.data.collections.get("Secondary motion") or rig.data.collections.new("Secondary motion")
for name, *_ in NEW_BONES:
    secondary.assign(rig.data.bones[name])

jacket = parts["Jacket"]
co = np.empty(len(jacket.data.vertices) * 3, np.float32)
jacket.data.vertices.foreach_get("co", co)
co = co.reshape(-1, 3)
x, y, z = co[:, 0], co[:, 1], co[:, 2]
neck_distance = np.hypot(x, y - 0.012)
collar_rise = smooth(1.365, 1.445, z) * (1.0 - smooth(0.125, 0.165, neck_distance))
side = smooth(-0.03, 0.03, x)                      # 0 on her right, 1 on her left, blended at the nape
wanted = {
    # The cropped back panel hangs free from about 1.13 m up; below that the mesh is the
    # waist underneath it (y < 0.06), which must stay with the body.
    "JacketHem.Back": ((1.0 - smooth(1.14, 1.27, z)) * smooth(1.085, 1.12, z) * smooth(0.060, 0.085, y)
                       * (1.0 - smooth(0.10, 0.17, np.abs(x))) * 0.40),
    "JacketCollar.L": collar_rise * side * 0.46,
    "JacketCollar.R": collar_rise * (1.0 - side) * 0.46,
}
weight_report = {}
bone_names = {bone.name for bone in rig.data.bones}
for name, amount in wanted.items():
    group = jacket.vertex_groups.new(name=name)
    chosen = np.flatnonzero(amount > 0.01)
    for index in chosen:
        vertex = jacket.data.vertices[int(index)]
        share = float(amount[index])
        # Take the new joint's share proportionally from the joints already moving this vertex.
        for element in list(vertex.groups):
            existing = jacket.vertex_groups[element.group]
            if existing.name in bone_names and existing.name != name:
                existing.add([int(index)], float(element.weight) * (1.0 - share), "REPLACE")
        group.add([int(index)], share, "REPLACE")
    weight_report[name] = {"vertices": int(len(chosen)), "max": round(float(amount.max()), 3)}
bpy.ops.object.select_all(action="DESELECT")
jacket.select_set(True)
bpy.context.view_layer.objects.active = jacket
bpy.ops.object.vertex_group_limit_total(group_select_mode="BONE_DEFORM", limit=4)
bpy.ops.object.vertex_group_normalize_all(group_select_mode="BONE_DEFORM", lock_active=False)
log({"jacket_weights": weight_report})

for obj in parts.values():
    obj.name = obj.name.replace("_v5", "_v6")
    obj.data.name = obj.name + "_FullSource"
rig["rig_version"] = "Rin articulated v6"
rig["Runtime_notes"] = ("Original 8K colour and 1,269,332 triangles retained. v6 adds per-part materials, "
                        "a generated roughness/metal map, emissive belt indicators and three jacket joints.")
notes = bpy.data.texts.new("READ ME - Rin Articulated v6")
notes.write("Rin v6 keeps the complete v5 surface, UVs, colour atlas, facial shapes, actions and hand/twist controls.\n"
            "Materials: Rin_Body_v6, Rin_Jacket_v6 (cloth sheen), Rin_Hair_v6. All use Rin_ORM_v6, generated by\n"
            "scripts/make_rin_v6_textures.py from the colour atlas; Rin_Emissive_v6 lights the belt indicators.\n"
            "New secondary joints (bone collection 'Secondary motion'): JacketHem.Back, JacketCollar.L, JacketCollar.R.\n"
            "Rotate them a few degrees to see the cloth move; the desktop renderer drives them with springs.\n"
            "The 'Companion' objects are Rin's floating instrument. It is exported separately as rin-companion.glb.\n")

# ---------------------------------------------------------------------------
# Review renders (before the companion is added, so framing matches v5)
# ---------------------------------------------------------------------------
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
camera = scene.camera or next(o for o in scene.objects if o.type == "CAMERA")
scene.camera = camera
saved_camera = (camera.location.copy(), camera.rotation_euler.copy(), camera.data.lens, camera.data.type,
                scene.render.resolution_x, scene.render.resolution_y)
REVIEW.mkdir(parents=True, exist_ok=True)
review = []


def shot(name, position, target, lens=85, size=(900, 1100)):
    position, target = Vector(position), Vector(target)
    camera.data.type = "PERSP"
    camera.location = position
    camera.rotation_euler = (target - position).to_track_quat("-Z", "Y").to_euler()
    camera.data.lens = lens
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.filepath = str(REVIEW / f"{name}.png")
    bpy.ops.render.render(write_still=True)
    review.append(f"{name}.png")


if "--no-render" not in sys.argv:
    shot("v6-jacket-front", (0, -1.5, 1.25), (0, 0, 1.22))
    shot("v6-jacket-back", (0, 1.5, 1.25), (0, 0, 1.22))
    shot("v6-hips-front", (0, -1.5, 0.95), (0, 0, 0.95))
    shot("v6-three-quarter", (2.6, -3.4, 1.15), (0, 0, 0.84), lens=85, size=(800, 1000))
    # Swing the new joints well past their runtime range to show the weights are smooth.
    for name, axis, angle in (("JacketHem.Back", (1, 0, 0), -0.40), ("JacketCollar.L", (0, 0, 1), 0.40),
                              ("JacketCollar.R", (0, 0, 1), -0.40)):
        rig.pose.bones[name].rotation_mode = "QUATERNION"
        rig.pose.bones[name].rotation_quaternion = Quaternion(axis, angle)
    bpy.context.view_layer.update()
    shot("v6-joints-collar", (0.55, -1.3, 1.45), (0, 0, 1.36))
    shot("v6-joints-hem", (1.2, 1.2, 1.20), (0, 0.05, 1.17))
    reset(rig)
camera.location, camera.rotation_euler, camera.data.lens, camera.data.type = saved_camera[:4]
scene.render.resolution_x, scene.render.resolution_y = saved_camera[4:]
log({"review": review})

# ---------------------------------------------------------------------------
# Companion in the authoring file, then save and export
# ---------------------------------------------------------------------------
with bpy.data.libraries.load(str(COMPANION), link=False) as (source, target):
    target.objects = [name for name in source.objects if name.startswith("Companion")]
for obj in target.objects:
    scene.collection.objects.link(obj)
companion = bpy.data.objects["Companion"]
companion.location = (0.40, -0.06, 1.52)
companion.rotation_euler = (0.0, 0.0, -0.35)

rig.animation_data.action = bpy.data.actions["Rin_Idle"]
scene.frame_start, scene.frame_end = 1, 157
scene.frame_set(1)
bpy.ops.object.select_all(action="DESELECT")
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
blend = OUT / "rin-articulated-v6.blend"
bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
log("saved authoring file")

reset(rig)
for obj in parts.values():
    world = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = world
    obj.select_set(True)
glb = OUT / "rin-articulated-v6.glb"
bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", use_selection=True,
    export_animations=True, export_animation_mode="ACTIONS", export_skins=True,
    export_def_bones=True, export_influence_nb=4, export_all_influences=False,
    export_tangents=True, export_image_format="AUTO", export_image_quality=100,
    export_morph=True, export_morph_normal=True, export_morph_tangent=False,
    export_cameras=False, export_lights=False, export_anim_slide_to_zero=True,
    export_yup=True, export_extras=True, export_force_sampling=True)
sys.path.insert(0, str(ROOT / "scripts"))
from repair_rin_tangents import repair_tangents
repaired = repair_tangents(glb)


def declare_occlusion(path):
    """glTF reads occlusion from the red channel of the roughness/metal image: point each
    costume material at it, so every viewer applies the baked shade (scripts/bake_rin_v6_ao.py)."""
    import struct
    raw = path.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    document, rest = json.loads(raw[20:20 + length]), raw[20 + length:]
    named = []
    for material in document["materials"]:
        texture = material.get("pbrMetallicRoughness", {}).get("metallicRoughnessTexture")
        if texture and material.get("name") in {"Rin_Body_v6", "Rin_Jacket_v6", "Rin_Hair_v6"}:
            material["occlusionTexture"] = {**texture, "strength": 1.0}
            named.append(material["name"])
    body = json.dumps(document, separators=(",", ":")).encode("utf-8")
    body += b" " * (-len(body) % 4)
    path.write_bytes(raw[:8] + struct.pack("<I", 20 + len(body) + len(rest)) + struct.pack("<I", len(body)) + raw[16:20] + body + rest)
    return sorted(named)


occluded = declare_occlusion(glb)
report = dict(
    source=str(SOURCE.relative_to(ROOT)).replace("\\", "/"), source_sha256=source_digest,
    runtime_asset=str(glb.relative_to(ROOT)).replace("\\", "/"),
    authoring_master=str(blend.relative_to(ROOT)).replace("\\", "/"),
    triangles_before=triangles_before,
    triangles_after=sum(len(p.vertices) - 2 for obj in parts.values() for p in obj.data.polygons),
    deform_bones=sum(bone.use_deform for bone in rig.data.bones),
    new_joints=[name for name, *_ in NEW_BONES], jacket_weights=weight_report,
    materials=sorted(m.name for m in materials.values()),
    textures={"orm": str(ORM.relative_to(ROOT)).replace("\\", "/"), "emissive": str(EMISSIVE.relative_to(ROOT)).replace("\\", "/")},
    actions=sorted(action.name for action in bpy.data.actions),
    morph_targets=[key.name for key in parts["Face"].data.shape_keys.key_blocks][1:],
    review=review, repaired_tangents=repaired, occlusion_materials=occluded, authoring_blend_bytes=blend.stat().st_size,
    bytes=glb.stat().st_size, sha256=hashlib.sha256(glb.read_bytes()).hexdigest(),
    build_seconds=round(time.monotonic() - START, 2))
(ROOT / "docs/rin-v6-build.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
log(report)
