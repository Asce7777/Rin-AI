"""Add exportable arm twist deformation and additive hand controls to v4.

Run with Blender --background --python scripts/build_rin_v5.py. The v4
master, all triangles, UVs, textures and existing actions remain unchanged.
"""
from pathlib import Path
from math import sin, cos
import hashlib
import json
import sys
import time

import bpy
import numpy as np
from mathutils import Vector, Quaternion

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets/rin/blender/production-v5'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'assets/rin/blender/production-v4/rin-full-quality-v4.blend'
START = time.monotonic()


def log(message):
    print('RIN_V5', round(time.monotonic()-START, 1), message, flush=True)


def reset(rig):
    rig.animation_data.action = None
    for bone in rig.pose.bones:
        bone.location = (0, 0, 0)
        bone.rotation_quaternion = (1, 0, 0, 0)
        bone.rotation_euler = (0, 0, 0)
        bone.scale = (1, 1, 1)
    for name in rig.keys():
        if name.startswith(('IK_', 'Face_', 'Hand_')):
            rig[name] = 0.0
    rig.update_tag()
    bpy.context.view_layer.update()


bpy.ops.wm.open_mainfile(filepath=str(SOURCE))
bpy.context.preferences.filepaths.save_version = 0
rig = bpy.data.objects['Rin_BodyRig']
parts = [o for o in bpy.context.scene.objects if o.type == 'MESH']
reset(rig)
before = sum(len(o.data.polygons) for o in parts)
source_digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
cleanup = {}
for obj in parts:
    count = len(obj.data.vertices)
    referenced = np.zeros(count, dtype=bool)
    loop_vertices = np.empty(len(obj.data.loops), np.int32)
    obj.data.loops.foreach_get('vertex_index', loop_vertices)
    referenced[loop_vertices] = True
    if referenced.all():
        continue
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    # Legacy separation retained edges as well as vertices outside the face
    # polygons, so delete by polygon membership instead of delete_loose.
    for edge in obj.data.edges:
        edge.select = False
    for polygon in obj.data.polygons:
        polygon.select = False
    obj.data.vertices.foreach_set('select', ~referenced)
    bpy.context.tool_settings.mesh_select_mode = (True, False, False)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.delete(type='VERT')
    bpy.ops.object.mode_set(mode='OBJECT')
    cleanup[obj.name] = {'vertices_before': count, 'vertices_after': len(obj.data.vertices),
                         'removed_unused_vertices': count-len(obj.data.vertices)}
log({'unused_vertex_cleanup': cleanup})
specs = []
for side in ('L', 'R'):
    # Upper-arm helpers undo part of the parent's axial twist near the
    # shoulder. Forearm helpers gradually acquire the wrist's axial twist.
    for region, source, centers, factors in (
        ('UpperArm', 'UpperArm', (.25, .60), (-.75, -.40)),
        ('Forearm', 'Hand', (.45, .90), (.50, 1.0)),
    ):
        for number, (center, factor) in enumerate(zip(centers, factors), 1):
            specs.append(dict(name=f'{region}Twist{number}.{side}',
                              parent=f'{region}.{side}', source=f'{source}.{side}',
                              center=center, factor=factor))

bpy.ops.object.select_all(action='DESELECT')
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
for spec in specs:
    parent = rig.data.edit_bones[spec['parent']]
    bone = rig.data.edit_bones.new(spec['name'])
    bone.head = parent.head + (parent.tail-parent.head)*spec['center']
    bone.tail = bone.head + (parent.tail-parent.head)*.16
    bone.roll = parent.roll
    bone.parent = parent
    bone.use_deform = True
finger_names = [b.name for b in rig.data.edit_bones
                if b.name.startswith(('Index', 'Middle', 'Ring', 'Little', 'Thumb'))]
for name in finger_names:
    original = rig.data.edit_bones[name]
    control = rig.data.edit_bones.new('CTRL_Curl_' + name)
    control.head, control.tail, control.roll = original.head, original.tail, original.roll
    control.parent = rig.data.edit_bones['Root']
    control.use_deform = False
bpy.ops.object.mode_set(mode='OBJECT')
twists = rig.data.collections.new('Arm twist deformation (automatic)')
helpers = rig.data.collections.new('Hand control mechanisms')
helpers.is_visible = False
for spec in specs:
    bone = rig.pose.bones[spec['name']]
    bone.rotation_mode = 'XYZ'
    twists.assign(bone.bone)
    # This metadata also drives the live renderer without Blender drivers.
    bone.bone['rin_twist_source'] = spec['source'].replace('.', '')
    bone.bone['rin_twist_factor'] = spec['factor']
    driver = bone.driver_add('rotation_euler', 1).driver
    variable = driver.variables.new()
    variable.name = 'twist'
    variable.type = 'TRANSFORMS'
    target = variable.targets[0]
    target.id = rig
    target.bone_target = spec['source']
    target.transform_type = 'ROT_Y'
    target.transform_space = 'LOCAL_SPACE'
    target.rotation_mode = 'SWING_TWIST_Y'
    driver.expression = f'twist*{spec["factor"]}'

for side in ('L', 'R'):
    for kind, maximum in (('Grip', 1.), ('Spread', 1.)):
        prop = f'Hand_{kind}_{side}'
        rig[prop] = 0.
        rig.id_properties_ui(prop).update(min=0 if kind == 'Grip' else -1,
                                         max=maximum, description=f'Additive {side} hand {kind.lower()}; 0 preserves existing clips')
for name in finger_names:
    side = name[-1]
    segment = int(name[-3])
    finger = name[:-3]
    control = rig.pose.bones['CTRL_Curl_' + name]
    control.rotation_mode = 'QUATERNION'
    helpers.assign(control.bone)
    # Match the existing runtime's curl axis in Blender's +Z-up coordinates.
    axis = rig.data.bones[name].matrix_local.to_3x3().inverted() @ Vector((0, 1 if side == 'L' else -1, 0))
    axis.normalize()
    curl = (1.05, 1.25, .90)[segment-1] * (.65 if finger == 'Thumb' else 1.)
    spread = 0. if segment != 1 or finger == 'Thumb' else (('Index', 'Middle', 'Ring', 'Little').index(finger)-1.5)*.16
    # Product of curl-axis quaternion and local-X spread quaternion.
    c, s = f'(grip*{curl}/2)', f'(spread*{spread}/2)'
    x, y, z = axis
    expressions = [f'cos({c})*cos({s})-{x}*sin({c})*sin({s})',
                   f'{x}*sin({c})*cos({s})+cos({c})*sin({s})',
                   f'{y}*sin({c})*cos({s})+{z}*sin({c})*sin({s})',
                   f'{z}*sin({c})*cos({s})-{y}*sin({c})*sin({s})']
    for index, expression in enumerate(expressions):
        driver = control.driver_add('rotation_quaternion', index).driver
        for variable_name, kind in (('grip', 'Grip'), ('spread', 'Spread')):
            variable = driver.variables.new()
            variable.name = variable_name
            variable.targets[0].id = rig
            variable.targets[0].data_path = f'["Hand_{kind}_{side}"]'
        driver.expression = expression
    constraint = rig.pose.bones[name].constraints.new('COPY_ROTATION')
    constraint.name = 'Additive hand grip and spread'
    constraint.target, constraint.subtarget = rig, control.name
    constraint.owner_space = constraint.target_space = 'LOCAL'
    constraint.mix_mode = 'AFTER'

# Redistribute only existing upper-arm/forearm weights. Keep each mesh's
# original surface, position, normals, UVs, materials and all other groups.
weight_report = {}
for obj in parts:
    co = np.empty(len(obj.data.vertices)*3, np.float32)
    obj.data.vertices.foreach_get('co', co)
    co = co.reshape(-1, 3)
    touched = 0
    for side in ('L', 'R'):
        for region in ('UpperArm', 'Forearm'):
            source_group = obj.vertex_groups.get(f'{region}.{side}')
            if source_group is None:
                continue
            original = np.array([next((g.weight for g in vertex.groups if g.group == source_group.index), 0.)
                                 for vertex in obj.data.vertices])
            ids = np.flatnonzero(original > 1e-6)
            if not len(ids):
                continue
            bone = rig.data.bones[f'{region}.{side}']
            start, end = np.array(bone.head_local), np.array(bone.tail_local)
            axis = end-start
            t = np.clip(((co[ids]-start)@axis)/(axis@axis), 0, 1)
            if region == 'UpperArm':
                names = [f'{region}Twist1.{side}', f'{region}Twist2.{side}', f'{region}.{side}']
                centers = [.25, .60, 1.0]
            else:
                names = [f'{region}.{side}', f'{region}Twist1.{side}', f'{region}Twist2.{side}']
                centers = [0, .45, .90]
            weights = np.stack([np.interp(t, centers, [1 if j == i else 0 for j in range(3)]) for i in range(3)], axis=1)
            for i, name in enumerate(names):
                group = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
                for row, vertex in enumerate(ids):
                    value = original[vertex]*weights[row, i]
                    if value > 1e-7:
                        group.add([int(vertex)], float(value), 'REPLACE')
                    elif name == source_group.name:
                        group.remove([int(vertex)])
            touched += len(ids)
    if touched:
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.vertex_group_limit_total(group_select_mode='BONE_DEFORM', limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode='BONE_DEFORM', lock_active=False)
    weight_report[obj.name] = touched
    obj.name = obj.name.replace('_v4', '_v5')
    obj.data.name = obj.name+'_FullSource'
    # Dual-quaternion skinning improves authoring previews; the exported
    # linear skin is separately checked because glTF has no DQ skin mode.
    for modifier in obj.modifiers:
        if modifier.type == 'ARMATURE':
            modifier.use_deform_preserve_volume = True
log({'redistributed_limb_vertices': weight_report})

rig['rig_version'] = 'Rin articulated v5'
rig['hand_controls'] = 'Hand_Grip_L/R and Hand_Spread_L/R add to all existing finger animation. Zero preserves clips.'
rig['twist_controls'] = '8 automatic longitudinal arm twist joints. Upper-arm roll distributes into sleeve; wrist roll distributes into forearm.'
rig['Runtime_notes'] = 'Original 8K textures and 1,269,332 triangles retained. v5 live runtime evaluates twist helpers; Blender drivers are baked for GLB.'
text_block = bpy.data.texts.new('READ ME - Rin Articulated v5')
text_block.write('Rin v5 retains the complete v4 surface, UVs, textures, facial shapes and original actions.\n'
                 '64 deform joints: 8 new arm twist joints plus existing 30 articulated finger joints.\n'
                 'Select Rin_BodyRig > Object Properties > Custom Properties: Hand_Grip_L/R (0..1), Hand_Spread_L/R (-1..1).\n'
                 'Grip/spread are additive, with zero preserving existing action. CTRL_Curl mechanisms are hidden by bone collection.\n'
                 'Existing IK_Arm/Leg and Face_ sliders remain available. Rin_Hand_Demo demonstrates hand articulation and wrist twist.\n'
                 'Blender uses preserve-volume skinning; GLB is portable linear skinning with baked constraints.\n'
                 'This is a deformation/authoring improvement, not manual retopology, new eye geometry or cloth simulation.\n')
reset(rig)
demo = bpy.data.actions.new('Rin_Hand_Demo')
demo.use_fake_user = True
rig.animation_data.action = demo
for frame, grip, spread, twist in ((1, 0., 0., 0.), (25, 0., .8, 0.), (50, .8, 0., .75), (75, .3, -.3, -.75), (100, 0., 0., 0.)):
    for side, sign in (('L', 1), ('R', -1)):
        for kind, value in (('Grip', grip), ('Spread', spread)):
            prop = f'Hand_{kind}_{side}'
            rig[prop] = value
            rig.keyframe_insert(data_path=f'["{prop}"]', frame=frame)
        hand = rig.pose.bones[f'Hand.{side}']
        hand.rotation_quaternion = Quaternion((0, 1, 0), twist*sign)
        hand.keyframe_insert(data_path='rotation_quaternion', frame=frame)
reset(rig)
rig.animation_data.action = bpy.data.actions['Rin_Idle']
bpy.context.scene.frame_start, bpy.context.scene.frame_end = 1, 157
bpy.context.scene.frame_set(1)
bpy.ops.object.select_all(action='DESELECT')
rig.select_set(True)
bpy.context.view_layer.objects.active = rig
blend = OUT / 'rin-articulated-v5.blend'
bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
reset(rig)
for obj in parts:
    world = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = world
    obj.select_set(True)
glb = OUT / 'rin-articulated-v5.glb'
bpy.ops.export_scene.gltf(filepath=str(glb), export_format='GLB', use_selection=True,
    export_animations=True, export_animation_mode='ACTIONS', export_skins=True,
    export_def_bones=True, export_influence_nb=4, export_all_influences=False,
    export_tangents=True, export_image_format='AUTO', export_image_quality=100,
    export_morph=True, export_morph_normal=True, export_morph_tangent=False,
    export_cameras=False, export_lights=False, export_anim_slide_to_zero=True,
    export_yup=True, export_extras=True, export_force_sampling=True)
sys.path.insert(0, str(ROOT/'scripts'))
from repair_rin_tangents import repair_tangents
repair_tangents(glb)
report = dict(source=str(SOURCE.relative_to(ROOT)).replace('\\', '/'), source_sha256=source_digest,
    runtime_asset=str(glb.relative_to(ROOT)).replace('\\', '/'),
    authoring_master=str(blend.relative_to(ROOT)).replace('\\', '/'),
    triangles_before=before, triangles_after=sum(len(o.data.polygons) for o in parts),
    unused_vertex_cleanup=cleanup, source_blend_bytes=SOURCE.stat().st_size,
    authoring_blend_bytes=blend.stat().st_size,
    deform_bones=sum(b.use_deform for b in rig.data.bones), twist_joints=specs,
    redistributed_limb_vertices=weight_report, actions=sorted(a.name for a in bpy.data.actions),
    morph_targets=[k.name for k in bpy.data.objects['Rin_Face_v5'].data.shape_keys.key_blocks][1:],
    bytes=glb.stat().st_size, sha256=hashlib.sha256(glb.read_bytes()).hexdigest(),
    build_seconds=round(time.monotonic()-START, 2))
(ROOT/'docs/rin-v5-build.json').write_text(json.dumps(report, indent=2)+'\n')
log(report)
