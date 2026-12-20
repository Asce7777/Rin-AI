"""Exercise saved v5 controls, IK, deformation and render matched arm reviews."""
from pathlib import Path
from math import pi
import hashlib
import json
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'assets/rin/blender/production-v5/review'
OUT.mkdir(parents=True, exist_ok=True)
report = {'errors': [], 'controls': [], 'captures': []}


def reset(rig):
    rig.animation_data.action = None
    for bone in rig.pose.bones:
        bone.location = (0, 0, 0)
        bone.rotation_quaternion = (1, 0, 0, 0)
        bone.rotation_euler = (0, 0, 0)
        bone.scale = (1, 1, 1)
    for name in rig.keys():
        if name.startswith(('IK_', 'Face_', 'Hand_')):
            rig[name] = 0.
    rig.update_tag()
    bpy.context.view_layer.update()


def arrays(obj, evaluated=False):
    data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh() if evaluated else obj.data
    co = np.empty(len(data.vertices)*3, np.float32)
    data.vertices.foreach_get('co', co)
    indices = np.empty(len(data.loops), np.int32)
    data.loops.foreach_get('vertex_index', indices)
    co = co.reshape(-1, 3)[indices]
    if evaluated:
        obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    return co


def render(name, close=False):
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.resolution_x = 800
    scene.render.resolution_y = 1000
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.film_transparent = False
    target = Vector((.245, 0, 1.07) if close else (0, 0, .85))
    camera = scene.camera
    camera.data.type = 'ORTHO'
    camera.data.ortho_scale = .63 if close else 1.88
    camera.location = target + Vector((.25 if close else 0, -4, .10 if close else 0))
    camera.rotation_euler = (target-camera.location).to_track_quat('-Z', 'Y').to_euler()
    scene.render.filepath = str(OUT/(name+'.png'))
    bpy.ops.render.render(write_still=True)
    report['captures'].append(str((OUT/(name+'.png')).relative_to(ROOT)))


def stress(rig):
    reset(rig)
    rig.pose.bones['UpperArm.L'].rotation_quaternion = Quaternion((0, 1, 0), .9)
    rig.pose.bones['Hand.L'].rotation_quaternion = Quaternion((0, 1, 0), 1.15)
    rig.update_tag()
    bpy.context.view_layer.update()


bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/rin/blender/production-v4/rin-full-quality-v4.blend'))
rig = bpy.data.objects['Rin_BodyRig']
reset(rig)
base_coords = {o.get('rin_role'): arrays(o) for o in bpy.context.scene.objects if o.type == 'MESH'}
stress(rig)
render('v4-arm-twist', close=True)
base_stress = {o.get('rin_role'): arrays(o, True) for o in bpy.context.scene.objects if o.type == 'MESH'}

bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/rin/blender/production-v5/rin-articulated-v5.blend'))
rig = bpy.data.objects['Rin_BodyRig']
parts = [o for o in bpy.context.scene.objects if o.type == 'MESH']
report['saved_action'] = rig.animation_data.action.name
report['deform_bones'] = sum(b.use_deform for b in rig.data.bones)
report['triangles'] = sum(len(o.data.polygons) for o in parts)
reset(rig)
report['max_original_coordinate_error_m'] = max(float(np.max(np.abs(arrays(o)-base_coords[o.get('rin_role')]))) for o in parts)
if report['max_original_coordinate_error_m'] != 0 or report['deform_bones'] != 64 or report['triangles'] != 1269332:
    report['errors'].append('Source geometry or skeleton count changed unexpectedly')
for side in ('L', 'R'):
    rig.pose.bones[f'UpperArm.{side}'].rotation_quaternion = Quaternion((0, 1, 0), .8)
    rig.pose.bones[f'Hand.{side}'].rotation_quaternion = Quaternion((0, 1, 0), 1.2)
rig.update_tag()
bpy.context.view_layer.update()
report['twist_drivers'] = []
for side in ('L', 'R'):
    for prefix, values in [('UpperArmTwist', (-.6, -.32)), ('ForearmTwist', (.6, 1.2))]:
        for number, expected in enumerate(values, 1):
            bone = rig.pose.bones[f'{prefix}{number}.{side}']
            actual = float(bone.rotation_euler.y)
            report['twist_drivers'].append({'name': bone.name, 'actual_radians': actual, 'expected_radians': expected})
            if abs(actual-expected) > 1e-5:
                report['errors'].append('Twist driver failed: '+bone.name)
reset(rig)
before = rig.pose.bones['Index2.L'].matrix.copy()
rig['Hand_Grip_L'] = .8
rig.update_tag()
bpy.context.view_layer.update()
angle = before.to_quaternion().rotation_difference(rig.pose.bones['Index2.L'].matrix.to_quaternion()).angle
report['grip_rotation_radians'] = min(angle, 2*pi-angle)
if report['grip_rotation_radians'] < .4:
    report['errors'].append('Hand grip did not deform finger chain')
reset(rig)
for kind, upper_name, lower_name in [('Leg', 'Thigh.', 'Shin.'), ('Arm', 'UpperArm.', 'Forearm.')]:
    for side in ('L', 'R'):
        prop = f'IK_{kind}_{side}'
        rig[prop] = 1.
        control = rig.pose.bones[f'CTRL_{kind}_{side}']
        control.location.x = -.006 if side == 'L' else .006
        rig.update_tag()
        bpy.context.view_layer.update()
        error = (rig.pose.bones[lower_name+side].tail-control.head).length
        report['controls'].append({'name': prop, 'effector_error_m': error})
        if error > .002:
            report['errors'].append('IK control regression: '+prop)
        reset(rig)
rig['Face_JawOpen'] = .6
rig.update_tag()
bpy.context.view_layer.update()
report['face_jaw_slider'] = float(bpy.data.objects['Rin_Face_v5'].data.shape_keys.key_blocks['JawOpen'].value)
if abs(report['face_jaw_slider']-.6) > .001:
    report['errors'].append('Face slider regression')
stress(rig)
for obj in parts:
    for modifier in obj.modifiers:
        if modifier.type == 'ARMATURE':
            modifier.use_deform_preserve_volume = False
render('v5-arm-twist-linear', close=True)
report['skin_changes'] = {}
for obj in parts:
    co = arrays(obj, True)
    if not np.isfinite(co).all() or np.abs(co).max() > 3:
        report['errors'].append('Invalid stressed skin: '+obj.name)
    change = np.linalg.norm(co-base_stress[obj.get('rin_role')], axis=1)
    report['skin_changes'][obj.get('rin_role')] = {'max_displacement_m': float(change.max()), 'triangle_corners_changed_over_0_1mm': int((change>.0001).sum())}
reset(rig)
rig['Hand_Grip_L'] = .8
rig['Hand_Spread_R'] = .7
rig.update_tag()
bpy.context.view_layer.update()
render('v5-hand-controls', close=True)
reset(rig)
rig.animation_data.action = bpy.data.actions['Rin_Idle']
bpy.context.scene.frame_set(40)
render('v5-idle')
report['ok'] = not report['errors']
(ROOT/'docs/rin-v5-blender-check.json').write_text(json.dumps(report, indent=2)+'\n')
print('RIN_V5_CHECK', json.dumps(report), flush=True)
if not report['ok']:
    raise RuntimeError('Saved v5 validation failed')
