"""Prepare an upright, unlit projection reference for Rin's face retouch."""
from pathlib import Path
from math import pi
import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender/face-v2'
OUT.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/rin/blender/rin-body-rig-v1.blend'))
bpy.context.preferences.filepaths.save_version=0
rig=bpy.data.objects['Rin_BodyRig'];mesh=bpy.data.objects['Rin_FullResolution_Body']
rig.animation_data.action=None
for p in rig.pose.bones:
    p.rotation_quaternion=(1,0,0,0);p.location=(0,0,0)
co=np.empty(len(mesh.data.vertices)*3,np.float32);mesh.data.vertices.foreach_get('co',co);co=co.reshape(-1,3)
weights=np.zeros(len(co),np.float32)
group_ids={g.index:g.name for g in mesh.vertex_groups}
for v in mesh.data.vertices:
    for g in v.groups:
        if group_ids[g.group]=='Head':weights[v.index]+=g.weight
        elif group_ids[g.group]=='Neck':weights[v.index]+=.35*g.weight
neck_blend=np.clip((co[:,2]-1.35)/.075,0,1)
weights*=neck_blend*neck_blend*(3-2*neck_blend)
angle=10*pi/180*weights
pivot=np.array((0,-.005,1.435),np.float32)
offset=co-pivot
corrected=co.copy()
corrected[:,0]=pivot[0]+offset[:,0]*np.cos(angle)+offset[:,2]*np.sin(angle)
corrected[:,2]=pivot[2]-offset[:,0]*np.sin(angle)+offset[:,2]*np.cos(angle)
corrected[weights==0]=co[weights==0]
# Preserve the source split normals while rotating them with the head.
loops=np.empty(len(mesh.data.loops),np.int32);mesh.data.loops.foreach_get('vertex_index',loops)
corner=np.empty(len(mesh.data.loops)*3,np.float32);mesh.data.corner_normals.foreach_get('vector',corner)
normals=np.zeros_like(co);normals[loops]=corner.reshape(-1,3)
nx=normals[:,0]*np.cos(angle)+normals[:,2]*np.sin(angle)
nz=-normals[:,0]*np.sin(angle)+normals[:,2]*np.cos(angle)
normals[:,0]=nx;normals[:,2]=nz
mesh.data.vertices.foreach_set('co',corrected.ravel());mesh.data.update()
mesh.data.normals_split_custom_set_from_vertices(normals.tolist())
np.savez_compressed(OUT/'head-correction.npz',before=co,after=corrected,weights=weights)
mesh['head_neutral_roll_correction_degrees']=10.0
mesh['head_correction_method']='Permanent rest-geometry correction, smoothly blended through neck; no animation compensation.'
scene=bpy.context.scene;scene.frame_set(1)
rig.animation_data.action=bpy.data.actions['Idle']
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'rin-upright-working.blend'),compress=True)
rig.animation_data.action=None
for p in rig.pose.bones:p.rotation_quaternion=(1,0,0,0);p.location=(0,0,0)
material=mesh.data.materials[0]
nodes=material.node_tree.nodes;links=material.node_tree.links
image=next(n for n in nodes if n.type=='TEX_IMAGE' and n.image.size[0]==8192)
output=next(n for n in nodes if n.type=='OUTPUT_MATERIAL')
emit=nodes.new('ShaderNodeEmission');links.new(image.outputs['Color'],emit.inputs['Color']);links.new(emit.outputs[0],output.inputs['Surface'])
cam=scene.camera;cam.data.type='ORTHO';cam.data.ortho_scale=.43
target=Vector((.005,0,1.51));cam.location=(.005,-4,1.51)
cam.rotation_euler=(target-cam.location).to_track_quat('-Z','Y').to_euler()
scene.render.resolution_x=1536;scene.render.resolution_y=1536;scene.render.resolution_percentage=100
scene.view_settings.view_transform='Standard';scene.view_settings.look='None';scene.view_settings.exposure=0;scene.view_settings.gamma=1
scene.render.image_settings.file_format='PNG';scene.render.filepath=str(OUT/'face-albedo-upright-input.png')
bpy.ops.render.render(write_still=True)
print('RIN_FACE_INPUT',scene.render.filepath,flush=True)
