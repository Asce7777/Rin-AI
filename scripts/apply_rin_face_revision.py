"""Bake the AI eye/mouth retouch onto Rin's existing facial surface.

Preserves the original 8K body/hair maps and all source triangles. The head
correction is already in the working rest mesh; all four rig actions remain.
"""
from pathlib import Path
from math import pi,sin,cos
import json
import hashlib
import bpy
import numpy as np
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender/face-v2'
REVIEW=OUT/'review';REVIEW.mkdir(parents=True,exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=str(OUT/'rin-upright-working.blend'))
bpy.context.preferences.filepaths.save_version=0
rig=bpy.data.objects['Rin_BodyRig'];body=bpy.data.objects['Rin_FullResolution_Body']
scene=bpy.context.scene;rig.animation_data.action=None
for p in rig.pose.bones:p.rotation_quaternion=(1,0,0,0);p.location=(0,0,0)
data=np.load(OUT/'face-surface-mask.npz')
face_ids=data['face_ids'];tri=data['triangles'];source_uv=data['source_uv'].copy();source_uv[:,1]=1-source_uv[:,1]
co=np.empty(len(body.data.vertices)*3,np.float32);body.data.vertices.foreach_get('co',co);co=co.reshape(-1,3)
upright_co=co.copy()
loop_vertex=np.empty(len(body.data.loops),np.int32);body.data.loops.foreach_get('vertex_index',loop_vertex)
all_tri=loop_vertex.reshape(-1,3)
# Include the tucked-under lip faces as well as front-facing skin. Otherwise
# the old mouth paint/shading survives on those few recessed triangles.
mouth_surface=((co[:,0]/.043)**2+((co[:,2]-1.489)/.027)**2<1)&(co[:,1]<-.035)
face_ids=np.unique(np.concatenate((face_ids,np.flatnonzero(mouth_surface[all_tri].all(1)))))
centers=co[all_tri[face_ids]].mean(1)
colors=data['source_colors'][all_tri[face_ids]].mean(1)
navy=(colors[:,2]>colors[:,0]*.95)&(colors[:,0]<110)
oval=(centers[:,0]/.082)**2+((centers[:,2]-1.535)/.11)**2<1
neck=(np.abs(centers[:,0])<.034)&(centers[:,2]>1.437)&(centers[:,2]<1.458)
mouth_faces=mouth_surface[all_tri[face_ids]].all(1)
face_ids=face_ids[((~navy)|mouth_faces|neck)&(oval|neck)]
tri=all_tri[face_ids]
# The source has a raised lip ridge in addition to the painted smile. Fair only
# its depth (never the feature's X/Z placement) so two parallel mouth lines do
# not survive the color cleanup as a strong highlight and shadow.
facial_vertices=np.unique(tri)
mx=co[facial_vertices,0]/.030;mz=(co[facial_vertices,2]-1.489)/.015
radius=np.sqrt(mx*mx+mz*mz)
ring=(radius>1.30)&(radius<2.15)
fit=np.column_stack((np.ones(len(mx)),mx,mz,mx*mx,mx*mz,mz*mz))
selected=ring.copy()
for iteration in range(3):
    coefficients=np.linalg.lstsq(fit[selected],co[facial_vertices[selected],1],rcond=None)[0]
    residual=co[facial_vertices,1]-fit@coefficients
    median=np.median(residual[ring]);mad=max(float(np.median(np.abs(residual[ring]-median))),.00015)
    selected=ring&(np.abs(residual-median)<mad*3)
t=np.clip((radius-.45)/(1.55-.45),0,1)
fairing=1-t*t*(3-2*t)
depth_delta=np.clip(fit@coefficients-co[facial_vertices,1],-.003,.003)*fairing
co[facial_vertices,1]+=depth_delta
body.data.vertices.foreach_set('co',co.ravel());body.data.update()
corner=np.empty(len(body.data.loops)*3,np.float32);body.data.corner_normals.foreach_get('vector',corner)
normals=np.zeros_like(co);normals[loop_vertex]=corner.reshape(-1,3)
fv=co[all_tri];face_normal=np.cross(fv[:,1]-fv[:,0],fv[:,2]-fv[:,0])
geometric=np.zeros_like(co)
for column in range(3):np.add.at(geometric,all_tri[:,column],face_normal)
geometric/=np.maximum(np.linalg.norm(geometric,axis=1,keepdims=True),1e-12)
normal_blend=np.zeros(len(co),np.float32);normal_blend[facial_vertices]=fairing
normals=normals*(1-normal_blend[:,None])+geometric*normal_blend[:,None]
normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
body.data.normals_split_custom_set_from_vertices(normals.tolist())
np.savez_compressed(OUT/'final-geometry.npz',co=co,upright= upright_co,mouth_depth_delta=depth_delta)
used,remap=np.unique(tri,return_inverse=True)
geometry=bpy.data.meshes.new('TemporaryFaceBakeSurface')
geometry.from_pydata(co[used].tolist(),[],remap.reshape(-1,3).tolist());geometry.update()
surface=bpy.data.objects.new('TemporaryFaceBakeSurface',geometry);scene.collection.objects.link(surface)
source_layer=geometry.uv_layers.new(name='OriginalUV')
source_layer.data.foreach_set('uv',source_uv[tri].ravel())
def projection(coords):
    return np.column_stack(((coords[:,0]-.005)/.43+.5,(coords[:,2]-1.51)/.43+.5)).astype(np.float32)
project_layer=geometry.uv_layers.new(name='FaceProjection')
project_layer.data.foreach_set('uv',projection(co[tri.ravel()]).ravel())
geometry.uv_layers.active=project_layer
def smooth(a,b,value):
    t=np.clip((value-a)/(b-a),0,1);return t*t*(3-2*t)
strength=np.zeros(len(used),np.float32)
for cx,cz,rx,rz in [(-.036,1.540,.033,.025),(.040,1.539,.033,.025),(0,1.488,.028,.013),(0,1.447,.035,.013)]:
    dist=np.sqrt(((co[used,0]-cx)/rx)**2+((co[used,2]-cz)/rz)**2)
    strength=np.maximum(strength,1-smooth(1,1.65,dist))
attribute=geometry.attributes.new('RetouchWeight','FLOAT','POINT');attribute.data.foreach_set('value',strength)
original=body.data.materials[0]
original_image=next(n.image for n in original.node_tree.nodes if n.type=='TEX_IMAGE' and n.image.size[0]==8192)
retouch=bpy.data.images.load(str(OUT/'face-retouch-projection-v2.png'),check_existing=True)
retouch.colorspace_settings.name='sRGB'
material=bpy.data.materials.new('TemporaryFaceBakeShader');material.use_nodes=True
nodes=material.node_tree.nodes;nodes.clear();links=material.node_tree.links
out=nodes.new('ShaderNodeOutputMaterial');emit=nodes.new('ShaderNodeEmission');mix=nodes.new('ShaderNodeMixRGB')
uv0=nodes.new('ShaderNodeUVMap');uv0.uv_map='OriginalUV'
uv1=nodes.new('ShaderNodeUVMap');uv1.uv_map='FaceProjection'
base=nodes.new('ShaderNodeTexImage');base.image=original_image
edit=nodes.new('ShaderNodeTexImage');edit.image=retouch
mask=nodes.new('ShaderNodeAttribute');mask.attribute_name='RetouchWeight'
links.new(uv0.outputs['UV'],base.inputs['Vector']);links.new(uv1.outputs['UV'],edit.inputs['Vector'])
links.new(base.outputs['Color'],mix.inputs[1]);links.new(edit.outputs['Color'],mix.inputs[2]);links.new(mask.outputs['Fac'],mix.inputs[0])
links.new(mix.outputs['Color'],emit.inputs['Color']);links.new(emit.outputs[0],out.inputs['Surface'])
geometry.materials.append(material)
baked=bpy.data.images.new('Rin_Face_Retouch_v2',width=2048,height=2048,alpha=False)
baked.colorspace_settings.name='sRGB'
target=nodes.new('ShaderNodeTexImage');target.image=baked;nodes.active=target
body.hide_render=True
bpy.ops.object.select_all(action='DESELECT');surface.select_set(True);bpy.context.view_layer.objects.active=surface
scene.render.engine='CYCLES';scene.cycles.samples=1;scene.cycles.device='CPU'
scene.render.bake.use_clear=True;scene.render.bake.margin=16
bpy.ops.object.bake(type='EMIT')
baked.filepath_raw=str(OUT/'rin-face-retouched-v2.png');baked.file_format='PNG';baked.save();baked.pack()
body.hide_render=False
bpy.data.objects.remove(surface,do_unlink=True);bpy.data.meshes.remove(geometry)
bpy.data.materials.remove(material)
# Do not embed the working portrait into the final .blend; only the baked map.
if retouch.users==0:bpy.data.images.remove(retouch)

loops=np.empty(len(body.data.loops),np.int32);body.data.loops.foreach_get('vertex_index',loops)
uv_face=body.data.uv_layers.get('FaceProjection') or body.data.uv_layers.new(name='FaceProjection')
uv_face.data.foreach_set('uv',projection(co[loops]).ravel())
body.data.uv_layers.active_index=0
body.data.uv_layers[0].active_render=True
face=original.copy();face.name='Rin_Face_CleanAmber_v2'
nodes=face.node_tree.nodes;links=face.node_tree.links
principled=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
uv_node=nodes.new('ShaderNodeUVMap');uv_node.uv_map='FaceProjection'
image_node=nodes.new('ShaderNodeTexImage');image_node.image=baked
links.new(uv_node.outputs['UV'],image_node.inputs['Vector'])
multiply=nodes.new('ShaderNodeMixRGB');multiply.blend_type='MULTIPLY';multiply.inputs[0].default_value=1
multiply.inputs[2].default_value=(.15,.15,.15,1)
links.new(image_node.outputs['Color'],multiply.inputs[1]);links.new(multiply.outputs['Color'],principled.inputs['Base Color'])
# Soft anime-style ambient fill keeps baked lip ridges from drawing a second
# dark line or a chalk-white highlight over the painted closed smile.
links.new(image_node.outputs['Color'],principled.inputs['Emission Color'])
principled.inputs['Emission Strength'].default_value=.65
for name,value in [('Metallic',0),('Roughness',.78)]:
    for link in list(principled.inputs[name].links):links.remove(link)
    principled.inputs[name].default_value=value
principled.inputs['Specular IOR Level'].default_value=0
normal=next(n for n in nodes if n.type=='NORMAL_MAP');normal.inputs['Strength'].default_value=0.0
body.data.materials.append(face)
indices=np.zeros(len(body.data.polygons),np.int32);indices[face_ids]=len(body.data.materials)-1
body.data.polygons.foreach_set('material_index',indices)
body['face_art_revision']='v2: local amber eye/lash and closed-mouth retouch; source body/hair atlas unchanged.'
scene.render.engine='BLENDER_EEVEE';scene.view_settings.view_transform='Standard'
scene.render.image_settings.file_format='PNG'
camera=scene.camera;camera.data.type='ORTHO'
for name,angle,close,action,time in [
    ('face-front',0,True,None,0),('face-left',35,True,None,0),('face-right',-35,True,None,0),
    ('face-profile',75,True,None,0),('body-front',0,False,None,0),('wave',0,False,'Wave',1.5),
    ('face-lookaround',0,True,'LookAround',1.5)]:
    rig.animation_data.action=bpy.data.actions[action] if action else None
    if action:scene.frame_set(round(time*30)+1)
    else:
        for p in rig.pose.bones:p.rotation_quaternion=(1,0,0,0);p.location=(0,0,0)
    bpy.context.view_layer.update()
    target=Vector((.005,0,1.51) if close else (0,0,.85))
    a=angle*pi/180;camera.location=target+Vector((4*sin(a),-4*cos(a),0))
    camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
    camera.data.ortho_scale=.43 if close else 1.88
    scene.render.resolution_x=1100 if close else 900;scene.render.resolution_y=1100
    scene.render.filepath=str(REVIEW/(name+'.png'));bpy.ops.render.render(write_still=True)
    print('RIN_FACE_RENDER',name,flush=True)
rig.animation_data.action=bpy.data.actions['Idle'];scene.frame_start=1;scene.frame_end=241;scene.frame_set(1)
target=Vector((0,0,.85));camera.location=(0,-4,.85)
camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler();camera.data.ortho_scale=1.88
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=='VIEW_3D':area.spaces.active.region_3d.view_location=(0,0,.85)
blend=OUT/'rin-face-v2.blend'
readme=bpy.data.texts.get('READ ME - Rin Body Rig')
if readme:
    readme.clear()
    readme.write('Rin v2: retouched facial colors and upright neutral head.\n\n'
                 'The 10-degree head correction is in the rest geometry, blended through the neck.\n'
                 'Eyes and closed smile have a separate cleaned, baked color map with soft face shading.\n'
                 'Original body/hair maps and all source triangles remain. The v1 files are preserved.\n'
                 'Idle, Wave, LookAround and WalkInPlace are body test clips.\n'
                 'No blinking, eye gaze, lip-sync or individual finger controls yet.\n'
                 'See START HERE.txt in this folder for the viewer and provenance.\n')
bpy.ops.wm.save_as_mainfile(filepath=str(blend),compress=True)
body.select_set(True)
world=body.matrix_world.copy();body.parent=None;body.matrix_world=world
glb=OUT/'rin-face-v2.glb'
bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',use_selection=True,
    export_animations=True,export_animation_mode='ACTIONS',export_skins=True,
    export_def_bones=True,export_influence_nb=4,export_all_influences=False,
    export_tangents=True,export_image_format='AUTO',export_image_quality=100,
    export_morph=False,export_cameras=False,export_lights=False,export_anim_slide_to_zero=True,
    export_yup=True,export_extras=True,export_force_sampling=True)
report=dict(source='assets/rin/blender/rin-body-rig-v1.blend',outputs=[str(blend.relative_to(ROOT)),str(glb.relative_to(ROOT))],
            triangles=len(body.data.polygons),face_triangles=len(face_ids),
            head_correction_degrees=10,head_correction='Rest geometry, not animation compensation',
            color_edit='Built-in image_gen eye/mouth retouch, locally blended and baked onto existing facial surface in Blender.',
            face_map='assets/rin/blender/face-v2/rin-face-retouched-v2.png',face_map_size=list(baked.size),
            face_normal_strength=0,original_body_normal_strength=.45,
            face_shading={'diffuse_factor':.15,'ambient_emission_factor':.65,'specular_factor':0},
            maximum_mouth_depth_adjustment_m=float(np.abs(depth_delta).max()),
            original_body_hair_textures_unchanged=True,
            model_sha256=hashlib.sha256(glb.read_bytes()).hexdigest(),
            preserved_actions=['Idle','Wave','LookAround','WalkInPlace'],
            limitations=['No independent eye gaze, blinking, lip sync or finger controls added.',
                          'Existing clothing rig limitations remain.'])
(ROOT/'docs/rin-face-v2-art-review.json').write_text(json.dumps(report,indent=2)+'\n')
print('RIN_FACE_REVISION_DONE',flush=True)
