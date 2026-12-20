"""Build the v3 authoring master and a lighter desktop rig in Blender 5.2.

Retains the original full-resolution source; optimization is a separate output.
Original 8K color images remain packed. No bitmap artwork is regenerated here.
"""
from pathlib import Path
import json,hashlib,time,sys
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender/production-v3';OUT.mkdir(parents=True,exist_ok=True)
start=time.time()
def log(value):print('RIN_V3',round(time.time()-start,1),value,flush=True)
def smooth(a,b,x):
    v=np.clip((x-a)/(b-a),0,1);return v*v*(3-2*v)
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/rin/blender/face-v2/rin-face-v2.blend'))
bpy.context.preferences.filepaths.save_version=0
rig=bpy.data.objects['Rin_BodyRig'];body=bpy.data.objects['Rin_FullResolution_Body']
rig.animation_data.action=None
for p in rig.pose.bones:p.rotation_quaternion=(1,0,0,0);p.location=(0,0,0);p.scale=(1,1,1)
bpy.context.view_layer.update()
inputs=np.load(OUT/'build-inputs.npz');colors=inputs['colors']
for index in inputs['promote']:body.data.polygons[int(index)].material_index=1
co=np.empty(len(body.data.vertices)*3,np.float32);body.data.vertices.foreach_get('co',co);co=co.reshape(-1,3)
# Five secondary controls remain actual deform bones in the exported skin.
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
bpy.ops.object.mode_set(mode='EDIT')
specs=[('HairSway.L',(.065,.005,1.56),(.085,.008,1.43),'Head'),('HairSway.R',(-.065,.005,1.56),(-.085,.008,1.43),'Head'),('HairSway.Back',(0,.065,1.56),(0,.075,1.44),'Head'),('JacketHem.L',(.16,.025,1.08),(.20,.025,.98),'Chest'),('JacketHem.R',(-.16,.025,1.08),(-.20,.025,.98),'Chest')]
for name,head,tail,parent in specs:
    bone=rig.data.edit_bones.new(name);bone.head=head;bone.tail=tail;bone.parent=rig.data.edit_bones[parent];bone.align_roll(Vector((0,1,0)))
bpy.ops.object.mode_set(mode='OBJECT')
collection=rig.data.collections.new('Secondary motion')
for name,*_ in specs:collection.assign(rig.data.bones[name])
navy=(colors[:,0]<125)&(colors[:,2]>colors[:,0]*.88)
teal=(colors[:,1]>colors[:,0]*1.08)&(colors[:,2]>colors[:,0]*1.08)
head_weights=np.array([next((g.weight for g in v.groups if body.vertex_groups[g.group].name=='Head'),0) for v in body.data.vertices])
arm_weights=np.array([sum(g.weight for g in v.groups if body.vertex_groups[g.group].name.startswith(('UpperArm.','Forearm.','Hand.'))) for v in body.data.vertices])
hair=(head_weights>.65)&(navy|teal)&(co[:,2]>1.43)
for name,*_ in specs:
    if name.startswith('Hair'):
        region=hair.copy()
        if name.endswith('Back'):region&=co[:,1]>.025
        elif name.endswith('.L'):region&=(co[:,0]>=0)&(co[:,1]<=.025)
        else:region&=(co[:,0]<0)&(co[:,1]<=.025)
        weight=(1-smooth(1.46,1.59,co[:,2]))*.75*head_weights
        group=body.vertex_groups.new(name=name);head=body.vertex_groups['Head']
        for i in np.flatnonzero(region&(weight>.01)):
            amount=float(weight[i]);group.add([int(i)],amount,'REPLACE');head.add([int(i)],float(head_weights[i]-amount),'REPLACE')
    else:
        side=1 if name.endswith('.L') else -1
        region=navy&(arm_weights<.05)&(co[:,0]*side>.14)&(co[:,2]>.99)&(co[:,2]<1.115)&((co[:,1]>.015)|(np.abs(co[:,0])>.23))
        weight=(1-smooth(1.015,1.11,co[:,2]))*.32
        group=body.vertex_groups.new(name=name)
        for i in np.flatnonzero(region&(weight>.01)):
            v=body.data.vertices[int(i)];amount=float(weight[i])
            for g in list(v.groups):
                n=body.vertex_groups[g.group].name
                if n in rig.data.bones:body.vertex_groups[g.group].add([int(i)],float(g.weight)*(1-amount),'REPLACE')
            group.add([int(i)],amount,'REPLACE')
log('Secondary skin weights added')
# Separate the small facial surface before simplifying the costume/hair mesh.
bpy.ops.object.select_all(action='DESELECT');body.select_set(True);bpy.context.view_layer.objects.active=body
bpy.context.tool_settings.mesh_select_mode=(False,False,True)
selection=np.array([p.material_index==1 for p in body.data.polygons],bool)
body.data.polygons.foreach_set('select',selection)
bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.separate(type='SELECTED');bpy.ops.object.mode_set(mode='OBJECT')
face=next(o for o in bpy.context.selected_objects if o.type=='MESH' and o!=body)
face.name='Rin_Face_v3';body.name='Rin_CostumeHair_v3'
# One UV stream per surface, rather than carrying the unused 2K face projection
# on every body vertex. Material references are adjusted before export.
for o,is_face in [(body,False),(face,True)]:
    active=o.data.uv_layers['FaceProjection'] if is_face else o.data.uv_layers[0]
    for layer in list(o.data.uv_layers):
        if layer!=active:o.data.uv_layers.remove(layer)
    active.name='UVMap';o.data.uv_layers.active=active;active.active_render=True
    o['rin_role']='face' if is_face else 'body'
face_mat=face.data.materials[1];face_mat.name='Rin_Face_Studio_v3'
for node in face_mat.node_tree.nodes:
    if node.type=='UVMAP':node.uv_map='UVMap'
p=next(n for n in face_mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
p.inputs['Emission Strength'].default_value=.56
multiply=next(n for n in face_mat.node_tree.nodes if n.type=='MIX_RGB' and n.blend_type=='MULTIPLY')
multiply.inputs[2].default_value=(.23,.23,.23,1)
material=body.data.materials[0];material.name='Rin_Costume_Studio8K_v3'
nodes=material.node_tree.nodes;links=material.node_tree.links
p=next(n for n in nodes if n.type=='BSDF_PRINCIPLED')
for input_name,operation,factor in [('Roughness','MAXIMUM',.64),('Metallic','MULTIPLY',.55)]:
    socket=p.inputs[input_name]
    if socket.links:
        old=socket.links[0].from_socket;links.remove(socket.links[0]);node=nodes.new('ShaderNodeMath');node.operation=operation;node.inputs[1].default_value=factor;links.new(old,node.inputs[0]);links.new(node.outputs[0],socket)
for n in nodes:
    if n.type=='NORMAL_MAP':n.inputs['Strength'].default_value=.30
# Portable geometry controls on the small face mesh, independently of the
# application's painted-eye shader. Jaw and cheek motion have actual depth.
fc=np.empty(len(face.data.vertices)*3,np.float32);face.data.vertices.foreach_get('co',fc);fc=fc.reshape(-1,3)
face.shape_key_add(name='Basis')
for name in ['JawOpen','Smile','Concern','BrowRaise','BlinkLeft','BlinkRight']:
    target=fc.copy();x,y,z=fc.T
    if name=='JawOpen':
        w=np.exp(-((x/.047)**4+((z-1.466)/.035)**4))*(1-smooth(1.489,1.507,z));target[:,2]-=.007*w;target[:,1]-=.0015*w
    elif name in {'Smile','Concern'}:
        w=np.exp(-(((np.abs(x)-.020)/.016)**2+((z-1.489)/.012)**2));target[:,2]+=(.0018 if name=='Smile' else -.0013)*w;target[:,1]-=.0006*w
    elif name=='BrowRaise':
        w=np.exp(-((x/.073)**4+((z-1.563)/.014)**2));target[:,2]+=.002*w
    else:
        cx=-.034 if name=='BlinkLeft' else .038
        w=np.exp(-(((x-cx)/.023)**4+((z-1.544)/.012)**4));target[:,2]-=.0015*w;target[:,1]+=.0007*w
    key=face.shape_key_add(name=name);key.data.foreach_set('co',target.ravel());key.value=0
for o in [body,face]:
    bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o
    bpy.ops.object.vertex_group_limit_total(group_select_mode='BONE_DEFORM',limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode='BONE_DEFORM',lock_active=False)
sys.path.insert(0,str(ROOT/'scripts'))
from rin_blender_controls import add_controls
add_controls(rig,face)
readme=bpy.data.texts.get('READ ME - Rin Body Rig') or bpy.data.texts.new('READ ME - Rin Body Rig')
readme.clear();readme.write('Rin v3 authoring master. Full original geometry is retained here.\nThe runtime .blend and .glb are separately simplified.\nFace has JawOpen, Smile, Concern, BrowRaise, BlinkLeft and BlinkRight geometry controls.\nArmature custom properties provide Face_ sliders and IK_Arm/Leg L/R switches.\nIK defaults to zero to preserve FK clips. Set a switch to 1, then pose the matching CTRL and POLE bones.\nPainted-eye closure/gaze and mouth interior are supplied by the application face shader.\nFive secondary bones add restrained hair and jacket movement.\nOriginal source and 8K color atlas are preserved. No individual-finger rig yet.\n')
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'rin-authoring-v3.blend'),compress=True)
log('Full-detail authoring master saved')
# Runtime images match the desktop's screen footprint. The packed authoring
# master above retains its 8K/4K originals. This is deterministic mip sizing,
# not repainting, generative reconstruction, or a replacement of the source.
runtime_images=[]
texture_dir=OUT/'textures';texture_dir.mkdir(exist_ok=True)
for image in list(bpy.data.images):
    if image.size[0]>=4096:
        original=list(image.size);target=4096 if image.size[0]>=8192 else 2048
        image.scale(target,target)
        # Exporters may reuse an old packed file even after image.scale().
        # Save to this output directory, reload, and pack the resized bytes.
        is_color=original[0]>=8192
        image.filepath_raw=str(texture_dir/(image.name+('.jpg' if is_color else '.png')));image.file_format='JPEG' if is_color else 'PNG';image.save(quality=95)
        resized=bpy.data.images.load(image.filepath_raw,check_existing=False);resized.colorspace_settings.name=image.colorspace_settings.name;resized.pack()
        for material in bpy.data.materials:
            if material.use_nodes:
                for node in material.node_tree.nodes:
                    if node.type=='TEX_IMAGE' and node.image==image:node.image=resized
        runtime_images.append({'name':image.name,'source':original,'runtime':[target,target]})
        if image.users==0:bpy.data.images.remove(image)
# The master remains untouched by this destructive application of its runtime
# simplification. Do not voxel-remesh, discard UVs or reduce the color atlas.
bpy.ops.object.select_all(action='DESELECT');body.select_set(True);bpy.context.view_layer.objects.active=body
before=len(body.data.polygons)
runtime_co=np.empty(len(body.data.vertices)*3,np.float32);body.data.vertices.foreach_get('co',runtime_co);runtime_co=runtime_co.reshape(-1,3)
loop_vertices=np.empty(len(body.data.loops),np.int32);body.data.loops.foreach_get('vertex_index',loop_vertices);triangles=loop_vertices.reshape(-1,3)
edge_pairs=np.concatenate((triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]]));edge_pairs.sort(axis=1)
keys=(edge_pairs[:,0].astype(np.uint64)<<32)|edge_pairs[:,1].astype(np.uint64)
unique,counts=np.unique(keys,return_counts=True);boundary=unique[counts==1]
protected=np.zeros(len(runtime_co),bool);protected[(boundary>>32).astype(int)]=True;protected[(boundary&np.uint64(0xffffffff)).astype(int)]=True
protected|=((runtime_co[:,2]>1.35)&(runtime_co[:,2]<1.485))|((np.abs(runtime_co[:,0])>.29)&(runtime_co[:,2]<1.03))
collapse=body.vertex_groups.new(name='RuntimeCollapse');collapse.add(np.flatnonzero(~protected).tolist(),1.0,'REPLACE')
# A soft retention zone protects the fitted top's folds from becoming broad
# UV fans while the legs, hidden surfaces and broad cloth areas simplify.
retain=(runtime_co[:,2]>1.02)&(runtime_co[:,2]<1.30)&(np.abs(runtime_co[:,0])<.20)&(runtime_co[:,1]<-.035)&(~protected)
collapse.add(np.flatnonzero(retain).tolist(),.02,'REPLACE')
hair_detail=(runtime_co[:,2]>=1.485)&(~protected)
collapse.add(np.flatnonzero(hair_detail).tolist(),.04,'REPLACE')
log(f'Preserving {int(protected.sum())} boundary, neckline and hand vertices')
dec=body.modifiers.new('Runtime surface optimization','DECIMATE');dec.ratio=.30;dec.use_collapse_triangulate=True
dec.vertex_group=collapse.name;dec.vertex_group_factor=1
bpy.ops.object.modifier_move_up(modifier=dec.name)
bpy.ops.object.modifier_apply(modifier=dec.name)
for p in body.data.polygons:p.use_smooth=True
normal_tree=KDTree(len(inputs['normal_points']))
for i,p in enumerate(inputs['normal_points']):normal_tree.insert(p,i)
normal_tree.balance()
normal_values=inputs['normal_values'];runtime_normals=[]
for vertex in body.data.vertices:
    neighbors=normal_tree.find_n(vertex.co,4);nearest=neighbors[0]
    if nearest[2]<1e-6:normal=normal_values[nearest[1]].copy()
    else:
        ids=np.array([n[1] for n in neighbors]);weights=1/np.maximum([n[2] for n in neighbors],1e-6)
        same=(normal_values[ids]@normal_values[nearest[1]])>.6
        normal=np.average(normal_values[ids[same]],axis=0,weights=weights[same])
    normal/=max(float(np.linalg.norm(normal)),1e-9);runtime_normals.append(normal.tolist())
body.data.normals_split_custom_set_from_vertices(runtime_normals)
log('Restored smooth normals from the full-detail source surface')
log(f'Runtime body: {before} -> {len(body.data.polygons)} triangles')
for o in [body,face]:
    bpy.ops.object.select_all(action='DESELECT');o.select_set(True);bpy.context.view_layer.objects.active=o
    bpy.ops.object.vertex_group_limit_total(group_select_mode='BONE_DEFORM',limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode='BONE_DEFORM',lock_active=False)
scene=bpy.context.scene;scene.frame_set(1)
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'rin-runtime-v3.blend'),compress=True)
for o in [body,face]:
    world=o.matrix_world.copy();o.parent=None;o.matrix_world=world;o.select_set(True)
glb=OUT/'rin-runtime-v3.glb'
bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',use_selection=True,export_animations=True,export_animation_mode='ACTIONS',export_skins=True,export_def_bones=True,export_influence_nb=4,export_all_influences=False,export_tangents=True,export_image_format='AUTO',export_image_quality=100,export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_cameras=False,export_lights=False,export_anim_slide_to_zero=True,export_yup=True,export_extras=True,export_force_sampling=True)
sys.path.insert(0,str(ROOT/'scripts'))
from repair_rin_tangents import repair_tangents
log(f'Repaired {repair_tangents(glb)} undefined UV tangents')
report={'source':'assets/rin/blender/face-v2/rin-face-v2.blend','runtime_asset':str(glb.relative_to(ROOT)).replace('\\','/'),'triangles_before':before+len(face.data.polygons),'triangles_after':len(body.data.polygons)+len(face.data.polygons),'face_triangles':len(face.data.polygons),'deform_bones':sum(b.use_deform for b in rig.data.bones),'morph_targets':[k.name for k in face.data.shape_keys.key_blocks][1:],'bytes':glb.stat().st_size,'sha256':hashlib.sha256(glb.read_bytes()).hexdigest(),'original_8k_color_retained_in_master':True,'runtime_images':runtime_images,'build_seconds':round(time.time()-start,2)}
(ROOT/'docs/rin-v3-build.json').write_text(json.dumps(report,indent=2)+'\n')
log(report)
