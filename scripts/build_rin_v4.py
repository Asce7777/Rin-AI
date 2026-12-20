"""Full-resolution Rin: preserve every source triangle and packed atlas.

Split existing surfaces without remeshing; add fitted finger chains. The fused
Meshy garment remains a skinned surface, not a newly retopologized cloth shell.
"""
from pathlib import Path
import hashlib,json,sys,time
import bpy,numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender/production-v4';OUT.mkdir(parents=True,exist_ok=True)
started=time.time()
def log(s):print('RIN_V4',round(time.time()-started,1),s,flush=True)
def smooth(a,b,v):
    u=np.clip((v-a)/(b-a),0,1);return u*u*(3-2*u)
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/rin/blender/face-v2/rin-face-v2.blend'))
source_obj=bpy.data.objects['Rin_FullResolution_Body'];source=np.empty(len(source_obj.data.vertices)*3,np.float32);source_obj.data.vertices.foreach_get('co',source);source=source.reshape(-1,3)
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/rin/blender/production-v3/rin-authoring-v3.blend'))
bpy.context.preferences.filepaths.save_version=0
rig=bpy.data.objects['Rin_BodyRig'];body=bpy.data.objects['Rin_CostumeHair_v3'];face=bpy.data.objects['Rin_Face_v3']
rig.animation_data.action=None
for pb in rig.pose.bones:pb.rotation_mode='QUATERNION';pb.rotation_quaternion=(1,0,0,0);pb.location=(0,0,0);pb.scale=(1,1,1)
for name in list(rig.keys()):
    if name.startswith(('IK_','Face_')):rig[name]=0.
bpy.context.scene.frame_set(1);bpy.context.view_layer.update()
co=np.empty(len(body.data.vertices)*3,np.float32);body.data.vertices.foreach_get('co',co);co=co.reshape(-1,3)
colors=np.load(ROOT/'assets/rin/blender/production-v3/build-inputs.npz')['colors']
# Exact position correspondence to the preserved v2 authoring surface.
tree=KDTree(len(source))
for i,p in enumerate(source):tree.insert(p,i)
tree.balance();matches=np.array([tree.find(p)[1] for p in co]);rgb=colors[matches]
log('Matched full-resolution source vertices')
before=sum(len(o.data.polygons) for o in [body,face])
assert before==1269332
# Anatomical landmarks fitted to front/side and cross-section inspections of
# the actual glove/finger surfaces; separate phalanges, including the thumb.
finger_specs=[]
roots=[(.351,-.051,.894),(.350,-.032,.892),(.345,-.012,.886),(.333,.006,.879)]
tips=[(.354,-.063,.813),(.347,-.036,.806),(.337,-.018,.811),(.322,.005,.828)]
names=['Index','Middle','Ring','Little']
for side,sign in [('L',1),('R',-1)]:
    for finger,start,tip in zip(names,roots,tips):
        a=np.array(start);b=np.array(tip)
        points=[a+(b-a)*t for t in [0,.46,.76,1]]
        for p in points:p[0]*=sign
        for j in range(3):finger_specs.append((f'{finger}{j+1}.{side}',points[j],points[j+1],f'Hand.{side}' if j==0 else f'{finger}{j}.{side}',finger,side,j))
    points=[np.array(p)*[sign,1,1] for p in [(.323,-.044,.921),(.312,-.058,.892),(.311,-.064,.871),(.313,-.065,.855)]]
    for j in range(3):finger_specs.append((f'Thumb{j+1}.{side}',points[j],points[j+1],f'Hand.{side}' if j==0 else f'Thumb{j}.{side}','Thumb',side,j))
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
bpy.ops.object.mode_set(mode='EDIT')
for name,a,b,parent,*_ in finger_specs:
    bone=rig.data.edit_bones.new(name);bone.head=a;bone.tail=b;bone.parent=rig.data.edit_bones[parent];bone.use_connect=False;bone.align_roll(Vector((0,-1,0)))
bpy.ops.object.mode_set(mode='OBJECT')
collection=rig.data.collections.new('Articulated fingers')
for name,*_ in finger_specs:collection.assign(rig.data.bones[name])
finger_counts={}
for side,sign in [('L',1),('R',-1)]:
    hand=body.vertex_groups[f'Hand.{side}'];hand_weights=np.array([next((g.weight for g in v.groups if g.group==hand.index),0) for v in body.data.vertices])
    ids=np.flatnonzero((hand_weights>.15)&(co[:,2]<.925)&(co[:,0]*sign>.285))
    p=co[ids];chains=[]
    for finger in names+['Thumb']:
        chain=[s for s in finger_specs if s[4]==finger and s[5]==side]
        a=np.array(chain[0][1]);b=np.array(chain[-1][2]);direction=b-a
        t=np.clip(((p-a)@direction)/(direction@direction),0,1)
        distance=np.linalg.norm(p-(a+t[:,None]*direction),axis=1)
        chains.append((chain,t,distance))
    nearest=np.argmin(np.array([x[2] for x in chains]),axis=0)
    for k,(chain,t,distance) in enumerate(chains):
        chosen=nearest==k;fade=smooth(0,.23,t)*(1-smooth(.017,.035,distance))
        amount=hand_weights[ids]*fade*chosen
        # Smoothly blend neighboring phalanges. Wrist/palm weights stay on Hand.
        centers=np.array([.18,.59,.88]);w=np.maximum(0,1-np.abs(t[:,None]-centers[None,:])/.40);w/=np.maximum(w.sum(1,keepdims=True),1e-9)
        for j,spec in enumerate(chain):
            group=body.vertex_groups.new(name=spec[0]);active=np.flatnonzero(amount*w[:,j]>1e-5)
            for n in active:group.add([int(ids[n])],float(amount[n]*w[n,j]),'REPLACE')
            finger_counts[spec[0]]=len(active)
        for n in np.flatnonzero(amount>0):hand.add([int(ids[n])],float(hand_weights[ids[n]]-amount[n]),'REPLACE')
log(f'Fitted 30 finger bones: {finger_counts}')
# Restore the v2 body material response as well as full-resolution imagery.
mat=body.data.materials[0];mat.name='Rin_Costume_Original8K_v4'
for node in list(mat.node_tree.nodes):
    if node.type=='MATH' and node.operation in {'MAXIMUM','MULTIPLY'}:
        if node.inputs[0].links:
            src=node.inputs[0].links[0].from_socket
            for link in list(node.outputs[0].links):mat.node_tree.links.new(src,link.to_socket)
        mat.node_tree.nodes.remove(node)
for n in mat.node_tree.nodes:
    if n.type=='NORMAL_MAP':n.inputs['Strength'].default_value=.45
face.name='Rin_Face_v4';body.name='Rin_Body_v4'
# Split by actual surface location, color and skin influence. Copying faces
# preserves UVs, custom normals and boundary weights exactly on both sides.
head=np.array([sum(g.weight for g in v.groups if body.vertex_groups[g.group].name.startswith(('Head','HairSway'))) for v in body.data.vertices])
arms=np.array([sum(g.weight for g in v.groups if body.vertex_groups[g.group].name.startswith(('UpperArm','Forearm'))) for v in body.data.vertices])
navy=(rgb[:,0]<135)&(rgb[:,2]>rgb[:,0]*.88)
teal=(rgb[:,1]>rgb[:,0]*1.08)&(rgb[:,2]>rgb[:,0]*1.08)
hair=(head>.50)&(co[:,2]>1.425)&((navy|teal)|(co[:,2]>1.615))
jacket=(~hair)&(co[:,2]>1.025)&(co[:,2]<1.45)&((arms>.18)|((navy|(co[:,1]>.018)|(np.abs(co[:,0])>.135))&(head<.35)))
# Skin below the rolled cuffs and the light front of the fitted shirt belong
# to the body, even where their original heat weights overlap the sleeve.
bare_arm=(arms>.15)&(co[:,2]<1.10)&(rgb[:,0]>235)&(rgb[:,1]<rgb[:,0]*.88)&(rgb[:,2]<rgb[:,0]*.84)
shirt_front=(np.abs(co[:,0])<.165)&(co[:,1]<-.045)&(co[:,2]>1.045)&(co[:,2]<1.30)&(rgb[:,0]>160)&(rgb[:,1]>145)&(rgb[:,2]>125)&((rgb[:,0].astype(float)-rgb[:,1])<30)
jacket&=~(bare_arm|shirt_front)
loops=np.empty(len(body.data.loops),np.int32);body.data.loops.foreach_get('vertex_index',loops);tri=loops.reshape(-1,3)
roles=np.zeros(len(tri),np.int8);roles[(jacket[tri].sum(1)>=2)]=1;roles[(hair[tri].sum(1)>=2)]=2
# Keep face selections indexed through a temporary face attribute as separation
# reindexes polygons after the first extraction.
attr=body.data.attributes.new('rin_surface_role','INT','FACE');attr.data.foreach_set('value',roles.astype(np.int32))
parts=[body,face]
for code,name,role in [(2,'Rin_Hair_v4','hair'),(1,'Rin_Jacket_v4','jacket')]:
    bpy.ops.object.select_all(action='DESELECT');body.select_set(True);bpy.context.view_layer.objects.active=body
    # Deselect vertices/edges too: selection mode state can otherwise include
    # stale edges from the previous extraction.
    bpy.context.tool_settings.mesh_select_mode=(False,False,True)
    values=np.empty(len(body.data.polygons),np.int32);body.data.attributes['rin_surface_role'].data.foreach_get('value',values)
    for v in body.data.vertices:v.select=False
    for e in body.data.edges:e.select=False
    body.data.polygons.foreach_set('select',values==code)
    bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.separate(type='SELECTED');bpy.ops.object.mode_set(mode='OBJECT')
    obj=next(o for o in bpy.context.selected_objects if o.type=='MESH' and o!=body);obj.name=name;obj['rin_role']=role;parts.append(obj)
body['rin_role']='body';face['rin_role']='face'
for obj in parts:
    obj.data.name=obj.name+'_FullSource'
    bpy.ops.object.select_all(action='DESELECT');obj.select_set(True);bpy.context.view_layer.objects.active=obj
    bpy.ops.object.vertex_group_limit_total(group_select_mode='BONE_DEFORM',limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode='BONE_DEFORM',lock_active=False)
    if 'rin_surface_role' in obj.data.attributes:obj.data.attributes.remove(obj.data.attributes['rin_surface_role'])
assert sum(len(o.data.polygons) for o in parts)==before
log({o.name:len(o.data.polygons) for o in parts})
rig['hand_controls']='30 fitted phalanx/metacarpal deform joints; all ten fingers articulated.'
rig['facial_controls']='Six face geometry shapes plus Blender Face_ controls. Painted eye/gaze and mouth interior are live app materials.'
rig['rig_version']='Rin full-quality v4'
rig['Runtime_notes']='Full original 8K atlas and source triangles. FK defaults; IK_ controls enable Blender IK. Separate body, face, hair and jacket surfaces.'
sys.path.insert(0,str(ROOT/'scripts'))
from rin_baked_actions import add_baked_actions
baked=add_baked_actions(rig,ROOT);log({'baked_actions':baked})
text=bpy.data.texts.new('READ ME - Rin Full Quality v4')
text.write('Full 8K runtime, all 1,269,332 original triangles retained. No decimation or image resizing.\nBody, face, jacket and hair are separate skinned objects sharing the original atlas.\nThirty fitted finger bones plus hair/hem secondary bones. This is surface separation, not new garment retopology or cloth simulation.\nRin_Idle, Rin_Walk, Rin_Run and Rin_Wave are baked full-body actions including fingers and secondary motion. Press Play to preview Rin_Idle; use the Action Editor to choose another action.\nThe app also supplies interactive contact IK, live facial materials and responsive secondary motion.\nOriginal v2 and Meshy source assets remain unchanged.\n')
bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
if baked:
    rig.animation_data.action=bpy.data.actions['Rin_Idle'];bpy.context.scene.frame_start=1;bpy.context.scene.frame_end=157;bpy.context.scene.frame_set(1)
blend=OUT/'rin-full-quality-v4.blend';bpy.ops.wm.save_as_mainfile(filepath=str(blend),compress=True)
rig.animation_data.action=None
for pb in rig.pose.bones:pb.location=(0,0,0);pb.rotation_quaternion=(1,0,0,0);pb.scale=(1,1,1)
bpy.context.view_layer.update()
for o in parts:
    world=o.matrix_world.copy();o.parent=None;o.matrix_world=world;o.select_set(True)
glb=OUT/'rin-full-quality-v4.glb'
bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',use_selection=True,export_animations=True,export_animation_mode='ACTIONS',export_skins=True,export_def_bones=True,export_influence_nb=4,export_all_influences=False,export_tangents=True,export_image_format='AUTO',export_image_quality=100,export_morph=True,export_morph_normal=True,export_morph_tangent=False,export_cameras=False,export_lights=False,export_anim_slide_to_zero=True,export_yup=True,export_extras=True,export_force_sampling=True)
sys.path.insert(0,str(ROOT/'scripts'))
from repair_rin_tangents import repair_tangents
log(f'Repaired undefined UV tangents: {repair_tangents(glb)}')
report={'source':'assets/rin/blender/production-v3/rin-authoring-v3.blend','runtime_asset':str(glb.relative_to(ROOT)).replace('\\','/'),'authoring_master':str(blend.relative_to(ROOT)).replace('\\','/'),'triangles_before':before,'triangles_after':sum(len(o.data.polygons) for o in parts),'parts':{o.name:len(o.data.polygons) for o in parts},'deform_bones':sum(b.use_deform for b in rig.data.bones),'finger_weights':finger_counts,'baked_actions':baked,'morph_targets':[k.name for k in face.data.shape_keys.key_blocks][1:],'images':{i.name:list(i.size) for i in bpy.data.images if i.size[0]>0},'bytes':glb.stat().st_size,'sha256':hashlib.sha256(glb.read_bytes()).hexdigest(),'build_seconds':round(time.time()-started,2)}
(ROOT/'docs/rin-v4-build.json').write_text(json.dumps(report,indent=2)+'\n');log(report)
