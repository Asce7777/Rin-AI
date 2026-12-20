"""Build Rin's full-resolution, non-destructive body rig with Blender 5.2.

Usage: blender --background --factory-startup --python scripts/rig_rin_blender.py
Original triangles, UVs and embedded texture images are retained. This is a body
rig, not an eye/mouth or individual-finger rig. Units are metres, +Z up, -Y front.
"""
from pathlib import Path
from math import sin, cos, pi
import hashlib
import json
import time
import bpy
import numpy as np
from mathutils import Vector, Quaternion

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'assets/rin/imports/Meshy_AI_Rin_Anime_FrontView_1018220220_image-to-3d-texture.glb'
OUT = ROOT / 'assets/rin/blender'
REVIEW = OUT / 'review'
OUT.mkdir(parents=True, exist_ok=True)
REVIEW.mkdir(parents=True, exist_ok=True)
START = time.time()

def log(message):
    print(f'RIN [{time.time()-START:.1f}s] {message}', flush=True)

def smooth(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)

bpy.ops.wm.read_factory_settings(use_empty=True)
source_digest=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
bpy.context.preferences.filepaths.save_version=0
bpy.ops.import_scene.gltf(filepath=str(SOURCE))
mesh = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
mesh.name = 'Rin_FullResolution_Body'
mesh.data.name = 'Rin_OriginalTopology'
bpy.context.view_layer.objects.active = mesh
mesh.select_set(True)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
co = np.empty(len(mesh.data.vertices)*3, np.float32)
mesh.data.vertices.foreach_get('co', co)
co = co.reshape(-1, 3)
lo, hi = co.min(0), co.max(0)
scale = 1.7 / float(hi[2]-lo[2])
offset = np.array([(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]])
co = ((co-offset)*scale).astype(np.float32)
mesh.data.vertices.foreach_set('co', co.ravel())
mesh.data.update()
rest_co = co.copy()
source_normals = next(n for n in mesh.data.materials[0].node_tree.nodes if n.type == 'NORMAL_MAP')
source_normals.inputs['Strength'].default_value = 0.45
mesh.data.materials[0].name = 'Rin_Original8K_SoftNormals'
log('Imported original mesh; original topology/UVs/images retained')

# The hierarchy follows the source A-pose. No head straightening or remeshing.
bones = {}
def bone(name, head, tail, parent=None, deform=True):
    bones[name] = dict(head=head, tail=tail, parent=parent, deform=deform)

bone('Root', (0,0,0), (0,0,.15), deform=False)
bone('Hips', (0,.008,.985), (0,.005,1.075), 'Root')
bone('Spine', (0,.005,1.075), (0,.008,1.18), 'Hips')
bone('Chest', (0,.008,1.18), (0,.008,1.335), 'Spine')
bone('Neck', (0,.008,1.335), (0,-.005,1.435), 'Chest')
bone('Head', (0,-.005,1.435), (0,-.005,1.635), 'Neck')
for side, sign in [('L',1),('R',-1)]:
    def pt(x,y,z): return (sign*x,y,z)
    bone('Shoulder.'+side,pt(.025,.008,1.315),pt(.134,.008,1.305),'Chest')
    bone('UpperArm.'+side,pt(.134,.008,1.305),pt(.226,.006,1.135),'Shoulder.'+side)
    bone('Forearm.'+side,pt(.226,.006,1.135),pt(.307,-.018,.975),'UpperArm.'+side)
    bone('Hand.'+side,pt(.307,-.018,.975),pt(.340,-.021,.89),'Forearm.'+side)
    bone('Thigh.'+side,pt(.079,.009,.985),pt(.098,-.023,.585),'Hips')
    bone('Shin.'+side,pt(.098,-.023,.585),pt(.125,.020,.175),'Thigh.'+side)
    bone('Foot.'+side,pt(.125,.020,.175),pt(.125,-.094,.063),'Shin.'+side)
    bone('Toes.'+side,pt(.125,-.094,.063),pt(.125,-.143,.055),'Foot.'+side)

data = bpy.data.armatures.new('Rin_BodySkeleton')
rig = bpy.data.objects.new('Rin_BodyRig',data)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
mesh.select_set(False);rig.select_set(True)
bpy.ops.object.mode_set(mode='EDIT')
for name, spec in bones.items():
    b=data.edit_bones.new(name);b.head=spec['head'];b.tail=spec['tail'];b.use_deform=spec['deform']
    if spec['parent']: b.parent=data.edit_bones[spec['parent']]
    # Keep local X close to world X for intuitive knee/elbow pose inspection.
    b.align_roll(Vector((0,1,0)))
bpy.ops.object.mode_set(mode='OBJECT')
rig.show_in_front=False
data.display_type='OCTAHEDRAL'
for collection_name, names in [('Torso',['Root','Hips','Spine','Chest','Neck','Head']),
                               ('Arms',[n for n in bones if any(n.startswith(p) for p in ('Shoulder.','UpperArm.','Forearm.','Hand.'))]),
                               ('Legs',[n for n in bones if any(n.startswith(p) for p in ('Thigh.','Shin.','Foot.','Toes.'))])]:
    collection=data.collections.new(collection_name)
    for name in names: collection.assign(data.bones[name])
for b in data.bones:
    b.color.palette='THEME04' if b.name.endswith('.L') else 'THEME03' if b.name.endswith('.R') else 'THEME09'

# Spatially constrained skinning: sleeves cannot inherit hip/head weights.
# Coordinates identical across UV seams receive identical weights.
names=[n for n,s in bones.items() if s['deform']]
weights=np.zeros((len(co),len(names)),np.float32)
index={n:i for i,n in enumerate(names)}
def put(name, value): weights[:,index[name]] += value
x,y,z=co.T
ax=np.abs(x)
hips=1-smooth(1.025,1.135,z)
chest=smooth(1.13,1.245,z)
put('Hips',hips)
put('Chest',chest)
put('Spine',np.maximum(0,1-hips-chest))
# Restrict head influence around the neck. Outer collar tips stay with chest.
head_boundary=1.435 + .045*smooth(.055,.13,ax)
head=smooth(head_boundary-.012,head_boundary+.018,z)
neck=smooth(1.345,1.415,z)*(1-head)
# The collar is wider than the neck; keep its lower part rigid with the jacket.
neck*=1-smooth(.058,.10,ax)
upper=head+neck
weights*= (1-upper)[:,None]
put('Neck',neck);put('Head',head)

boundary=np.interp(z,[.78,1.0,1.04,1.13,1.25,1.35],[.25,.225,.18,.125,.125,.105])
arm=smooth(boundary-.008,boundary+.016,ax)*(1-smooth(1.325,1.365,z))*smooth(.73,.78,z)
weights*=(1-arm)[:,None]
for side,sign in [('L',1),('R',-1)]:
    mask=arm*(x*sign>0)
    start=np.array(bones['UpperArm.'+side]['head'])
    elbow=np.array(bones['Forearm.'+side]['head'])
    wrist=np.array(bones['Hand.'+side]['head'])
    direction=(wrist-start);direction/=np.linalg.norm(direction)
    s=(co-start)@direction
    elbow_s=(elbow-start)@direction
    wrist_s=(wrist-start)@direction
    fore=smooth(elbow_s-.043,elbow_s+.043,s)
    hand=smooth(wrist_s-.024,wrist_s+.024,s)
    shoulder=(1-smooth(-.015,.060,s))*(1-fore)
    put('Shoulder.'+side,mask*shoulder)
    put('UpperArm.'+side,mask*np.maximum(0,1-fore-shoulder))
    put('Forearm.'+side,mask*(fore-hand))
    put('Hand.'+side,mask*hand)

# The hands overlap the thighs in height. Never classify them as legs.
legs=(1-smooth(.895,.985,z))*(1-arm)
weights*=(1-legs)[:,None]
for side,sign in [('L',1),('R',-1)]:
    lateral=smooth(-.027,.027,sign*x)
    mask=legs*lateral
    shin=1-smooth(.54,.635,z)
    foot=1-smooth(.145,.23,z)
    toes=(1-smooth(-.125,-.085,y))*(1-smooth(.075,.11,z))
    put('Thigh.'+side,mask*(1-shin))
    put('Shin.'+side,mask*(shin-foot))
    put('Foot.'+side,mask*(foot-toes))
    put('Toes.'+side,mask*toes)

# Calculate heat weights on a temporary welded proxy, then interpolate them
# onto the untouched source surface. This follows the sleeve's connectivity
# instead of cutting through a rolled cuff with a coordinate threshold.
proxy=mesh.copy();proxy.data=mesh.data.copy();proxy.name='Temporary_WeightProxy'
scene=bpy.context.scene;scene.collection.objects.link(proxy)
proxy.parent=None;proxy.modifiers.clear();proxy.vertex_groups.clear();proxy.data.materials.clear()
bpy.ops.object.select_all(action='DESELECT');proxy.select_set(True)
bpy.context.view_layer.objects.active=proxy
bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles(threshold=.000003);bpy.ops.object.mode_set(mode='OBJECT')
decimate=proxy.modifiers.new('Weight calculation proxy only','DECIMATE');decimate.ratio=.035
bpy.ops.object.modifier_apply(modifier=decimate.name)
proxy_vertex_count=len(proxy.data.vertices)
rig.select_set(True);bpy.context.view_layer.objects.active=rig
bpy.ops.object.parent_set(type='ARMATURE_AUTO')
if any(not v.groups for v in proxy.data.vertices):
    raise RuntimeError('Heat weight calculation left unweighted proxy vertices')
for group in proxy.vertex_groups: mesh.vertex_groups.new(name=group.name)
bpy.ops.object.select_all(action='DESELECT');mesh.select_set(True)
bpy.context.view_layer.objects.active=mesh
transfer=mesh.modifiers.new('Transfer proxy weights','DATA_TRANSFER')
transfer.object=proxy;transfer.use_vert_data=True;transfer.data_types_verts={'VGROUP_WEIGHTS'}
transfer.vert_mapping='POLYINTERP_NEAREST'
transfer.layers_vgroup_select_src='ALL';transfer.layers_vgroup_select_dst='NAME'
bpy.ops.object.modifier_apply(modifier=transfer.name)
heat=np.zeros_like(weights)
group_names={g.index:g.name for g in mesh.vertex_groups}
for vertex in mesh.data.vertices:
    for group in vertex.groups:
        name=group_names[group.group]
        if name in index: heat[vertex.index,index[name]]=group.weight
if np.any(heat.sum(1)<1e-5):raise RuntimeError('Weight transfer left unweighted source vertices')
heat/=heat.sum(1,keepdims=True)
# Jacket panels above the belt must not inherit leg or distant-head motion.
for name in names:
    if name.startswith(('Thigh.','Shin.','Foot.','Toes.')):
        heat[z>1.015,index[name]]=0
    if name in ('Head','Neck'):
        heat[z<1.32,index[name]]=0
heat/=np.maximum(heat.sum(1,keepdims=True),1e-12)
blend=np.maximum(arm,smooth(1.0,1.08,z))*(1-smooth(1.34,1.41,z))
weights=weights*(1-blend[:,None])+heat*blend[:,None]
# Keep each sleeve attached to its own arm chain. Diffusion on the fused jacket
# can leak a small influence from the opposite arm across the back panel.
# Fold those influences into the chest before reducing to four influences;
# dropping competing distant bones by rank would create visible creases.
allowed=smooth(boundary-.045,boundary+.025,ax)
for side,sign in [('L',1),('R',-1)]:
    gate=allowed*smooth(0,.06,sign*x)
    for part in ('UpperArm.','Forearm.','Hand.'):
        j=index[part+side];removed=weights[:,j]*(1-gate)
        weights[:,j]-=removed;weights[:,index['Chest']]+=removed
    j=index['Shoulder.'+side]
    weights[:,index['Chest']]+=weights[:,j];weights[:,j]=0
# Free forearms use one proximal torso anchor, rather than tiny influences
# from multiple spine bones competing with hand/elbow weights.
proximal=smooth(.19,.24,ax)*smooth(.78,.86,z)*(1-smooth(1.31,1.37,z))
for name in ('Hips','Spine','Neck','Head'):
    j=index[name];removed=weights[:,j]*proximal
    weights[:,j]-=removed;weights[:,index['Chest']]+=removed
mesh.vertex_groups.clear()
proxy_data=proxy.data
bpy.data.objects.remove(proxy,do_unlink=True)
bpy.data.meshes.remove(proxy_data)
log(f'Transferred heat weights from {proxy_vertex_count}-vertex proxy; source mesh unchanged')

weights=np.maximum(weights,0)
# Average coincident UV-seam vertices, then smooth the weight field on the
# welded surface graph. Geometry and UVs themselves remain untouched.
welded,inverse=np.unique(np.round(co,6),axis=0,return_inverse=True)
counts=np.bincount(inverse)
field=np.column_stack([np.bincount(inverse,weights=weights[:,i],minlength=len(welded))/counts for i in range(len(names))]).astype(np.float32)
edge_ids=np.empty(len(mesh.data.edges)*2,np.int32);mesh.data.edges.foreach_get('vertices',edge_ids)
edge_ids=inverse[edge_ids.reshape(-1,2)]
edge_ids=np.unique(np.sort(edge_ids,axis=1),axis=0)
src=np.concatenate((edge_ids[:,0],edge_ids[:,1]));dst=np.concatenate((edge_ids[:,1],edge_ids[:,0]))
degree=np.maximum(np.bincount(dst,minlength=len(welded)),1)
for iteration in range(10):
    for i in range(len(names)):
        average=np.bincount(dst,weights=field[src,i],minlength=len(welded))/degree
        field[:,i]=.4*field[:,i]+.6*average
weights=field[inverse]
log('Smoothed weights over the welded surface; UV seams share identical weights')
# Restrict to four influences for portable real-time skinning.
top=np.argpartition(weights,-4,axis=1)[:,-4:]
limited=np.zeros_like(weights)
np.put_along_axis(limited,top,np.take_along_axis(weights,top,axis=1),axis=1)
discarded=float((weights.sum(1)-limited.sum(1)).max())
log(f'Maximum discarded influence during four-weight reduction: {discarded:.6f}')
weights=limited/np.maximum(limited.sum(1,keepdims=True),1e-12)
quant=np.round(weights*16384).astype(np.int16)
weights=quant.astype(np.float32)/np.maximum(quant.sum(1,keepdims=True),1)
for name in names:
    group=mesh.vertex_groups.new(name=name)
    q=quant[:,index[name]]
    ids=np.flatnonzero(q>0)
    ordered=ids[np.argsort(q[ids],kind='stable')]
    cuts=np.flatnonzero(np.diff(q[ordered]))+1
    for chunk in np.split(ordered,cuts):
        if len(chunk):group.add(chunk.tolist(),float(q[chunk[0]]/16384),'REPLACE')
mesh.parent=rig
modifier=mesh.modifiers.new('Rin Body Deformation','ARMATURE');modifier.object=rig
# Standard linear skinning matches GLB playback; no Blender-only volume mode.
modifier.use_deform_preserve_volume=False
mesh['source_file']=str(SOURCE.relative_to(ROOT))
mesh['original_triangles']=len(mesh.data.polygons)
mesh['preparation']='Uniform scale/translation only; no remesh/decimation; source UVs and maps retained.'
rig['facial_controls']='Not present. Facial topology and eye/mouth controls are a separate art pass.'
rig['hand_controls']='Rigid hands; individual finger articulation not included.'
rig['rig_version']='Rin body rig 1'
log('Fitted 21 deform bones and assigned seam-consistent weights')

scene=bpy.context.scene
scene.render.fps=30
scene.unit_settings.system='METRIC'
scene.unit_settings.scale_length=1
axes=[Vector((1,0,0)),Vector((0,1,0)),Vector((0,0,1))]
def reset():
    for p in rig.pose.bones:
        p.rotation_mode='QUATERNION';p.rotation_quaternion=(1,0,0,0);p.location=(0,0,0);p.scale=(1,1,1)

def rotate(name,rx=0,ry=0,rz=0):
    p=rig.pose.bones[name]
    q=Quaternion((1,0,0,0))
    for axis,angle in zip(axes,[rx,ry,rz]):
        if angle: q=Quaternion(axis,angle)@q
    rest=p.bone.matrix_local.to_quaternion()
    p.rotation_quaternion=rest.inverted()@q@rest

sole=np.flatnonzero(co[:,2]<.008)[::6]
def skin_subset(ids):
    bpy.context.view_layer.update()
    result=np.zeros((len(ids),3),np.float32)
    positions=co[ids]
    for name in names:
        m=rig.pose.bones[name].matrix @ rig.data.bones[name].matrix_local.inverted()
        a=np.array(m,dtype=np.float32)
        result+=(positions@a[:3,:3].T+a[:3,3])*weights[ids,index[name],None]
    return result

def pose(kind,t):
    reset()
    if kind=='Idle':
        b=sin(2*pi*t/6)
        rotate('Chest',rx=.008*b,rz=.009*sin(2*pi*t/8))
        rotate('Head',rx=.010*b,rz=.025*sin(2*pi*t/8))
        for side,s in [('L',1),('R',-1)]: rotate('Forearm.'+side,rx=-.025*b,ry=s*.018*b)
    elif kind=='Wave':
        envelope=sin(pi*min(t/0.75,1)/2) if t<.75 else sin(pi*min((3-t)/.75,1)/2) if t>2.25 else 1
        rotate('UpperArm.L',ry=-.80*envelope)
        rotate('Forearm.L',ry=-1.25*envelope)
        rotate('Hand.L',ry=.18*sin(t*2*pi*2.2)*envelope,rz=.10*envelope)
        rotate('Head',rz=.08*envelope,ry=-.025*envelope)
        rotate('Chest',rz=.025*envelope)
    elif kind=='LookAround':
        a=sin(2*pi*t/6)
        rotate('Head',rz=.25*a,rx=.045*sin(2*pi*t/3))
        rotate('Neck',rz=.05*a)
        rotate('Chest',rz=.025*a)
    elif kind=='WalkInPlace':
        a=2*pi*t
        for side,s in [('L',1),('R',-1)]:
            phase=a+(pi if s<0 else 0)
            rotate('Thigh.'+side,rx=.26*cos(phase))
            rotate('Shin.'+side,rx=.43*max(0,-sin(phase)))
            rotate('Foot.'+side,rx=-.12*cos(phase)-.12*max(0,-sin(phase)))
            rotate('UpperArm.'+side,rx=-.16*cos(phase))
            rotate('Forearm.'+side,rx=-.05-.04*cos(phase))
        rotate('Chest',rz=.035*sin(a))
        rotate('Hips',rz=-.022*sin(a))
        feet=skin_subset(sole)
        rig.pose.bones['Root'].location.z=-float(feet[:,2].min())
    elif kind=='ElbowTest':
        rotate('UpperArm.L',ry=-.30)
        rotate('Forearm.L',ry=-1.55)
        rotate('UpperArm.R',rx=-.25)
        rotate('Forearm.R',rx=-1.25)
    elif kind=='KneeTest':
        rotate('Thigh.L',rx=-.55)
        rotate('Shin.L',rx=1.15)
        rotate('Foot.L',rx=-.4)
    bpy.context.view_layer.update()

rig.animation_data_create()
durations={'Idle':8,'Wave':3,'LookAround':6,'WalkInPlace':1}
actions={}
for name,duration in durations.items():
    action=bpy.data.actions.new(name)
    action.use_fake_user=True
    rig.animation_data.action=action
    for frame in range(1,duration*30+2):
        scene.frame_set(frame)
        pose(name,(frame-1)/30)
        for p in rig.pose.bones:
            p.keyframe_insert(data_path='rotation_quaternion',frame=frame,group=p.name)
        rig.pose.bones['Root'].keyframe_insert(data_path='location',frame=frame,group='Root')
    actions[name]=action
    log(f'Authored {name}: {duration}s')
rig.animation_data.action=None
reset();bpy.context.view_layer.update()

# Quantitative pose diagnostics, including UV-seam continuity and rest fidelity.
edges=np.empty(len(mesh.data.edges)*2,np.int32);mesh.data.edges.foreach_get('vertices',edges)
edges=edges.reshape(-1,2)
rest_length=np.linalg.norm(co[edges[:,0]]-co[edges[:,1]],axis=1)
valid=rest_length>.0001
checks={}
for kind,t in [('Rest',0),('Wave',1.5),('LookAround',1.5),('ElbowTest',0),('KneeTest',0),('WalkInPlace',.25)]:
    pose(kind,t)
    deps=bpy.context.evaluated_depsgraph_get()
    evaluated=mesh.evaluated_get(deps)
    v=np.empty(len(co)*3,np.float32);evaluated.data.vertices.foreach_get('co',v);v=v.reshape(-1,3)
    length=np.linalg.norm(v[edges[:,0]]-v[edges[:,1]],axis=1)
    stretch=length[valid]/rest_length[valid]
    checks[kind]=dict(edge_ratio_percentiles=dict(zip(['p1','p50','p95','p99','max'],[float(a) for a in np.percentile(stretch,[1,50,95,99,100])])),
                      edges_over_2x=int((stretch>2).sum()),edges_over_4x=int((stretch>4).sum()),
                      min_height_m=float(v[:,2].min()),bounds=[v.min(0).tolist(),v.max(0).tolist()])
    if kind=='Rest': checks[kind]['max_vertex_displacement_m']=float(np.linalg.norm(v-co,axis=1).max())
log('Measured rest fidelity and deformation in six poses')
reset();bpy.context.view_layer.update()

# Studio and editable working file. Lights/camera are excluded from GLB export.
studio=bpy.data.collections.new('Review Studio');scene.collection.children.link(studio)
scene.render.engine='BLENDER_EEVEE'
scene.render.resolution_x=900;scene.render.resolution_y=1100;scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.world=bpy.data.worlds.new('Rin Studio World');scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs['Color'].default_value=(.14,.16,.20,1)
scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=.7
scene.view_settings.view_transform='Standard'
for name,loc,power,size in [('Key',(-3,-4,5),450,4),('Fill',(3,-2,3),220,3),('Rim',(1,3,4),500,3)]:
    ld=bpy.data.lights.new(name,'AREA');ld.energy=power;ld.shape='DISK';ld.size=size
    light=bpy.data.objects.new(name,ld);studio.objects.link(light);light.location=loc
    light.rotation_euler=(Vector((0,0,1))-light.location).to_track_quat('-Z','Y').to_euler()
cd=bpy.data.cameras.new('Rin Review Camera');camera=bpy.data.objects.new('Rin Review Camera',cd);studio.objects.link(camera)
scene.camera=camera;cd.type='ORTHO'
views=[('neutral-front','Rest',0,0,False),('wave-front','Wave',1.5,0,False),
       ('elbow-three-quarter','ElbowTest',0,35,False),('knee-side','KneeTest',0,90,False),
       ('face-neutral','Rest',0,0,True),('face-turn','LookAround',1.5,0,True)]
for filename,kind,t,angle,face in views:
    pose(kind,t)
    radians=angle*pi/180
    target=Vector((0,0,1.48 if face else .85))
    camera.location=(4*sin(radians),-4*cos(radians),target.z)
    camera.rotation_euler=(target-camera.location).to_track_quat('-Z','Y').to_euler()
    cd.ortho_scale=.49 if face else 1.88
    scene.render.resolution_x=900;scene.render.resolution_y=900 if face else 1100
    scene.render.filepath=str(REVIEW/f'{filename}.png')
    bpy.ops.render.render(write_still=True)
    log(f'Rendered {filename}')
reset();bpy.context.view_layer.update()
rig.animation_data.action=actions['Idle']
scene.frame_start=1;scene.frame_end=241;scene.frame_set(1)
camera.location=(0,-4,.85);camera.rotation_euler=(Vector((0,0,.85))-camera.location).to_track_quat('-Z','Y').to_euler();cd.ortho_scale=1.88
scene.render.resolution_y=1100
for area in [area for screen in bpy.data.screens for area in screen.areas]:
    if area.type=='VIEW_3D':
        space=area.spaces.active
        space.region_3d.view_distance=2.6
        space.region_3d.view_location=(0,0,.85)
        space.region_3d.view_rotation=Quaternion((1,0,0),pi/2)
        space.region_3d.view_perspective='ORTHO'
        space.shading.type='MATERIAL'
        space.overlay.show_floor=False
        space.overlay.show_extras=False
readme=bpy.data.texts.new('READ ME - Rin Body Rig')
readme.write('Rin full-resolution body rig\n\nOriginal GLB is untouched. 1.27M source triangles; 8K color / 4K normal / 4K ORM maps.\n'
             'Select Rin_BodyRig and enter Pose Mode to edit bones. Actions: Idle, Wave, LookAround, WalkInPlace.\n'
             'Hands are rigid. Eyes and mouth remain source geometry and texture; no blinking/lip-sync yet.\n'
             'WalkInPlace is a preview cycle, not foot-locked production locomotion.\n'
             'The jacket/body remain one mesh; region-constrained weights keep sleeves from following the hips.\n'
             'No decimation or remeshing was performed. Normal-map strength is 0.45 (source 1.0).\n')
blend=OUT/'rin-body-rig-v1.blend'
bpy.ops.object.select_all(action='DESELECT')
rig.select_set(True);bpy.context.view_layer.objects.active=rig
bpy.ops.wm.save_as_mainfile(filepath=str(blend),compress=True)
log('Saved editable full-resolution Blender project')
bpy.ops.object.select_all(action='DESELECT')
mesh.select_set(True);rig.select_set(True);bpy.context.view_layer.objects.active=rig
glb=OUT/'rin-body-rig-v1.glb'
# A skinned mesh's parent transform is ignored by glTF. Keep the exported mesh
# at scene root while the saved Blender project retains friendly parenting.
world=mesh.matrix_world.copy();mesh.parent=None;mesh.matrix_world=world
bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',use_selection=True,
    export_animations=True,export_animation_mode='ACTIONS',export_skins=True,
    export_def_bones=True,export_influence_nb=4,export_all_influences=False,
    export_tangents=True,export_image_format='AUTO',export_image_quality=100,
    export_morph=False,export_cameras=False,export_lights=False,export_anim_slide_to_zero=True,
    export_yup=True,export_extras=True,export_force_sampling=True)
log('Exported skinned GLB with four actions')
report=dict(blender=bpy.app.version_string,source=str(SOURCE.relative_to(ROOT)),
            source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            source_unchanged=hashlib.sha256(SOURCE.read_bytes()).hexdigest()==source_digest,vertices=len(co),triangles=len(mesh.data.polygons),
            coordinate_system='Blender: +Z up, -Y front. GLB: +Y up, +Z front.',
            normalization=dict(height_m=1.7,scale=scale,offset=offset.tolist()),
            bones=bones,weights=dict(unweighted_vertices=int((weights.sum(1)==0).sum()),
            max_influences=int((quant>0).sum(1).max()),max_discarded_influence=discarded,weight_sum_min=float(weights.sum(1).min()),
            weight_sum_max=float(weights.sum(1).max())),
            weight_proxy_vertices=proxy_vertex_count,normal_map_strength=.45,actions=durations,pose_checks=checks,
            outputs=[str(blend.relative_to(ROOT)),str(glb.relative_to(ROOT))],
            limitations=['Body FK rig; rigid hands, no individual finger animation.',
                          'Large arm/knee poses can still distort small jacket/accessory regions.',
                          'No independent eyeballs, blink shapes, mouth interior or lip-sync shapes.',
                          'WalkInPlace is a preview cycle and needs foot-plant refinement for locomotion.',
                          'Full-resolution asset requires separate runtime profiling/optimization.',
                          'Source texture projection artifacts on hair and face remain.'])
(ROOT/'docs/rin-blender-rig-review.json').write_text(json.dumps(report,indent=2)+'\n')
log('DONE')
