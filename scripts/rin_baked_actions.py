"""Convert sampled glTF local transforms to Blender pose-bone basis keys."""
from pathlib import Path
import json,struct
import bpy
from mathutils import Matrix,Quaternion,Vector
def matrix(p,q,s):return Matrix.LocRotScale(Vector(p),Quaternion((q[3],q[0],q[1],q[2])),Vector(s))
def add_baked_actions(rig,root):
    folder=root/'assets/rin/blender/production-v4';samples=folder/'runtime-motion.json'
    if not samples.exists():return []
    raw=(folder/'rin-full-quality-v4.glb').read_bytes();n=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+n])
    bases={node['name'].replace('.',''):matrix(node.get('translation',[0,0,0]),node.get('rotation',[0,0,0,1]),node.get('scale',[1,1,1])).inverted() for node in doc['nodes'] if 'name' in node}
    aliases={b.name.replace('.',''):b for b in rig.pose.bones if b.bone.use_deform};checks=[]
    for clip in json.loads(samples.read_text()):
        previous=bpy.data.actions.get(clip['name'])
        if previous:bpy.data.actions.remove(previous)
        action=bpy.data.actions.new(clip['name']);action.use_fake_user=True;rig.animation_data.action=action
        first={};prior={}
        for i,frame in enumerate(clip['frames']):
            for alias,values in frame['bones'].items():
                pb=aliases.get(alias)
                if not pb:continue
                delta=bases[alias]@matrix(values['p'],values['q'],values['s']);p,q,s=delta.decompose()
                if i==0:first[alias]=(p.copy(),q.copy(),s.copy())
                # Close the very small breathing/finger drift at loop seams;
                # retain the foot cycle's existing phase and trajectory.
                if clip['loop']:
                    u=max(0.,min(1.,(frame['t']-(clip['duration']-.18))/.18));u=u*u*u*(u*(u*6-15)+10)
                    a,b,c=first[alias];p=p.lerp(a,u);q=q.slerp(b,u);s=s.lerp(c,u)
                if alias in prior and prior[alias].dot(q)<0:q.negate()
                prior[alias]=q.copy();pb.location=p;pb.rotation_quaternion=q;pb.scale=s
                # Samples must land on exact Blender frames. A fractional last
                # frame (e.g. 0.68s * 30) is truncated by forced glTF sampling.
                for field in ['location','rotation_quaternion','scale']:pb.keyframe_insert(data_path=field,frame=1+i,group=pb.name)
            if i==len(clip['frames'])//2:
                bpy.context.scene.frame_set(1+i)
                bpy.context.view_layer.update();errors=[];named=[]
                for alias,v in frame['bones'].items():
                    if alias not in aliases:continue
                    target=Vector((v['world'][0],-v['world'][2],v['world'][1]));actual=rig.matrix_world@aliases[alias].head;errors.append((actual-target).length);named.append((errors[-1],alias,list(actual),list(target)))
                error=max(errors);checks.append({'name':clip['name'],'samples':len(clip['frames']),'max_joint_conversion_error_m':error})
                if error>.002:
                    print('POSE_CONVERSION',sorted(named,reverse=True)[:6],flush=True)
                    raise RuntimeError(f'{clip["name"]}: Blender pose conversion mismatch {error}')
        # LINEAR samples are sufficiently dense and cannot overshoot joint limits.
        for slot in action.slots:
            for layer in action.layers:
                for strip in layer.strips:
                    bag=strip.channelbag(slot)
                    if bag:
                        for curve in bag.fcurves:
                            for key in curve.keyframe_points:key.interpolation='LINEAR'
        rig.animation_data.action=None
    for pb in rig.pose.bones:pb.location=(0,0,0);pb.rotation_quaternion=(1,0,0,0);pb.scale=(1,1,1)
    bpy.context.scene.render.fps=30;bpy.context.scene.frame_set(1);bpy.context.view_layer.update()
    return checks
