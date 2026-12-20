"""Exercise the saved full-quality Blender rig and its animation controls."""
from pathlib import Path
import bpy,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'assets/rin/blender/production-v4/rin-full-quality-v4.blend'
bpy.ops.wm.open_mainfile(filepath=str(path))
rig=bpy.data.objects['Rin_BodyRig'];face=bpy.data.objects['Rin_Face_v4']
report={'errors':[],'active_action_on_open':rig.animation_data.action.name if rig.animation_data.action else None,'triangles':sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type=='MESH'),'parts':{o.name:o.get('rin_role') for o in bpy.context.scene.objects if o.type=='MESH'},'deform_bones':sum(b.use_deform for b in rig.data.bones),'image_sizes':sorted(set(tuple(i.size) for i in bpy.data.images if i.size[0]>1)),'actions':sorted(a.name for a in bpy.data.actions),'controls':[]}
rig.animation_data.action=None
for pb in rig.pose.bones:pb.location=(0,0,0);pb.rotation_quaternion=(1,0,0,0);pb.scale=(1,1,1)
bpy.context.view_layer.update()
for kind,upper_name,lower_name in [('Leg','Thigh.','Shin.'),('Arm','UpperArm.','Forearm.')]:
    for side in ['L','R']:
        prop=f'IK_{kind}_{side}';rig[prop]=1.0
        control=rig.pose.bones[f'CTRL_{kind}_{side}'];control.location.x=-.006 if side=='L' else .006
        rig.update_tag();bpy.context.view_layer.update()
        upper=rig.pose.bones[upper_name+side];lower=rig.pose.bones[lower_name+side];pole=rig.pose.bones[f'POLE_{kind}_{side}'].head
        target=control.head;error=(lower.tail-target).length
        axis=(lower.tail-upper.head).normalized();bend=lower.head-upper.head;bend-=axis*bend.dot(axis);preferred=pole-upper.head;preferred-=axis*preferred.dot(axis)
        alignment=bend.normalized().dot(preferred.normalized());report['controls'].append({'name':prop,'effector_error_m':error,'pole_alignment':alignment})
        if error>.002 or alignment<.9:report['errors'].append(prop+' IK target/pole failed')
        control.location=(0,0,0);rig[prop]=0.0;rig.update_tag();bpy.context.view_layer.update()
rig['Face_JawOpen']=.6;rig.update_tag();bpy.context.view_layer.update();report['jaw_slider']=float(face.data.shape_keys.key_blocks['JawOpen'].value)
if abs(report['jaw_slider']-.6)>.001:report['errors'].append('Face slider failed')
report['finger_joints']=sum(b.name.startswith(('Index','Middle','Ring','Little','Thumb')) for b in rig.data.bones)
if report['finger_joints']!=30 or report['triangles']!=1269332:report['errors'].append('Full-detail rig integrity failed')
if report['active_action_on_open']!='Rin_Idle':report['errors'].append('Saved idle preview not configured')
report['ok']=not report['errors'];(ROOT/'docs/rin-v4-blender-check.json').write_text(json.dumps(report,indent=2)+'\n');print('RIN_BLENDER_CONTROLS',json.dumps(report),flush=True)
if not report['ok']:raise RuntimeError('Saved Blender control validation failed')
