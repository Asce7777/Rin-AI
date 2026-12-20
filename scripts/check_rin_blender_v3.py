"""Exercise animator controls in the saved Blender file, without saving edits."""
from pathlib import Path
import bpy,json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender/production-v3'
report={'files':[],'errors':[]}
for file in ['rin-authoring-v3.blend','rin-runtime-v3.blend']:
    bpy.ops.wm.open_mainfile(filepath=str(OUT/file))
    rig=bpy.data.objects['Rin_BodyRig'];face=bpy.data.objects['Rin_Face_v3']
    entry={'file':file,'triangles':sum(len(o.data.polygons) for o in bpy.context.scene.objects if o.type=='MESH'),'deform_bones':sum(b.use_deform for b in rig.data.bones),'image_sizes':sorted(set(tuple(i.size) for i in bpy.data.images if i.size[0]>1)),'controls':[]}
    for kind,upper_name,lower_name in [('Leg','Thigh.','Shin.'),('Arm','UpperArm.','Forearm.')]:
        for side in ['L','R']:
            prop=f'IK_{kind}_{side}';rig[prop]=1.0
            control=rig.pose.bones[f'CTRL_{kind}_{side}'];control.location.x=-.006 if side=='L' else .006
            rig.update_tag();bpy.context.view_layer.update()
            upper=rig.pose.bones[upper_name+side];lower=rig.pose.bones[lower_name+side];pole=rig.pose.bones[f'POLE_{kind}_{side}'].head
            target=control.head;error=(lower.tail-target).length
            axis=(lower.tail-upper.head).normalized();bend=lower.head-upper.head;bend-=axis*bend.dot(axis)
            preferred=pole-upper.head;preferred-=axis*preferred.dot(axis)
            alignment=bend.normalized().dot(preferred.normalized())
            entry['controls'].append({'name':prop,'effector_error_m':error,'pole_alignment':alignment})
            if error>.002 or alignment<.9:report['errors'].append(file+': '+prop+' IK target/pole failed')
            control.location=(0,0,0);rig[prop]=0.0;rig.update_tag();bpy.context.view_layer.update()
    rig['Face_JawOpen']=.6;rig.update_tag();bpy.context.view_layer.update()
    entry['jaw_slider']=float(face.data.shape_keys.key_blocks['JawOpen'].value)
    if abs(entry['jaw_slider']-.6)>.001:report['errors'].append(file+': face slider failed')
    report['files'].append(entry)
report['ok']=not report['errors']
(ROOT/'docs/rin-v3-blender-check.json').write_text(json.dumps(report,indent=2)+'\n');print('RIN_BLENDER_CONTROLS',json.dumps(report),flush=True)
if not report['ok']:raise RuntimeError('Saved Blender control validation failed')
