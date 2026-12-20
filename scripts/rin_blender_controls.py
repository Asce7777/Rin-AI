"""Animator-facing controls kept in .blend, baked out of portable skin exports."""
from math import atan2,sin,cos
import bpy
from mathutils import Vector
def add_controls(rig,face):
    bpy.ops.object.select_all(action='DESELECT');rig.select_set(True);bpy.context.view_layer.objects.active=rig
    bpy.ops.object.mode_set(mode='EDIT')
    specs=[]
    for side,sign in [('L',1),('R',-1)]:
        for kind,end,parent,offset in [('Leg','Shin.','Thigh.',(0,-.30,0)),('Arm','Forearm.','UpperArm.',(0,-.24,0))]:
            lower=rig.data.edit_bones[end+side];upper=rig.data.edit_bones[parent+side]
            target_name=f'CTRL_{kind}_{side}';pole_name=f'POLE_{kind}_{side}'
            for name,head in [(target_name,lower.tail.copy()),(pole_name,lower.head+Vector(offset))]:
                b=rig.data.edit_bones.new(name);b.head=head;b.tail=head+Vector((0,0,.055));b.parent=rig.data.edit_bones['Root'];b.use_deform=False
            specs.append((kind,side,upper.name,lower.name,target_name,pole_name))
    bpy.ops.object.mode_set(mode='OBJECT')
    collection=rig.data.collections.new('Animator IK controls')
    for kind,side,upper_name,lower_name,target,pole in specs:
        for name in [target,pole]:collection.assign(rig.data.bones[name]);rig.data.bones[name].color.palette='THEME04' if side=='L' else 'THEME03'
        constraint=rig.pose.bones[lower_name].constraints.new('IK');constraint.name=f'{kind} IK {side}';constraint.target=rig;constraint.subtarget=target;constraint.pole_target=rig;constraint.pole_subtarget=pole;constraint.chain_count=2;constraint.use_stretch=False
        upper=rig.data.bones[upper_name];lower=rig.data.bones[lower_name]
        axis=(upper.tail_local-upper.head_local).normalized()
        normal=(lower.tail_local-upper.head_local).cross(rig.data.bones[pole].head_local-upper.head_local)
        projected=normal.cross(upper.tail_local-upper.head_local).normalized();x_axis=upper.matrix_local.to_3x3().col[0].normalized()
        constraint.pole_angle=atan2(axis.dot(x_axis.cross(projected)),x_axis.dot(projected))
        prop=f'IK_{kind}_{side}';rig[prop]=0.0;rig.id_properties_ui(prop).update(min=0,max=1,description=f'{kind} {side}: 0 = FK clips, 1 = target and pole controls')
        driver=constraint.driver_add('influence').driver;driver.expression='v';var=driver.variables.new();var.name='v';var.targets[0].id=rig;var.targets[0].data_path=f'["{prop}"]'
        # Calibrate the pole against evaluated Blender IK, including the
        # source skeleton's unusual rolls. An analytic angle alone can leave
        # a knee facing away from its pole by 180 degrees.
        rig[prop]=1.0
        def measured():
            rig.update_tag();bpy.context.view_layer.update()
            u=rig.pose.bones[upper_name];l=rig.pose.bones[lower_name]
            axis=(l.tail-u.head).normalized();bend=l.head-u.head;bend-=axis*bend.dot(axis)
            wanted=rig.pose.bones[pole].head-u.head;wanted-=axis*wanted.dot(axis)
            bend.normalize();wanted.normalize()
            return bend.dot(wanted),atan2(axis.dot(bend.cross(wanted)),bend.dot(wanted))
        for _ in range(2):
            score,error=measured();angle=constraint.pole_angle;best=(score,angle)
            for candidate in [angle+error,angle-error]:
                constraint.pole_angle=atan2(sin(candidate),cos(candidate));value,_=measured()
                if value>best[0]:best=(value,constraint.pole_angle)
            constraint.pole_angle=best[1]
        rig[prop]=0.0;rig.update_tag();bpy.context.view_layer.update()
    for key in face.data.shape_keys.key_blocks:
        if key.name=='Basis':continue
        prop='Face_'+key.name;rig[prop]=0.0;rig.id_properties_ui(prop).update(min=0,max=1,description=f'Face shape: {key.name}')
        driver=key.driver_add('value').driver;driver.expression='v';var=driver.variables.new();var.name='v';var.targets[0].id=rig;var.targets[0].data_path=f'["{prop}"]'
    rig['Runtime_notes']='FK defaults preserve clips; switch IK properties to 1 for Blender animation. Desktop uses its own contact IK and facial material.'
