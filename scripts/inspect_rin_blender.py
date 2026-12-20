"""Run with Blender --background --python scripts/inspect_rin_blender.py.

Read-only inspection of the source GLB; temporary outputs stay in .test_runs.
"""
from pathlib import Path
import json
import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.test_runs/rin-blender'
OUT.mkdir(parents=True, exist_ok=True)
SOURCE = ROOT / 'assets/rin/imports/Meshy_AI_Rin_Anime_FrontView_1018220220_image-to-3d-texture.glb'
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(SOURCE))
obj = next(o for o in bpy.context.scene.objects if o.type == 'MESH')
bpy.context.view_layer.objects.active = obj
obj.select_set(True)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
coords = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
obj.data.vertices.foreach_get('co', coords)
coords = coords.reshape(-1, 3)
lo, hi = coords.min(0), coords.max(0)
scale = 1.7 / (hi[2] - lo[2])
offset = np.array([(lo[0]+hi[0])/2, (lo[1]+hi[1])/2, lo[2]])
coords = ((coords - offset) * scale).astype(np.float32)
obj.data.vertices.foreach_set('co', coords.ravel())
obj.data.update()
edges = np.empty(len(obj.data.edges)*2, dtype=np.int32)
obj.data.edges.foreach_get('vertices', edges)
np.savez_compressed(OUT/'geometry.npz', co=coords, edges=edges.reshape(-1, 2))
info = dict(blender=bpy.app.version_string, vertices=len(coords), polygons=len(obj.data.polygons),
            bounds=[coords.min(0).tolist(), coords.max(0).tolist()],
            normalization=dict(height_m=1.7, original_bounds=[lo.tolist(),hi.tolist()], scale=float(scale), offset=offset.tolist()),
            materials=[], images=[])
for mat in bpy.data.materials:
    nodes=[]
    for n in mat.node_tree.nodes:
        values={i.name: list(i.default_value) if hasattr(i.default_value,'__len__') else i.default_value
                for i in n.inputs if hasattr(i,'default_value') and not i.is_linked and isinstance(i.default_value,(float,int,str))}
        nodes.append(dict(name=n.name,type=n.type,values=values,image=n.image.name if n.type=='TEX_IMAGE' and n.image else None))
    info['materials'].append(dict(name=mat.name,nodes=nodes))
info['images']=[dict(name=i.name,size=list(i.size),packed=bool(i.packed_file)) for i in bpy.data.images]
(OUT/'source-inspection.json').write_text(json.dumps(info,indent=2))
print('RIN_INSPECTION',json.dumps(info),flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'source-normalized.blend'),compress=True)
scene=bpy.context.scene
scene.render.engine='BLENDER_EEVEE'
scene.render.resolution_x=900
scene.render.resolution_y=1100
scene.render.resolution_percentage=100
scene.render.image_settings.file_format='PNG'
scene.world=bpy.data.worlds.new('Studio')
scene.world.use_nodes=True
scene.world.node_tree.nodes['Background'].inputs['Color'].default_value=(0.14,0.16,0.20,1)
scene.world.node_tree.nodes['Background'].inputs['Strength'].default_value=0.7
scene.view_settings.view_transform='Standard'
for name,loc,power,size in [('Key',(-3,-4,5),450,4),('Fill',(3,-2,3),220,3),('Rim',(1,3,4),500,3)]:
    data=bpy.data.lights.new(name,'AREA');data.energy=power;data.shape='DISK';data.size=size
    light=bpy.data.objects.new(name,data);scene.collection.objects.link(light);light.location=loc
    light.rotation_euler=(Vector((0,0,1))-light.location).to_track_quat('-Z','Y').to_euler()
data=bpy.data.cameras.new('Review');cam=bpy.data.objects.new('Review',data);scene.collection.objects.link(cam)
scene.camera=cam;data.type='ORTHO';data.ortho_scale=1.88
for name,loc in [('front',(0,-4,0.85)),('side',(4,0,0.85))]:
    cam.location=loc;cam.rotation_euler=(Vector((0,0,0.85))-cam.location).to_track_quat('-Z','Y').to_euler()
    scene.render.filepath=str(OUT/f'source-{name}.png');bpy.ops.render.render(write_still=True)
