"""Check Rin v2's head correction, retouched material, rig and source preservation."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree
from check_rin_glb import GLB

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender/face-v2'
source=GLB(ROOT/'assets/rin/imports/Meshy_AI_Rin_Anime_FrontView_1018220220_image-to-3d-texture.glb')
original=GLB(ROOT/'assets/rin/blender/rin-body-rig-v1.glb')
revised=GLB(OUT/'rin-face-v2.glb')
geometry=np.load(OUT/'final-geometry.npz');co=geometry['co']
expected=np.column_stack((co[:,0],co[:,2],-co[:,1]))
src_primitive=source.doc['meshes'][0]['primitives'][0]
source_uv=source.accessor(src_primitive['attributes']['TEXCOORD_0'])
position_tree=cKDTree(expected)
uv_tree=cKDTree(np.column_stack((expected,source_uv)))
errors=[];uv_errors=[];weight_errors=[];vertices=0;triangles=0;maximum_influences=0
for mesh in revised.doc['meshes']:
    for primitive in mesh['primitives']:
        attrs=primitive['attributes'];positions=revised.accessor(attrs['POSITION'])
        vertices+=len(positions);triangles+=revised.accessor(primitive['indices']).size//3
        errors.append(float(position_tree.query(positions)[0].max()))
        mat=revised.doc['materials'][primitive['material']]
        texture=mat['pbrMetallicRoughness']['baseColorTexture']
        uv=revised.accessor(attrs['TEXCOORD_'+str(texture.get('texCoord',0))])
        if 'CleanAmber' in mat.get('name',''):
            # glTF UV V starts at the top; Blender's projection starts at bottom.
            projected=np.column_stack(((positions[:,0]-.005)/.43+.5,1-((positions[:,1]-1.51)/.43+.5)))
            uv_errors.append(float(np.abs(uv-projected).max()))
        else:
            uv_errors.append(float(uv_tree.query(np.column_stack((positions,uv)))[0].max()))
        weights=revised.accessor(attrs['WEIGHTS_0']);joints=revised.accessor(attrs['JOINTS_0'])
        assert np.isfinite(weights).all() and np.isfinite(positions).all()
        assert weights.sum(1).min()>.99999 and joints.max()<21
        maximum_influences=max(maximum_influences,int((weights>0).sum(1).max()))
        weight_errors.append(float(np.abs(weights.sum(1)-1).max()))

def images(glb):
    result=[]
    for image in glb.doc['images']:
        view=glb.doc['bufferViews'][image['bufferView']];start=glb.binary+view.get('byteOffset',0)
        result.append(hashlib.sha256(glb.raw[start:start+view['byteLength']]).hexdigest())
    return result

head=np.load(OUT/'head-correction.npz')
body_mask=head['before'][:,2]<1.34
body_difference=float(np.linalg.norm(co[body_mask]-head['before'][body_mask],axis=1).max())
selection=json.loads((OUT/'face-selection.json').read_text())
old_report=json.loads((ROOT/'docs/rin-blender-export-check.json').read_text())
report=dict(model='assets/rin/blender/face-v2/rin-face-v2.glb',model_sha256=hashlib.sha256(revised.raw).hexdigest(),
            original_import_unchanged=hashlib.sha256(source.raw).hexdigest()=='6c468e97b5d60f46a2df56cf081b254d7c8b426e9db61f47fccffda15a106cfd',
            v1_export_unchanged=hashlib.sha256(original.raw).hexdigest()==old_report['output_sha256'],
            original_body_hair_maps_byte_identical=set(images(source)).issubset(images(revised)),
            retouched_face_map_embedded=hashlib.sha256((OUT/'rin-face-retouched-v2.png').read_bytes()).hexdigest() in images(revised),
            triangles=triangles,vertices=vertices,max_export_position_error_m=max(errors),max_uv_error=max(uv_errors),
            body_below_neck_max_displacement_m=body_difference,
            eye_line_roll_before_degrees=selection['landmarks']['before']['eye_line_roll_degrees'],
            eye_line_roll_after_degrees=selection['landmarks']['after']['eye_line_roll_degrees'],
            max_mouth_fairing_m=float(np.abs(geometry['mouth_depth_delta']).max()),
            skin_count=len(revised.doc.get('skins',[])),joint_count=len(revised.doc['skins'][0]['joints']),
            materials=[m['name'] for m in revised.doc['materials']],
            max_influences=maximum_influences,max_weight_sum_error=max(weight_errors),
            animations=[a['name'] for a in revised.doc['animations']])
report['ok']=bool(report['original_import_unchanged'] and report['v1_export_unchanged']
    and report['original_body_hair_maps_byte_identical'] and report['retouched_face_map_embedded']
    and triangles==1269332 and max(errors)<1e-6 and max(uv_errors)<1e-6
    and body_difference==0 and abs(report['eye_line_roll_after_degrees'])<3
    and report['eye_line_roll_before_degrees']-report['eye_line_roll_after_degrees']>8
    and report['max_mouth_fairing_m']<=.00301 and report['skin_count']==1 and report['joint_count']==21
    and maximum_influences<=4 and max(weight_errors)<1e-5
    and set(report['animations'])=={'Idle','Wave','LookAround','WalkInPlace'})
(ROOT/'docs/rin-face-v2-export-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
raise SystemExit(0 if report['ok'] else 1)
