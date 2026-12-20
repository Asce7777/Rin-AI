"""Prove full geometry, UV and original texture preservation in selected GLB."""
from pathlib import Path
from io import BytesIO
import json,hashlib,sys
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.check_rin_glb import GLB
from avatar.model import current_model
spec,path=current_model();original=GLB(ROOT/'assets/rin/blender/face-v2/rin-face-v2.glb');result=GLB(path)
def primitives(g):return [p for m in g.doc['meshes'] for p in m['primitives']]
def positions(g):return np.concatenate([g.accessor(p['attributes']['POSITION']) for p in primitives(g)])
def atlas(g):
    m=next(m for m in g.doc['materials'] if not m['name'].startswith('Rin_Face'))
    output={}
    for role in ['baseColorTexture','normalTexture','metallicRoughnessTexture']:
        ref=m['pbrMetallicRoughness'][role] if role!='normalTexture' else m[role]
        i=g.doc['images'][g.doc['textures'][ref['index']]['source']];v=g.doc['bufferViews'][i['bufferView']];start=g.binary+v.get('byteOffset',0);data=g.raw[start:start+v['byteLength']]
        output[role]={'dimensions':list(Image.open(BytesIO(data)).size),'sha256':hashlib.sha256(data).hexdigest()}
    return output
a,b=positions(original),positions(result)
error_forward=cKDTree(a).query(b)[0];error_reverse=cKDTree(b).query(a)[0]
uv_errors=[]
source=[];target=[]
for g,items in [(original,source),(result,target)]:
    for p in primitives(g):
        if g.doc['materials'][p['material']]['name'].startswith('Rin_Face'):continue
        items.append(np.column_stack((g.accessor(p['attributes']['POSITION']),g.accessor(p['attributes']['TEXCOORD_0']))))
uv_error=cKDTree(np.concatenate(source)).query(np.concatenate(target))[0]
images_a,images_b=atlas(original),atlas(result)
report={'asset':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(result.raw).hexdigest(),'triangles':sum(result.doc['accessors'][p['indices']]['count']//3 for p in primitives(result)),'original_triangles':sum(original.doc['accessors'][p['indices']]['count']//3 for p in primitives(original)),'max_geometry_error_m':float(error_forward.max()),'max_missing_source_vertex_error_m':float(error_reverse.max()),'max_body_position_uv_error':float(uv_error.max()),'original_maps':images_a,'runtime_maps':images_b,'all_original_maps_byte_identical':images_a==images_b,'skin_joints':len(result.doc['skins'][0]['joints']),'meshes':[m['name'] for m in result.doc['meshes']]}
report['ok']=report['triangles']==report['original_triangles']==1269332 and max(error_forward.max(),error_reverse.max(),uv_error.max())<1e-6 and images_a==images_b and report['skin_joints']==56
(ROOT/'docs/rin-v4-detail-check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));raise SystemExit(0 if report['ok'] else 1)
