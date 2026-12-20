"""Verify the rigged GLB against Rin's unmodified source, including texture bytes."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import struct
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'assets/rin/imports/Meshy_AI_Rin_Anime_FrontView_1018220220_image-to-3d-texture.glb'
OUTPUT=ROOT/'assets/rin/blender/rin-body-rig-v1.glb'
EXPECTED_SOURCE='6c468e97b5d60f46a2df56cf081b254d7c8b426e9db61f47fccffda15a106cfd'

class GLB:
    def __init__(self,path):
        self.raw=path.read_bytes()
        magic,version,length=struct.unpack_from('<III',self.raw)
        assert magic==0x46546c67 and version==2 and length==len(self.raw)
        n=struct.unpack_from('<I',self.raw,12)[0]
        self.doc=json.loads(self.raw[20:20+n]);self.binary=28+n
    def accessor(self,index):
        a=self.doc['accessors'][index];v=self.doc['bufferViews'][a['bufferView']]
        assert 'sparse' not in a
        dtype=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        size={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
        return np.ndarray((a['count'],size),dtype=dtype,buffer=self.raw,
                          offset=self.binary+v.get('byteOffset',0)+a.get('byteOffset',0),
                          strides=(v.get('byteStride',dtype.itemsize*size),dtype.itemsize))
    def image(self,role):
        m=self.doc['materials'][0]
        ref=m['pbrMetallicRoughness'][role] if role in ('baseColorTexture','metallicRoughnessTexture') else m[role]
        image=self.doc['images'][self.doc['textures'][ref['index']]['source']]
        v=self.doc['bufferViews'][image['bufferView']];start=self.binary+v.get('byteOffset',0)
        raw=self.raw[start:start+v['byteLength']]
        return {'sha256':hashlib.sha256(raw).hexdigest(),'dimensions':list(Image.open(BytesIO(raw)).size),'bytes':len(raw)}

def main():
    original,result=GLB(SOURCE),GLB(OUTPUT)
    review=json.loads((ROOT/'docs/rin-blender-rig-review.json').read_text())
    a=original.doc['meshes'][0]['primitives'][0];b=result.doc['meshes'][0]['primitives'][0]
    original_pos=original.accessor(a['attributes']['POSITION']).astype(np.float64)
    offset=review['normalization']['offset']
    gltf_offset=np.array([offset[0],offset[2],-offset[1]])
    normalized=(original_pos-gltf_offset)*review['normalization']['scale']
    output_pos=result.accessor(b['attributes']['POSITION'])
    geometry_distance=cKDTree(normalized).query(output_pos)[0]
    original_uv=original.accessor(a['attributes']['TEXCOORD_0'])
    output_uv=result.accessor(b['attributes']['TEXCOORD_0'])
    # Include UV coordinates in correspondence checks so seam vertices match
    # the right island, even when their positions are identical.
    attribute_distance=cKDTree(np.column_stack((normalized,original_uv))).query(np.column_stack((output_pos,output_uv)))[0]
    attributes=b['attributes'];weights=result.accessor(attributes['WEIGHTS_0'])
    joints=result.accessor(attributes['JOINTS_0'])
    textures={role:{'source':original.image(role),'output':result.image(role)} for role in ('baseColorTexture','normalTexture','metallicRoughnessTexture')}
    report=dict(source_sha256=hashlib.sha256(original.raw).hexdigest(),output_sha256=hashlib.sha256(result.raw).hexdigest(),
                source_unchanged=hashlib.sha256(original.raw).hexdigest()==EXPECTED_SOURCE,
                triangles_source=original.accessor(a['indices']).size//3,
                triangles_output=result.accessor(b['indices']).size//3,
                vertices_source=len(original_pos),vertices_output=len(output_pos),
                max_geometry_error_m=float(geometry_distance.max()),
                max_position_uv_correspondence_error=float(attribute_distance.max()),
                textures=textures,images_byte_identical=all(v['source']['sha256']==v['output']['sha256'] for v in textures.values()),
                skins=len(result.doc.get('skins',[])),skin_joints=len(result.doc['skins'][0]['joints']),
                max_influences=int((weights>0).sum(1).max()),unweighted_vertices=int((weights.sum(1)==0).sum()),
                max_weight_sum_error=float(np.max(np.abs(weights.sum(1)-1))),
                finite_weights=bool(np.isfinite(weights).all()),joint_indices_valid=bool(joints.max()<len(result.doc['skins'][0]['joints'])),
                animations=[a['name'] for a in result.doc.get('animations',[])],
                normal_map_strength=result.doc['materials'][0]['normalTexture'].get('scale',1))
    report['ok']=bool(report['source_unchanged'] and report['triangles_source']==report['triangles_output']
        and report['max_geometry_error_m']<1e-6 and report['max_position_uv_correspondence_error']<1e-6
        and report['images_byte_identical'] and report['skins']==1 and report['skin_joints']==21
        and report['max_influences']<=4 and report['unweighted_vertices']==0 and report['max_weight_sum_error']<1e-5
        and report['finite_weights'] and report['joint_indices_valid']
        and set(report['animations'])=={'Idle','Wave','LookAround','WalkInPlace'})
    (ROOT/'docs/rin-blender-export-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return 0 if report['ok'] else 1

if __name__=='__main__':raise SystemExit(main())
