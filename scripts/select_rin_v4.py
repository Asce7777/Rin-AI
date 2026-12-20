"""Select the full-detail runtime, with no storage/triangle budget reduction."""
from pathlib import Path
import hashlib,json,struct
ROOT=Path(__file__).resolve().parents[1]
r=json.loads((ROOT/'docs/rin-v4-build.json').read_text());asset=ROOT/r['runtime_asset'];raw=asset.read_bytes()
assert hashlib.sha256(raw).hexdigest()==r['sha256']
n=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+n])
assert sum(doc['accessors'][p['indices']]['count']//3 for m in doc['meshes'] for p in m['primitives'])==1269332
assert len(doc['skins'][0]['joints'])==56
spec={'id':'rin-full-quality-v4','name':'Rin Full Quality v4','url':'../blender/production-v4/rin-full-quality-v4.glb','sha256':r['sha256'],'bytes':len(raw),'triangles':1269332,'joints':56,'morph_targets':r['morph_targets'],'authoring_master':r['authoring_master'],'source_master':'assets/rin/blender/face-v2/rin-face-v2.glb','runtime_color_size':8192,'master_color_size':8192,'parts':['body','face','hair','jacket'],'finger_bones':30,'preserve_source_detail':True}
path=ROOT/'assets/rin/design/runtime-model.json';temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(spec,indent=2)+'\n');temp.replace(path);print(json.dumps(spec))
