"""Select a locally built and verified runtime asset for the desktop app."""
from pathlib import Path
import hashlib,json,struct
ROOT=Path(__file__).resolve().parents[1]
report=json.loads((ROOT/'docs/rin-v3-build.json').read_text())
asset=ROOT/report['runtime_asset'];raw=asset.read_bytes()
assert hashlib.sha256(raw).hexdigest()==report['sha256']
n=struct.unpack_from('<I',raw,12)[0];doc=json.loads(raw[20:20+n])
assert sum(doc['accessors'][p['indices']]['count']//3 for m in doc['meshes'] for p in m['primitives'])==report['triangles_after']
assert len(doc['skins'][0]['joints'])==26
spec={'id':'rin-studio-v3','name':'Rin Studio v3','url':'../blender/production-v3/rin-runtime-v3.glb','sha256':report['sha256'],'bytes':len(raw),'triangles':report['triangles_after'],'joints':26,'morph_targets':report['morph_targets'],'authoring_master':'assets/rin/blender/production-v3/rin-authoring-v3.blend','source_master':'assets/rin/blender/face-v2/rin-face-v2.glb','runtime_color_size':4096,'master_color_size':8192}
path=ROOT/'assets/rin/design/runtime-model.json';temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(spec,indent=2)+'\n');temp.replace(path)
print(json.dumps(spec))
