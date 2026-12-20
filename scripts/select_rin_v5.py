"""Select the verified articulated v5 asset; v4 remains available for rollback."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
build = json.loads((ROOT/'docs/rin-v5-build.json').read_text())
for name in ('blender', 'detail'):
    check = json.loads((ROOT/f'docs/rin-v5-{name}-check.json').read_text())
    if not check['ok']:
        raise RuntimeError(f'v5 {name} validation has not passed')
    if name == 'detail' and check['sha256'] != build['sha256']:
        raise RuntimeError('v5 detail validation belongs to a different build')
asset = ROOT/build['runtime_asset']
if hashlib.sha256(asset.read_bytes()).hexdigest() != build['sha256']:
    raise RuntimeError('v5 asset does not match validated build')
spec = {'id': 'rin-articulated-v5', 'name': 'Rin Articulated v5',
        'url': '../blender/production-v5/rin-articulated-v5.glb',
        'sha256': build['sha256'], 'bytes': asset.stat().st_size,
        'triangles': 1269332, 'joints': 64, 'morph_targets': build['morph_targets'],
        'authoring_master': build['authoring_master'],
        'source_master': 'assets/rin/blender/production-v4/rin-full-quality-v4.blend',
        'runtime_color_size': 8192, 'master_color_size': 8192,
        'parts': ['body', 'face', 'hair', 'jacket'], 'finger_bones': 30,
        'twist_bones': 8, 'preserve_source_detail': True}
path = ROOT/'assets/rin/design/runtime-model.json'
temporary = path.with_suffix('.json.tmp')
temporary.write_text(json.dumps(spec, indent=2)+'\n')
temporary.replace(path)
print(json.dumps(spec, indent=2))
