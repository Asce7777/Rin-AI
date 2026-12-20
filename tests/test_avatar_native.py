"""Integrity of the original master and full-detail runtime rig."""
import hashlib
import json
import struct
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def test_native_face_surface_manifest_matches_the_exact_master_and_valid_triangles():
    path=ROOT/'assets/rin/blender/face-v2/rin-face-v2.glb'
    raw=path.read_bytes()
    manifest=json.loads((ROOT/'assets/rin/design/native-face-surface.json').read_text())
    assert hashlib.sha256(raw).hexdigest()==manifest['model_sha256']
    assert raw[:4]==b'glTF' and struct.unpack_from('<I',raw,8)[0]==len(raw)
    length=struct.unpack_from('<I',raw,12)[0]
    document=json.loads(raw[20:20+length])
    primitive=next(p for p in document['meshes'][0]['primitives'] if p['material']==0)
    index_count=document['accessors'][primitive['indices']]['count']
    selected=manifest['promoted_triangles']
    assert index_count==manifest['body_index_count']
    assert selected and len(selected)==len(set(selected))
    assert min(selected)>=0 and max(selected)<index_count//3
    assert 'TEXCOORD_1' in primitive['attributes']
    assert len(document['skins'][0]['joints'])==21
    assert {a['name'] for a in document['animations']}=={'Idle','Wave','LookAround','WalkInPlace'}
    assert sum(document['accessors'][p['indices']]['count']//3 for p in document['meshes'][0]['primitives'])==1269332

def test_native_service_reports_supported_expressions_and_accepts_runtime_model_metadata():
    from avatar.settings import Settings
    from avatar.native import NativeService
    from avatar.motion import EXPRESSIONS
    service=NativeService(Settings(renderer='native3d'))
    assert set(service.status()['expressions'])==EXPRESSIONS
    service.report(connected=True,model='Rin face v2',model_asset='../blender/face-v2/rin-face-v2.glb')
    assert service.status()['model']=='Rin face v2'
    assert service.status()['connected']
    service.stop()

def test_selected_runtime_preserves_full_quality_with_valid_fingers_and_surfaces():
    import numpy as np
    from avatar.model import current_model
    from scripts.check_rin_glb import GLB
    spec,path=current_model();glb=GLB(path)
    assert hashlib.sha256(glb.raw).hexdigest()==spec['sha256']
    assert spec['preserve_source_detail'] and spec['runtime_color_size']==8192
    joint_count=len(glb.doc['skins'][0]['joints'])
    assert joint_count==spec['joints']==67
    assert len(glb.doc['meshes'])==4
    assert spec['triangles']==1269332
    assert sum(glb.doc['accessors'][p['indices']]['count']//3 for m in glb.doc['meshes'] for p in m['primitives'])==1269332
    names={glb.doc['nodes'][i]['name'] for i in glb.doc['skins'][0]['joints']}
    assert spec['twist_bones']==8
    assert set(spec['secondary_bones'])<=names and {'JacketHem.Back','JacketCollar.L','JacketCollar.R'}<=names
    assert {f'{region}Twist{segment}.{side}' for side in ['L','R'] for region in ['UpperArm','Forearm'] for segment in [1,2]}<=names
    assert {f'{finger}{segment}.{side}' for side in ['L','R'] for finger in ['Thumb','Index','Middle','Ring','Little'] for segment in [1,2,3]}<=names
    assert {'Rin_Idle','Rin_Walk','Rin_Run','Rin_Wave'}<={a['name'] for a in glb.doc['animations']}
    morphs=[]
    for mesh in glb.doc['meshes']:
        morphs.extend(mesh.get('extras',{}).get('targetNames',[]))
        for primitive in mesh['primitives']:
            attrs=primitive['attributes'];weights=glb.accessor(attrs['WEIGHTS_0']);joints=glb.accessor(attrs['JOINTS_0'])
            assert np.isfinite(weights).all() and np.allclose(weights.sum(1),1,atol=1e-6)
            assert joints.max()<joint_count and (weights>0).sum(1).max()<=4
            if 'TANGENT' in attrs:
                tangent=glb.accessor(attrs['TANGENT']);normal=glb.accessor(attrs['NORMAL'])
                assert np.allclose(np.linalg.norm(tangent[:,:3],axis=1),1,atol=1e-5)
                assert np.max(np.abs((tangent[:,:3]*normal).sum(1)))<1e-4
    assert set(morphs)=={'JawOpen','Smile','Concern','BrowRaise','BlinkLeft','BlinkRight'}


def test_portable_full_body_clips_animate_real_fingers_and_close_gait_loops():
    import numpy as np
    from avatar.model import current_model
    from scripts.check_rin_glb import GLB
    _,path=current_model();g=GLB(path)
    for action in [a for a in g.doc['animations'] if a['name'].startswith('Rin_')]:
        moving_fingers=set()
        for channel in action['channels']:
            name=g.doc['nodes'][channel['target']['node']]['name']
            values=g.accessor(action['samplers'][channel['sampler']]['output'])
            if channel['target']['path']=='rotation' and name.startswith(('Index','Middle','Ring','Little','Thumb')):
                if np.max(np.ptp(values,axis=0))>.001:moving_fingers.add(name)
            if action['name'] in {'Rin_Idle','Rin_Walk','Rin_Run'}:
                assert np.allclose(values[0],values[-1],atol=2e-5), (action['name'],name)
        assert len(moving_fingers)>=20,action['name']

def test_runtime_asset_selection_rejects_path_escape(tmp_path,monkeypatch):
    import pytest
    import avatar.model as model
    assets=tmp_path/'assets';(assets/'design').mkdir(parents=True)
    (assets/'web').mkdir()
    (assets/'design/runtime-model.json').write_text(json.dumps({'url':'../../outside.glb'}))
    monkeypatch.setattr(model,'ASSETS',assets)
    with pytest.raises(ValueError,match='Invalid or missing'):model.current_model()
