"""Verify v5's portable skin, baked helper motion and exact original artwork."""
from pathlib import Path
from io import BytesIO
import hashlib
import json
import sys

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_rin_glb import GLB


def attributes(glb):
    return np.concatenate([np.column_stack((glb.accessor(p['attributes']['POSITION']),
                                           glb.accessor(p['attributes']['TEXCOORD_0'])))
                           for mesh in glb.doc['meshes'] for p in mesh['primitives']])


def images(glb):
    result = []
    for img in glb.doc['images']:
        view = glb.doc['bufferViews'][img['bufferView']]
        start = glb.binary + view.get('byteOffset', 0)
        data = glb.raw[start:start+view['byteLength']]
        result.append({'sha256': hashlib.sha256(data).hexdigest(), 'size': list(Image.open(BytesIO(data)).size)})
    return sorted(result, key=lambda item: item['sha256'])


def morph_accessor(glb, index):
    accessor = glb.doc['accessors'][index]
    count = accessor['count']
    if 'bufferView' in accessor and 'sparse' not in accessor:
        return glb.accessor(index)
    result = np.zeros((count, 3), dtype=np.float32)
    sparse = accessor.get('sparse')
    if sparse:
        indices, values = sparse['indices'], sparse['values']
        view = glb.doc['bufferViews'][indices['bufferView']]
        dtype = {5121: 'u1', 5123: '<u2', 5125: '<u4'}[indices['componentType']]
        ids = np.frombuffer(glb.raw, dtype=dtype, count=sparse['count'], offset=glb.binary+view.get('byteOffset', 0)+indices.get('byteOffset', 0))
        view = glb.doc['bufferViews'][values['bufferView']]
        data = np.frombuffer(glb.raw, dtype='<f4', count=sparse['count']*3, offset=glb.binary+view.get('byteOffset', 0)+values.get('byteOffset', 0)).reshape(-1, 3)
        result[ids] = data
    return result


def main():
    previous = GLB(ROOT/'assets/rin/blender/production-v4/rin-full-quality-v4.glb')
    current = GLB(ROOT/'assets/rin/blender/production-v5/rin-articulated-v5.glb')
    a, b = attributes(previous), attributes(current)
    report = {'errors': [], 'sha256': hashlib.sha256(current.raw).hexdigest(),
              'max_position_uv_error': float(cKDTree(a).query(b)[0].max()),
              'max_missing_source_vertex_error': float(cKDTree(b).query(a)[0].max()),
              'all_images_byte_identical': images(previous) == images(current),
              'images': images(current), 'joints': len(current.doc['skins'][0]['joints']),
              'triangles': sum(current.doc['accessors'][p['indices']]['count']//3
                               for mesh in current.doc['meshes'] for p in mesh['primitives']),
              'skin': [], 'twist_weighted_vertices': {}, 'animated_twist_channels': {}}
    report['morph_geometry_errors'] = {}
    for old_mesh in previous.doc['meshes']:
        for old_primitive in old_mesh['primitives']:
            if not old_primitive.get('targets'):
                continue
            new_primitive = next(p for m in current.doc['meshes'] for p in m['primitives'] if p.get('targets'))
            def position_uv(glb, primitive):
                return np.column_stack((glb.accessor(primitive['attributes']['POSITION']), glb.accessor(primitive['attributes']['TEXCOORD_0'])))
            mapping = cKDTree(position_uv(previous, old_primitive)).query(position_uv(current, new_primitive))[1]
            for name, old_target, new_target in zip(old_mesh['extras']['targetNames'], old_primitive['targets'], new_primitive['targets']):
                error = float(np.abs(morph_accessor(previous, old_target['POSITION'])[mapping]-morph_accessor(current, new_target['POSITION'])).max())
                report['morph_geometry_errors'][name] = error
                if error > 1e-6:
                    report['errors'].append('Facial shape changed: '+name)
    joint_names = [current.doc['nodes'][i]['name'] for i in current.doc['skins'][0]['joints']]
    twists = [name for name in joint_names if 'Twist' in name]
    for mesh in current.doc['meshes']:
        for primitive in mesh['primitives']:
            attrs = primitive['attributes']
            weights = current.accessor(attrs['WEIGHTS_0'])
            joints = current.accessor(attrs['JOINTS_0'])
            entry = {'mesh': mesh['name'], 'max_weight_error': float(np.abs(weights.sum(1)-1).max()),
                     'max_influences': int((weights>0).sum(1).max()),
                     'unweighted_vertices': int((weights.sum(1)<.999).sum()),
                     'joint_indices_valid': bool(joints.max() < report['joints'])}
            report['skin'].append(entry)
            if entry['max_weight_error'] > 1e-5 or entry['max_influences'] > 4 or entry['unweighted_vertices'] or not entry['joint_indices_valid']:
                report['errors'].append('Invalid skin: '+mesh['name'])
            for name in twists:
                report['twist_weighted_vertices'][name] = report['twist_weighted_vertices'].get(name, 0)+int(((joints == joint_names.index(name)) & (weights > 1e-5)).any(1).sum())
            for key in ('POSITION', 'NORMAL', 'TANGENT', 'WEIGHTS_0'):
                if key in attrs and not np.isfinite(current.accessor(attrs[key])).all():
                    report['errors'].append('Non-finite '+key)
    for action in current.doc['animations']:
        moving = []
        for channel in action['channels']:
            name = current.doc['nodes'][channel['target']['node']].get('name', '')
            values = current.accessor(action['samplers'][channel['sampler']]['output'])
            if 'Twist' in name and channel['target']['path'] == 'rotation' and np.ptp(values, axis=0).max() > .001:
                moving.append(name)
        report['animated_twist_channels'][action['name']] = moving
    if report['joints'] != 64 or report['triangles'] != 1269332 or len(twists) != 8:
        report['errors'].append('Unexpected topology/skeleton count')
    if max(report['max_position_uv_error'], report['max_missing_source_vertex_error']) > 1e-6 or not report['all_images_byte_identical']:
        report['errors'].append('Original geometry, UVs or texture bytes changed')
    if any(count < 100 for count in report['twist_weighted_vertices'].values()):
        report['errors'].append('Twist joints lack useful skin weights')
    if len(report['animated_twist_channels'].get('Rin_Hand_Demo', [])) < 4:
        report['errors'].append('Portable hand demo lost twist driver baking')
    report['ok'] = not report['errors']
    (ROOT/'docs/rin-v5-detail-check.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
