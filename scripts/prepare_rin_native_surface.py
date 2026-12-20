"""Select leftover eye triangles for the existing live facial material.

This creates an index manifest, not replacement artwork or a remeshed asset.
The source GLB and all of its geometry/textures remain unchanged.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial import cKDTree
from check_rin_glb import GLB

ROOT=Path(__file__).resolve().parents[1]
path=ROOT/'assets/rin/blender/face-v2/rin-face-v2.glb'
glb=GLB(path)
primitives=glb.doc['meshes'][0]['primitives']
body=next(p for p in primitives if p['material']==0)
face=next(p for p in primitives if p['material']==1)
co=glb.accessor(body['attributes']['POSITION'])
tri=glb.accessor(body['indices']).reshape(-1,3)
fc=glb.accessor(face['attributes']['POSITION'])
center=co[tri].mean(1)
x,y,z=center.T
eye=np.zeros(len(center),bool)
for cx,cy in [(-.034,1.540),(.038,1.539)]:
    eye|=((x-cx)/.028)**2+((y-cy)/.020)**2<1
candidate=np.flatnonzero(eye&(z>.04))
distance=cKDTree(fc).query(center[candidate])[0]
selected=candidate[distance<.0035]
manifest={'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
          'body_index_count':int(tri.size),'promoted_triangles':selected.tolist(),
          'reason':'Original eye fragments adjacent to the retouched face must blink with the same material.'}
out=ROOT/'assets/rin/design/native-face-surface.json'
out.write_text(json.dumps(manifest,separators=(',',':'))+'\n',encoding='utf-8')
print('Promoted eye triangles:',len(selected))
