"""Prepare geometry correspondences for the non-destructive v3 build."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from check_rin_glb import GLB
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender/production-v3';OUT.mkdir(parents=True,exist_ok=True)
source=GLB(ROOT/'assets/rin/blender/face-v2/rin-face-v2.glb')
primitive=next(p for p in source.doc['meshes'][0]['primitives'] if p['material']==0)
co=source.accessor(primitive['attributes']['POSITION'])
tri=source.accessor(primitive['indices']).reshape(-1,3)
manifest=json.loads((ROOT/'assets/rin/design/native-face-surface.json').read_text())
points=co[tri[manifest['promoted_triangles']]].mean(1)
points=np.column_stack((points[:,0],-points[:,2],points[:,1]))
mask=np.load(ROOT/'assets/rin/blender/face-v2/face-surface-mask.npz')
geometry=np.load(ROOT/'assets/rin/blender/face-v2/final-geometry.npz')['co']
# Original vertex order is retained in the authoring .blend.
src=GLB(ROOT/'assets/rin/imports/Meshy_AI_Rin_Anime_FrontView_1018220220_image-to-3d-texture.glb')
source_tri=src.accessor(src.doc['meshes'][0]['primitives'][0]['indices']).reshape(-1,3)
dist,ids=cKDTree(geometry[source_tri].mean(1)).query(points)
assert dist.max()<1e-6
source_points=[];source_normals=[]
for mesh in source.doc['meshes']:
    for p in mesh['primitives']:
        positions=source.accessor(p['attributes']['POSITION']);normals=source.accessor(p['attributes']['NORMAL'])
        source_points.append(np.column_stack((positions[:,0],-positions[:,2],positions[:,1])))
        source_normals.append(np.column_stack((normals[:,0],-normals[:,2],normals[:,1])))
np.savez_compressed(OUT/'build-inputs.npz',promote=ids,colors=mask['source_colors'],normal_points=np.concatenate(source_points),normal_values=np.concatenate(source_normals))
print('Prepared',len(ids),'face corrections')
