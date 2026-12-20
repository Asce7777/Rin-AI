"""Analyze mesh/texture correspondence for the local facial material assignment.

No texture pixels are edited here. Artwork comes from image_gen and is baked
onto the selected 3D facial surface in Blender.
"""
from pathlib import Path
from io import BytesIO
import json
import math
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from check_rin_glb import GLB

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'assets/rin/blender/face-v2'
source=GLB(ROOT/'assets/rin/imports/Meshy_AI_Rin_Anime_FrontView_1018220220_image-to-3d-texture.glb')
primitive=source.doc['meshes'][0]['primitives'][0]
uv=source.accessor(primitive['attributes']['TEXCOORD_0'])
tri=source.accessor(primitive['indices']).reshape(-1,3)
correction=np.load(OUT/'head-correction.npz');co=correction['after'];before=correction['before']
normalization=json.loads((ROOT/'docs/rin-blender-rig-review.json').read_text())['normalization']
raw_co=source.accessor(primitive['attributes']['POSITION'])
blender_co=np.column_stack((raw_co[:,0],-raw_co[:,2],raw_co[:,1]))
expected=(blender_co-np.array(normalization['offset']))*normalization['scale']
assert np.max(np.abs(before-expected))<1e-6, 'Vertex order differs from the inspected source'
mat=source.doc['materials'][0]
im=source.doc['images'][source.doc['textures'][mat['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]
view=source.doc['bufferViews'][im['bufferView']];start=source.binary+view.get('byteOffset',0)
pixels=np.asarray(Image.open(BytesIO(source.raw[start:start+view['byteLength']])).convert('RGB'))
height,width=pixels.shape[:2]
colors=pixels[np.clip((uv[:,1]*height).astype(int),0,height-1),np.clip((uv[:,0]*width).astype(int),0,width-1)].astype(float)
r,g,b=colors.T;x,y,z=co.T
roi=(np.abs(x)<.09)&(z>1.435)&(z<1.64)&(y<-.035)
skin=roi&(r>110)&(r>g*1.08)&(g>b*1.07)&(r-g<95)
# Infer the facial depth from nearby skin samples so foreground hair strands
# don't receive eye/mouth artwork simply because they overlap in projection.
ids=np.flatnonzero(roi);seeds=np.flatnonzero(skin)
_,neighbors=cKDTree(co[seeds][:,[0,2]]).query(co[ids][:,[0,2]],k=24)
depth=np.median(co[seeds[neighbors],1],axis=1)
surface=np.zeros(len(co),bool)
surface[ids]=np.abs(co[ids,1]-depth)<.008
surface|=skin
faces=surface[tri].all(1)
# Restrict back-facing triangles as an additional guard against hair interiors.
v=co[tri];normals=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
faces&=normals[:,1]<0
np.savez_compressed(OUT/'face-surface-mask.npz',face_ids=np.flatnonzero(faces),triangles=tri[faces],source_uv=uv,source_colors=colors.astype(np.uint8))
eye_region=(((x+.036)/.022)**2+((z-1.54)/.019)**2<1)|(((x-.040)/.022)**2+((z-1.54)/.019)**2<1)
iris=(r>135)&(g>65)&(g<195)&(b<g*.68)&(r-g>35)&eye_region&(before[:,1]<-.045)
landmarks={}
for name,points in [('before',before),('after',co)]:
    centers=[np.median(points[iris&(before[:,0]*sign>0)],axis=0) for sign in [-1,1]]
    delta=centers[1]-centers[0]
    landmarks[name]={'iris_centers_m':[p.tolist() for p in centers],
                     'eye_line_roll_degrees':math.degrees(math.atan2(float(delta[2]),float(delta[0])))}
report={'selected_face_triangles':int(faces.sum()),'head_roll_correction_degrees':10,'landmarks':landmarks,
        'unchanged_body_vertices':int((np.linalg.norm(co-before,axis=1)<1e-8).sum()),
        'max_body_displacement_below_neck_m':float(np.linalg.norm(co[before[:,2]<1.34]-before[before[:,2]<1.34],axis=1).max())}
(OUT/'face-selection.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
