from pathlib import Path
import bpy,numpy as np
ROOT=Path(__file__).resolve().parents[1]
bpy.ops.wm.open_mainfile(filepath=str(ROOT/'assets/rin/blender/face-v2/rin-face-v2.blend'))
o=bpy.data.objects['Rin_FullResolution_Body']
p=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',p);p=p.reshape(-1,3)
c=np.load(ROOT/'assets/rin/blender/production-v3/build-inputs.npz')['colors']
mask=(p[:,0]>.29)&(p[:,2]<1)&(p[:,2]>.82)
np.savez(ROOT/'.test_runs/rin-hand.npz',p=p[mask],c=c[mask],source_points=p)
print('HAND',p[mask].min(0),p[mask].max(0),mask.sum(),flush=True)
