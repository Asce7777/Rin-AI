"""Repair undefined tangent directions at collapsed/degenerate UV triangles."""
from pathlib import Path
import json,struct
import numpy as np
def repair_tangents(path):
    raw=bytearray(Path(path).read_bytes());length=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+length]);binary=28+length;fixed=0
    def array(index,size):
        a=doc['accessors'][index];v=doc['bufferViews'][a['bufferView']]
        return np.ndarray((a['count'],size),dtype='<f4',buffer=raw,offset=binary+v.get('byteOffset',0)+a.get('byteOffset',0),strides=(v.get('byteStride',size*4),4))
    for mesh in doc['meshes']:
        for primitive in mesh['primitives']:
            attrs=primitive['attributes']
            if 'TANGENT' not in attrs:continue
            tangent=array(attrs['TANGENT'],4);normal=array(attrs['NORMAL'],3)
            xyz=tangent[:,:3].copy();xyz-=normal*np.sum(xyz*normal,axis=1,keepdims=True)
            lengths=np.linalg.norm(xyz,axis=1);bad=(lengths<1e-8)|~np.isfinite(lengths)
            if bad.any():
                n=normal[bad];axes=np.zeros_like(n);axes[np.arange(len(n)),np.argmin(np.abs(n),axis=1)]=1
                xyz[bad]=np.cross(axes,n);fixed+=int(bad.sum())
            xyz/=np.maximum(np.linalg.norm(xyz,axis=1,keepdims=True),1e-12)
            tangent[:,:3]=xyz;tangent[:,3]=np.where(tangent[:,3]<0,-1,1)
    Path(path).write_bytes(raw);return fixed
if __name__=='__main__':
    import sys
    print('Repaired tangent directions:',repair_tangents(sys.argv[1]))
