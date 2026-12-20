/* Editable curved surfaces and smooth two-bone skinning for Rin's v2 mesh. */
import * as T from 'three';
export function loft(rings,{segments=40,start=0,end=Math.PI*2,fold=0}={}) {
  if(rings.length>3){
    const shape=new T.CatmullRomCurve3(rings.map(r=>new T.Vector3(r[1],r[0],r[2])));
    const offset=new T.CatmullRomCurve3(rings.map(r=>new T.Vector3(r[3]||0,r[4]||0,0)));
    const n=Math.max(24,rings.length*4);rings=Array.from({length:n+1},(_,i)=>{const p=shape.getPoint(i/n),o=offset.getPoint(i/n);return[p.y,p.x,p.z,o.x,o.y];});
  }
  const p=[],uv=[],indices=[];
  for(let i=0;i<rings.length;i++){
    const [y,rx,rz,cx=0,cz=0]=rings[i];
    for(let j=0;j<=segments;j++){
      const a=start+(end-start)*j/segments,f=1+fold*Math.sin(a*7+i*.82)*Math.sin(Math.PI*i/(rings.length-1));
      p.push(cx+Math.sin(a)*rx*f,y,cz+Math.cos(a)*rz*f);uv.push(j/segments,i/(rings.length-1));
      if(i&&j){const b=i*(segments+1)+j;indices.push(b,b-1,b-segments-2,b,b-segments-2,b-segments-1);}
    }
  }
  if(rings.at(-1)[0]<rings[0][0])for(let k=0;k<indices.length;k+=3)[indices[k+1],indices[k+2]]=[indices[k+2],indices[k+1]];
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(indices);g.computeVertexNormals();
  if(Math.abs(end-start-Math.PI*2)<.001){const normal=g.attributes.normal;for(let i=0;i<rings.length;i++){const a=i*(segments+1),b=a+segments,v=new T.Vector3(normal.getX(a)+normal.getX(b),normal.getY(a)+normal.getY(b),normal.getZ(a)+normal.getZ(b)).normalize();normal.setXYZ(a,...v);normal.setXYZ(b,...v);}}
  return g;
}

export function strand(points,width,depth=.018,segments=24){
  const curve=new T.CatmullRomCurve3(points.map(p=>new T.Vector3(...p))),vertices=[],uv=[],indices=[];
  const sides=10;
  for(let i=0;i<=segments;i++){
    const t=i/segments,p=curve.getPoint(t),tan=curve.getTangent(t).normalize();
    const across=new T.Vector3().crossVectors(tan,new T.Vector3(0,0,1)).normalize();
    const normal=new T.Vector3().crossVectors(across,tan).normalize();
    const taper=Math.max(.008,Math.pow(Math.sin(Math.PI*(.16+.84*t)),.75))*(1-t*.7);
    for(let j=0;j<=sides;j++){
      const a=j/sides*Math.PI*2,v=p.clone().addScaledVector(across,Math.cos(a)*width*taper).addScaledVector(normal,Math.sin(a)*depth*taper);
      vertices.push(...v);
      uv.push(j/sides,1-t);
      if(i&&j){let b=i*(sides+1)+j;indices.push(b,b-sides-2,b-1,b,b-sides-1,b-sides-2);}
    }
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(vertices,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(indices);g.computeVertexNormals();return g;
}

export function skinTube(root,first,second,rings,material,name,bendDistance) {
  const geometry=loft(rings,{segments:32,fold:name.includes('Sleeve')?.035:0});
  const p=geometry.attributes.position,ids=[],weights=[];
  root.updateMatrixWorld(true);
  for(let i=0;i<p.count;i++){
    const y=-p.getY(i),v=T.MathUtils.smoothstep(y,bendDistance-.11,bendDistance+.11);
    ids.push(0,v>0?1:0,0,0);weights.push(1-v,v,0,0);
  }
  geometry.setAttribute('skinIndex',new T.Uint16BufferAttribute(ids,4));geometry.setAttribute('skinWeight',new T.Float32BufferAttribute(weights,4));
  geometry.applyMatrix4(first.matrixWorld);
  const mesh=new T.SkinnedMesh(geometry,material);mesh.name=name;root.add(mesh);
  mesh.bind(new T.Skeleton([first,second]));mesh.frustumCulled=false;
  return mesh;
}
