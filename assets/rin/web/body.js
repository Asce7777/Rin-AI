/* Rin's observatory uniform and articulated body.
 * The large forms are sampled, shaped surfaces, not scaled primitive meshes.
 * Profiles, seams and fold relief are deliberately separate: adding vertices
 * cannot substitute for the silhouette and construction of a garment.
 */
import * as T from 'three';

const TAU=Math.PI*2,clamp=T.MathUtils.clamp;
const gaussian=(v,centre,width)=>Math.exp(-(((v-centre)/width)**2));
const signedPower=(v,p)=>Math.sign(v)*Math.abs(v)**p;

/** A curved cross-section surface, with optional local seam/fold relief.
 * Rings: [height, half width, half depth, centre X, centre Z, exponent].
 * Exponent 2 is an ellipse; slightly higher exponents make a tailored rather
 * than cylindrical cross section. No disconnected shapes supply the anatomy.
 */
function tailored(rings,{segments=56,rows=60,start=0,end=TAU,opening=null,detail=null,paint=null,capTop=false,capBottom=false}={}){
  const profile=new T.CatmullRomCurve3(rings.map(r=>new T.Vector3(r[1],r[0],r[2])));
  const centres=new T.CatmullRomCurve3(rings.map(r=>new T.Vector3(r[3]||0,r[4]||0,r[5]||2)));
  const vertices=[],uv=[],colours=[],indices=[],descending=rings.at(-1)[0]<rings[0][0];
  for(let i=0;i<=rows;i++){
    const t=i/rows,p=profile.getPoint(t),c=centres.getPoint(t),e=2/Math.max(1.6,c.z);
    for(let j=0;j<=segments;j++){
      const u=j/segments,edge=opening?.(p.y)??start,a=edge+((opening?TAU-edge:end)-edge)*u,sn=Math.sin(a),cs=Math.cos(a);
      let x=c.x+signedPower(sn,e)*Math.max(.0002,p.x),y=p.y,z=c.y+signedPower(cs,e)*Math.max(.0002,p.z);
      const d=detail?.({x,y,z,t,u,a,sn,cs})||{};
      x+=(d.x||0)+sn*(d.radial||0);y+=d.y||0;z+=(d.z||0)+cs*(d.radial||0);
      vertices.push(x,y,z);uv.push(u,t);
      if(paint){const rgb=paint({x,y,z,t,u,a,sn,cs});colours.push(...rgb.map(value=>clamp(value,0,1)));}
      if(i&&j){const b=i*(segments+1)+j;indices.push(b,b-1,b-segments-2,b,b-segments-2,b-segments-1);}
    }
  }
  if(descending)for(let k=0;k<indices.length;k+=3)[indices[k+1],indices[k+2]]=[indices[k+2],indices[k+1]];
  for(const [enabled,row,top]of [[capTop,0,true],[capBottom,rows,false]])if(enabled){
    let x=0,y=0,z=0;for(let j=0;j<segments;j++){const n=(row*(segments+1)+j)*3;x+=vertices[n];y+=vertices[n+1];z+=vertices[n+2];}
    const centre=vertices.length/3;vertices.push(x/segments,y/segments,z/segments);uv.push(.5,top?0:1);if(paint)colours.push(1,1,1);
    for(let j=0;j<segments;j++){const a=row*(segments+1)+j,b=a+1;const flip=top!==descending;indices.push(centre,flip?b:a,flip?a:b);}
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(vertices,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(indices);
  if(paint)g.setAttribute('color',new T.Float32BufferAttribute(colours,3));g.computeVertexNormals();
  if(!opening&&Math.abs(end-start-TAU)<.001){const n=g.attributes.normal;for(let i=0;i<=rows;i++){const a=i*(segments+1),b=a+segments,v=new T.Vector3(n.getX(a)+n.getX(b),n.getY(a)+n.getY(b),n.getZ(a)+n.getZ(b)).normalize();n.setXYZ(a,v.x,v.y,v.z);n.setXYZ(b,v.x,v.y,v.z);}}
  return g;
}

/** A fabric panel between two independently drawn, curved seam lines. */
function panel(inner,outer,{rows=40,columns=12,bulge=.006,insetU=0,insetT=0,offset=0}={}){
  const a=new T.CatmullRomCurve3(inner.map(p=>new T.Vector3(...p))),b=new T.CatmullRomCurve3(outer.map(p=>new T.Vector3(...p)));
  const p=[],uv=[],ix=[];
  const point=(t,u)=>{const v=a.getPoint(t).lerp(b.getPoint(t),u);v.z+=Math.sin(u*Math.PI)*bulge;return v;};
  for(let i=0;i<=rows;i++)for(let j=0;j<=columns;j++){
    const t=insetT+(1-2*insetT)*i/rows,u=insetU+(1-2*insetU)*j/columns,v=point(t,u);
    if(offset){
      const tangent=point(Math.min(1,t+.001),u).sub(point(Math.max(0,t-.001),u)),across=point(t,Math.min(1,u+.001)).sub(point(t,Math.max(0,u-.001)));
      const normal=new T.Vector3().crossVectors(tangent,across).normalize();if(normal.z<0)normal.negate();v.addScaledVector(normal,offset);
    }
    p.push(...v);uv.push(u,t);if(i&&j){const k=i*(columns+1)+j;ix.push(k,k-columns-2,k-1,k,k-columns-1,k-columns-2);}
  }
  const g=new T.BufferGeometry();g.setAttribute('position',new T.Float32BufferAttribute(p,3));g.setAttribute('uv',new T.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();return g;
}

/** Small, deterministic textile maps. They only supply the weave/grain;
 * seams, hems, toe panels, wrinkles and the body remain real geometry.
 * DataTextures also embed directly into the portable GLB export.
 */
function textile(kind){
  const size=128,colour=new Uint8Array(size*size*4),normal=new Uint8Array(size*size*4);
  const grain=(x,y)=>{
    const n=Math.sin(x*127.1+y*311.7)*43758.5453;return n-Math.floor(n);
  };
  const height=(x,y)=>{
    if(kind==='leather')return .28*grain((x+size)%size,(y+size)%size)+.11*Math.cos(x*.31)*Math.sin(y*.37);
    if(kind==='knit')return .32*Math.cos(x*Math.PI/2)+.12*Math.sin((y+x*.15)*Math.PI/2)+.04*grain(x,y);
    const diagonal=kind==='twill'?(Math.floor(x/2)+Math.floor(y/2))%3<2:((x>>1)+(y>>1))%2===0;
    return (diagonal?.34*Math.cos(x*Math.PI/2):.34*Math.cos(y*Math.PI/2))+.035*grain(x,y);
  };
  for(let y=0;y<size;y++)for(let x=0;x<size;x++){
    const i=(y*size+x)*4,h=height(x,y),dx=height((x+1)%size,y)-height((x-1+size)%size,y),dy=height(x,(y+1)%size)-height(x,(y-1+size)%size);
    const v=Math.round(249+h*10);colour.set([v,v,v,255],i);normal.set([clamp(Math.round(128-dx*56),0,255),clamp(Math.round(128-dy*56),0,255),253,255],i);
  }
  // Canvas sources are supported by the exporter's normal-map convention
  // conversion as well as ordinary PNG embedding. Raw DataTexture sources
  // cannot be passed to that converter's drawImage path.
  const textureFrom=bytes=>{const canvas=document.createElement('canvas');canvas.width=canvas.height=size;canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(bytes),size,size),0,0);const texture=new T.CanvasTexture(canvas);texture.flipY=false;return texture;};
  const map=textureFrom(colour),normalMap=textureFrom(normal);
  map.colorSpace=T.SRGBColorSpace;
  for(const texture of [map,normalMap]){texture.wrapS=texture.wrapT=T.RepeatWrapping;texture.repeat.set(kind==='leather'?5:7,kind==='knit'?10:7);texture.magFilter=T.LinearFilter;texture.minFilter=T.LinearMipmapLinearFilter;texture.generateMipmaps=true;texture.anisotropy=4;texture.needsUpdate=true;}
  return{map,normalMap};
}

export function buildBody({root,joint,mesh,mats,tube,rounded,cloth,ring,ell}){
  // Keep shared palette colours live when the workshop changes a colour.
  for(const [name,source,roughness,kind]of [['jacketFabric','jacket',.87,'woven'],['shirtFabric','lining',.93,'knit'],['leggingFabric','dark',.96,'knit'],['shortFabric','dark',.91,'twill'],['leather','sole',.68,'leather'],['bootLeather','lining',.75,'leather']]){
    mats[name]=mats[source].clone();mats[name].color=mats[source].color;mats[name].roughness=roughness;mats[name].vertexColors=true;
    mats[name].userData={...mats[name].userData,paletteKey:source};
    Object.assign(mats[name],textile(kind));mats[name].normalScale.setScalar(kind==='leather'?.12:.20);
  }
  mats.leather.side=T.DoubleSide;
  mats.seam=new T.MeshStandardMaterial({color:'#595561',roughness:.93});
  mats.creamSeam=new T.MeshStandardMaterial({color:'#a89b86',roughness:.9});
  mats.hardware=new T.MeshStandardMaterial({color:'#9a713e',metalness:.76,roughness:.37});
  mats.bootRubber=new T.MeshStandardMaterial({color:'#292a2e',roughness:.95});
  mats.stitchThread=new T.MeshStandardMaterial({color:'#ffffff',vertexColors:true,roughness:.95});
  const surface=(parent,name,rings,material,options)=>mesh(parent,name,tailored(rings,options),material);
  function skinGeometry(name,g,bones,basis,weightAt,material){
    const p=g.attributes.position,ids=[],weights=[];
    root.updateMatrixWorld(true);
    for(let i=0;i<p.count;i++){
      const w=weightAt(p.getX(i),p.getY(i),p.getZ(i));
      for(let k=0;k<4;k++){const value=w[k]||0;ids.push(value>0?k:0);weights.push(value);}
    }
    g.setAttribute('skinIndex',new T.Uint16BufferAttribute(ids,4));g.setAttribute('skinWeight',new T.Float32BufferAttribute(weights,4));g.applyMatrix4(basis.matrixWorld);
    const skin=new T.SkinnedMesh(g,mats[material]);skin.name=name;root.add(skin);skin.bind(new T.Skeleton(bones));skin.frustumCulled=false;return skin;
  }
  function weighted(name,first,second,rings,material,bendDistance,options={}){
    return skinGeometry(name,tailored(rings,options),[first,second],first,(_x,y)=>{const v=T.MathUtils.smoothstep(-y,bendDistance-.13,bendDistance+.13);return[1-v,v];},material);
  }
  const neutralPaint=({cs})=>{const light=.90+.10*Math.max(0,cs);return[light,light,light];};
  const hips=joint('Hips',root,[0,1.87,0]),spine=joint('Spine',hips,[0,.13,0]);

  // Continuous fitted top: waist, rib cage, chest, shoulder transition, crew
  // neckline. The front relief is in the surface itself, not attached spheres.
  const shirtRings=[[.078,.249,.155],[.13,.239,.148],[.23,.232,.153],[.34,.263,.181],[.46,.305,.209],[.55,.301,.205],[.63,.271,.175],[.69,.213,.130],[.747,.108,.090]];
  surface(spine,'TailoredCreamTop',shirtRings,'shirtFabric',{
    segments:88,rows:96,
    detail:({x,y,cs,sn})=>{
      const front=Math.max(0,cs)**3;
      // Continuous ribcage and bust shaping gives the tank the rounded,
      // fitted silhouette of the sheet without separate spherical volumes.
      const chest=.038*gaussian(y,.505,.138)*(gaussian(x,-.121,.116)+gaussian(x,.121,.116))+.009*gaussian(y,.425,.18);
      const underbust=-.0045*gaussian(y,.358+.09*Math.abs(x),.035)*gaussian(x,0,.245);
      const waistFold=-.0055*gaussian(y,.129+.21*x,.016)*gaussian(x,-.080,.16)+.0037*gaussian(y,.151+.20*x,.018)*gaussian(x,-.090,.17)-.0046*gaussian(y,.246-.26*x,.020)*gaussian(x,.100,.14)+.0027*gaussian(y,.274-.24*x,.020)*gaussian(x,.090,.15);
      return{z:front*(chest+underbust),radial:front*waistFold,y:front*gaussian(y,.747,.030)*-.026};
    },
    paint:({x,y,cs})=>{const front=Math.max(0,cs)**4,crease=front*(.045*gaussian(y,.129+.21*x,.016)*gaussian(x,-.080,.16)+.035*gaussian(y,.246-.26*x,.020)*gaussian(x,.100,.14)+.018*gaussian(y,.359+.09*Math.abs(x),.035));const v=.985-crease-.025*Math.max(0,-cs);return[v,v*.994,v*.978];}
  });
  tube(spine,'CrewNeckBinding',[[-.108,.742,.011],[-.087,.728,.067],[0,.718,.091],[.087,.728,.067],[.108,.742,.011]],.006,'lining');
  tube(spine,'TopLowerHem',[[-.225,.085,.071],[-.13,.078,.134],[0,.078,.158],[.13,.078,.134],[.225,.085,.071]],.0037,'creamSeam');
  surface(spine,'WaistBelowCroppedTop',[[.023,.258,.157],[.071,.247,.151],[.125,.237,.147]],'skin',{rows:24,segments:64});
  // A continuous shoulder/clavicle surface sits under the neckline and
  // jacket. It closes the formerly empty wedges beside the collar when
  // viewed from above or with the head turned.
  surface(spine,'ClavicleAndNeckBase',[[.675,.235,.120],[.705,.200,.115],[.735,.140,.094],[.78,.107,.083],[.86,.084,.077],[.91,.078,.072]],'skin',{rows:44,segments:64,
    detail:({x,y,cs})=>({z:-.003*gaussian(y,.747-.12*Math.abs(x),.012)*gaussian(x,0,.16)*Math.max(0,cs)**4})
  });

  // Cropped jacket. Each fold is local to its seam, elbow or gathered hem;
  // there is no regularly repeating corrugation across the whole garment.
  const jacketRings=[[.095,.305,.186],[.14,.326,.203],[.25,.337,.216],[.40,.350,.231],[.55,.368,.234],[.66,.377,.214],[.725,.310,.174],[.775,.180,.110],[.805,.098,.074]];
  const jacketProfile=new T.CatmullRomCurve3(jacketRings.map(r=>new T.Vector3(r[1],r[0],r[2])));
  const jacketOpening=y=>.61+.20*gaussian(y,.585,.19)-.055*gaussian(y,.795,.055);
  const jacketRadius=y=>{let low=0,high=1;for(let i=0;i<16;i++){const mid=(low+high)/2;if(jacketProfile.getPoint(mid).y<y)low=mid;else high=mid;}return jacketProfile.getPoint((low+high)/2);};
  const jacketPoint=(x,y,lift=.006)=>{
    const p=jacketRadius(y);return[x,y,p.z*Math.sqrt(Math.max(.001,1-(x/p.x)**2))+lift];
  };
  const jacketDetail=({y,a,cs,sn,t})=>{
    const side=Math.abs(sn),front=Math.max(0,cs),back=Math.max(0,-cs);
    const diagonal=.009*Math.sin(y*28+a*3.5)*gaussian(y,.29,.17)*side**3;
    const lowerGather=.009*Math.sin(a*10+.5)*gaussian(y,.132,.037);
    const shoulderFold=.009*Math.sin(a*5-y*17)*gaussian(y,.62,.09)*side**2;
    const backDart=-.008*gaussian(Math.abs(a-Math.PI),.75,.13)*gaussian(y,.40,.23)*back;
    return{radial:diagonal+lowerGather+shoulderFold+backDart,y:.010*Math.sin(a*2+.7)*gaussian(y,.10,.055)};
  };
  surface(spine,'CroppedUtilityJacket',jacketRings,'jacketFabric',{
    opening:jacketOpening,segments:96,rows:96,detail:jacketDetail,
    paint:({y,a,cs,sn})=>{const v=.86+.10*Math.max(0,cs)+.04*Math.sin(y*31+a*4)*gaussian(y,.27,.19)*Math.abs(sn)**3;return[v,v,.985*v];}
  });
  surface(spine,'JacketGatheredHem',[[.092,.307,.189],[.112,.313,.194],[.140,.328,.207]],'sole',{opening:jacketOpening,rows:16,segments:72});
  // A single sewn collar wraps continuously around the nape. Both faces
  // and the thin perimeter share vertices; there are no separate side
  // panels or a disconnected vertical nape wall. The material groups put
  // ivory on the inside with a navy facing border around the whole rim.
  const collarSeamHalf=[[.548,jacketOpening(.548)],[.691,jacketOpening(.691)],[.755,1.26],[.778,1.93],[.790,2.50],[.790,Math.PI]];
  const collarRimHalf=[[.251,.550,.185],[.333,.795,.130],[.374,.963,.027],[.294,.997,-.096],[.160,.990,-.160],[0,.990,-.177]];
  const mirrorCollar=half=>[...half,...half.slice(0,-1).reverse().map(([x,y,z])=>[-x,y,z])];
  const collarSeamParameters=new T.CatmullRomCurve3([...collarSeamHalf,...collarSeamHalf.slice(0,-1).reverse().map(([y,a])=>[y,TAU-a])].map(([y,a])=>new T.Vector3(y,a,0)));
  const collarSeamPoint=t=>{
    const parameter=collarSeamParameters.getPoint(t),y=parameter.x,a=clamp(parameter.y,jacketOpening(y),TAU-jacketOpening(y)),p=jacketRadius(y),sn=Math.sin(a),cs=Math.cos(a),d=jacketDetail({y,a,sn,cs});
    return new T.Vector3(sn*(p.x+d.radial+.001),y+(d.y||0),cs*(p.z+d.radial+.001));
  };
  const collarRim=new T.CatmullRomCurve3(mirrorCollar(collarRimHalf).map(p=>new T.Vector3(...p)));
  const collarPoint=(t,v)=>{
    const p=collarSeamPoint(t).lerp(collarRim.getPoint(t),v),radial=new T.Vector3(p.x,0,p.z).normalize();
    return p.addScaledVector(radial,Math.sin(v*Math.PI)*.005);
  };
  const collarRows=160,collarColumns=28,collarPositions=[],collarUV=[],collarNavy=[],collarCream=[],collarLayerSize=(collarRows+1)*(collarColumns+1);
  for(let layer=0;layer<2;layer++)for(let i=0;i<=collarRows;i++)for(let j=0;j<=collarColumns;j++){
    const t=i/collarRows,v=j/collarColumns,p=collarPoint(t,v);
    const tangent=collarPoint(Math.min(1,t+.0005),v).sub(collarPoint(Math.max(0,t-.0005),v));
    const across=collarPoint(t,Math.min(1,v+.001)).sub(collarPoint(t,Math.max(0,v-.001)));
    const n=new T.Vector3().crossVectors(tangent,across).normalize();
    p.addScaledVector(n,layer===0?.003:-.003);collarPositions.push(...p);collarUV.push(t,v);
  }
  for(let i=0;i<collarRows;i++)for(let j=0;j<collarColumns;j++){
    const a=i*(collarColumns+1)+j,b=a+collarColumns+1,c=b+1,d=a+1;
    collarNavy.push(a,b,c,a,c,d);
    const inside=j>=3&&j<collarColumns-3&&i>=5&&i<collarRows-5?collarCream:collarNavy;
    inside.push(a+collarLayerSize,d+collarLayerSize,c+collarLayerSize,a+collarLayerSize,c+collarLayerSize,b+collarLayerSize);
  }
  const closeCollarEdge=(a,b)=>collarNavy.push(a,a+collarLayerSize,b+collarLayerSize,a,b+collarLayerSize,b);
  for(let i=0;i<collarRows;i++){closeCollarEdge(i*(collarColumns+1),(i+1)*(collarColumns+1));closeCollarEdge((i+1)*(collarColumns+1)+collarColumns,i*(collarColumns+1)+collarColumns);}
  for(let j=0;j<collarColumns;j++){closeCollarEdge(j+1,j);closeCollarEdge(collarRows*(collarColumns+1)+j,collarRows*(collarColumns+1)+j+1);}
  const collarGeometry=new T.BufferGeometry();collarGeometry.setAttribute('position',new T.Float32BufferAttribute(collarPositions,3));collarGeometry.setAttribute('uv',new T.Float32BufferAttribute(collarUV,2));
  collarGeometry.setIndex([...collarNavy,...collarCream]);collarGeometry.addGroup(0,collarNavy.length,0);collarGeometry.addGroup(collarNavy.length,collarCream.length,1);collarGeometry.computeVertexNormals();
  mesh(spine,'ContinuousFlaredStandingCollar',collarGeometry,[mats.jacket,mats.lining]);
  tube(spine,'CollarContinuousBrassRim',Array.from({length:81},(_,i)=>collarRim.getPoint(i/80).toArray()),.0045,'trim');
  for(const s of [-1,1]){
    const side=s<0?'L':'R';
    const zipAt=y=>{const p=jacketRadius(y),a=jacketOpening(y),sn=Math.sin(a)*s,cs=Math.cos(a),d=jacketDetail({y,a:s>0?a:TAU-a,sn,cs});return[sn*(p.x+d.radial),y+(d.y||0),cs*(p.z+d.radial)+.008];};
    const zip=[.104,.19,.29,.40,.51,.61,.71,.765].map(zipAt);
    tube(spine,`JacketFrontBinding${side}`,zip,.010,'sole');
    tube(spine,`JacketBrassZip${side}`,zip.map(p=>[p[0]-s*.003,p[1],p[2]+.007]),.0033,'hardware');
    for(let i=0;i<25;i++){
      const p=zipAt(.111+i*.024);
      rounded(spine,`JacketZipTooth${side}${i}`,[p[0]-s*.002,p[1],p[2]+.008],[.009,.0045,.006],'hardware',.0015);
    }
    const zipSlide=zipAt(side==='L'?.195:.145);
    rounded(spine,`ZipSlider${side}`,[zipSlide[0],zipSlide[1],zipSlide[2]+.010],[.020,.034,.014],'hardware',.005);
    const pull=rounded(spine,`HangingZipPull${side}`,[zipSlide[0],zipSlide[1]-.037,zipSlide[2]+.014],[.011,.047,.008],'trim',.004);pull.rotation.z=s*.12;

    for(const [j,t]of (s>0?[.12,.19]:[.88,.81]).entries()){
      const p=collarPoint(t,.84);p.z+=.008;ell(spine,`CollarStud${side}${j}`,p.toArray(),[.006,.006,.003],'hardware');
    }

    // Angled welt pockets, shoulder darts and front straps sit on the cloth
    // surface, not on floating rectangular front blocks.
    const pocketInner=[[s*.228,.160],[s*.238,.226],[s*.255,.303]].map(p=>jacketPoint(...p,.010));
    const pocketOuter=[[s*.297,.180],[s*.310,.245],[s*.314,.320]].map(p=>jacketPoint(...p,.010));
    mesh(spine,`AngledWeltPocket${side}`,panel(pocketInner,pocketOuter,{rows:24,columns:8,bulge:.012}),'jacket');
    tube(spine,`WeltPocketLip${side}`,[[s*.255,.303],[s*.286,.315],[s*.314,.320]].map(p=>jacketPoint(...p,.019)),.005,'sole');
    tube(spine,`PocketFineZip${side}`,[[s*.257,.306],[s*.286,.318],[s*.310,.322]].map(p=>jacketPoint(...p,.024)),.0022,'trim');
    tube(spine,`ShoulderSeam${side}`,[[s*.198,.748,.109],[s*.279,.731,.114],[s*.358,.697,.102]],.0025,'seam');
    const strapInner=[[s*.270,.356],[s*.285,.481],[s*.286,.617]].map(p=>jacketPoint(...p,.014));
    const strapOuter=[[s*.294,.356],[s*.309,.481],[s*.310,.617]].map(p=>jacketPoint(...p,.014));
    mesh(spine,`CurvedChestUtilityStrap${side}`,panel(strapInner,strapOuter,{rows:28,columns:5,bulge:.002}),'leather');
    const fastener=rounded(spine,`ChestStrapFastener${side}`,jacketPoint(s*.288,.409,.024),[.031,.049,.014],'hardware',.006);fastener.rotation.y=s*.55;
  }
  const shirtBadge=ring(spine,'CreamTopObservatoryBadge',[.132,.535,.247],.025,.0024,'hardware');shirtBadge.rotation.set(.1,.35,-.40);
  tube(spine,'CreamTopBadgeOrbit',[[.097,.522,.259],[.132,.548,.254],[.167,.540,.240]],.0018,'trim');
  const onBack=(x,y,lift=.009)=>{const p=jacketPoint(x,y,lift);p[2]*=-1;return p;};
  tube(spine,'JacketBackObservatoryInsignia',Array.from({length:65},(_,i)=>{const a=i/64*TAU;return onBack(Math.cos(a)*.101,.506+Math.sin(a)*.101);}),.0045,'trim');
  tube(spine,'JacketBackOrbit',[onBack(-.150,.455),onBack(0,.506,.012),onBack(.150,.557)],.0037,'trim');
  tube(spine,'JacketBackYoke',[onBack(-.325,.621),onBack(-.20,.655),onBack(0,.666),onBack(.20,.655),onBack(.325,.621)],.0028,'seam');
  tube(spine,'BackInsigniaStarVertical',[onBack(.020,.526,.014),onBack(.020,.552,.014)],.0022,'trim');
  tube(spine,'BackInsigniaStarAcross',[onBack(.007,.539,.014),onBack(.033,.539,.014)],.0022,'trim');

  // The lower rise changes continuously from one waist ellipse to the
  // two-lobed cross section of the short legs. That saddle gives a real
  // crotch/seat transition, instead of a flat plate over two thigh tubes.
  const shortsRiseRings=[[.180,.274,.173],[.115,.301,.191],[.015,.333,.208],[-.085,.342,.202],[-.165,.350,.190]];
  const shortsRiseDetail=({x,y,z,cs,sn})=>{
    const blend=T.MathUtils.smoothstep(-y,.018,.165),legX=Math.abs(sn)*.350-.174;
    const joinedDepth=Math.sqrt(Math.max(0,1-(legX/.176)**2))*.190;
    const saddle=(Math.sign(cs)*joinedDepth-z)*blend;
    return{z:saddle+.004*gaussian(x,0,.033)*Math.max(0,cs)**7*(1-blend),radial:.003*Math.sin(x*48+y*24)*gaussian(y,-.06,.07)*Math.max(0,cs)**4*(1-blend)};
  };
  const riseProfile=new T.CatmullRomCurve3(shortsRiseRings.map(r=>new T.Vector3(r[1],r[0],r[2])));
  const risePoint=(x,y,lift=.003)=>{
    let low=0,high=1;for(let i=0;i<16;i++){const mid=(low+high)/2;if(riseProfile.getPoint(mid).y>y)low=mid;else high=mid;}
    const p=riseProfile.getPoint((low+high)/2),sn=clamp(x/p.x,-1,1),cs=Math.sqrt(Math.max(0,1-sn*sn)),z=p.z*cs,d=shortsRiseDetail({x,y,z,sn,cs});
    return[x+sn*d.radial,y,z+d.z+cs*d.radial+lift];
  };
  const shortsRise=surface(hips,'TailoredShortsRise',shortsRiseRings,'shortFabric',{
    segments:96,rows:72,detail:shortsRiseDetail,
    paint:({x,y,cs})=>{const v=.91+.09*Math.max(0,cs)-.025*gaussian(y,-.13,.03)*gaussian(x,0,.055);return[v,v,v];}
  });
  surface(hips,'LeatherWaistBelt',[[.105,.304,.194],[.170,.290,.186]],'leather',{segments:72,rows:10,paint:neutralPaint});
  rounded(hips,'WaistBrassBuckle',[-.027,.139,.201],[.106,.072,.026],'hardware',.014);
  rounded(hips,'BuckleDarkCentre',[-.027,.139,.217],[.070,.037,.008],'sole',.007);
  tube(hips,'BuckleProng',[[-.020,.139,.224],[.024,.139,.224]],.004,'hardware');
  const riseThreads=[],legBones={};
  for(const s of [-1,1]){
    const side=s<0?'L':'R';
    for(let i=0;i<3;i++){
      const x=s*(.11+i*.077),z=.190-i*.018;
      rounded(hips,`StitchedBeltLoop${side}${i}`,[x,.137,z+.004],[.022,.103,.017],'dark',.005);
    }
    riseThreads.push(tube(hips,`ShortsPocketOpening${side}`,[risePoint(s*.105,.087),risePoint(s*.175,.035),risePoint(s*.262,-.006)],.0031,'seam'));
    riseThreads.push(tube(hips,`ShortsPocketDoubleStitch${side}`,[risePoint(s*.109,.070),risePoint(s*.177,.017),risePoint(s*.258,-.022)],.0015,'creamSeam'));
    const fly=side==='L';if(fly)riseThreads.push(tube(hips,'ShortsFlyStitch',[risePoint(.025,.092),risePoint(.027,-.030),risePoint(.008,-.122)],.0024,'seam'));
  }

  const neck=joint('Neck',spine,[0,.87,0]);
  surface(neck,'SculptedNeck',[[0,.082,.078],[.095,.077,.073],[.18,.082,.074],[.225,.100,.082]],'skin',{segments:48,rows:30});
  surface(neck,'ObservatoryChoker',[[.015,.082,.080],[.055,.082,.080]],'sole',{segments:48,rows:8});
  rounded(neck,'ChokerBrassClasp',[0,.035,.084],[.032,.029,.012],'hardware',.006);
  tube(neck,'Necklace',[[0,.020,.084],[-.088,-.085,.103],[0,-.135,.122],[.088,-.085,.103],[0,.020,.084]],.004,'sole');
  rounded(neck,'NecklaceCentreTag',[0,-.135,.130],[.025,.039,.009],'hardware',.006);

  for(const s of [-1,1]){
    const side=s<0?'L':'R',shoulder=joint(`Shoulder${side}`,spine,[s*.405,.71,0]);
    const elbow=joint(`Elbow${side}`,shoulder,[s*.012,-.43,0]),wrist=joint(`Wrist${side}`,elbow,[0,-.43,0]);
    const sleeveRings=[[.050,.016,.028,-s*.028,-.006],[.015,.079,.083,-s*.026,-.003],[-.050,.116,.123,-s*.017,0],[-.140,.132,.137,-s*.008,.003],[-.245,.137,.142,s*.004,.004],[-.350,.133,.139,s*.009,.008],[-.430,.145,.143,s*.007,.014],[-.490,.133,.130,s*.004,.007],[-.543,.112,.113,0,.003],[-.591,.100,.102,0,0]];
    weighted(`ShapedThreeQuarterSleeve${side}`,shoulder,elbow,sleeveRings,'jacketFabric',.43,{
      rows:72,segments:56,capTop:true,
      detail:({y,a,sn,cs})=>{
        const elbowGather=.011*Math.sin(a*4+y*39+s*.8)*gaussian(y,-.455,.083);
        const shoulderDrape=.007*Math.sin(a*3-y*17)*gaussian(y,-.24,.13);
        const hemFold=.004*Math.sin(a*7+s)*gaussian(y,-.548,.032);
        const seamDimple=-.004*gaussian(a,s>0?Math.PI*.52:Math.PI*1.48,.08)*gaussian(y,-.23,.21);
        return{radial:elbowGather+shoulderDrape+hemFold+seamDimple,z:.004*gaussian(y,-.17,.15)};
      },
      paint:({y,a,cs})=>{const crease=.055*Math.sin(a*5+y*44+s*.8)*gaussian(y,-.46,.09),v=.89+.08*Math.max(0,cs)+crease;return[v,v,v];}
    });
    // Two overlapping cuff rolls give a real turned-back sleeve edge.
    surface(elbow,`RolledCuffOuter${side}`,[[-.079,.149,.144],[-.127,.142,.137],[-.173,.129,.125],[-.210,.113,.111]],'shirtFabric',{
      rows:36,segments:64,detail:({a,y})=>({radial:.006*Math.sin(a*6+y*33)+.004*Math.sin(a*3-y*22),y:.007*Math.cos(a*3+s)}),paint:({a})=>{const v=.95+.035*Math.cos(a*6);return[v,v,v];}
    });
    surface(elbow,`RolledCuffLip${side}`,[[-.193,.117,.114],[-.216,.119,.115],[-.231,.106,.104]],'lining',{rows:18,segments:56,detail:({a,y})=>({radial:.003*Math.cos(a*5+y*18),y:.004*Math.sin(a*3)})});
    tube(elbow,`CuffTurnedSeam${side}`,[[-.104,-.220,.032],[-.061,-.226,.095],[0,-.230,.116],[.067,-.224,.090],[.109,-.216,.019]],.0022,'creamSeam');
    surface(elbow,`ContouredForearm${side}`,[[-.204,.073,.073],[-.263,.069,.070],[-.325,.062,.064],[-.385,.056,.057],[-.445,.054,.053]],'skin',{rows:40,segments:48,detail:({y,cs})=>({z:.004*gaussian(y,-.28,.08)*Math.max(0,cs)**3})});

    // Sleeve patch follows the outward-facing plane rather than floating on
    // the front of the arm. Its badge is kept intentionally legible at 440px.
    const patch=rounded(shoulder,`ObservatorySleevePatch${side}`,[s*.132,-.195,.027],[.010,.143,.105],'sole',.008);patch.rotation.z=-s*.08;
    const sleeveOrbit=ring(shoulder,`SleeveOrbitBadge${side}`,[s*.141,-.191,.027],.035,.0027,'trim');sleeveOrbit.rotation.y=s*Math.PI/2;
    tube(shoulder,`SleeveBadgeOrbitLine${side}`,[[s*.145,-.209,-.017],[s*.146,-.191,.027],[s*.145,-.173,.071]],.0025,'trim');
    const sleeveTab=rounded(shoulder,`SleeveUtilityTab${side}`,[s*.123,-.303,.078],[.016,.066,.038],'trim',.005);sleeveTab.rotation.z=-s*.12;

    surface(wrist,`LeatherGloveWrist${side}`,[[.020,.060,.058],[-.015,.065,.060],[-.067,.061,.053]],'leather',{rows:22,segments:40,paint:neutralPaint});
    rounded(wrist,`GloveBrassClasp${side}`,[0,-.013,.063],[.045,.048,.013],'hardware',.008);
    surface(wrist,`ShapedGlovePalm${side}`,[[-.047,.049,.030],[-.078,.064,.034],[-.119,.065,.032],[-.148,.053,.028]],'leather',{rows:30,segments:40,paint:neutralPaint,capBottom:true});
    tube(wrist,`GlovePalmSeam${side}`,[[-.047,-.064,.023],[-.059,-.096,.030],[-.052,-.127,.027]],.002,'seam');
    const lengths=[.069,.087,.080,.060];
    for(let f=0;f<4;f++){
      const finger=joint(`Finger${side}${f}`,wrist,[s*(f-1.5)*.027,-.134+Math.abs(f-1.5)*.007,.012]),length=lengths[f];
      surface(finger,`FingerlessGlove${side}${f}`,[[.013,.014,.018],[-.009,.016,.018],[-.027,.014,.017,0,.004]],'leather',{rows:14,segments:20,capTop:true,paint:neutralPaint});
      surface(finger,`ArticulatedFinger${side}${f}`,[[-.024,.0125,.015,0,.004],[-.039,.013,.014,0,.006],[-length+.018,.011,.013,0,.014],[-length+.004,.008,.009,0,.021],[-length,.001,.002,0,.023]],'skin',{rows:24,segments:20,capBottom:true});
      tube(finger,`FingerCrease${side}${f}`,[[-.009,-.039,.017],[0,-.041,.020],[.009,-.039,.017]],.0009,'mouth');
    }
    const thumbFrame=new T.Group();thumbFrame.name=`ThumbPalmAngle${side}`;thumbFrame.position.set(-s*.052,-.084,.014);thumbFrame.rotation.z=-s*.70;wrist.add(thumbFrame);
    const thumb=joint(`Thumb${side}`,thumbFrame,[0,0,0]);
    surface(thumb,`ShapedThumb${side}`,[[.005,.019,.021],[-.022,.019,.020,0,.004],[-.043,.016,.017,0,.011],[-.060,.011,.012,0,.018],[-.066,.002,.003,0,.020]],'skin',{rows:28,segments:24,capTop:true,capBottom:true});

    const hip=joint(`Hip${side}`,hips,[s*.174,-.12,0]),knee=joint(`Knee${side}`,hip,[0,-.72,0]),ankle=joint(`Ankle${side}`,knee,[0,-.70,0]);
    legBones[side]=hip;
    const legRings=[[.045,.155,.171],[0,.166,.176],[-.115,.170,.176,s*.007,-.003],[-.265,.153,.151,s*.009,-.006],[-.415,.127,.122,s*.005,-.003],[-.565,.102,.102,0,.004],[-.675,.091,.095,0,.008],[-.745,.092,.100,0,.006],[-.840,.105,.115,s*.006,-.011],[-.960,.107,.119,s*.008,-.018],[-1.080,.096,.103,s*.006,-.014],[-1.235,.074,.080,0,-.005],[-1.420,.060,.066,0,0]];
    weighted(`AnatomicalLeggings${side}`,hip,knee,legRings,'leggingFabric',.72,{
      rows:96,segments:56,capTop:true,
      detail:({y,a,cs,sn})=>({z:.007*gaussian(y,-.687,.047)*Math.max(0,cs)**4-.004*gaussian(y,-.727,.04)*Math.max(0,-cs)**4,x:s*.003*gaussian(y,-.95,.14),radial:.0014*Math.sin(a*4+y*42)*gaussian(y,-.75,.07)}),
      paint:({y,a,cs})=>{const v=.86+.12*Math.max(0,cs)-.025*gaussian(y,-.73,.05)*Math.max(0,-cs)**3;return[v,v,v];}
    });
    const shortLegGeometry=tailored([[.045,.168,.185],[-.020,.176,.191],[-.095,.175,.188],[-.155,.169,.179],[-.198,.161,.169]],{
      rows:40,segments:56,
      detail:({y,a,sn,cs})=>({radial:.0035*Math.sin(a*5+y*24)*gaussian(y,-.12,.07)-.0018*gaussian(a,s>0?Math.PI/2:Math.PI*1.5,.035),y:.017*Math.max(0,sn*s)*gaussian(y,-.198,.030)}),
      paint:({cs,a})=>{const v=.90+.10*Math.max(0,cs)-.12*gaussian(a,s>0?Math.PI/2:Math.PI*1.5,.030);return[v,v,v];}
    });
    skinGeometry(`TailoredShortLeg${side}`,shortLegGeometry,[hips,hip],hip,(_x,y)=>{const v=T.MathUtils.smoothstep(-y,-.035,.180);return[1-v,v];},'shortFabric');
    surface(hip,`TurnedShortsHem${side}`,[[-.178,.166,.176],[-.198,.163,.172],[-.208,.158,.167]],'dark',{rows:14,segments:56,detail:({a})=>({y:.015*Math.max(0,Math.sin(a)*s)})});
    tube(hip,`ShortsHemTopstitch${side}`,[[-.151,-.192+(s<0?.013:0),.057],[-.099,-.194,.137],[0,-.196,.176],[.099,-.194,.137],[.151,-.192+(s>0?.013:0),.057]],.0018,'seam');
    tube(hip,`ShortLegSideSeam${side}`,[[s*.176,-.033,.024],[s*.176,-.102,.022],[s*.165,-.178,.021]],.002,'seam');

    // Boot last: a close ankle, sloped instep and a broad forward toe box.
    // Super-elliptic lower sections make flat soles and rounded square toes.
    const bootRings=[[.155,.080,.084,0,0,2.1],[.115,.090,.092,0,0,2.2],[.045,.097,.110,0,.008,2.3],[-.045,.108,.147,0,.034,2.7],[-.120,.127,.205,0,.075,3.0],[-.200,.136,.229,0,.089,3.4],[-.247,.134,.232,0,.091,3.5]];
    surface(ankle,`PanelledUtilityBoot${side}`,bootRings,'bootLeather',{rows:64,segments:64,capTop:true,capBottom:true,paint:neutralPaint});
    surface(ankle,`BootAnkleCollar${side}`,[[.156,.083,.088],[.139,.093,.098],[.105,.094,.101]],'sole',{rows:18,segments:48});
    surface(ankle,`BootHeelAndQuarter${side}`,[[.116,.095,.098],[.040,.102,.115],[-.070,.115,.152,0,.028,2.7],[-.168,.131,.209,0,.065,3.0],[-.231,.138,.234,0,.086,3.4]],'jacket',{
      rows:45,segments:48,start:Math.PI*.53,end:Math.PI*1.47
    });
    surface(ankle,`BootWelt${side}`,[[-.234,.138,.236,0,.090,3.5],[-.251,.143,.241,0,.090,3.6],[-.267,.143,.241,0,.090,3.6]],'creamSeam',{rows:12,segments:64});
    surface(ankle,`BootSculptedRubberSole${side}`,[[-.260,.143,.242,0,.090,3.6],[-.285,.146,.244,0,.090,3.6],[-.308,.139,.237,0,.090,3.6],[-.316,.133,.230,0,.090,3.5]],'bootRubber',{
      rows:24,segments:64,capBottom:true,detail:({a,y})=>({y:.006*Math.cos(a*2)*gaussian(y,-.303,.020)})
    });
    // A shaped toe overlay and curved tongue share the contours of the last.
    surface(ankle,`BootReinforcedToe${side}`,[[-.133,.132,.210,0,.079,3.1],[-.180,.140,.231,0,.089,3.5],[-.228,.140,.238,0,.092,3.5]],'lining',{rows:24,segments:36,start:-1.02,end:1.02,detail:()=>({z:.003})});
    const tongueLeft=[[-.043,.138,.089],[-.045,.056,.124],[-.055,-.038,.178],[-.071,-.117,.251]],tongueRight=tongueLeft.map(p=>[-p[0],p[1],p[2]]);
    mesh(ankle,`CurvedBootTongue${side}`,panel(tongueLeft,tongueRight,{rows:36,columns:12,bulge:.012}),'sole');
    mesh(ankle,`CreamBootTongueTop${side}`,panel([[-.045,.146,.091],[-.050,.091,.111],[-.041,.028,.137]],[[.045,.146,.091],[.050,.091,.111],[.041,.028,.137]],{rows:24,columns:12,bulge:.009}),'lining');
    tube(ankle,`BootTongueTopStitch${side}`,[[-.033,.135,.101],[0,.139,.108],[.033,.135,.101]],.0017,'creamSeam');
    rounded(ankle,`BootTongueFastener${side}`,[0,.085,.132],[.029,.027,.009],'hardware',.006);
    for(let i=0;i<5;i++){
      const y=.101-i*.041,z=.106+i*.032,x=.048+i*.003;
      tube(ankle,`CrossedBootLaceA${side}${i}`,[[-x,y,z],[0,y-.018,z+.018],[x,y-.027,z+.024]],.0038,'dark');
      tube(ankle,`CrossedBootLaceB${side}${i}`,[[x,y,z],[-.004,y-.018,z+.020],[-x,y-.027,z+.024]],.0038,'dark');
      for(const e of [-1,1])ring(ankle,`BootEyelet${side}${i}${e}`,[e*x,y,z+.003],.007,.0023,'hardware');
    }
    tube(ankle,`ToeCapStitch${side}`,[[-.112,-.146,.199],[-.080,-.147,.277],[0,-.148,.301],[.080,-.147,.277],[.112,-.146,.199]],.002,'creamSeam');
    for(const e of [-1,1]){
      const strap=rounded(ankle,`BootAnkleFastener${side}${e}`,[e*.101,.070,.030],[.024,.094,.104],'jacket',.012);strap.rotation.z=e*.055;
      const buckle=ring(ankle,`BootStrapBuckle${side}${e}`,[e*.116,.072,.050],.020,.0045,'hardware');buckle.rotation.y=e*Math.PI/2;
    }
    for(let i=0;i<5;i++)for(const e of [-1,1]){
      const tread=rounded(ankle,`SeparatedSoleLug${side}${i}${e}`,[e*.093,-.304,-.076+i*.080],[.079,.027,.048],'bootRubber',.008);tread.rotation.z=e*.065;
    }
    const heelTab=mesh(ankle,`BootPullTab${side}`,panel([[-.022,.165,-.080],[-.021,.213,-.094],[-.018,.175,-.110]],[[.022,.165,-.080],[.021,.213,-.094],[.018,.175,-.110]],{rows:18,columns:5,bulge:0}),'trim');

    // Utility pouch construction: softened shell, flap, stitched rim and
    // metal strap. Keep hardware compact enough to preserve the waist line.
    const pouchScale=side==='L'?.78:1,pouchX=s*.344,pouchY=side==='L'?-.033:-.067,pouchZ=side==='L'?-.034:-.003;
    const pouch=rounded(hips,`UtilityPouchShell${side}`,[pouchX,pouchY,pouchZ],[.112*pouchScale,.205*pouchScale,.098],'jacket',.021);pouch.rotation.z=-s*.07;
    rounded(hips,`UtilityPouchFlap${side}`,[pouchX,pouchY+.066*pouchScale,pouchZ+.056],[.116*pouchScale,.074*pouchScale,.018],'sole',.014);
    rounded(hips,`PouchLeatherStrap${side}`,[pouchX,pouchY-.004,pouchZ+.066],[.026,.144*pouchScale,.010],'sole',.006);
    rounded(hips,`UtilityPouchBrassLatch${side}`,[pouchX,pouchY+.018,pouchZ+.074],[.031,.043,.010],'hardware',.006);
    tube(hips,`PouchEdgeStitch${side}`,[[pouchX-.042*pouchScale,pouchY-.071*pouchScale,pouchZ+.051],[pouchX-.041*pouchScale,pouchY-.086*pouchScale,pouchZ+.051],[pouchX+.041*pouchScale,pouchY-.086*pouchScale,pouchZ+.051],[pouchX+.042*pouchScale,pouchY-.071*pouchScale,pouchZ+.051]],.0015,'seam');
  }
  // The rise uses the same longitudinal blend as the short legs, translated
  // from each hip's local Y into pelvis Y. Matching the shared boundary's
  // weights keeps the saddle joined during sitting and deep hip bends.
  // Seam threads use those identical weights and cannot float away.
  const riseWeights=(x,y)=>{
    const amount=T.MathUtils.smoothstep(-(y+.120),-.035,.180),right=T.MathUtils.smoothstep(x,-.085,.085);
    return[1-amount,amount*(1-right),amount*right];
  };
  hips.remove(shortsRise);
  skinGeometry('TailoredShortsRise',shortsRise.geometry,[hips,legBones.L,legBones.R],hips,riseWeights,'shortFabric');
  const threadPosition=[],threadNormal=[],threadUV=[],threadColour=[],threadIndex=[];
  for(const object of riseThreads){
    const g=object.geometry,p=g.attributes.position,n=g.attributes.normal,uv=g.attributes.uv,offset=threadPosition.length/3,c=object.material.color;
    threadPosition.push(...p.array);threadNormal.push(...n.array);threadUV.push(...uv.array);
    for(let i=0;i<p.count;i++)threadColour.push(c.r,c.g,c.b);
    for(const index of g.index.array)threadIndex.push(index+offset);
    hips.remove(object);g.dispose();
  }
  const threadGeometry=new T.BufferGeometry();threadGeometry.setAttribute('position',new T.Float32BufferAttribute(threadPosition,3));threadGeometry.setAttribute('normal',new T.Float32BufferAttribute(threadNormal,3));threadGeometry.setAttribute('uv',new T.Float32BufferAttribute(threadUV,2));threadGeometry.setAttribute('color',new T.Float32BufferAttribute(threadColour,3));threadGeometry.setIndex(threadIndex);
  skinGeometry('DeformingShortsPocketAndFlyStitches',threadGeometry,[hips,legBones.L,legBones.R],hips,riseWeights,'stitchThread');
  // A short hanging instrument tag on one hip supplies the reference's
  // deliberate asymmetry without obscuring the shaped trousers.
  ring(hips,'UtilityCarabiner',[.295,.066,.114],.033,.006,'hardware').rotation.y=.35;
  tube(hips,'UtilityHangingChain',[[.300,.038,.126],[.405,-.053,.130],[.399,-.205,.134]],.005,'hardware');
  rounded(hips,'InstrumentToolTagFrame',[.397,-.252,.134],[.056,.112,.018],'hardware',.012);
  rounded(hips,'InstrumentToolTagInset',[.397,-.250,.146],[.038,.081,.007],'teal',.008);
  return{hips,spine,neck};
}
